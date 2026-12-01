"""Frames between two endpoints in the same atom order, for viewing or as a NEB guess.

Two interpolations:

* ``linear`` - straight lines in Cartesian space after superposition. Simple,
  but a group that rotates passes through itself (bonds shrink mid-way).
* ``idpp`` - image dependent pair potential (Smidstrup et al., J. Chem. Phys.
  140, 214106 (2014)). Each frame's interatomic distances are pulled towards
  the linear interpolation of the endpoint distances, with springs keeping the
  frames evenly spaced along the path, so rotations stay rotations and atoms
  do not run into each other.

Pure numpy; no Qt, no SciPy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

INTERP_IDPP = "idpp"
INTERP_LINEAR = "linear"
INTERPOLATIONS = (INTERP_IDPP, INTERP_LINEAR)

IDPP_MAX_STEPS = 400
IDPP_STEP = 0.1  # fraction of the force taken per step
IDPP_MAX_MOVE = 0.05  # A per atom per step
IDPP_FORCE_TOL = 0.01
IDPP_SPRING = 1.0
MAX_FRAMES = 500
CONSTRAINT_ITERATIONS = 300
CONSTRAINT_TOLERANCE = 1e-3  # A
CONSTRAINT_RELAXATION = 0.8


class Cancelled(Exception):
    """The caller's progress callback asked to stop."""


def _kabsch_onto(moving: np.ndarray, target: np.ndarray) -> np.ndarray:
    from .core import apply_transform, kabsch

    rot, shift = kabsch(moving, target)
    return apply_transform(moving, rot, shift)


def linear_frames(start: np.ndarray, end: np.ndarray, count: int) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    return [start + (end - start) * t for t in np.linspace(0.0, 1.0, count)]


def _idpp_gradient(x: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Energy and gradient of the IDPP objective for a stack of frames.

    ``x``: (frames, atoms, 3); ``target``: (frames, atoms, atoms) distances.
    """
    diff = x[:, :, None, :] - x[:, None, :, :]
    d = np.sqrt((diff**2).sum(-1))
    n = x.shape[1]
    eye = np.eye(n, dtype=bool)[None]
    d_safe = np.where(eye, 1.0, d)
    d_safe = np.maximum(d_safe, 1e-3)
    w = d_safe**-4
    delta = d_safe - target
    energy = 0.5 * np.where(eye, 0.0, w * delta**2).sum(axis=(1, 2))
    # d/dd of d^-4 (d - D)^2, summed over j for each atom i.
    de_dd = np.where(eye, 0.0, -4.0 * d_safe**-5 * delta**2 + 2.0 * w * delta)
    grad = (de_dd[..., None] * diff / d_safe[..., None]).sum(axis=2)
    return energy, grad


def idpp_frames(
    start: np.ndarray,
    end: np.ndarray,
    count: int,
    max_steps: int = IDPP_MAX_STEPS,
    progress=None,
) -> list[np.ndarray]:
    """IDPP path with ``count`` frames including both ends (which stay fixed).

    ``progress(step, max_steps)`` is called every few steps; returning False
    stops the optimisation with :class:`Cancelled`.
    """
    frames = linear_frames(start, end, count)
    if count <= 2 or len(start) < 2:
        return frames
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    d0 = np.linalg.norm(start[:, None] - start[None], axis=-1)
    d1 = np.linalg.norm(end[:, None] - end[None], axis=-1)
    ts = np.linspace(0.0, 1.0, count)
    target = np.array([(1 - t) * d0 + t * d1 for t in ts[1:-1]])
    path = np.array(frames)
    for step in range(max_steps):
        if progress is not None and step % 5 == 0 and progress(step, max_steps) is False:
            raise Cancelled()
        inner = path[1:-1]
        _, grad = _idpp_gradient(inner, target)
        force = -grad
        # NEB: keep only the perpendicular part of the true force and add
        # springs along the tangent so the frames stay evenly spaced.
        tangent = path[2:] - path[:-2]
        norms = np.linalg.norm(tangent.reshape(len(inner), -1), axis=1)
        norms[norms == 0] = 1.0
        tangent = tangent / norms[:, None, None]
        parallel = (force * tangent).sum(axis=(1, 2))
        force = force - parallel[:, None, None] * tangent
        ahead = np.linalg.norm((path[2:] - path[1:-1]).reshape(len(inner), -1), axis=1)
        behind = np.linalg.norm((path[1:-1] - path[:-2]).reshape(len(inner), -1), axis=1)
        force = force + (IDPP_SPRING * (ahead - behind))[:, None, None] * tangent
        biggest = np.abs(force).max()
        if biggest < IDPP_FORCE_TOL:
            break
        step = force * IDPP_STEP
        move = np.linalg.norm(step, axis=-1).max()
        if move > IDPP_MAX_MOVE:
            step = step * (IDPP_MAX_MOVE / move)
        path[1:-1] = inner + step
    # The objective ignores rigid motion; put every frame back where the
    # straight path would have it so the animation does not drift or spin.
    out = [path[0]]
    for k in range(1, count - 1):
        out.append(_kabsch_onto(path[k], frames[k]))
    out.append(path[-1])
    return out


def rigid_pairs(
    count: int, start_bonds: set[tuple[int, int]], end_bonds: set[tuple[int, int]]
) -> list[tuple[int, int]]:
    """1-2 and 1-3 pairs held by bonds present at both ends.

    These are the bond lengths and angles a reaction does not touch; bonds
    that form or break (and angles across them) are left free.
    """
    kept = {(min(a, b), max(a, b)) for a, b in set(start_bonds) & set(end_bonds)}
    neighbours: list[list[int]] = [[] for _ in range(count)]
    for a, b in kept:
        neighbours[a].append(b)
        neighbours[b].append(a)
    pairs = set(kept)
    for row in neighbours:
        for x in range(len(row)):
            for y in range(x + 1, len(row)):
                i, j = row[x], row[y]
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def constrain_frames(
    frames: Sequence[np.ndarray],
    pairs: Sequence[tuple[int, int]],
    numbers: Sequence[int] | None = None,
    progress=None,
) -> list[np.ndarray]:
    """Hold ``pairs`` at distances interpolated between the endpoints.

    An iterative, mass-weighted projection (SHAKE-like) applied to every frame
    except the two ends: bond lengths and angles the reaction keeps stay
    sensible, while torsions and the bonds that change move freely. Light
    atoms (hydrogens) take most of each correction.
    """
    frames = [np.asarray(f, dtype=float).copy() for f in frames]
    if len(frames) <= 2 or not pairs:
        return frames
    from rdkit import Chem

    n = len(frames[0])
    if numbers is None:
        mass = np.ones(n)
    else:
        table = Chem.GetPeriodicTable()
        mass = np.array(
            [max(table.GetAtomicWeight(int(z)), 1.0) if z > 0 else 1.0 for z in numbers]
        )
    inv = 1.0 / mass
    i = np.array([p[0] for p in pairs], dtype=int)
    j = np.array([p[1] for p in pairs], dtype=int)
    d0 = np.linalg.norm(frames[0][i] - frames[0][j], axis=1)
    d1 = np.linalg.norm(frames[-1][i] - frames[-1][j], axis=1)
    share_i = inv[i] / (inv[i] + inv[j])
    share_j = inv[j] / (inv[i] + inv[j])
    # Each atom's correction is averaged over the constraints it takes part in.
    load = np.bincount(np.concatenate([i, j]), minlength=n).astype(float)
    load[load == 0] = 1.0
    ts = np.linspace(0.0, 1.0, len(frames))
    for k in range(1, len(frames) - 1):
        if progress is not None and progress(k, len(frames)) is False:
            raise Cancelled()
        x = frames[k]
        target = (1 - ts[k]) * d0 + ts[k] * d1
        for _ in range(CONSTRAINT_ITERATIONS):
            diff = x[i] - x[j]
            d = np.linalg.norm(diff, axis=1)
            d = np.maximum(d, 1e-6)
            error = d - target
            if np.abs(error).max() < CONSTRAINT_TOLERANCE:
                break
            step = (error / d)[:, None] * diff * CONSTRAINT_RELAXATION
            move = np.zeros_like(x)
            np.add.at(move, i, -step * share_i[:, None])
            np.add.at(move, j, step * share_j[:, None])
            x += move / load[:, None] * 2.0
        frames[k] = x
    return frames


def build_path(
    start: np.ndarray,
    end: np.ndarray,
    count: int,
    method: str = INTERP_IDPP,
    align: bool = True,
    fit_atoms: Sequence[int] | None = None,
    progress=None,
    constraints: Sequence[tuple[int, int]] | None = None,
    numbers: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """``count`` frames from ``start`` to ``end`` (same atom order).

    ``align`` first superimposes ``start`` onto ``end`` (on ``fit_atoms`` or
    all atoms) so the path carries no overall rotation or translation.
    """
    from .core import MappingError, apply_transform, kabsch

    start = np.asarray(start, dtype=float).reshape(-1, 3)
    end = np.asarray(end, dtype=float).reshape(-1, 3)
    if start.shape != end.shape:
        raise MappingError("The two structures have different numbers of atoms.")
    if not 2 <= count <= MAX_FRAMES:
        raise MappingError(f"Choose between 2 and {MAX_FRAMES} frames.")
    if align:
        idx = list(fit_atoms) if fit_atoms else list(range(len(start)))
        rot, shift = kabsch(start[idx], end[idx])
        start = apply_transform(start, rot, shift)
    if method == INTERP_LINEAR:
        frames = linear_frames(start, end, count)
    elif method == INTERP_IDPP:
        frames = idpp_frames(start, end, count, progress=progress)
    else:
        raise MappingError(f"Unknown interpolation {method!r}.")
    if constraints:
        frames = constrain_frames(frames, constraints, numbers)
    return frames


def frames_xyz(symbols: Sequence[str], frames: Sequence[np.ndarray], title: str = "") -> str:
    """Multi-frame XYZ text, the format NEB programs read as a path guess."""
    from .core import Structure, xyz_text

    parts = []
    numbers = [0] * len(symbols)
    for k, coords in enumerate(frames):
        structure = Structure(numbers, coords, [], list(symbols))
        comment = f"{title} frame {k + 1}/{len(frames)}".strip()
        parts.append(xyz_text(structure, coords, comment))
    return "".join(parts)


def frame_bonds(
    numbers: Sequence[int],
    coords: np.ndarray,
    start_bonds: set[tuple[int, int]],
    end_bonds: set[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Bonds to draw in one frame: the unchanged ones, plus changing ones in reach."""
    from rdkit import Chem

    from .core import BOND_TOLERANCE

    keep = start_bonds & end_bonds
    changing = start_bonds ^ end_bonds
    table = Chem.GetPeriodicTable()
    out = set(keep)
    for a, b in changing:
        za, zb = numbers[a], numbers[b]
        if za <= 0 or zb <= 0:
            continue
        limit = (table.GetRcovalent(za) + table.GetRcovalent(zb)) * BOND_TOLERANCE
        if np.linalg.norm(coords[a] - coords[b]) < limit:
            out.add((a, b))
    return out
