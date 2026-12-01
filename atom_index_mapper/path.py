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
) -> list[np.ndarray]:
    """IDPP path with ``count`` frames including both ends (which stay fixed)."""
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
    for _ in range(max_steps):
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


def build_path(
    start: np.ndarray,
    end: np.ndarray,
    count: int,
    method: str = INTERP_IDPP,
    align: bool = True,
    fit_atoms: Sequence[int] | None = None,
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
        return linear_frames(start, end, count)
    if method == INTERP_IDPP:
        return idpp_frames(start, end, count)
    raise MappingError(f"Unknown interpolation {method!r}.")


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
