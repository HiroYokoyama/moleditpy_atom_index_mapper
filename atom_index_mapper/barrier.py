"""How costly a mapping is as a reaction: what must break or invert, not how it looks.

Two endpoints of a path differ in two kinds of ways. Some changes are cheap:
rotating about a single bond (a methyl, a whole segment), puckering a ring,
moving fragments rigidly. Others need a real barrier: breaking or forming a
bond, inverting a tetrahedral centre, or turning a double bond from E to Z.

A mapping is judged here on the expensive changes first, so the atom order it
gives describes the path that crosses the fewest of them:

1. bonds formed or broken,
2. stereo inversions - tetrahedral centres whose handedness flips and double
   bonds whose substituents go from cis to trans or back,
3. the change in 1-2 and 1-3 distances (bond lengths and angles), which a
   rotation about a bond leaves untouched, so conformational differences
   never count against a mapping,
4. the overall RMSD after superposition, only to choose between mappings that
   are equal in everything above (two rotamers of a methyl group).

Pure numpy + RDKit periodic table; no Qt.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from rdkit import Chem

# A bond this much shorter than the covalent-radius sum is treated as double
# when the file gives no bond orders. C-C: 1.52 - 0.10 = 1.42 A, between
# aromatic/double (1.34-1.40) and a conjugated single bond (1.46-1.48).
DOUBLE_BOND_SHORTENING = 0.10
# Sum of the three bond angles above which a three-connected atom is planar.
PLANAR_ANGLE_SUM = 350.0
# |triple product| of unit vectors below this is a flat centre with no handedness.
CHIRAL_VOLUME_MIN = 0.15
# A dihedral within this many degrees of 90 has no clear cis/trans sense.
CIS_TRANS_MARGIN = 25.0
# Three-connected centres that keep their handedness at room temperature
# (phosphines, sulfoxides, ...). Amines invert in nanoseconds and are left out.
PYRAMIDAL_STEREO_ELEMENTS = {15, 16, 33, 34}
# Local geometry differences below this (A) count as equal.
LOCAL_TOLERANCE = 0.02
# Candidate swaps are only tried between atoms this close after superposition.
SWAP_RADIUS = 3.5
MAX_REFINE_PASSES = 6


@dataclass(frozen=True)
class ChangeCost:
    """Lexicographic cost of a mapping; smaller is a cheaper path."""

    bonds: int
    stereo: int
    local: float
    rmsd: float

    def key(self) -> tuple:
        return (self.bonds, self.stereo, round(self.local / LOCAL_TOLERANCE), self.rmsd)

    def __lt__(self, other: ChangeCost) -> bool:
        return self.key() < other.key()


@dataclass
class StereoChanges:
    inverted: list[int] = field(default_factory=list)
    flipped: list[tuple[int, int]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.inverted) + len(self.flipped)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return v / n


def _neighbours(n: int, bonds: Sequence[tuple[int, int]]) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(n)]
    for a, b in bonds:
        out[a].append(b)
        out[b].append(a)
    for row in out:
        row.sort()
    return out


def is_planar(coords: np.ndarray, centre: int, neighbours: Sequence[int]) -> bool:
    if len(neighbours) != 3:
        return False
    vecs = _unit(coords[list(neighbours)] - coords[centre])
    total = 0.0
    for i, j in combinations(range(3), 2):
        total += np.degrees(np.arccos(np.clip(vecs[i] @ vecs[j], -1.0, 1.0)))
    return total >= PLANAR_ANGLE_SUM


def double_bonds(structure) -> list[tuple[int, int]]:
    """Bonds that cannot rotate freely: double (or aromatic) with sp2 ends.

    File bond orders are used when the structure has them; otherwise a bond is
    double when it is clearly shorter than a single bond and both ends are
    trigonal (three neighbours in a plane, or two for N/P imines and azo).
    """
    table = Chem.GetPeriodicTable()
    nbrs = _neighbours(len(structure), structure.bonds)
    orders = getattr(structure, "orders", None)
    out = []
    for a, b in structure.bonds:
        # Both ends need a substituent besides each other for cis/trans to exist.
        if len(nbrs[a]) < 2 or len(nbrs[b]) < 2:
            continue
        if len(nbrs[a]) > 3 or len(nbrs[b]) > 3:
            continue
        if orders:
            if orders.get((a, b), 1.0) < 1.5:
                continue
        else:
            za, zb = structure.numbers[a], structure.numbers[b]
            if za <= 1 or zb <= 1:
                continue
            single = table.GetRcovalent(za) + table.GetRcovalent(zb)
            length = float(np.linalg.norm(structure.coords[a] - structure.coords[b]))
            if length > single - DOUBLE_BOND_SHORTENING:
                continue
        ends_ok = True
        for atom in (a, b):
            if len(nbrs[atom]) == 3 and not is_planar(structure.coords, atom, nbrs[atom]):
                ends_ok = False
        if ends_ok:
            out.append((a, b))
    return out


def stereo_centres(structure) -> list[int]:
    """Atoms whose handedness costs a barrier to invert."""
    nbrs = _neighbours(len(structure), structure.bonds)
    out = []
    for atom, row in enumerate(nbrs):
        tetrahedral = len(row) == 4 or (
            len(row) == 3 and structure.numbers[atom] in PYRAMIDAL_STEREO_ELEMENTS
        )
        if tetrahedral and abs(_volume(structure.coords, atom, row[:3])) >= CHIRAL_VOLUME_MIN:
            out.append(atom)
    return out


def _volume(coords: np.ndarray, centre: int, three: Sequence[int]) -> float:
    v = _unit(coords[list(three)] - coords[centre])
    return float(np.linalg.det(v))


def _dihedral(coords: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    p0, p1, p2, p3 = coords[[a, b, c, d]]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / (np.linalg.norm(b1) or 1.0)
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    x = v @ w
    y = np.cross(b1, v) @ w
    return float(np.degrees(np.arctan2(y, x)))


class CostModel:
    """Precomputed reference-side features, so a mapping is scored in microseconds."""

    def __init__(self, ref, cur):
        self.ref = ref
        self.cur = cur
        n = len(ref)
        self.n = n
        self.ref_adj = np.zeros((n, n), dtype=bool)
        for a, b in ref.bonds:
            self.ref_adj[a, b] = self.ref_adj[b, a] = True
        self.cur_adj = np.zeros((n, n), dtype=bool)
        for a, b in cur.bonds:
            self.cur_adj[a, b] = self.cur_adj[b, a] = True
        self.ref_nbrs = _neighbours(n, ref.bonds)
        self.cur_nbrs = _neighbours(n, cur.bonds)
        # Stereo features. Which neighbours define the sense is chosen per
        # mapping (the first ones already paired), so a partial mapping of the
        # heavy atoms can already be judged before hydrogens are placed.
        self.centres = stereo_centres(ref)
        self.cur_centres = set(stereo_centres(cur))
        self.doubles = double_bonds(ref)
        self.cur_doubles = {tuple(sorted(p)) for p in double_bonds(cur)}
        # 1-2 and 1-3 pairs of the reference: invariant to bond rotations.
        pairs = set()
        for a, b in ref.bonds:
            pairs.add((a, b))
        for centre, row in enumerate(self.ref_nbrs):
            for i, j in combinations(row, 2):
                pairs.add((min(i, j), max(i, j)))
        pairs = sorted(pairs)
        self.pair_i = np.array([p[0] for p in pairs], dtype=int)
        self.pair_j = np.array([p[1] for p in pairs], dtype=int)
        self.pair_d = np.linalg.norm(ref.coords[self.pair_i] - ref.coords[self.pair_j], axis=1)

    # ------------------------------------------------------------------
    def bond_changes(self, order: Sequence[int]) -> int:
        o = np.asarray(order, dtype=int)
        mapped = self.cur_adj[np.ix_(o, o)]
        return int(np.triu(mapped ^ self.ref_adj, 1).sum())

    def stereo_changes(self, order) -> StereoChanges:
        """Inverted centres and cis/trans-flipped double bonds (reference numbers).

        ``order`` is a full list or a partial ``{reference: current}`` dict;
        features whose atoms are not all paired yet are skipped.
        """
        mapping = order if isinstance(order, dict) else dict(enumerate(order))
        out = StereoChanges()
        for atom in self.centres:
            if self._centre_inverted(mapping, atom):
                out.inverted.append(atom)
        for pair in self.doubles:
            if self._double_flipped(mapping, pair):
                out.flipped.append(pair)
        return out

    def _centre_inverted(self, mapping, atom: int) -> bool:
        c = mapping.get(atom)
        if c is None or c not in self.cur_centres:
            return False
        three = [i for i in self.ref_nbrs[atom] if i in mapping][:3]
        if len(three) < 3:
            return False
        mapped = [mapping[i] for i in three]
        if not all(self.cur_adj[c, m] for m in mapped):
            return False
        v_ref = _volume(self.ref.coords, atom, three)
        v_cur = _volume(self.cur.coords, c, mapped)
        if abs(v_ref) < CHIRAL_VOLUME_MIN or abs(v_cur) < CHIRAL_VOLUME_MIN:
            return False
        return bool(np.sign(v_ref) != np.sign(v_cur))

    def _double_flipped(self, mapping, pair: tuple[int, int]) -> bool:
        a, b = pair
        if a not in mapping or b not in mapping:
            return False
        ca, cb = mapping[a], mapping[b]
        if (min(ca, cb), max(ca, cb)) not in self.cur_doubles:
            return False
        x = next((i for i in self.ref_nbrs[a] if i != b and i in mapping), None)
        y = next((i for i in self.ref_nbrs[b] if i != a and i in mapping), None)
        if x is None or y is None:
            return False
        cx, cy = mapping[x], mapping[y]
        if not (self.cur_adj[ca, cx] and self.cur_adj[cb, cy]):
            return False
        ref_angle = abs(_dihedral(self.ref.coords, x, a, b, y))
        cur_angle = abs(_dihedral(self.cur.coords, cx, ca, cb, cy))
        if abs(ref_angle - 90.0) < CIS_TRANS_MARGIN or abs(cur_angle - 90.0) < CIS_TRANS_MARGIN:
            return False
        return (ref_angle < 90.0) != (cur_angle < 90.0)

    def partial_key(self, mapping: dict[int, int]) -> tuple:
        """Cost key of a partial mapping, for choosing between graph placements."""
        from .core import _score

        stereo = len(self.stereo_changes(mapping))
        keep = np.array(
            [i in mapping and j in mapping for i, j in zip(self.pair_i, self.pair_j)], dtype=bool
        )
        local = 0.0
        if keep.any():
            pi = np.array([mapping[i] for i in self.pair_i[keep]])
            pj = np.array([mapping[j] for j in self.pair_j[keep]])
            d = np.linalg.norm(self.cur.coords[pi] - self.cur.coords[pj], axis=1)
            local = float(np.sqrt(((d - self.pair_d[keep]) ** 2).mean()))
        return (stereo, round(local / LOCAL_TOLERANCE), _score(mapping, self.ref, self.cur))

    def local(self, order: Sequence[int]) -> float:
        if len(self.pair_i) == 0:
            return 0.0
        o = np.asarray(order, dtype=int)
        d = np.linalg.norm(
            self.cur.coords[o[self.pair_i]] - self.cur.coords[o[self.pair_j]], axis=1
        )
        return float(np.sqrt(((d - self.pair_d) ** 2).mean()))

    def rmsd(self, order: Sequence[int]) -> float:
        from .core import fitted_rmsd

        return fitted_rmsd(self.cur.coords[list(order)], self.ref.coords)

    def cost(self, order: Sequence[int]) -> ChangeCost:
        return ChangeCost(
            bonds=self.bond_changes(order),
            stereo=len(self.stereo_changes(order)),
            local=self.local(order),
            rmsd=self.rmsd(order),
        )

    # ------------------------------------------------------------------
    def refine(
        self, order: Sequence[int], locked: set[int] | None = None, branches: bool = False
    ) -> list[int]:
        """Swap same-element atoms while that makes the path cheaper.

        With ``branches`` whole equivalent groups on one centre (the methyls of a
        tBu, the tBu groups of a phosphine) are exchanged as well: needed when
        not every symmetric placement was tried.
        """
        locked = locked or set()
        order = self._refine_atoms(order, locked)
        if branches:
            moves = self._branch_moves(locked)
            for _ in range(MAX_REFINE_PASSES):
                moved = self._refine_branches(order, moves)
                if moved == order:
                    break
                order = self._refine_atoms(moved, locked)
        return order

    def _refine_branches(self, order: list[int], moves: list[dict[int, int]]) -> list[int]:
        best, best_cost = list(order), self.cost(order)
        for move in moves:
            trial = list(best)
            for atom, source in move.items():
                trial[atom] = best[source]
            cost = self.cost(trial)
            if cost < best_cost:
                best, best_cost = trial, cost
        return best

    def _branch_moves(self, locked: set[int]) -> list[dict[int, int]]:
        """Exchanges of two, and rotations of three, equivalent groups on one centre."""
        moves = []
        for centre, row in enumerate(self.ref_nbrs):
            heavy = [i for i in row if self.ref.numbers[i] != 1]
            onto = {}
            for i, j in combinations(heavy, 2):
                match = self._branch_match(centre, i, j)
                if match and not locked & (set(match) | set(match.values())):
                    back = {b: a for a, b in match.items()}
                    onto[i, j], onto[j, i] = match, back
                    moves.append({**match, **back})
            for i, j, k in combinations(heavy, 3):
                for cycle in ((i, j, k), (i, k, j)):
                    steps = list(zip(cycle, cycle[1:] + cycle[:1]))
                    if all(step in onto for step in steps):
                        moves.append({a: b for step in steps for a, b in onto[step].items()})
        return moves

    def _branch(self, centre: int, root: int) -> list[int]:
        seen, stack = {centre, root}, [root]
        while stack:
            for nbr in self.ref_nbrs[stack.pop()]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        return sorted(seen - {centre})

    def _branch_match(self, centre: int, first: int, second: int) -> dict[int, int] | None:
        """Atom of the group at ``first`` -> its counterpart at ``second``, or None."""
        from .core import _graph

        numbers = self.ref.numbers
        if numbers[first] != numbers[second]:
            return None
        graphs, heavies, hydrogens = [], [], []
        for root in (first, second):
            branch = self._branch(centre, root)
            if (second if root == first else first) in branch:
                return None  # both in one ring
            heavy = [i for i in branch if numbers[i] != 1]
            on = {i: [n for n in self.ref_nbrs[i] if numbers[n] == 1] for i in heavy}
            if len(heavy) + sum(len(h) for h in on.values()) != len(branch):
                return None
            graph = _graph(self.ref, heavy)
            for atom, i in zip(graph.GetAtoms(), heavy):
                atom.SetIsotope(1 + len(on[i]) + (100 if i == root else 0))
            graphs.append(graph)
            heavies.append(heavy)
            hydrogens.append(on)
        if len(heavies[0]) != len(heavies[1]):
            return None
        found = graphs[1].GetSubstructMatch(graphs[0])
        if len(found) != len(heavies[0]):
            return None
        out = {}
        for i, position in zip(heavies[0], found):
            j = heavies[1][position]
            out[i] = j
            out.update(zip(hydrogens[0][i], hydrogens[1][j]))
        return out

    def _refine_atoms(self, order: Sequence[int], locked: set[int]) -> list[int]:
        """Swap same-element atoms while that makes the path cheaper.

        Fixes what a greedy graph match leaves: a hydrogen pair on a CH2 that
        inverts the centre, two oxygens of a carboxylate, a proton put on the
        wrong neighbour. ``locked`` reference atoms (pinned pairs) never move.

        Each swap is scored incrementally: only the bonds, stereo features and
        1-2/1-3 pairs that touch the two swapped atoms are recomputed.
        """
        from .core import _align_on

        order = list(order)
        n = self.n
        # Which features each reference atom takes part in.
        centre_of: list[list[int]] = [[] for _ in range(n)]
        for atom in self.centres:
            for k in [atom] + self.ref_nbrs[atom]:
                centre_of[k].append(atom)
        double_of: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        for a, b in self.doubles:
            for k in {a, b, *self.ref_nbrs[a], *self.ref_nbrs[b]}:
                double_of[k].append((a, b))
        pair_of: list[list[int]] = [[] for _ in range(n)]
        for p, (i, j) in enumerate(zip(self.pair_i, self.pair_j)):
            pair_of[int(i)].append(p)
            pair_of[int(j)].append(p)

        mapping = dict(enumerate(order))
        inverted = {a for a in self.centres if self._centre_inverted(mapping, a)}
        flipped = {d for d in self.doubles if self._double_flipped(mapping, d)}
        sq = np.zeros(len(self.pair_i))

        def pair_sq(ps):
            if not ps:
                return np.zeros(0)
            idx = np.asarray(ps, dtype=int)
            oi = np.asarray([order[k] for k in self.pair_i[idx]])
            oj = np.asarray([order[k] for k in self.pair_j[idx]])
            d = np.linalg.norm(self.cur.coords[oi] - self.cur.coords[oj], axis=1)
            return (d - self.pair_d[idx]) ** 2

        sq[:] = pair_sq(list(range(len(self.pair_i))))
        bonds = self.bond_changes(order)
        best_key = ChangeCost(
            bonds, len(inverted) + len(flipped), self._local_from(sq), self.rmsd(order)
        ).key()

        def rows_mismatch(i: int, j: int) -> int:
            """Mismatched bond entries in rows i and j, entry (i, j) once."""
            o = np.asarray(order, dtype=int)
            row_i = self.cur_adj[o[i], o] ^ self.ref_adj[i]
            row_j = self.cur_adj[o[j], o] ^ self.ref_adj[j]
            return int(row_i.sum() + row_j.sum() - row_i[j])

        for _ in range(MAX_REFINE_PASSES):
            improved = False
            moved = _align_on(mapping, self.ref, self.cur)
            by_element: dict[int, list[int]] = defaultdict(list)
            for r in range(n):
                if r not in locked:
                    by_element[self.ref.numbers[r]].append(r)
            for members in by_element.values():
                for i, j in combinations(members, 2):
                    # Siblings (two atoms on one centre) are always tried: a
                    # conformational change can leave them far apart after a
                    # global superposition although swapping them is what
                    # fixes the centre's handedness.
                    siblings = bool(set(self.ref_nbrs[i]) & set(self.ref_nbrs[j]))
                    near = siblings or (
                        np.linalg.norm(moved[order[i]] - self.ref.coords[j]) < SWAP_RADIUS
                        or np.linalg.norm(moved[order[j]] - self.ref.coords[i]) < SWAP_RADIUS
                    )
                    if not near:
                        continue
                    # Only rows and columns i and j of the bond table change.
                    before = rows_mismatch(i, j)
                    order[i], order[j] = order[j], order[i]
                    new_bonds = bonds + rows_mismatch(i, j) - before
                    if new_bonds > best_key[0]:
                        order[i], order[j] = order[j], order[i]
                        continue
                    mapping[i], mapping[j] = order[i], order[j]
                    touched_c = set(centre_of[i]) | set(centre_of[j])
                    touched_d = set(double_of[i]) | set(double_of[j])
                    new_inv = (inverted - touched_c) | {
                        a for a in touched_c if self._centre_inverted(mapping, a)
                    }
                    new_flip = (flipped - touched_d) | {
                        d for d in touched_d if self._double_flipped(mapping, d)
                    }
                    ps = sorted(set(pair_of[i]) | set(pair_of[j]))
                    new_sq = sq.copy()
                    if ps:
                        new_sq[ps] = pair_sq(ps)
                    stereo = len(new_inv) + len(new_flip)
                    key = (new_bonds, stereo, round(self._local_from(new_sq) / LOCAL_TOLERANCE))
                    accept = key < best_key[:3]
                    rm = None
                    if not accept and key == best_key[:3]:
                        rm = self.rmsd(order)
                        accept = rm < best_key[3] - 1e-9
                    if accept:
                        if rm is None:
                            rm = self.rmsd(order)
                        best_key = key + (rm,)
                        bonds, inverted, flipped, sq = new_bonds, new_inv, new_flip, new_sq
                        improved = True
                    else:
                        order[i], order[j] = order[j], order[i]
                        mapping[i], mapping[j] = order[i], order[j]
            if not improved:
                break
        return order

    def _local_from(self, sq: np.ndarray) -> float:
        if len(sq) == 0:
            return 0.0
        return float(np.sqrt(sq.mean()))
