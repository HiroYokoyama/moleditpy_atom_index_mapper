"""Mapping, renumbering and superposition on real RDKit molecules."""

import itertools

import numpy as np
import pytest

pytest.importorskip("rdkit")

from rdkit import Chem

from atom_index_mapper import core

from .helpers import bonds_after, diels_alder, embedded, rotation, scrambled


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",
        "Cc1ccccc1",
        "OC(=O)c1ccccc1C(F)(F)F",
        "C1CCCCC1",
        "CC(C)(C)c1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1",
    ],
)
def test_a_shuffled_copy_maps_back_with_every_bond(smiles):
    ref = core.structure_from_mol(embedded(smiles), perceive=True)
    cur, _ = scrambled(ref, seed=3, noise=0.02)
    result = core.find_mapping(ref, cur)
    assert sorted(result.mapping) == list(range(len(ref)))
    # Symmetric molecules may come back as an equivalent labelling; what
    # matters is that the shape and every bond agree.
    assert result.rmsd < 0.08
    assert result.formed == [] and result.broken == []
    assert bonds_after(cur, result.mapping) == set(ref.bonds)


def test_methyl_hydrogens_follow_the_geometry_not_the_file_order():
    ref = core.structure_from_mol(embedded("CC(C)(C)C"), perceive=True)
    cur, where = scrambled(ref, seed=8)
    result = core.find_mapping(ref, cur)
    assert result.rmsd < 1e-6
    assert result.mapping == [where[i] for i in range(len(ref))]


def test_diels_alder_keeps_both_fragments_bonds():
    product, reactant = diels_alder()
    cur, where = scrambled(reactant, seed=5)
    result = core.find_mapping(product, cur)
    assert result.mapping == [where[i] for i in range(len(product))]
    assert result.formed == [(2, 3), (4, 5)]
    assert result.broken == []


def test_a_proton_transfer_moves_only_that_hydrogen():
    keto = core.structure_from_mol(embedded("CC(C)=O"), perceive=True)
    oxygen = keto.numbers.index(8)
    hydrogen = keto.numbers.index(1)
    coords = keto.coords.copy()
    axis = coords[oxygen] - coords[1]
    coords[hydrogen] = coords[oxygen] + axis / np.linalg.norm(axis) * 0.97
    enol = core.Structure(keto.numbers, coords, core.perceive_bonds(keto.numbers, coords))
    cur, where = scrambled(enol, seed=9)
    result = core.find_mapping(keto, cur)
    assert result.mapping == [where[i] for i in range(len(keto))]
    assert len(result.formed) == 1 and len(result.broken) == 1
    assert hydrogen in result.formed[0] and hydrogen in result.broken[0]


def test_distance_method_pairs_overlaid_frames_without_moving_them():
    ref = core.structure_from_mol(embedded("CCO"), perceive=True)
    perm = list(range(len(ref)))[::-1]
    cur = core.Structure([ref.numbers[i] for i in perm], ref.coords[perm] + 0.01, [])
    result = core.find_mapping(ref, cur, core.METHOD_DISTANCE)
    assert [perm[c] for c in result.mapping] == list(range(len(ref)))


def test_pinned_pairs_are_kept():
    ref = core.structure_from_mol(embedded("CC"), perceive=True)
    cur, where = scrambled(ref, seed=1)
    hydrogens = [i for i, z in enumerate(ref.numbers) if z == 1]
    wrong = where[hydrogens[1]]
    result = core.find_mapping(ref, cur, fixed={hydrogens[0]: wrong})
    assert result.mapping[hydrogens[0]] == wrong
    assert sorted(result.mapping) == list(range(len(ref)))


def test_pins_must_join_the_same_element():
    ref = core.structure_from_mol(embedded("CO"), perceive=True)
    with pytest.raises(core.MappingError, match="different elements"):
        core.find_mapping(ref, ref, fixed={ref.numbers.index(6): ref.numbers.index(8)})


def test_different_atoms_are_refused_with_the_difference():
    a = core.structure_from_mol(embedded("CCO"), perceive=True)
    b = core.Structure([7 if z == 8 else z for z in a.numbers], a.coords, a.bonds)
    with pytest.raises(
        core.MappingError, match="N: reference 0, current 1; O: reference 1, current 0"
    ):
        core.find_mapping(a, b)
    c = core.structure_from_mol(embedded("CC"), perceive=True)
    with pytest.raises(core.MappingError, match="has 8 atoms but the current molecule has 9"):
        core.find_mapping(c, a)


def test_renumber_moves_atoms_with_their_coordinates_and_properties():
    mol = embedded("CO")
    mol.GetAtomWithIdx(0).SetIntProp("_original_atom_id", 41)
    order = list(range(mol.GetNumAtoms()))[::-1]
    out = core.renumber(mol, order)
    last = mol.GetNumAtoms() - 1
    assert out.GetAtomWithIdx(last).GetIntProp("_original_atom_id") == 41
    assert np.allclose(
        list(out.GetConformer().GetAtomPosition(last)),
        list(mol.GetConformer().GetAtomPosition(0)),
    )


def test_superpose_by_index_recovers_a_rigid_motion():
    ref = core.structure_from_mol(embedded("CC(=O)N"), perceive=True)
    moved = ref.coords @ rotation(4).T + np.array([10.0, 0.0, -3.0])
    cur = core.Structure(ref.numbers, moved, ref.bonds)
    result = core.superpose_by_index(cur, ref)
    assert result.rmsd_before > 1
    assert result.rmsd_after < 1e-8
    assert result.fitted_on == len(ref)


def test_superpose_on_a_subset_fits_those_atoms_only():
    product, reactant = diels_alder()
    ring = [0, 1, 2, 5]
    moved = core.Structure(reactant.numbers, reactant.coords @ rotation(2).T + 4.0, reactant.bonds)
    result = core.superpose_by_index(moved, product, atoms=ring)
    assert np.allclose(result.coords[ring], product.coords[ring], atol=1e-6)
    assert result.rmsd_after > 0.1
    heavy = core.superpose_by_index(moved, product, heavy_only=True)
    assert heavy.fitted_on == 6


def test_superpose_refuses_unmatched_numbering():
    ref = core.structure_from_mol(embedded("CO"), perceive=True)
    flipped = core.Structure(ref.numbers[::-1], ref.coords[::-1], [])
    with pytest.raises(core.MappingError, match="Match the indices first"):
        core.superpose_by_index(flipped, ref)


def test_assignment_without_scipy_is_optimal(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_scipy(name, *args, **kwargs):
        if name.startswith("scipy"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 8):
        cost = rng.random((n, n))
        cols = core.assignment(cost)
        best = min(sum(cost[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        assert sorted(cols) == list(range(n))
        assert abs(sum(cost[i, cols[i]] for i in range(n)) - best) < 1e-12


def test_xyz_frames_and_dummy_atoms(tmp_path):
    path = tmp_path / "path.xyz"
    path.write_text(
        "3\nfirst\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n3\n\nO 0 0 0\nH 0.97 0 0\nX -0.24 0.93 0\n",
        encoding="utf-8",
    )
    frames = core.read_structures(str(path))
    assert [label for label, _ in frames] == ["Frame 1: first", "Frame 2"]
    assert frames[0][1].bonds == [(0, 1), (0, 2)]
    assert frames[1][1].numbers == [8, 1, 0]
    assert frames[1][1].symbols[2] == "X"


def test_a_cut_short_xyz_is_reported(tmp_path):
    path = tmp_path / "bad.xyz"
    path.write_text("3\n\nO 0 0 0\n", encoding="utf-8")
    with pytest.raises(core.MappingError, match="cut short"):
        core.read_structures(str(path))


def test_sdf_keeps_its_bonds_unless_geometry_is_asked_for(tmp_path):
    mol = embedded("CCO")
    path = tmp_path / "m.sdf"
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    ((_, from_file),) = core.read_structures(str(path))
    assert len(from_file.bonds) == mol.GetNumBonds()
    ((_, perceived),) = core.read_structures(str(path), perceive=True)
    assert perceived.bonds == from_file.bonds
    with pytest.raises(core.MappingError, match="Cannot read .cube"):
        core.read_structures(str(tmp_path / "x.cube"))


def test_pins_text():
    assert core.parse_pins("1:3, 5-8; 2=2", 9, 9) == {0: 2, 4: 7, 1: 1}
    assert core.parse_pins("  ", 3, 3) == {}
    for bad, message in (
        ("1:", "Cannot read"),
        ("1:10", "outside"),
        ("1:2,1:3", "twice"),
    ):
        with pytest.raises(core.MappingError, match=message):
            core.parse_pins(bad, 9, 9)


def test_formula_and_xyz_text():
    ref = core.structure_from_mol(embedded("CCO"), perceive=True)
    assert ref.formula() == "C2H6O"
    lines = core.xyz_text(ref, comment="x").splitlines()
    assert lines[0] == "9" and lines[1] == "x"


def test_swap_and_move_orders():
    assert core.swap_order(5, 1, 3) == [0, 3, 2, 1, 4]
    assert core.move_order(5, 3, 0) == [3, 0, 1, 2, 4]
    assert core.move_order(5, 0, 3) == [1, 2, 3, 0, 4]
    assert core.swap_order(3, 1, 1) == [0, 1, 2]
    with pytest.raises(core.MappingError, match="outside 1-5"):
        core.move_order(5, 0, 5)


@pytest.mark.parametrize("method", [core.METHOD_MINIMAL, core.METHOD_CONNECTIVITY])
@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_every_pinned_hydrogen_survives_hydrogen_assignment(method, seed):
    ref = core.structure_from_mol(embedded("CCO"), perceive=True)
    cur, where = scrambled(ref, seed=seed)
    hydrogens = [i for i, z in enumerate(ref.numbers) if z == 1]
    # Pin two methyl hydrogens crosswise.
    pins = {hydrogens[0]: where[hydrogens[1]], hydrogens[1]: where[hydrogens[0]]}
    result = core.find_mapping(ref, cur, method, fixed=pins)
    for r, c in pins.items():
        assert result.mapping[r] == c
    assert sorted(result.mapping) == list(range(len(ref)))


def test_all_methods_are_known_and_unknown_is_refused():
    ref = core.structure_from_mol(embedded("CCO"), perceive=True)
    for method in core.METHODS:
        assert core.find_mapping(ref, ref, method).bond_changes == 0
    with pytest.raises(core.MappingError, match="Unknown method"):
        core.find_mapping(ref, ref, "magic")


def test_find_mappings_returns_at_least_one_and_at_most_count():
    ref = core.structure_from_mol(embedded("CC(C)(C)C"), perceive=True)
    cur, _ = scrambled(ref, seed=5)
    for method in core.METHODS:
        results = core.find_mappings(ref, cur, method, count=3)
        assert 1 <= len(results) <= 3
        for r in results:
            assert sorted(r.mapping) == list(range(len(ref)))


def test_result_summary_fields():
    product, reactant = diels_alder()
    result = core.find_mapping(product, reactant, core.METHOD_MINIMAL)
    assert result.bond_changes == len(result.formed) + len(result.broken) == 2
    assert result.stereo_changes == 0
    text = result.describe()
    assert "2 bond change(s)" in text and "0 stereo inversion(s)" in text


def test_renumber_rewrites_xyz_line_numbers():
    mol = embedded("CO")
    for atom in mol.GetAtoms():
        atom.SetIntProp("xyz_unique_id", atom.GetIdx())
        atom.SetIntProp("_original_atom_id", 50 + atom.GetIdx())
    order = list(range(mol.GetNumAtoms()))[::-1]
    out = core.renumber(mol, order)
    assert [a.GetIntProp("xyz_unique_id") for a in out.GetAtoms()] == list(range(mol.GetNumAtoms()))
    # The editor link is a property of the atom and moves with it.
    assert [a.GetIntProp("_original_atom_id") for a in out.GetAtoms()] == [50 + i for i in order]


def test_picked_order_numbers_picks_consecutively():
    assert core.picked_order(6, [4, 1], 0) == [4, 1, 0, 2, 3, 5]
    assert core.picked_order(6, [4, 1], 2) == [0, 2, 4, 1, 3, 5]
    assert core.picked_order(6, [5], 5) == [0, 1, 2, 3, 4, 5]
    assert core.picked_order(4, [3, 2, 1, 0], 0) == [3, 2, 1, 0]
    # Whatever the picks, the result is a permutation.
    for picks in itertools.permutations(range(5), 3):
        for first in range(3):
            order = core.picked_order(5, list(picks), first)
            assert sorted(order) == list(range(5))
            assert order[first : first + 3] == list(picks)


def test_picked_order_refuses_bad_input():
    with pytest.raises(core.MappingError, match="at least one"):
        core.picked_order(4, [], 0)
    with pytest.raises(core.MappingError, match="twice"):
        core.picked_order(4, [1, 1], 0)
    with pytest.raises(core.MappingError, match="run past"):
        core.picked_order(4, [0, 1, 2], 2)
    with pytest.raises(core.MappingError, match="outside"):
        core.picked_order(4, [7], 0)


def test_bond_orders_come_from_the_file_only_when_it_has_them():
    mol = embedded("C=CC(=O)O")
    s = core.structure_from_mol(mol)
    assert s.orders is not None
    assert s.orders[(0, 1)] == 2.0 and s.orders[(1, 2)] == 1.0
    assert core.structure_from_mol(mol, perceive=True).orders is None
    flat = Chem.RWMol(mol)
    for bond in flat.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
    assert core.structure_from_mol(flat.GetMol()).orders is None
    # Orders follow the bonds' canonical (low, high) keys.
    swapped = core.Structure(
        s.numbers,
        s.coords,
        [(b, a) for a, b in s.bonds],
        s.symbols,
        {(b, a): v for (a, b), v in s.orders.items()},
    )
    assert swapped.orders == s.orders


def _toy():
    # 0 C, 1 O, 2 C, H 3-5 on C0, H 6 on O1, H 7-8 on C2, H 9 bridging O1 and C2
    numbers = [6, 8, 6, 1, 1, 1, 1, 1, 1, 1]
    bonds = [(0, 1), (1, 2), (0, 3), (0, 4), (0, 5), (1, 6), (2, 7), (2, 8), (1, 9), (2, 9)]
    return numbers, bonds


def test_attached_hydrogens_skip_bridging_protons():
    numbers, bonds = _toy()
    h = core.attached_hydrogens(numbers, bonds)
    assert h == {0: [3, 4, 5], 1: [6], 2: [7, 8]}
    assert core.unit(0, h) == [0, 3, 4, 5]
    assert core.unit(9, h) == [9]


def test_with_hydrogens_expands_picks():
    numbers, bonds = _toy()
    h = core.attached_hydrogens(numbers, bonds)
    assert core.with_hydrogens([2, 1], h) == [2, 7, 8, 1, 6]
    assert core.with_hydrogens([0, 4], h) == [0, 3, 5, 4]
    assert core.with_hydrogens([7, 2], h) == [7, 2, 8]
    assert core.with_hydrogens([], h) == []


def test_unit_move_order():
    numbers, bonds = _toy()
    h = core.attached_hydrogens(numbers, bonds)
    order = core.unit_move_order(10, 2, 0, h)
    assert order[:3] == [2, 7, 8]
    assert sorted(order) == list(range(10))
    order = core.unit_move_order(10, 0, 6, h)
    assert order[6:] == [0, 3, 4, 5]
    with pytest.raises(core.MappingError, match="do not fit"):
        core.unit_move_order(10, 0, 7, h)
    assert core.unit_move_order(10, 9, 0, h)[0] == 9


def test_unit_swap_order_keeps_hydrogens_with_their_atom():
    numbers, bonds = _toy()
    h = core.attached_hydrogens(numbers, bonds)
    order = core.unit_swap_order(10, 0, 2, h)
    pos = {c: r for r, c in enumerate(order)}
    assert pos[0] == 2 and pos[2] == 0
    # C2's two H take two of C0's H numbers; C0's three take the rest.
    assert sorted(pos[x] for x in (7, 8)) == [3, 4]
    assert sorted(pos[x] for x in (3, 4, 5)) == [5, 7, 8]
    assert pos[1] == 1 and pos[6] == 6 and pos[9] == 9
    # Swapping an atom with one of its own hydrogens is a plain swap.
    assert core.unit_swap_order(10, 0, 3, h) == core.swap_order(10, 0, 3)


@pytest.mark.parametrize("seed", range(40))
def test_unit_orders_are_permutations(seed):
    import random

    rng = random.Random(seed)
    n = rng.randint(3, 14)
    numbers = [rng.choice([1, 1, 6, 7, 8]) for _ in range(n)]
    heavy = [i for i in range(n) if numbers[i] != 1]
    if len(heavy) < 2:
        numbers[0] = numbers[1] = 6
        heavy = [i for i in range(n) if numbers[i] != 1]
    bonds = [(i, rng.choice(heavy)) for i in range(n) if numbers[i] == 1]
    h = core.attached_hydrogens(numbers, bonds)
    a, b = rng.sample(heavy, 2)
    swap = core.unit_swap_order(n, a, b, h)
    assert sorted(swap) == list(range(n))
    pos = {c: r for r, c in enumerate(swap)}
    assert pos[a] == b and pos[b] == a
    for i in range(n):
        if i not in core.unit(a, h) + core.unit(b, h):
            assert pos[i] == i
    target = rng.randrange(n - len(core.unit(a, h)) + 1)
    move = core.unit_move_order(n, a, target, h)
    assert sorted(move) == list(range(n))
    assert move[target : target + len(core.unit(a, h))] == core.unit(a, h)


def test_xyz_files_may_hold_atomic_numbers(tmp_path):
    path = tmp_path / "numbers.xyz"
    path.write_text("3\nwater\n8 0.0 0.0 0.0\n1 0.96 0.0 0.0\n1 -0.24 0.93 0.0\n", encoding="utf-8")
    ((_, water),) = core.read_structures(str(path))
    assert water.numbers == [8, 1, 1] and water.symbols == ["O", "H", "H"]
    assert water.bonds == [(0, 1), (0, 2)]
