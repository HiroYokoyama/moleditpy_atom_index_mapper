"""The minimal-change mapping: what counts as expensive, and that it is avoided."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from atom_index_mapper import barrier, core

from .helpers import embedded, rotation, scrambled


def structure(smiles, seed=7, perceive=True):
    return core.structure_from_mol(embedded(smiles, seed), perceive=perceive)


def conformer_pair(smiles, seed_a=1, seed_b=101, shuffle=3):
    """Two conformers of one stereo-defined molecule, the second shuffled."""
    ref = structure(smiles, seed_a)
    cur, where = scrambled(structure(smiles, seed_b), shuffle)
    return ref, cur, where


def identity_order(n):
    return list(range(n))


# ---------------------------------------------------------------- perception


def test_double_bonds_are_found_from_geometry_alone():
    s = structure("C/C=C/C")
    assert s.orders is None
    assert barrier.double_bonds(s) == [(1, 2)]


def test_single_and_conjugated_single_bonds_are_not_double():
    # Butadiene: the central C2-C3 is a single bond between sp2 atoms.
    s = structure("C=CC=C")
    found = barrier.double_bonds(s)
    assert (1, 2) not in found
    # Terminal =CH2 ends have two substituents (both H): still reported.
    assert (0, 1) in found and (2, 3) in found


def test_imine_double_bond_is_found():
    s = structure("C/C=N/C")
    assert (1, 2) in barrier.double_bonds(s)


def test_file_bond_orders_are_preferred_over_lengths():
    mol = embedded("C/C=C/C")
    s = core.structure_from_mol(mol)
    assert s.orders is not None and s.orders[(1, 2)] == 2.0
    assert barrier.double_bonds(s) == [(1, 2)]
    # Lengthen the double bond: file orders still say double.
    conf = mol.GetConformer()
    rdMolTransforms.SetBondLength(conf, 1, 2, 1.55)
    assert (1, 2) in barrier.double_bonds(core.structure_from_mol(mol))
    assert (1, 2) not in barrier.double_bonds(core.structure_from_mol(mol, perceive=True))


def test_aromatic_bonds_count_as_double():
    mol = embedded("c1ccccc1C")
    s = core.structure_from_mol(mol)
    assert s.orders[(0, 1)] == 1.5
    assert len(barrier.double_bonds(s)) >= 6


def test_stereo_centres_include_tetrahedral_atoms_but_not_amines():
    s = structure("C[C@H](N)O")
    centres = barrier.stereo_centres(s)
    assert 1 in centres  # the CH
    assert 0 in centres  # a methyl carbon has handedness through its H too
    assert 2 not in centres  # pyramidal N inverts freely


def test_phosphine_is_a_stereo_centre():
    s = structure("CP(CC)c1ccccc1")
    assert 1 in barrier.stereo_centres(s)


def test_flat_centres_have_no_handedness():
    s = structure("C=C")
    assert barrier.stereo_centres(s) == []


# ---------------------------------------------------------------- cost terms


def test_identity_costs_nothing():
    s = structure("CC(O)C=CC")
    model = barrier.CostModel(s, s)
    cost = model.cost(identity_order(len(s)))
    assert cost.bonds == 0 and cost.stereo == 0
    assert cost.local < 1e-9 and cost.rmsd < 1e-6


def test_mirror_image_inverts_every_centre_but_keeps_bonds():
    s = structure("C[C@H](O)CC")
    mirror = core.Structure(s.numbers, s.coords * np.array([-1.0, 1.0, 1.0]), s.bonds)
    model = barrier.CostModel(s, mirror)
    changes = model.stereo_changes(identity_order(len(s)))
    assert 1 in changes.inverted
    assert model.bond_changes(identity_order(len(s))) == 0
    # Bond lengths and angles are the same in a mirror image.
    assert model.local(identity_order(len(s))) < 1e-9


def test_swapping_two_hydrogens_on_a_ch2_is_an_inversion():
    s = structure("CCC")
    hs = [h for a, b in s.bonds for h in (a, b) if s.numbers[h] == 1 and 1 in (a, b)]
    h1, h2 = sorted(set(hs))[:2]
    order = identity_order(len(s))
    order[h1], order[h2] = order[h2], order[h1]
    model = barrier.CostModel(s, s)
    assert model.stereo_changes(order).inverted == [1]


def test_cis_trans_flip_is_reported():
    cis = structure("C/C=C\\C")
    trans = structure("C/C=C/C")
    model = barrier.CostModel(cis, trans)
    flipped = model.stereo_changes(identity_order(len(cis))).flipped
    assert flipped == [(1, 2)]


def test_rotation_about_a_single_bond_changes_no_local_geometry():
    mol = embedded("CCCC")
    a = core.structure_from_mol(mol, perceive=True)
    conf = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, 0, 1, 2, 3, 65.0)
    b = core.structure_from_mol(mol, perceive=True)
    model = barrier.CostModel(a, b)
    order = identity_order(len(a))
    assert model.local(order) < 0.01
    assert model.rmsd(order) > 0.3  # the overall shape did change
    assert len(model.stereo_changes(order)) == 0


def test_partial_mappings_are_judged_on_what_is_paired():
    s = structure("C[C@H](O)CC")
    mirror = core.Structure(s.numbers, s.coords * np.array([-1.0, 1.0, 1.0]), s.bonds)
    model = barrier.CostModel(s, mirror)
    heavy = {i: i for i, z in enumerate(s.numbers) if z != 1}
    # The CH centre has three heavy neighbours: enough to see the inversion.
    assert model.partial_key(heavy)[0] >= 1
    assert model.partial_key({0: 0, 1: 1})[0] == 0


def test_cost_ordering_is_lexicographic():
    a = barrier.ChangeCost(bonds=0, stereo=3, local=1.0, rmsd=5.0)
    b = barrier.ChangeCost(bonds=1, stereo=0, local=0.0, rmsd=0.0)
    c = barrier.ChangeCost(bonds=0, stereo=2, local=2.0, rmsd=9.0)
    assert a < b and c < a
    # Differences inside the tolerance fall through to the RMSD.
    d = barrier.ChangeCost(bonds=0, stereo=0, local=0.100, rmsd=1.0)
    e = barrier.ChangeCost(bonds=0, stereo=0, local=0.101, rmsd=0.5)
    assert e < d


# ---------------------------------------------------------------- refinement


def test_refine_repairs_a_ch2_inversion():
    s = structure("CCC")
    hs = sorted({h for a, b in s.bonds for h in (a, b) if s.numbers[h] == 1 and 1 in (a, b)})
    order = identity_order(len(s))
    order[hs[0]], order[hs[1]] = order[hs[1]], order[hs[0]]
    model = barrier.CostModel(s, s)
    fixed = model.refine(order)
    assert model.cost(fixed).stereo == 0
    assert fixed == identity_order(len(s))


def test_refine_never_moves_locked_atoms():
    s = structure("CCC")
    hs = sorted({h for a, b in s.bonds for h in (a, b) if s.numbers[h] == 1 and 1 in (a, b)})
    order = identity_order(len(s))
    order[hs[0]], order[hs[1]] = order[hs[1]], order[hs[0]]
    model = barrier.CostModel(s, s)
    kept = model.refine(order, locked={hs[0], hs[1]})
    assert kept[hs[0]] == order[hs[0]] and kept[hs[1]] == order[hs[1]]


def test_incremental_refine_agrees_with_a_full_rescore():
    ref, cur, _ = conformer_pair("CC(C)C[C@H](C)CC", shuffle=4)
    start = core.find_mapping(ref, cur, core.METHOD_CONNECTIVITY).mapping
    model = barrier.CostModel(ref, cur)
    refined = model.refine(start)
    assert sorted(refined) == list(range(len(ref)))
    assert not model.cost(start) < model.cost(refined)
    # Refining again finds nothing more to improve.
    assert model.refine(refined) == refined


# ---------------------------------------------------------------- whole mappings


STEREO_DEFINED = [
    "CCCCCCC",
    "CC(C)C[C@H](C)CC",
    "OC[C@@H](O)[C@H](O)CO",
    "C[C@H](N)C(=O)O",
    "CC/C=C\\C[C@@H](C)O",
    "C1CCC(CC1)CCC(=O)O",
    "CC(C)c1ccccc1C(C)C",
]


@pytest.mark.parametrize("smiles", STEREO_DEFINED)
@pytest.mark.parametrize("seed", [101, 102, 103])
def test_another_conformer_maps_without_breaking_or_inverting_anything(smiles, seed):
    ref, cur, _ = conformer_pair(smiles, seed_b=seed, shuffle=seed)
    result = core.find_mapping(ref, cur, core.METHOD_MINIMAL)
    assert result.bond_changes == 0
    assert result.inverted == [] and result.flipped == []


def test_minimal_beats_closest_shape_on_a_flexible_chain():
    """The old geometric choice inverts CH2 centres; the minimal one never does."""
    worse = 0
    for seed in (101, 102, 103, 104):
        ref, cur, _ = conformer_pair("CCCCCCC", seed_b=seed, shuffle=seed)
        minimal = core.find_mapping(ref, cur, core.METHOD_MINIMAL)
        closest = core.find_mapping(ref, cur, core.METHOD_CONNECTIVITY)
        assert minimal.stereo_changes == 0
        worse += closest.stereo_changes
    assert worse > 0


def test_a_carboxylic_acid_rotation_is_not_a_proton_transfer():
    for seed in (101, 103, 105):
        ref, cur, _ = conformer_pair("C[C@H](N)C(=O)O", seed_b=seed, shuffle=seed)
        assert core.find_mapping(ref, cur, core.METHOD_MINIMAL).bond_changes == 0


def test_a_real_stereoisomer_difference_is_reported_once():
    ref = structure("C[C@H](O)CC", 1)
    other, _ = scrambled(structure("C[C@@H](O)CC", 2), 5)
    result = core.find_mapping(ref, other, core.METHOD_MINIMAL)
    assert result.bond_changes == 0
    assert len(result.inverted) == 1


def test_an_unavoidable_cis_trans_change_is_reported():
    cis = structure("C/C=C\\C", 1)
    trans, _ = scrambled(structure("C/C=C/C", 2), 6)
    result = core.find_mapping(cis, trans, core.METHOD_MINIMAL)
    assert result.bond_changes == 0
    assert len(result.flipped) == 1
    assert result.inverted == []


def test_bond_changes_outrank_stereo_in_a_reaction():
    from .helpers import diels_alder

    product, reactant = diels_alder()
    shuffled, _ = scrambled(reactant, 8)
    result = core.find_mapping(product, shuffled, core.METHOD_MINIMAL)
    assert result.bond_changes == 2
    assert result.stereo_changes == 0


def test_candidates_are_distinct_and_ranked():
    ref, cur, _ = conformer_pair("CC(C)c1ccccc1C(C)C", shuffle=9)
    results = core.find_mappings(ref, cur, core.METHOD_MINIMAL, count=6)
    assert 1 <= len(results) <= 6
    keys = [core._result_key(r) for r in results]
    assert keys == sorted(keys)
    assert len({tuple(r.mapping) for r in results}) == len(results)
    assert results[0].mapping == core.find_mapping(ref, cur, core.METHOD_MINIMAL).mapping


def test_minimal_respects_pins():
    ref, cur, where = conformer_pair("CCO", shuffle=2)
    hydrogens = [i for i, z in enumerate(ref.numbers) if z == 1]
    # Pin one methyl H to the "wrong" one of its siblings.
    h = hydrogens[0]
    sibling = next(
        x
        for x in hydrogens[1:]
        if set(core.Structure(ref.numbers, ref.coords, ref.bonds).neighbours()[x])
        == set(core.Structure(ref.numbers, ref.coords, ref.bonds).neighbours()[h])
    )
    pins = {h: where[sibling]}
    result = core.find_mapping(ref, cur, core.METHOD_MINIMAL, fixed=pins)
    assert result.mapping[h] == where[sibling]


def test_minimal_handles_hydrogen_free_and_tiny_molecules():
    for smiles in ("O=C=O", "[H][H]", "ClCl", "FC(F)(F)F"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=3)
        s = core.structure_from_mol(mol, perceive=True)
        moved = core.Structure(s.numbers, s.coords @ rotation(2).T, s.bonds)
        result = core.find_mapping(s, moved, core.METHOD_MINIMAL)
        assert result.bond_changes == 0 and result.rmsd < 1e-4


def test_minimal_is_quick_on_a_steroid():
    import time

    smiles = "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@@]43C)[C@@H]1CC[C@@H]2[C@H](C)CCCC(C)C"
    ref, cur, _ = conformer_pair(smiles, seed_b=50, shuffle=3)
    start = time.perf_counter()
    result = core.find_mapping(ref, cur, core.METHOD_MINIMAL)
    assert time.perf_counter() - start < 20.0
    assert result.bond_changes == 0 and result.stereo_changes == 0


@pytest.mark.parametrize("shuffle", [0, 1])
def test_cut_search_reports_itself_and_makes_no_false_inversion(shuffle):
    """Six tBu groups have millions of placements; none of them must stay inside out."""
    ref = structure("CC(C)(C)[Si](OCCO[Si](C(C)(C)C)(C(C)(C)C)C(C)(C)C)(C(C)(C)C)C(C)(C)C")
    cur, _ = scrambled(ref, shuffle, 0.02)
    result = core.find_mapping(ref, cur, core.METHOD_MINIMAL)
    assert result.truncated
    assert result.bond_changes == 0 and result.stereo_changes == 0


def test_complete_search_is_not_called_cut():
    ref = structure("CC(C)(C)P(C(C)(C)C)C(C)(C)C")
    cur, _ = scrambled(ref, 1, 0.02)
    result = core.find_mapping(ref, cur, core.METHOD_MINIMAL)
    assert not result.truncated and result.stereo_changes == 0
