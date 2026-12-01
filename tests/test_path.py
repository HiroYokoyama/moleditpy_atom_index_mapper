"""Frames between two endpoints."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from rdkit.Chem import rdMolTransforms

from atom_index_mapper import core
from atom_index_mapper import path as paths

from .helpers import diels_alder, embedded, rotation


def ethane_rotation(angle=120.0):
    mol = embedded("CC")
    start = mol.GetConformer().GetPositions()
    conf = mol.GetConformer()
    current = rdMolTransforms.GetDihedralDeg(conf, 2, 0, 1, 5)
    rdMolTransforms.SetDihedralDeg(conf, 2, 0, 1, 5, current + angle)
    end = mol.GetConformer().GetPositions()
    return core.structure_from_mol(mol), start, end


def shortest_bond(frame, bonds):
    return min(np.linalg.norm(frame[a] - frame[b]) for a, b in bonds)


@pytest.mark.parametrize("method", paths.INTERPOLATIONS)
def test_endpoints_and_frame_count(method):
    _, start, end = ethane_rotation()
    frames = paths.build_path(start, end, 9, method)
    assert len(frames) == 9
    assert np.allclose(frames[-1], end)
    # The start is superimposed onto the end, so it keeps its shape.
    assert core.fitted_rmsd(frames[0], start) < 1e-6


def test_linear_frames_are_evenly_spaced():
    a = np.zeros((2, 3))
    b = np.array([[1.0, 0, 0], [0, 2.0, 0]])
    frames = paths.linear_frames(a, b, 5)
    assert np.allclose(frames[2], (a + b) / 2)
    steps = [np.linalg.norm(frames[k + 1] - frames[k]) for k in range(4)]
    assert np.allclose(steps, steps[0])


def test_idpp_keeps_bonds_that_linear_squashes():
    s, start, end = ethane_rotation(120.0)
    linear = paths.build_path(start, end, 11, paths.INTERP_LINEAR)
    idpp = paths.build_path(start, end, 11, paths.INTERP_IDPP)
    worst_linear = min(shortest_bond(f, s.bonds) for f in linear)
    worst_idpp = min(shortest_bond(f, s.bonds) for f in idpp)
    assert worst_linear < 1.0  # C-H shrinks through the rotation axis
    assert worst_idpp > 1.05  # stays a C-H bond
    assert worst_idpp > worst_linear


def test_idpp_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 5, 3)) * 1.5
    target = np.abs(rng.normal(size=(2, 5, 5))) + 1.0
    target = (target + target.transpose(0, 2, 1)) / 2
    energy, grad = paths._idpp_gradient(x, target)
    h = 1e-6
    numeric = np.zeros_like(x)
    for f in range(2):
        for i in range(5):
            for k in range(3):
                xp = x.copy()
                xp[f, i, k] += h
                numeric[f, i, k] = (paths._idpp_gradient(xp, target)[0][f] - energy[f]) / h
    assert np.abs(numeric - grad).max() < 1e-3


def test_frames_do_not_drift_or_spin():
    _, start, end = ethane_rotation()
    moved_end = end @ rotation(4).T + 3.0
    frames = paths.build_path(start, moved_end, 7, paths.INTERP_IDPP)
    centres = [f.mean(axis=0) for f in frames]
    # The centre moves smoothly from start to end, never outside them.
    for c in centres:
        assert np.linalg.norm(c - moved_end.mean(axis=0)) < 1.0


def test_a_reaction_path_forms_its_bonds_along_the_way():
    product, reactant = diels_alder()
    frames = paths.build_path(reactant.coords, product.coords, 11, paths.INTERP_IDPP)
    start_bonds = set(reactant.bonds)
    end_bonds = set(product.bonds)
    counts = [len(paths.frame_bonds(product.numbers, f, start_bonds, end_bonds)) for f in frames]
    assert counts[0] == len(start_bonds)
    assert counts[-1] == len(end_bonds)
    assert counts == sorted(counts)  # bonds only form, never flicker


def test_bad_requests_are_refused():
    _, start, end = ethane_rotation()
    with pytest.raises(core.MappingError):
        paths.build_path(start, end[:-1], 5)
    with pytest.raises(core.MappingError):
        paths.build_path(start, end, 1)
    with pytest.raises(core.MappingError):
        paths.build_path(start, end, paths.MAX_FRAMES + 1)
    with pytest.raises(core.MappingError):
        paths.build_path(start, end, 5, "spline")


def test_two_frames_are_just_the_endpoints():
    _, start, end = ethane_rotation()
    frames = paths.build_path(start, end, 2, paths.INTERP_IDPP, align=False)
    assert np.allclose(frames[0], start) and np.allclose(frames[1], end)


def test_fit_atoms_choose_the_superposition():
    _, start, end = ethane_rotation()
    frames = paths.build_path(start, end + 5.0, 3, paths.INTERP_LINEAR, fit_atoms=[0, 1])
    # The C-C axis is fitted exactly.
    assert np.allclose(frames[0][[0, 1]], (end + 5.0)[[0, 1]], atol=1e-6)


def test_multi_frame_xyz_round_trips():
    s, start, end = ethane_rotation()
    frames = paths.build_path(start, end, 4, paths.INTERP_LINEAR)
    text = paths.frames_xyz(s.symbols, frames, "path")
    parsed = core.parse_xyz_frames(text)
    assert len(parsed) == 4
    assert parsed[0][0] == "path frame 1/4"
    assert parsed[2][1] == s.symbols
    assert np.allclose(parsed[3][2], frames[3], atol=1e-6)


def test_rigid_pairs_are_kept_bonds_and_their_angles():
    start = {(0, 1), (1, 2), (2, 3)}
    end = {(0, 1), (1, 2), (3, 4)}  # 2-3 breaks, 3-4 forms
    pairs = paths.rigid_pairs(5, start, end)
    assert pairs == [(0, 1), (0, 2), (1, 2)]


def test_constraints_hold_interpolated_distances():
    _, start, end = ethane_rotation(120.0)
    s = core.structure_from_mol(embedded("CC"))
    pairs = paths.rigid_pairs(len(s), set(s.bonds), set(s.bonds))
    free = paths.build_path(start, end, 9, paths.INTERP_LINEAR)
    held = paths.build_path(
        start, end, 9, paths.INTERP_LINEAR, constraints=pairs, numbers=s.numbers
    )
    for f in held:
        for i, j in pairs:
            d = np.linalg.norm(f[i] - f[j])
            d0 = np.linalg.norm(held[0][i] - held[0][j])
            assert abs(d - d0) < 0.01  # the same at both ends here
    assert min(shortest_bond(f, s.bonds) for f in free) < 1.0
    assert min(shortest_bond(f, s.bonds) for f in held) > 1.08
    # Endpoints are untouched.
    assert np.allclose(held[-1], end) and np.allclose(held[0], free[0])


def test_constraints_leave_changing_bonds_free():
    from .helpers import diels_alder

    product, reactant = diels_alder()
    pairs = paths.rigid_pairs(len(product), set(reactant.bonds), set(product.bonds))
    formed = set(product.bonds) - set(reactant.bonds)
    assert formed and not (formed & set(pairs))
    frames = paths.build_path(
        reactant.coords,
        product.coords,
        7,
        paths.INTERP_IDPP,
        constraints=pairs,
        numbers=product.numbers,
    )
    a, b = min(formed)
    lengths = [np.linalg.norm(f[a] - f[b]) for f in frames]
    assert lengths[0] > lengths[-1] + 1.0  # the forming bond still closes


def test_constraints_without_pairs_change_nothing():
    _, start, end = ethane_rotation()
    frames = paths.linear_frames(start, end, 5)
    out = paths.constrain_frames(frames, [])
    assert all(np.allclose(x, y) for x, y in zip(out, frames))


def test_idpp_can_be_cancelled():
    _, start, end = ethane_rotation()
    with pytest.raises(paths.Cancelled):
        paths.idpp_frames(start, end, 7, progress=lambda step, total: False)
