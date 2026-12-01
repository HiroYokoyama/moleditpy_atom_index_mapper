"""Candidates, picking in 3D, the reference overlay and the path player.

The host pieces the dialog talks to (3D Select, atom labels, 3D style, the
plotter) are replaced by small fakes with the same attribute names, which
tests/test_api.py checks against the real MoleditPy source.
"""

import sys
import types

import numpy as np
import pytest

pytest.importorskip("rdkit")
QtGui = pytest.importorskip("PySide6.QtGui")

from rdkit import Chem

from atom_index_mapper import core, overlay

from .helpers import embedded, rotation
from .test_dialog import FakeContext, make_dialog, write_xyz


class FakeEdit3D:
    def __init__(self):
        self.measurement_mode = False
        self.selected_atoms_for_measurement = []

    def toggle_measurement_mode(self, checked):
        self.measurement_mode = checked
        if not checked:
            self.clear_measurement_selection()

    def clear_measurement_selection(self):
        self.selected_atoms_for_measurement.clear()


class FakeView3D:
    def __init__(self):
        self.atom_info_display_mode = None
        self.atom_index_base = 0
        self.current_3d_style = "ball_and_stick"
        self.styles = []

    def toggle_atom_info_display(self, mode):
        self.atom_info_display_mode = None if self.atom_info_display_mode == mode else mode

    def set_atom_index_base(self, base):
        self.atom_index_base = base

    def set_3d_style(self, style):
        self.styles.append(style)
        self.current_3d_style = style


class FakePlotter:
    def __init__(self):
        self.actors = {}
        self.renders = 0

    def add_mesh(self, mesh, name=None, **kwargs):
        self.actors[name] = (mesh, kwargs)

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def render(self):
        self.renders += 1

    def clear(self):
        self.actors.clear()


class FakeMainWindow:
    def __init__(self):
        self.edit_3d_manager = FakeEdit3D()
        self.view_3d_manager = FakeView3D()
        self.init_manager = types.SimpleNamespace(measurement_action=QtGui.QAction("3D Select"))
        action = self.init_manager.measurement_action
        action.setCheckable(True)
        action.triggered.connect(self.edit_3d_manager.toggle_measurement_mode)


class HostContext(FakeContext):
    """FakeContext plus the 3D side of the host."""

    def __init__(self, mol=None):
        super().__init__(mol)
        self.mw = FakeMainWindow()
        self.plotter = FakePlotter()
        self.drawn = []
        self.refreshes = 0

    def get_main_window(self):
        return self.mw

    def draw_molecule_3d(self, mol):
        # The host clears the plotter and the 3D selection on every redraw.
        self.plotter.clear()
        self.mw.edit_3d_manager.clear_measurement_selection()
        self.drawn.append(mol)


@pytest.fixture
def warnings(monkeypatch):
    from atom_index_mapper import dialog

    seen = []
    monkeypatch.setattr(dialog.QMessageBox, "warning", lambda *args: seen.append(args[2]))
    return seen


@pytest.fixture
def fake_pyvista(monkeypatch):
    module = types.ModuleType("pyvista")

    class PolyData:
        def __init__(self, points, lines=None):
            self.points = np.asarray(points)
            self.lines = lines

    module.PolyData = PolyData
    monkeypatch.setitem(sys.modules, "pyvista", module)
    return module


def shuffled_pair(tmp_path, smiles="CC(=O)O", seed=3):
    mol = embedded(smiles)
    n = mol.GetNumAtoms()
    order = [int(i) for i in np.random.default_rng(seed).permutation(n)]
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol, order, lambda c: c @ rotation(seed).T + 2.0)
    return mol, path, order


# ------------------------------------------------------------ candidates


def test_match_lists_candidates_and_can_switch_between_them(qapp, tmp_path, warnings):
    mol, path, _ = shuffled_pair(tmp_path, "CC(C)c1ccccc1")
    context = HostContext(mol)
    dlg = make_dialog(context)
    assert dlg.cmb_method.currentData() == core.METHOD_MINIMAL
    dlg.load_reference(str(path))
    dlg.spin_candidates.setValue(4)
    best = dlg.match_indices()
    assert warnings == []
    rows = dlg.cand_table.rowCount()
    assert 1 <= rows <= 4
    assert dlg.cand_table.item(0, 1).text() == str(best.bond_changes)
    assert context.undo == 1
    if rows > 1:
        other = dlg.apply_candidate(1)
        assert other is not None
        assert context.undo == 2
        assert [a.GetSymbol() for a in context.current_molecule.GetAtoms()] == [
            dlg.reference().symbols[i] for i in range(len(other.mapping))
        ]
        dlg.apply_candidate(0)
        assert context.undo == 3
        assert "Candidate 1 of" in dlg.lbl_result.text()


def test_candidates_go_stale_when_the_molecule_changes(qapp, tmp_path, warnings):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.match_indices()
    assert dlg._candidates_valid()
    # The user edits the molecule elsewhere.
    moved = core.with_coordinates(
        context.current_molecule, context.current_molecule.GetConformer().GetPositions() + 1.0
    )
    context.current_molecule = moved
    dlg._update_buttons()
    assert not dlg._candidates_valid()
    assert not dlg.btn_candidate.isEnabled()
    assert dlg.apply_candidate(0) is None
    assert "changed since" in warnings[-1]


def test_result_reports_stereo_changes(qapp, tmp_path, warnings):
    ref_mol = embedded("C[C@H](O)CC", 1)
    path = tmp_path / "ref.xyz"
    write_xyz(path, ref_mol)
    other = embedded("C[C@@H](O)CC", 2)
    context = HostContext(other)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    result = dlg.match_indices()
    assert len(result.inverted) == 1
    assert "inverted centres" in dlg.lbl_result.text()
    row = result.inverted[0]
    assert dlg.table.item(row, 5).text() == "inverted"


def test_method_help_follows_the_choice(qapp):
    dlg = make_dialog(HostContext(embedded("CC")))
    for key in (core.METHOD_MINIMAL, core.METHOD_CONNECTIVITY, core.METHOD_DISTANCE):
        dlg.cmb_method.setCurrentIndex(dlg.cmb_method.findData(key))
        assert dlg.lbl_method.text()
    dlg.cmb_method.setCurrentIndex(dlg.cmb_method.findData(core.METHOD_MINIMAL))
    assert "stereocentre" in dlg.lbl_method.text()


# ------------------------------------------------------------ picking


def test_3d_picks_are_read_in_click_order(qapp, tmp_path, warnings):
    mol = embedded("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [2, 0, 7]
    context.selected = [1]  # the 2D selection is ignored while 3D picks exist
    assert dlg._picked_atoms() == [2, 0, 7]
    context.mw.edit_3d_manager.selected_atoms_for_measurement.clear()
    assert dlg._picked_atoms() == [1]
    context.selected = [99, -1, 1, 1]
    assert dlg._picked_atoms() == [1]


def test_start_picking_turns_on_3d_select(qapp):
    context = HostContext(embedded("CCO"))
    dlg = make_dialog(context)
    dlg.btn_pick.setChecked(True)
    assert context.mw.edit_3d_manager.measurement_mode
    assert dlg.btn_pick.text() == "Stop Picking"
    dlg.btn_pick.setChecked(False)
    assert not context.mw.edit_3d_manager.measurement_mode
    # Turning 3D Select off in the host is reflected on the button.
    context.mw.init_manager.measurement_action.trigger()
    dlg._poll()
    assert dlg.btn_pick.isChecked()


def test_disabled_3d_select_is_explained(qapp, warnings):
    context = HostContext(embedded("CCO"))
    context.mw.init_manager.measurement_action.setEnabled(False)
    dlg = make_dialog(context)
    dlg.btn_pick.setChecked(True)
    assert not dlg.btn_pick.isChecked()
    assert "not available" in warnings[-1]


def test_apply_clicked_order(qapp, warnings):
    mol = embedded("CCO")
    for atom in mol.GetAtoms():
        atom.SetIntProp("_original_atom_id", 100 + atom.GetIdx())
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.chk_follow_h.setChecked(False)
    picks = context.mw.edit_3d_manager.selected_atoms_for_measurement
    picks[:] = [2, 0]
    dlg._update_selection()
    assert "→ numbers 1-2" in dlg.lbl_picked.text()
    assert dlg.btn_apply_picks.isEnabled()
    order = dlg.apply_picked_order()
    assert order[:2] == [2, 0]
    ids = [a.GetIntProp("_original_atom_id") for a in context.current_molecule.GetAtoms()]
    assert ids[:3] == [102, 100, 101]
    assert context.undo == 1
    assert picks == []  # stale picks are cleared
    assert dlg.spin_first.value() == 3  # the next run continues


def test_apply_clicked_order_from_a_later_number(qapp, warnings):
    mol = embedded("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.chk_follow_h.setChecked(False)
    dlg._update_selection()
    dlg.spin_first.setValue(8)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0, 1, 2]
    assert dlg.apply_picked_order() is None
    assert "run past" in warnings[-1]
    dlg.spin_first.setValue(7)
    order = dlg.apply_picked_order()
    assert order[6:9] == [0, 1, 2]


def test_single_number_from_a_3d_pick(qapp, warnings):
    mol = embedded("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [2]
    dlg._update_selection()
    assert dlg.lbl_selected.text() == "3 (O)"
    dlg.spin_number.setValue(1)
    assert dlg.apply_number()[:3] == [2, 1, 0]
    assert context.current_molecule.GetAtomWithIdx(0).GetSymbol() == "O"


def test_superimpose_on_3d_picks(qapp, tmp_path, warnings):
    mol = embedded("CCCO")
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol, transform=lambda c: c @ rotation(2).T + 1.0)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.cmb_fit.setCurrentIndex(dlg.cmb_fit.findData("selected"))
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0, 1, 2]
    result = dlg.superimpose()
    assert warnings == []
    assert result.fitted_on == 3 and result.rmsd_after < 1e-5


# ------------------------------------------------------------ view options


def test_atom_numbers_use_the_hosts_1_based_index_labels(qapp):
    context = HostContext(embedded("CC"))
    dlg = make_dialog(context)
    view = context.mw.view_3d_manager
    dlg.chk_numbers.setChecked(True)
    assert view.atom_info_display_mode == "rdkit_index" and view.atom_index_base == 1
    dlg.chk_numbers.setChecked(False)
    assert view.atom_info_display_mode is None
    view.toggle_atom_info_display("rdkit_index")
    dlg._poll()
    assert dlg.chk_numbers.isChecked()


def test_overlay_draws_the_reference_in_stick_style(qapp, tmp_path, fake_pyvista):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    view = context.mw.view_3d_manager
    dlg.chk_overlay.setChecked(True)
    assert view.current_3d_style == "stick"
    assert overlay.ATOM_ACTOR in context.plotter.actors
    assert overlay.BOND_ACTOR in context.plotter.actors
    mesh, kwargs = context.plotter.actors[overlay.ATOM_ACTOR]
    assert np.allclose(mesh.points, dlg.reference().coords)
    assert kwargs["color"] == dlg._overlay_color and kwargs["pickable"] is False
    # A host redraw wipes it; the poll puts it back.
    context.draw_molecule_3d(context.current_molecule)
    assert overlay.ATOM_ACTOR not in context.plotter.actors
    dlg._poll()
    assert overlay.ATOM_ACTOR in context.plotter.actors
    dlg.chk_overlay.setChecked(False)
    assert overlay.ATOM_ACTOR not in context.plotter.actors
    assert view.current_3d_style == "ball_and_stick"


def test_overlay_without_stick_keeps_the_style(qapp, tmp_path, fake_pyvista):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_stick.setChecked(False)
    dlg.chk_overlay.setChecked(True)
    assert context.mw.view_3d_manager.styles == []
    dlg.chk_stick.setChecked(True)
    assert context.mw.view_3d_manager.current_3d_style == "stick"
    dlg.close()
    assert context.mw.view_3d_manager.current_3d_style == "ball_and_stick"
    assert overlay.ATOM_ACTOR not in context.plotter.actors


def test_overlay_colour_is_used_and_remembered(qapp, tmp_path, fake_pyvista, monkeypatch):
    from atom_index_mapper import dialog

    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    monkeypatch.setattr(
        dialog.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#00aa00"))
    )
    dlg._pick_overlay_color()
    assert context.plotter.actors[overlay.ATOM_ACTOR][1]["color"] == "#00aa00"
    dlg.close()
    again = make_dialog(HostContext(mol))
    assert again._overlay_color == "#00aa00"


def test_overlay_is_a_no_op_without_pyvista(qapp, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    assert context.plotter.actors == {}
    assert overlay.draw(None, dlg.reference()) is False


# ------------------------------------------------------------ path player


def _matched_dialog(qapp, tmp_path, smiles="CC(=O)O"):
    mol, path, _ = shuffled_pair(tmp_path, smiles)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    return context, dlg


def test_path_needs_the_same_atom_order(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    assert "Match Indices first" in dlg.lbl_summary.text()
    assert dlg.build_path() is None
    assert "Match Indices first" in warnings[-1]


def test_build_play_and_stop(qapp, tmp_path, warnings):
    context, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(7)
    frames = dlg.build_path()
    assert warnings == [] and len(frames) == 7
    assert dlg.btn_play.isEnabled() and dlg.slider.maximum() == 6
    loaded = context.current_molecule
    dlg.slider.setValue(3)
    assert dlg._previewing and context.drawn[-1].GetNumAtoms() == loaded.GetNumAtoms()
    # Showing frames never changes the loaded molecule or the undo stack.
    assert context.current_molecule is loaded
    undo = context.undo
    dlg.btn_play.setChecked(True)
    assert dlg._play_timer.isActive()
    dlg._next_frame()
    dlg.btn_play.setChecked(False)
    assert not dlg._play_timer.isActive()
    dlg.stop_preview()
    assert not dlg._previewing
    assert context.drawn[-1] is loaded
    assert context.undo == undo


def test_back_and_forth_and_wrap_around(qapp, tmp_path):
    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(3)
    dlg.build_path()
    dlg.chk_bounce.setChecked(True)
    seen = []
    for _ in range(6):
        dlg._next_frame()
        seen.append(dlg.slider.value())
    assert seen == [1, 2, 1, 0, 1, 2]
    dlg.chk_bounce.setChecked(False)
    dlg.slider.setValue(2)
    dlg._next_frame()
    assert dlg.slider.value() == 0


def test_frames_draw_forming_bonds(qapp, tmp_path, warnings):
    from .helpers import diels_alder

    product, reactant = diels_alder()
    ref_path = tmp_path / "product.xyz"
    ref_path.write_text(core.xyz_text(product, comment="product"), encoding="utf-8")
    rw = Chem.RWMol()
    for z in reactant.numbers:
        rw.AddAtom(Chem.Atom(z))
    for a, b in reactant.bonds:
        rw.AddBond(a, b, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(reactant.coords):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    mol.AddConformer(conf)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(ref_path))
    dlg.spin_frames.setValue(5)
    assert dlg.build_path() is not None
    assert "2 bond(s) change" in dlg.lbl_result.text()
    first, last = dlg._frame_mols[0], dlg._frame_mols[-1]
    assert first.GetNumBonds() == len(reactant.bonds)
    assert last.GetNumBonds() == len(product.bonds)
    dlg.chk_dynamic.setChecked(False)
    dlg.build_path()
    assert {m.GetNumBonds() for m in dlg._frame_mols} == {len(reactant.bonds)}


def test_export_writes_a_multi_frame_xyz(qapp, tmp_path, warnings, monkeypatch):
    from atom_index_mapper import dialog

    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(5)
    dlg.build_path()
    target = tmp_path / "out"
    monkeypatch.setattr(
        dialog.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), ""))
    )
    written = dlg.export_path()
    assert written == str(target) + ".xyz"
    with open(written, encoding="utf-8") as handle:
        frames = core.parse_xyz_frames(handle.read())
    assert len(frames) == 5
    assert np.allclose(frames[-1][2], dlg.reference().coords, atol=1e-6)


def test_use_this_frame_is_one_undo_step(qapp, tmp_path, warnings):
    context, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(5)
    frames = dlg.build_path()
    undo = context.undo
    dlg.slider.setValue(2)
    kept = dlg.keep_frame()
    assert np.allclose(kept, frames[2])
    assert np.allclose(context.current_molecule.GetConformer().GetPositions(), frames[2])
    assert context.undo == undo + 1
    assert not dlg._frames  # the path described the old coordinates


def test_a_changed_molecule_drops_the_path(qapp, tmp_path):
    context, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.build_path()
    context.current_molecule = core.with_coordinates(
        context.current_molecule, context.current_molecule.GetConformer().GetPositions() + 2.0
    )
    dlg._show_frame(1)
    assert not dlg._frames and not dlg.btn_play.isEnabled()


def test_actions_stop_the_preview_first(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.build_path()
    dlg.slider.setValue(2)
    assert dlg._previewing
    dlg.superimpose()
    assert not dlg._previewing
    assert warnings == []


def test_new_settings_are_remembered(qapp, tmp_path):
    import json

    import atom_index_mapper

    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.spin_frames.setValue(33)
    dlg.cmb_interp.setCurrentIndex(dlg.cmb_interp.findData("linear"))
    dlg.cmb_direction.setCurrentIndex(dlg.cmb_direction.findData("backward"))
    dlg.spin_fps.setValue(24)
    dlg.chk_bounce.setChecked(False)
    dlg.chk_dynamic.setChecked(False)
    dlg.spin_candidates.setValue(9)
    dlg.tabs.setCurrentIndex(3)
    dlg.close()
    with open(atom_index_mapper.SETTINGS_FILE, encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["frames"] == 33 and saved["interp"] == "linear"
    assert saved["direction"] == "backward" and saved["fps"] == 24
    assert saved["bounce"] is False and saved["dynamic_bonds"] is False
    assert saved["candidates"] == 9 and saved["tab"] == 3
    again = make_dialog(HostContext(embedded("CC")))
    assert again.spin_frames.value() == 33 and again.tabs.currentIndex() == 3


# ------------------------------------------------------------ hydrogens follow


def _h_of(mol, heavy):
    return sorted(
        n.GetIdx() for n in mol.GetAtomWithIdx(heavy).GetNeighbors() if n.GetAtomicNum() == 1
    )


def _tagged(smiles):
    mol = embedded(smiles)
    for atom in mol.GetAtoms():
        atom.SetIntProp("_original_atom_id", atom.GetIdx())
    return mol


def _ids(mol):
    return [a.GetIntProp("_original_atom_id") for a in mol.GetAtoms()]


def test_hydrogens_follow_clicked_atoms(qapp, warnings):
    mol = _tagged("CCO")  # C0 C1 O2, then H on C0 (3), C1 (2), O2 (1)
    context = HostContext(mol)
    dlg = make_dialog(context)
    assert dlg.chk_follow_h.isChecked()
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [2, 1]
    dlg._update_selection()
    assert "→ numbers 1-5 (with 3 H)" in dlg.lbl_picked.text()
    dlg.apply_picked_order()
    ids = _ids(context.current_molecule)
    expected = [2] + _h_of(mol, 2) + [1] + _h_of(mol, 1)
    assert ids[:5] == expected
    assert sorted(ids) == list(range(mol.GetNumAtoms()))
    assert "each followed by its hydrogens (3 H)" in dlg.lbl_result.text()
    assert dlg.spin_first.value() == 6


def test_a_picked_hydrogen_keeps_its_own_place(qapp, warnings):
    mol = _tagged("CO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    h_c = _h_of(mol, 0)
    # Pick the carbon, then one of its hydrogens explicitly.
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0, h_c[2]]
    dlg.apply_picked_order()
    ids = _ids(context.current_molecule)
    assert ids[:4] == [0, h_c[0], h_c[1], h_c[2]]


def test_move_carries_the_hydrogens(qapp, warnings):
    mol = _tagged("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.radio_move.setChecked(True)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [1]
    dlg._update_selection()
    dlg.spin_number.setValue(1)
    dlg.apply_number()
    ids = _ids(context.current_molecule)
    assert ids[:3] == [1] + _h_of(mol, 1)
    assert ids[3:5] == [0, 2]
    assert "follow it as 2-3" in dlg.lbl_result.text()


def test_move_that_does_not_fit_is_refused(qapp, warnings):
    mol = _tagged("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.radio_move.setChecked(True)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0]
    dlg._update_selection()
    dlg.spin_number.setValue(mol.GetNumAtoms())
    assert dlg.apply_number() is None
    assert "do not fit" in warnings[-1]
    assert context.undo == 0


def test_swap_exchanges_hydrogens_too(qapp, warnings):
    mol = _tagged("CCO")
    context = HostContext(mol)
    dlg = make_dialog(context)
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0]
    dlg._update_selection()
    dlg.spin_number.setValue(2)  # swap C0 (3 H) with C1 (2 H)
    order = dlg.apply_number()
    new = context.current_molecule
    assert _ids(new)[:2] == [1, 0]
    # Every hydrogen is still bonded to the same carbon as before.
    for atom in new.GetAtoms():
        if atom.GetAtomicNum() == 1:
            parent = atom.GetNeighbors()[0].GetIntProp("_original_atom_id")
            old = mol.GetAtomWithIdx(atom.GetIntProp("_original_atom_id"))
            assert parent == old.GetNeighbors()[0].GetIdx()
    # The carbon's former hydrogen numbers now belong to the other carbon.
    assert sorted(order[h] for h in _h_of(mol, 0)[:2]) == sorted(_h_of(mol, 1))
    assert "hydrogens swapped" in dlg.lbl_result.text()


def test_follow_choice_is_remembered(qapp):
    import json

    import atom_index_mapper

    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.chk_follow_h.setChecked(False)
    dlg.close()
    with open(atom_index_mapper.SETTINGS_FILE, encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["follow_h"] is False
    assert not make_dialog(HostContext(embedded("CC"))).chk_follow_h.isChecked()
