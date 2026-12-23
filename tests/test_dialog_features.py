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

    def add_point_labels(self, points, labels, name=None, **kwargs):
        self.actors[name] = ((np.asarray(points), list(labels)), kwargs)

    def add_text(self, text, name=None, **kwargs):
        self.actors[name] = (text, kwargs)

    def remove_actor(self, name, render=True):
        self.actors.pop(name, None)

    def render(self):
        self.renders += 1

    def clear(self):
        self.actors.clear()


class FakeController:
    """Plugin3DController with the batch API; records every call."""

    def __init__(self, context):
        self.context = context
        self.overrides = {}
        self.batches = []

    def set_atom_colors(self, colors):
        self.batches.append(dict(colors))
        for index, color in colors.items():
            if color is None:
                self.overrides.pop(index, None)
            else:
                self.overrides[index] = color
        # The host redraws the molecule after changing overrides.
        self.context.draw_molecule_3d(self.context.current_molecule)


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
        self.controller = FakeController(self)

    def get_3d_controller(self):
        return self.controller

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
            self.point_data = {}
            self.cell_data = {}

    module.PolyData = PolyData
    monkeypatch.setitem(sys.modules, "pyvista", module)
    return module


def use_thin(dlg):
    dlg.cmb_overlay_style.setCurrentIndex(dlg.cmb_overlay_style.findData("thin"))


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


def test_atom_numbers_are_drawn_by_the_plugin(qapp, fake_pyvista):
    context = HostContext(embedded("CCO"))
    dlg = make_dialog(context)
    dlg.chk_numbers.setChecked(True)
    (points, labels), kwargs = context.plotter.actors[overlay.CUR_LABELS]
    assert labels == [str(i + 1) for i in range(9)]
    assert np.allclose(points, context.current_molecule.GetConformer().GetPositions())
    assert kwargs["always_visible"] is True
    # A host redraw wipes them; the poll puts them back.
    context.draw_molecule_3d(context.current_molecule)
    dlg._poll()
    assert overlay.CUR_LABELS in context.plotter.actors
    dlg.chk_numbers.setChecked(False)
    assert overlay.CUR_LABELS not in context.plotter.actors


def test_ignoring_hydrogens_drops_their_labels(qapp, fake_pyvista):
    context = HostContext(embedded("CCO"))
    dlg = make_dialog(context)
    dlg.chk_numbers.setChecked(True)
    dlg.chk_hide_h.setChecked(True)
    (_, labels), _ = context.plotter.actors[overlay.CUR_LABELS]
    assert labels == ["1", "2", "3"]


def test_overlay_draws_the_reference_in_stick_style(qapp, tmp_path, fake_pyvista):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    use_thin(dlg)
    dlg.load_reference(str(path))
    view = context.mw.view_3d_manager
    dlg.chk_overlay.setChecked(True)
    assert view.current_3d_style == "stick"
    assert overlay.ATOM_ACTOR in context.plotter.actors
    assert overlay.BOND_ACTOR in context.plotter.actors
    mesh, kwargs = context.plotter.actors[overlay.ATOM_ACTOR]
    assert np.allclose(mesh.points, dlg.reference().coords)
    assert kwargs["rgb"] is True and kwargs["pickable"] is False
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
    use_thin(dlg)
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
    use_thin(dlg)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    monkeypatch.setattr(
        dialog.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#00aa00"))
    )
    dlg.chk_carbon.setChecked(False)
    dlg._pick_overlay_color()
    colors = context.plotter.actors[overlay.ATOM_ACTOR][0].point_data["colors"]
    assert {tuple(c) for c in colors} == {(0, 170, 0)}
    dlg.close()
    again = make_dialog(HostContext(mol))
    assert again._overlay_color == "#00aa00"


def test_overlay_is_a_no_op_without_pyvista(qapp, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    use_thin(dlg)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    assert context.plotter.actors == {}
    assert overlay.draw(None, None) == []


# ------------------------------------------------------------ path player


def _matched_dialog(qapp, tmp_path, smiles="CC(=O)O"):
    mol, path, _ = shuffled_pair(tmp_path, smiles)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    return context, dlg


def test_path_before_matching_follows_the_file_numbering(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    assert "Match Indices first" in dlg.lbl_summary.text()
    dlg.spin_frames.setValue(5)
    frames = dlg.build_path(wait=True)
    assert warnings == [] and len(frames) == 5
    assert "as numbered in the two files" in dlg.lbl_result.text()
    assert dlg.status()["path"] == "warn"
    assert "file order" in dlg.status_chips["path"].text()
    # Atom i really goes to reference atom i.
    assert np.allclose(frames[-1], dlg.reference().coords)
    dlg.match_indices()  # renumbering drops the old path
    assert not dlg._frames
    dlg.build_path(wait=True)
    assert dlg.status()["path"] == "done"
    assert "as numbered" not in dlg.lbl_result.text()


def test_path_needs_the_same_atom_count(qapp, tmp_path, warnings):
    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CCO"))
    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.load_reference(str(path))
    assert dlg.build_path(wait=True) is None
    assert "atoms but the loaded molecule has" in warnings[-1]


def test_build_play_and_stop(qapp, tmp_path, warnings):
    context, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(7)
    frames = dlg.build_path(wait=True)
    assert warnings == [] and len(frames) == 7
    assert dlg.btn_play.isEnabled() and dlg.slider.maximum() == 6
    loaded = context.current_molecule
    dlg.chk_endpoints.setChecked(False)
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
    dlg.build_path(wait=True)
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
    assert dlg.build_path(wait=True) is not None
    assert "2 bond(s) change" in dlg.lbl_result.text()
    first, last = dlg._frame_mols[0], dlg._frame_mols[-1]
    assert first.GetNumBonds() == len(reactant.bonds)
    assert last.GetNumBonds() == len(product.bonds)
    dlg.chk_dynamic.setChecked(False)
    dlg.build_path(wait=True)
    assert {m.GetNumBonds() for m in dlg._frame_mols} == {len(reactant.bonds)}


def test_export_writes_a_multi_frame_xyz(qapp, tmp_path, warnings, monkeypatch):
    from atom_index_mapper import dialog

    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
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
    frames = dlg.build_path(wait=True)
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
    dlg.build_path(wait=True)
    context.current_molecule = core.with_coordinates(
        context.current_molecule, context.current_molecule.GetConformer().GetPositions() + 2.0
    )
    dlg._show_frame(1)
    assert not dlg._frames and not dlg.btn_play.isEnabled()


def test_actions_stop_the_preview_first(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.build_path(wait=True)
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


# ------------------------------------------------------------ comparison colours


def _overlaid(qapp, tmp_path, smiles="CC(=O)OC"):
    mol = embedded(smiles)
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol, transform=lambda c: c + 0.05)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    return context, dlg


def test_carbon_only_colours_both_molecules_carbons(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    use_thin(dlg)
    assert dlg.chk_carbon.isChecked()  # the default
    dlg.chk_overlay.setChecked(True)
    mol = context.current_molecule
    carbons = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6}
    # One batch call colours every carbon of the loaded molecule.
    assert context.controller.batches[-1] == {i: dlg._loaded_color for i in carbons}
    assert set(context.controller.overrides) == carbons
    # The reference keeps heteroatom colours, carbons in the overlay colour.
    ref = dlg.reference()
    colors = context.plotter.actors[overlay.ATOM_ACTOR][0].point_data["colors"]
    for i, c in zip(range(len(ref)), colors):
        expected = (
            dlg._overlay_color if ref.numbers[i] == 6 else overlay.element_color(ref.numbers[i])
        )
        assert tuple(c) == overlay.rgb(expected)


def test_turning_carbon_colouring_off_removes_the_overrides(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    use_thin(dlg)
    dlg.chk_overlay.setChecked(True)
    dlg.chk_carbon.setChecked(False)
    assert context.controller.overrides == {}
    assert set(context.controller.batches[-1].values()) == {None}
    colors = context.plotter.actors[overlay.ATOM_ACTOR][0].point_data["colors"]
    assert {tuple(c) for c in colors} == {overlay.rgb(dlg._overlay_color)}


def test_closing_and_overlay_off_clear_the_colours(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    assert context.controller.overrides
    dlg.chk_overlay.setChecked(False)
    assert context.controller.overrides == {}
    dlg.chk_overlay.setChecked(True)
    dlg.close()
    assert context.controller.overrides == {}


def test_colours_follow_a_renumbering(qapp, tmp_path, fake_pyvista, warnings):
    mol, path, _ = shuffled_pair(tmp_path, "CC(=O)OC")
    context = HostContext(mol)
    dlg = make_dialog(context)
    use_thin(dlg)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    dlg.match_indices()
    new = context.current_molecule
    carbons = {a.GetIdx() for a in new.GetAtoms() if a.GetAtomicNum() == 6}
    assert set(context.controller.overrides) == carbons


def test_loaded_colour_is_used_and_remembered(qapp, tmp_path, fake_pyvista, monkeypatch):
    from atom_index_mapper import dialog

    context, dlg = _overlaid(qapp, tmp_path)

    use_thin(dlg)
    dlg.chk_overlay.setChecked(True)
    monkeypatch.setattr(
        dialog.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#123456"))
    )
    dlg._pick_loaded_color()
    assert set(context.controller.overrides.values()) == {"#123456"}
    dlg.close()
    assert make_dialog(HostContext(embedded("C")))._loaded_color == "#123456"


def test_host_without_batch_api_gets_single_calls(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    use_thin(dlg)
    calls = []

    class OldController:
        def set_atom_color(self, index, color):
            calls.append((index, color))

    context.get_3d_controller = lambda: OldController()
    dlg.chk_overlay.setChecked(True)
    carbons = [a.GetIdx() for a in context.current_molecule.GetAtoms() if a.GetAtomicNum() == 6]
    assert sorted(i for i, _ in calls) == carbons


# ------------------------------------------------------------ reference labels, hydrogens


def test_overlay_labels_both_structures_and_can_skip_hydrogens(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    use_thin(dlg)
    dlg.chk_overlay.setChecked(True)
    dlg.chk_numbers.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    (ref_points, ref_labels), ref_kwargs = context.plotter.actors[overlay.REF_LABELS]
    (_, cur_labels), _ = context.plotter.actors[overlay.CUR_LABELS]
    assert len(ref_labels) == len(cur_labels) == n
    assert ref_kwargs["text_color"] == dlg._overlay_color
    assert np.allclose(ref_points, dlg.reference().coords + overlay.REF_LABEL_OFFSET)
    dlg.chk_hide_h.setChecked(True)
    heavy = [i for i, z in enumerate(dlg.reference().numbers) if z != 1]
    (_, ref_labels), _ = context.plotter.actors[overlay.REF_LABELS]
    (_, cur_labels), _ = context.plotter.actors[overlay.CUR_LABELS]
    assert ref_labels == cur_labels == [str(i + 1) for i in heavy]
    mesh = context.plotter.actors[overlay.ATOM_ACTOR][0]
    assert len(mesh.points) == len(heavy)


def test_hidden_hydrogens_leave_the_loaded_molecule_alone(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    mol = context.current_molecule
    n = mol.GetNumAtoms()
    before = len(context.drawn)
    dlg.chk_overlay.setChecked(True)
    dlg.chk_hide_h.setChecked(True)
    # Whatever is redrawn starts with the complete loaded molecule, hydrogens included.
    for shown in context.drawn[before:]:
        assert [a.GetAtomicNum() for a in shown.GetAtoms()][:n] == [
            a.GetAtomicNum() for a in mol.GetAtoms()
        ]


def test_links_join_corresponding_atoms_and_flag_far_pairs(qapp, tmp_path, fake_pyvista):
    mol = embedded("CCO")
    ref_mol = Chem.Mol(mol)
    conf = ref_mol.GetConformer()
    pos = conf.GetPositions()
    pos += 0.05  # everything slightly apart, so every pair has a visible line
    pos[2] += [1.0, 0.0, 0.0]  # the O is about 1 A away in the reference
    pos[5] += [0.0, 0.7, 0.0]
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, p.tolist())
    path = tmp_path / "ref.xyz"
    write_xyz(path, ref_mol)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    assert dlg.chk_links.isChecked()
    dlg.spin_threshold.setValue(0.5)
    far = dlg.far_pairs()
    assert [i for i, _ in far] == [2, 5]
    assert far[0][1] == pytest.approx(np.linalg.norm([1.05, 0.05, 0.05]), abs=1e-4)
    assert overlay.LINK_FAR in context.plotter.actors
    assert overlay.FAR_MARKERS in context.plotter.actors
    assert overlay.LINK_NEAR in context.plotter.actors
    text, _ = context.plotter.actors[overlay.COUNT_TEXT]
    assert text.startswith("2 of 9 pairs")
    assert "2 of 9 pairs farther apart than 0.50" in dlg.lbl_pairs.text()
    assert "3 (1.05 Å)" in dlg.lbl_pairs.text()
    # A higher threshold leaves only the O.
    dlg.spin_threshold.setValue(0.8)
    assert [i for i, _ in dlg.far_pairs()] == [2]
    dlg.spin_threshold.setValue(2.0)
    assert dlg.far_pairs() == []
    assert overlay.LINK_FAR not in context.plotter.actors
    assert "none farther apart" in dlg.lbl_pairs.text()


def test_links_skip_hydrogens_when_asked(qapp, tmp_path, fake_pyvista):
    mol = embedded("CCO")
    ref_mol = Chem.Mol(mol)
    conf = ref_mol.GetConformer()
    pos = conf.GetPositions()
    pos[5] += [0.0, 1.5, 0.0]  # a hydrogen far away
    for i, p in enumerate(pos):
        conf.SetAtomPosition(i, p.tolist())
    path = tmp_path / "ref.xyz"
    write_xyz(path, ref_mol)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    assert [i for i, _ in dlg.far_pairs()] == [5]
    dlg.chk_hide_h.setChecked(True)
    assert dlg.far_pairs() == []
    assert "3 pairs connected" in dlg.lbl_pairs.text()


def test_links_need_the_same_order(qapp, tmp_path, fake_pyvista):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.chk_overlay.setChecked(True)
    assert overlay.LINK_NEAR not in context.plotter.actors
    assert "Match Indices first" in dlg.lbl_pairs.text()


def test_link_options_are_remembered(qapp):
    import json

    import atom_index_mapper

    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.chk_links.setChecked(False)
    dlg.spin_threshold.setValue(1.25)
    dlg.chk_hide_h.setChecked(True)
    dlg.chk_carbon.setChecked(False)
    dlg.close()
    with open(atom_index_mapper.SETTINGS_FILE, encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["links"] is False and saved["threshold"] == 1.25
    assert saved["hide_h"] is True and saved["carbon_only"] is False
    again = make_dialog(HostContext(embedded("CC")))
    assert again.spin_threshold.value() == 1.25 and again.chk_hide_h.isChecked()


def test_dashes_cover_the_segment():
    p, q = np.zeros(3), np.array([1.0, 0, 0])
    d = overlay.dashes(p, q)
    assert d.shape[1:] == (2, 3)
    assert np.allclose(d[0][0], p)
    assert d[-1][1][0] <= 1.0 + 1e-9
    lengths = np.linalg.norm(d[:, 1] - d[:, 0], axis=1)
    assert np.all(lengths <= overlay.DASH + 1e-9)
    assert len(overlay.dashes(p, p)) == 0


def test_far_pairs_helper():
    a = np.zeros((3, 3))
    b = np.array([[0, 0, 0], [0.6, 0, 0], [0, 0, 2.0]])
    assert overlay.far_pairs(a, b, [0, 1, 2], 0.5) == [(1, pytest.approx(0.6)), (2, 2.0)]
    assert overlay.far_pairs(a, b, [0, 1], 0.5) == [(1, pytest.approx(0.6))]
    assert overlay.far_pairs(None, b, [0], 0.5) == []


# ------------------------------------------------------------ building feedback and status


def test_build_runs_in_the_background_with_progress(qapp, tmp_path, warnings):
    import time

    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.tabs.setCurrentIndex(3)
    dlg.spin_frames.setValue(9)
    assert dlg.build_path() is None  # returns at once
    assert dlg.btn_build.text() == "Cancel"
    assert dlg.progress.isVisibleTo(dlg) and dlg.lbl_building.isVisibleTo(dlg)
    assert dlg.status()["path"] == "busy"
    assert not dlg.btn_match.isEnabled()
    deadline = time.time() + 30
    while dlg._worker is not None and time.time() < deadline:
        qapp.processEvents()
    assert dlg._worker is None
    assert len(dlg._frames) == 9
    assert dlg.btn_build.text() == "Build Path"
    assert not dlg.progress.isVisibleTo(dlg)
    assert dlg.status()["path"] == "done"
    assert warnings == []


def test_build_can_be_cancelled(qapp, tmp_path, warnings):
    from atom_index_mapper.dialog import PathWorker

    context, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    seen = []
    worker = PathWorker(
        {
            "start": np.zeros((3, 3)),
            "end": np.eye(3),
            "count": 5,
            "method": "idpp",
            "numbers": [6, 6, 6],
            "start_bonds": set(),
            "end_bonds": set(),
            "dynamic": False,
            "mol": context.current_molecule,
        }
    )
    worker.failed.connect(seen.append)
    worker.cancel()
    worker.run()
    assert seen == [""]


def test_progress_is_reported(qapp, tmp_path):
    from atom_index_mapper.dialog import PathWorker

    _matched_dialog(qapp, tmp_path)
    mol = embedded("CC")
    coords = mol.GetConformer().GetPositions()
    steps = []
    built = []
    worker = PathWorker(
        {
            "start": coords,
            "end": coords @ rotation(1).T,
            "count": 6,
            "method": "idpp",
            "numbers": [a.GetAtomicNum() for a in mol.GetAtoms()],
            "start_bonds": set(),
            "end_bonds": set(),
            "dynamic": False,
            "mol": mol,
        }
    )
    worker.progressed.connect(lambda p, what: steps.append((p, what)))
    worker.built.connect(lambda frames, mols: built.append((frames, mols)))
    worker.run()
    assert built and len(built[0][0]) == 6 and len(built[0][1]) == 6
    assert steps[-1][0] == 100
    assert [p for p, _ in steps] == sorted(p for p, _ in steps)


def test_status_row_follows_the_work(qapp, tmp_path, warnings):
    mol, path, _ = shuffled_pair(tmp_path)
    context = HostContext(mol)
    dlg = make_dialog(context)
    assert dlg.status() == {"reference": "todo", "order": "todo", "fit": "todo", "path": "todo"}
    dlg.load_reference(str(path))
    assert dlg.status()["reference"] == "done"
    assert dlg.status()["order"] == "warn"
    dlg.match_indices()
    assert dlg.status()["order"] == "done"
    assert dlg.status()["fit"] == "todo"  # still where it was loaded
    assert "Not fitted" in dlg.status_chips["fit"].text()
    dlg.superimpose()
    assert dlg.status()["fit"] == "done"
    assert "Fitted" in dlg.status_chips["fit"].text()
    dlg.build_path(wait=True)
    assert dlg.status()["path"] == "done"
    assert "frames" in dlg.status_chips["path"].text()


def test_status_flags_different_atoms(qapp, tmp_path):
    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CCO"))
    dlg = make_dialog(HostContext(embedded("CCN")))
    dlg.load_reference(str(path))
    assert dlg.status()["order"] == "warn"
    assert "Different atoms" in dlg.status_chips["order"].text()


def test_label_actors_with_pyvista_suffixes_are_found_and_removed():
    plotter = FakePlotter()
    plotter.actors[overlay.CUR_LABELS + "-labels"] = object()
    plotter.actors[overlay.CUR_LABELS + "-points"] = object()
    assert overlay._has_actor(plotter, overlay.CUR_LABELS)
    overlay.remove(plotter)
    assert plotter.actors == {}


# ------------------------------------------------------------ same-model overlay


def test_model_overlay_is_the_default_and_draws_one_combined_molecule(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    assert dlg.cmb_overlay_style.currentData() == "model"
    dlg.chk_overlay.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    shown = context.drawn[-1]
    assert shown.GetNumAtoms() == 2 * n
    ref = dlg.reference()
    assert np.allclose(shown.GetConformer().GetPositions()[n:], ref.coords)
    # The loaded molecule itself is untouched, and no thin sticks are drawn.
    assert context.current_molecule.GetNumAtoms() == n
    assert overlay.ATOM_ACTOR not in context.plotter.actors
    assert overlay.SENTINEL in context.plotter.actors


def test_model_overlay_colours_reference_carbons_in_one_batch(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    mol = context.current_molecule
    n = mol.GetNumAtoms()
    ref = dlg.reference()
    loaded_c = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6}
    ref_c = {n + i for i, z in enumerate(ref.numbers) if z == 6}
    assert set(context.controller.overrides) == loaded_c | ref_c
    assert {context.controller.overrides[i] for i in ref_c} == {dlg._overlay_color}
    assert len(context.controller.batches) == 1
    # Without carbon-only, the whole reference gets the overlay colour.
    dlg.chk_carbon.setChecked(False)
    assert set(context.controller.overrides) == set(range(n, 2 * n))


def test_model_overlay_without_hydrogens_leaves_out_reference_hydrogens(
    qapp, tmp_path, fake_pyvista
):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    dlg.chk_hide_h.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    heavy = sum(1 for z in dlg.reference().numbers if z != 1)
    assert context.drawn[-1].GetNumAtoms() == n + heavy


def test_model_overlay_comes_back_after_a_host_redraw(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    context.draw_molecule_3d(context.current_molecule)  # the host redraws on its own
    assert context.drawn[-1].GetNumAtoms() == n
    dlg._poll()
    assert context.drawn[-1].GetNumAtoms() == 2 * n
    drawn = len(context.drawn)
    dlg._poll()  # nothing changed: no redraw
    assert len(context.drawn) == drawn


def test_turning_the_model_overlay_off_redraws_the_plain_molecule(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    dlg.chk_overlay.setChecked(False)
    assert context.drawn[-1].GetNumAtoms() == n
    assert context.controller.overrides == {}
    dlg.chk_overlay.setChecked(True)
    dlg.cmb_overlay_style.setCurrentIndex(dlg.cmb_overlay_style.findData("thin"))
    assert context.drawn[-1].GetNumAtoms() == n
    assert overlay.ATOM_ACTOR in context.plotter.actors
    dlg.cmb_overlay_style.setCurrentIndex(dlg.cmb_overlay_style.findData("model"))
    assert context.drawn[-1].GetNumAtoms() == 2 * n
    dlg.close()
    assert context.drawn[-1].GetNumAtoms() == n


def test_picks_on_reference_atoms_are_ignored(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [n + 1, 2, n + 3]
    assert dlg._picked_atoms() == [2]


def test_frames_are_shown_with_the_reference(qapp, tmp_path, fake_pyvista, warnings):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_endpoints.setChecked(False)
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
    dlg.chk_overlay.setChecked(True)
    n = context.current_molecule.GetNumAtoms()
    dlg.slider.setValue(2)
    shown = context.drawn[-1]
    assert shown.GetNumAtoms() == 2 * n
    assert np.allclose(shown.GetConformer().GetPositions()[:n], dlg._frames[2])
    dlg.stop_preview()
    shown = context.drawn[-1]
    assert np.allclose(
        shown.GetConformer().GetPositions()[:n],
        context.current_molecule.GetConformer().GetPositions(),
    )


def test_structure_to_mol_keeps_orders_and_coordinates():
    mol = embedded("C=CC(=O)O")
    s = core.structure_from_mol(mol)
    out = core.structure_to_mol(s)
    assert out.GetNumAtoms() == mol.GetNumAtoms()
    assert out.GetBondBetweenAtoms(0, 1).GetBondType() == Chem.BondType.DOUBLE
    assert np.allclose(out.GetConformer().GetPositions(), s.coords)
    heavy = [i for i, z in enumerate(s.numbers) if z != 1]
    part = core.structure_to_mol(s, heavy)
    assert part.GetNumAtoms() == len(heavy)
    assert all(a.GetAtomicNum() != 1 for a in part.GetAtoms())
    geometric = core.structure_from_mol(mol, perceive=True)
    assert {b.GetBondType() for b in core.structure_to_mol(geometric).GetBonds()} == {
        Chem.BondType.SINGLE
    }


# ------------------------------------------------------------ wheel guard


def _wheel(widget, up=True):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    delta = 120 if up else -120
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(widget.mapToGlobal(QPoint(5, 5))),
        QPoint(0, 0),
        QPoint(0, delta),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QtWidgets.QApplication.sendEvent(widget, event)


QtCore = pytest.importorskip("PySide6.QtCore")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


def test_wheel_over_an_unfocused_value_does_not_change_it(qapp):
    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.show()
    for widget in (dlg.spin_frames, dlg.spin_threshold, dlg.cmb_method, dlg.spin_candidates):
        widget.clearFocus()
        before = widget.value() if hasattr(widget, "value") else widget.currentIndex()
        _wheel(widget)
        _wheel(widget, up=False)
        after = widget.value() if hasattr(widget, "value") else widget.currentIndex()
        assert after == before, widget
    dlg.close()


def test_wheel_changes_a_focused_value(qapp, monkeypatch):
    from atom_index_mapper import dialog

    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.show()
    spin = dlg.spin_frames  # enabled whatever the options (disabled widgets ignore the wheel)
    # A real click gives focus; a test process may never be the active app.
    monkeypatch.setattr(dialog, "_has_focus", lambda widget: widget == spin)
    before = spin.value()
    _wheel(spin)
    assert spin.value() != before
    dlg.close()


def test_every_value_widget_is_guarded(qapp):
    from atom_index_mapper.dialog import QSlider

    dlg = make_dialog(HostContext(embedded("CC")))
    for widget in dlg.findChildren(QtWidgets.QWidget):
        if isinstance(widget, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QSlider)):
            assert widget.focusPolicy() == QtCore.Qt.FocusPolicy.StrongFocus


# ------------------------------------------------------------ start and end while playing


def test_playing_shows_the_frame_between_its_start_and_end(qapp, tmp_path, fake_pyvista, warnings):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.cmb_ends_style.setCurrentIndex(dlg.cmb_ends_style.findData("model"))
    assert dlg.chk_endpoints.isChecked()  # the default
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
    n = context.current_molecule.GetNumAtoms()
    dlg.slider.setValue(2)
    shown = context.drawn[-1]
    assert shown.GetNumAtoms() == 3 * n
    pos = shown.GetConformer().GetPositions()
    assert np.allclose(pos[:n], dlg._frames[2])
    assert np.allclose(pos[n : 2 * n], dlg._frames[0])
    assert np.allclose(pos[2 * n :], dlg._frames[-1])
    # Start carbons in the start colour, end carbons in the reference colour.
    numbers = [a.GetAtomicNum() for a in context.current_molecule.GetAtoms()]
    start_c = {n + i for i, z in enumerate(numbers) if z == 6}
    end_c = {2 * n + i for i, z in enumerate(numbers) if z == 6}
    assert {context.controller.overrides[i] for i in start_c} == {dlg._start_color}
    assert {context.controller.overrides[i] for i in end_c} == {dlg._overlay_color}
    dlg.stop_preview()
    assert context.drawn[-1].GetNumAtoms() == n
    assert context.controller.overrides == {}


def test_endpoints_without_hydrogens(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.cmb_ends_style.setCurrentIndex(dlg.cmb_ends_style.findData("model"))
    dlg.chk_hide_h.setChecked(True)
    dlg.spin_frames.setValue(4)
    dlg.build_path(wait=True)
    dlg.slider.setValue(1)
    n = context.current_molecule.GetNumAtoms()
    heavy = sum(1 for a in context.current_molecule.GetAtoms() if a.GetAtomicNum() != 1)
    assert context.drawn[-1].GetNumAtoms() == n + 2 * heavy


def test_thin_endpoints_draw_two_thin_structures(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    assert dlg.cmb_ends_style.currentData() == "thin"  # the default
    dlg.spin_frames.setValue(4)
    dlg.build_path(wait=True)
    dlg.slider.setValue(1)
    n = context.current_molecule.GetNumAtoms()
    assert context.drawn[-1].GetNumAtoms() == n
    start = context.plotter.actors[overlay.START_ATOM_ACTOR][0]
    end = context.plotter.actors[overlay.ATOM_ACTOR][0]
    assert np.allclose(start.points, dlg._frames[0])
    assert np.allclose(end.points, dlg._frames[-1])
    dlg.chk_carbon.setChecked(False)
    start = context.plotter.actors[overlay.START_ATOM_ACTOR][0]
    assert {tuple(c) for c in start.point_data["colors"]} == {overlay.rgb(dlg._start_color)}


def test_start_colour_and_path_options_are_remembered(qapp, tmp_path, monkeypatch):
    import json

    import atom_index_mapper
    from atom_index_mapper import dialog

    dlg = make_dialog(HostContext(embedded("CC")))
    monkeypatch.setattr(
        dialog.QColorDialog, "getColor", staticmethod(lambda *a, **k: QtGui.QColor("#abcdef"))
    )
    dlg._pick_start_color()
    dlg.chk_endpoints.setChecked(False)
    dlg.chk_constrain.setChecked(False)
    dlg.close()
    with open(atom_index_mapper.SETTINGS_FILE, encoding="utf-8") as handle:
        saved = json.load(handle)
    assert saved["start_color"] == "#abcdef"
    assert saved["endpoints"] is False and saved["constrain"] is False
    again = make_dialog(HostContext(embedded("CC")))
    assert again._start_color == "#abcdef" and not again.chk_constrain.isChecked()


def test_constrained_build_keeps_bonds_and_angles(qapp, tmp_path, warnings):
    from atom_index_mapper import path as paths

    ref_mol = embedded("CCCCCC", 1)
    cur_mol = embedded("CCCCCC", 77)
    ref_s = core.structure_from_mol(ref_mol, perceive=True)
    cur_s = core.structure_from_mol(cur_mol, perceive=True)
    order = core.find_mapping(ref_s, cur_s, core.METHOD_MINIMAL).mapping
    path = tmp_path / "ref.xyz"
    write_xyz(path, ref_mol)
    context = HostContext(core.renumber(cur_mol, order))
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.cmb_interp.setCurrentIndex(dlg.cmb_interp.findData("linear"))
    pairs = paths.rigid_pairs(len(ref_s), set(ref_s.bonds), set(ref_s.bonds))

    def worst(frames):
        a, b = frames[0], frames[-1]
        out = 0.0
        for f in frames:
            for i, j in pairs:
                lo, hi = sorted((np.linalg.norm(a[i] - a[j]), np.linalg.norm(b[i] - b[j])))
                d = np.linalg.norm(f[i] - f[j])
                out = max(out, lo - d, d - hi)
        return out

    dlg.chk_constrain.setChecked(False)
    loose = worst(dlg.build_path(wait=True))
    dlg.chk_constrain.setChecked(True)
    tight = worst(dlg.build_path(wait=True))
    assert loose > 0.3
    assert tight < 0.05


def test_playing_with_endpoints_switches_to_stick_and_back(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    view = context.mw.view_3d_manager
    dlg.spin_frames.setValue(4)
    dlg.build_path(wait=True)
    assert view.current_3d_style == "ball_and_stick"
    dlg.slider.setValue(1)
    assert view.current_3d_style == "stick"
    dlg.stop_preview()
    assert view.current_3d_style == "ball_and_stick"
    dlg.chk_stick.setChecked(False)
    dlg.slider.setValue(2)
    assert view.current_3d_style == "ball_and_stick"


def test_thin_endpoints_work_with_the_model_overlay(qapp, tmp_path, fake_pyvista):
    context, dlg = _overlaid(qapp, tmp_path)
    dlg.chk_overlay.setChecked(True)  # reference drawn as the same model...
    dlg.spin_frames.setValue(4)
    dlg.build_path(wait=True)
    n = context.current_molecule.GetNumAtoms()
    dlg.slider.setValue(1)
    # ...but while playing, the start and end are thin and the frame alone is a model.
    assert context.drawn[-1].GetNumAtoms() == n
    assert overlay.START_ATOM_ACTOR in context.plotter.actors
    dlg.stop_preview()
    assert context.drawn[-1].GetNumAtoms() == 2 * n  # the model overlay is back


def test_a_path_for_an_old_reference_is_not_used(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    job_frames = dlg.build_path(wait=True)
    assert job_frames
    # Simulate a build that finishes after the reference was replaced.
    from atom_index_mapper.dialog import PathWorker

    dlg._job["reference"] = object()
    dlg._worker = PathWorker(dlg._job)
    dlg._forget_path()
    dlg._path_built(job_frames, dlg._frame_mols or [None] * len(job_frames))
    assert not dlg._frames
    assert "reference changed" in dlg.lbl_result.text()


def test_changing_the_reference_cancels_a_running_build(qapp, tmp_path, warnings):
    _, dlg = _matched_dialog(qapp, tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(200)
    dlg.build_path()
    assert dlg._worker is not None
    worker = dlg._worker
    dlg._frame_changed()
    assert worker._cancel


# ------------------------------------------------------------ drag and drop


def _mime(*paths):
    data = QtCore.QMimeData()
    data.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
    return data


def _drag(dlg, kind, mime, actions=None):
    actions = actions or QtCore.Qt.DropAction.CopyAction | QtCore.Qt.DropAction.MoveAction
    pos = QtCore.QPoint(10, 10)
    buttons = QtCore.Qt.MouseButton.LeftButton
    mods = QtCore.Qt.KeyboardModifier.NoModifier
    if kind == "enter":
        event = QtGui.QDragEnterEvent(pos, actions, mime, buttons, mods)
    elif kind == "move":
        event = QtGui.QDragMoveEvent(pos, actions, mime, buttons, mods)
    else:
        # A real drop always follows a drag entering the window; Qt does not
        # deliver a drop to a widget that did not accept the enter.
        _drag(dlg, "enter", mime, actions)
        event = QtGui.QDropEvent(QtCore.QPointF(pos), actions, mime, buttons, mods)
    QtWidgets.QApplication.sendEvent(dlg, event)
    return event


def test_dropping_a_structure_file_loads_it_as_the_reference(qapp, tmp_path, warnings):
    mol = embedded("CCO")
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol)
    dlg = make_dialog(HostContext(embedded("CCO")))
    assert dlg.acceptDrops()
    enter = _drag(dlg, "enter", _mime(path))
    assert enter.isAccepted()
    assert enter.dropAction() == QtCore.Qt.DropAction.CopyAction  # never a move
    assert dlg.ref_box.title().startswith("Drop the file")
    QtWidgets.QApplication.sendEvent(dlg, QtGui.QDragLeaveEvent())
    drop = _drag(dlg, "drop", _mime(path))
    assert drop.isAccepted() and drop.dropAction() == QtCore.Qt.DropAction.CopyAction
    assert dlg.ref_box.title().startswith("Reference structure")
    assert dlg.path == ""  # loaded only after the drop has returned
    qapp.processEvents()
    assert dlg.path == str(path)
    assert dlg.status()["reference"] == "done"
    assert warnings == []


def test_unsupported_files_and_folders_are_refused(qapp, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("hello", encoding="utf-8")
    dlg = make_dialog(HostContext(embedded("CC")))
    for mime in (_mime(text), _mime(tmp_path), QtCore.QMimeData()):
        assert not _drag(dlg, "enter", mime).isAccepted()
        assert not _drag(dlg, "move", mime).isAccepted()
        assert not _drag(dlg, "drop", mime).isAccepted()
    qapp.processEvents()
    assert dlg.path == ""


def test_a_move_only_drag_is_refused(qapp, tmp_path):
    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CC"))
    dlg = make_dialog(HostContext(embedded("CC")))
    event = _drag(dlg, "enter", _mime(path), actions=QtCore.Qt.DropAction.MoveAction)
    assert not event.isAccepted()


def test_the_first_readable_of_several_files_is_used(qapp, tmp_path, warnings):
    text = tmp_path / "a.txt"
    text.write_text("x", encoding="utf-8")
    first = tmp_path / "first.xyz"
    second = tmp_path / "second.mol"
    write_xyz(first, embedded("CC"))
    Chem.MolToMolFile(embedded("CC"), str(second))
    dlg = make_dialog(HostContext(embedded("CC")))
    _drag(dlg, "drop", _mime(text, first, second))
    qapp.processEvents()
    assert dlg.path == str(first)
    assert "1 other dropped file(s) ignored" in dlg.lbl_result.text()


def test_a_bad_dropped_file_is_reported_not_raised(qapp, tmp_path, warnings):
    broken = tmp_path / "broken.xyz"
    broken.write_text("3\ncut short\nC 0 0 0\n", encoding="utf-8")
    dlg = make_dialog(HostContext(embedded("CC")))
    _drag(dlg, "drop", _mime(broken))
    qapp.processEvents()
    assert dlg.path == ""
    assert "Could not read broken.xyz" in warnings[-1]


def test_drag_leave_restores_the_reference_box(qapp, tmp_path):
    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CC"))
    dlg = make_dialog(HostContext(embedded("CC")))
    _drag(dlg, "enter", _mime(path))
    QtWidgets.QApplication.sendEvent(dlg, QtGui.QDragLeaveEvent())
    assert dlg.ref_box.title().startswith("Reference structure")
    assert dlg.ref_box.styleSheet() == ""


def test_drops_work_again_after_the_window_is_reopened(qapp, tmp_path, warnings):
    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CC"))
    dlg = make_dialog(HostContext(embedded("CC")))
    dlg.show()
    dlg.close()
    _drag(dlg, "drop", _mime(path))
    qapp.processEvents()
    assert dlg.path == ""  # closed: nothing happens
    dlg.show()
    _drag(dlg, "drop", _mime(path))
    qapp.processEvents()
    assert dlg.path == str(path)
    dlg.close()


def test_the_path_box_leaves_drops_to_the_window(qapp):
    dlg = make_dialog(HostContext(embedded("CC")))
    assert not dlg.edit_path.acceptDrops()
    assert "drop" in dlg.edit_path.placeholderText()


def test_reference_paths_use_native_separators(qapp, tmp_path, warnings):
    import os

    path = tmp_path / "ref.xyz"
    write_xyz(path, embedded("CC"))
    dlg = make_dialog(HostContext(embedded("CC")))
    # Qt reports files with forward slashes on every platform.
    assert dlg.load_reference(str(path).replace(os.sep, "/"))
    assert dlg.path == os.path.normpath(str(path))
    assert dlg.edit_path.text() == dlg.path


# ------------------------------------------------ v0.3.0 align & match UX


def test_match_and_superimpose_report_max_deviation(qapp, tmp_path, warnings):
    mol = embedded("CC(=O)O")
    coords = mol.GetConformer().GetPositions().copy()
    # Perturb atom 2 (oxygen) so it clearly has the largest deviation.
    coords[2] += np.array([1.5, 0.0, 0.0])
    ref_mol = core.with_coordinates(mol, coords)
    path = tmp_path / "ref.xyz"
    write_xyz(path, ref_mol)

    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.match_indices()
    assert warnings == []
    assert "Max deviation:" in dlg.lbl_result.text()
    assert "(atom 3, O)" in dlg.lbl_result.text()

    dlg.superimpose()
    assert warnings == []
    assert "Max deviation:" in dlg.lbl_result.text()
    assert "(atom 3, O)" in dlg.lbl_result.text()


def test_superimpose_after_matching_moves_in_one_undo_step(qapp, tmp_path, warnings):
    mol, path, _ = shuffled_pair(tmp_path, "CC(=O)O", seed=7)
    orig_coords = mol.GetConformer().GetPositions().copy()

    # Default is off: coordinates are not moved onto the reference.
    ctx_off = HostContext(Chem.Mol(mol))
    dlg_off = make_dialog(ctx_off)
    assert not dlg_off.chk_superpose_after.isChecked()
    dlg_off.load_reference(str(path))
    dlg_off.match_indices()
    assert not np.allclose(
        ctx_off.current_molecule.GetConformer().GetPositions(), dlg_off.reference().coords, atol=0.1
    )
    assert ctx_off.camera_resets == 0

    # Turned on: renumber + Kabsch superimpose in a single undo step.
    ctx_on = HostContext(Chem.Mol(mol))
    dlg_on = make_dialog(ctx_on)
    dlg_on.chk_superpose_after.setChecked(True)
    dlg_on.load_reference(str(path))
    dlg_on.match_indices()
    assert warnings == []
    assert ctx_on.undo == 1
    assert ctx_on.camera_resets == 1
    assert np.allclose(
        ctx_on.current_molecule.GetConformer().GetPositions(),
        dlg_on.reference().coords,
        atol=1e-4,
    )
    assert "Superimposed using" in dlg_on.lbl_result.text()
    assert "Max deviation:" in dlg_on.lbl_result.text()

    # With 'selected' fit and < 3 picks: still renumbers safely without moving coordinates.
    ctx_sel = HostContext(Chem.Mol(mol))
    dlg_sel = make_dialog(ctx_sel)
    dlg_sel.chk_superpose_after.setChecked(True)
    dlg_sel.cmb_fit.setCurrentIndex(dlg_sel.cmb_fit.findData("selected"))
    dlg_sel.load_reference(str(path))
    result = dlg_sel.match_indices()
    assert result is not None
    assert "Not superimposed" in dlg_sel.lbl_result.text()
    assert np.allclose(
        ctx_sel.current_molecule.GetConformer().GetPositions(),
        orig_coords[result.mapping],
        atol=1e-5,
    )


def test_path_align_modes_control_interpolation_frame(qapp, tmp_path, warnings):
    mol = embedded("CCCO")
    shift = np.array([5.0, 0.0, 0.0])
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol, transform=lambda c: c + shift)

    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.spin_frames.setValue(5)
    dlg.cmb_interp.setCurrentIndex(dlg.cmb_interp.findData("linear"))

    cur_coords = mol.GetConformer().GetPositions()
    ref_coords = dlg.reference().coords

    # Default 'all': start is Kabsch-aligned onto end.
    assert dlg.cmb_path_align.currentData() == "all"
    frames_all = dlg.build_path(wait=True)
    assert np.allclose(frames_all[0], ref_coords, atol=1e-5)

    # 'none': keep current coordinates without rigid-body alignment.
    dlg.cmb_path_align.setCurrentIndex(dlg.cmb_path_align.findData("none"))
    frames_none = dlg.build_path(wait=True)
    assert np.allclose(frames_none[0], cur_coords, atol=1e-5)
    assert np.allclose(frames_none[-1], ref_coords, atol=1e-5)
    assert np.allclose(frames_none[2], cur_coords + 0.5 * shift, atol=1e-5)

    # 'heavy': aligns on heavy atoms.
    dlg.cmb_path_align.setCurrentIndex(dlg.cmb_path_align.findData("heavy"))
    frames_heavy = dlg.build_path(wait=True)
    assert np.allclose(frames_heavy[0], ref_coords, atol=1e-5)

    # 'selected': requires at least 3 picked atoms.
    dlg.cmb_path_align.setCurrentIndex(dlg.cmb_path_align.findData("selected"))
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0, 1]
    assert dlg.build_path(wait=True) is None
    assert "at least three" in warnings[-1]
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = [0, 1, 2]
    frames_sel = dlg.build_path(wait=True)
    assert frames_sel is not None
    assert np.allclose(frames_sel[0], ref_coords, atol=1e-5)


def test_new_align_and_superpose_settings_are_remembered(qapp, tmp_path):
    mol = embedded("CO")
    dlg = make_dialog(HostContext(mol))
    dlg.chk_superpose_after.setChecked(True)
    dlg.cmb_path_align.setCurrentIndex(dlg.cmb_path_align.findData("none"))
    dlg.close()

    again = make_dialog(HostContext(mol))
    assert again.chk_superpose_after.isChecked()
    assert again.cmb_path_align.currentData() == "none"


# ------------------------------------------ equal elements, edited molecules


def _same_elements_pair(tmp_path, smiles="CCCCO"):
    """A reference with the same element column but permuted carbons."""
    mol = embedded(smiles)
    order = list(range(mol.GetNumAtoms()))
    order[0], order[2] = order[2], order[0]
    path = tmp_path / "ref.xyz"
    write_xyz(path, mol, order, lambda c: c @ rotation(3).T + 2.0)
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    return context, dlg


def test_equal_elements_with_other_bonds_are_not_called_matched(qapp, tmp_path, warnings):
    _, dlg = _same_elements_pair(tmp_path)
    assert dlg.status()["order"] == "warn"
    assert "not matched yet" in dlg.status_chips["order"].text()
    assert "Match Indices first" in dlg.lbl_summary.text()
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
    assert "bond(s) differ" in dlg.lbl_result.text()
    assert dlg.status()["path"] == "warn"
    dlg.match_indices()
    assert dlg.status()["order"] == "done"
    dlg.superimpose()
    assert dlg.status()["order"] == "done"
    dlg.build_path(wait=True)
    assert dlg.status()["path"] == "done"


def test_a_matched_reaction_keeps_its_bond_changes_and_the_green_badge(qapp, tmp_path, warnings):
    from .helpers import diels_alder

    product, reactant = diels_alder()
    mol = core.structure_to_mol(product)
    path = tmp_path / "ref.xyz"
    write_xyz(path, core.structure_to_mol(reactant))
    dlg = make_dialog(HostContext(mol))
    dlg.load_reference(str(path))
    assert dlg.status()["order"] == "warn"
    result = dlg.match_indices()
    assert result.bond_changes == 2
    assert dlg.status()["order"] == "done"


@pytest.mark.parametrize("smiles", ["CC", "CCCCO"])
def test_frame_is_not_written_into_another_molecule(qapp, tmp_path, warnings, smiles):
    context, dlg = _same_elements_pair(tmp_path)
    dlg.match_indices()
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
    dlg.slider.setValue(2)
    assert dlg._previewing
    other = embedded(smiles, seed=11)
    context.current_molecule = other
    before = other.GetConformer().GetPositions().copy()
    assert dlg.keep_frame() is None
    assert context.current_molecule is other
    assert np.allclose(other.GetConformer().GetPositions(), before)
    assert not dlg._frames and not dlg._previewing
    assert "changed since the path was built" in dlg.lbl_result.text()


def test_preview_stops_when_the_molecule_is_replaced(qapp, tmp_path, warnings):
    context, dlg = _same_elements_pair(tmp_path)
    dlg.spin_frames.setValue(5)
    dlg.build_path(wait=True)
    dlg.slider.setValue(2)
    context.current_molecule = embedded("CC")
    dlg._poll()
    assert not dlg._previewing and context.drawn[-1] is context.current_molecule


def test_saved_constraints_follow_the_renumbering(qapp, tmp_path, warnings):
    context, dlg = _same_elements_pair(tmp_path)
    host = context.mw
    host.constraints = [["Distance", [0, 4], 1.4, 1.0e5], ("Angle", (0, 1, 2), 110.0)]
    host.get_constraints_3d = lambda: host.constraints
    host.set_constraints_3d = lambda value: setattr(host, "constraints", value)
    seen = []
    host.compute_manager = types.SimpleNamespace(
        create_atom_id_mapping=lambda: seen.append(context.current_molecule)
    )
    dlg.match_indices()
    assert host.constraints == [["Distance", [2, 4], 1.4, 1.0e5], ["Angle", (2, 1, 0), 110.0]]
    assert seen == [context.current_molecule]
    dlg.superimpose()
    assert host.constraints[0][1] == [2, 4] and len(seen) == 1


def test_atoms_picked_after_a_match_select_the_fit_of_the_next_candidate(qapp, tmp_path, warnings):
    mol, path, _ = shuffled_pair(tmp_path, "CC(C)c1ccccc1")
    context = HostContext(mol)
    dlg = make_dialog(context)
    dlg.load_reference(str(path))
    dlg.spin_candidates.setValue(3)
    dlg.match_indices()
    dlg.chk_superpose_after.setChecked(True)
    dlg.cmb_fit.setCurrentIndex(dlg.cmb_fit.findData("selected"))
    first, second = (dlg._candidates[i].mapping for i in (0, 1))
    picked = [i for i, z in enumerate(dlg.reference().numbers) if z == 6][:4]
    context.mw.edit_3d_manager.selected_atoms_for_measurement[:] = picked
    fitted = []
    original = core.superpose_by_index

    def superpose(structure, ref, atoms=None, heavy_only=False):
        fitted.append(atoms)
        return original(structure, ref, atoms=atoms, heavy_only=heavy_only)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "superpose_by_index", superpose)
        dlg.apply_candidate(1)
    assert [second[i] for i in fitted[0]] == [first[i] for i in picked]
