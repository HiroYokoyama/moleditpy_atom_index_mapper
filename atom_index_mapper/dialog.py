"""The mapper window. The decisions live in ``core``, ``barrier`` and ``path``."""

from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from rdkit import Chem

from . import PLUGIN_NAME, core, load_settings, overlay, save_settings
from . import path as paths

logger = logging.getLogger(__name__)

FILE_FILTER = "Structures (*.xyz *.mol *.sdf *.sd *.mol2 *.pdb);;All files (*)"
FIT_CHOICES = [
    ("all", "All atoms"),
    ("heavy", "Heavy atoms"),
    ("selected", "Selected atoms"),
]
METHOD_CHOICES = [
    (core.METHOD_MINIMAL, "Minimal change (recommended)"),
    (core.METHOD_CONNECTIVITY, "Closest shape"),
    (core.METHOD_DISTANCE, "Distance (already overlaid)"),
]
METHOD_HELP = {
    core.METHOD_MINIMAL: (
        "Keeps every bond the two structures share and never inverts a stereocentre or "
        "flips a double bond unless the structures really differ there. Rotations about "
        "single bonds and of whole groups cost nothing, so a different conformation does "
        "not change the answer."
    ),
    core.METHOD_CONNECTIVITY: (
        "Keeps shared bonds, then picks the symmetric choice that superimposes best "
        "overall. Can swap equivalent atoms (the two O of a COOH, the H of a CH2) when the "
        "conformations differ."
    ),
    core.METHOD_DISTANCE: (
        "Pairs each atom with the nearest atom of the same element, without moving "
        "anything. For frames of one path that already lie on top of each other."
    ),
}
INTERP_CHOICES = [
    (paths.INTERP_IDPP, "IDPP (recommended)"),
    (paths.INTERP_LINEAR, "Linear"),
]
DIRECTION_CHOICES = [
    ("forward", "Loaded → reference"),
    ("backward", "Reference → loaded"),
]
# How often the window looks at the host's selection and 3D view.
POLL_MS = 400


class AtomIndexMapperDialog(QDialog):
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.settings = load_settings()
        self.path = ""
        self.references: list[tuple[str, core.Structure]] = []
        # Match candidates and the molecule they apply to.
        self._candidates: list[core.MappingResult] = []
        self._candidate_base = None
        self._candidate_mark = None
        # Path animation state.
        self._frames: list[np.ndarray] = []
        self._frame_mols: list = []
        self._frame_mark = None
        self._previewing = False
        self._bounce_dir = 1
        self._shown_selection = None
        self._style_before_overlay = None
        self.setWindowTitle(PLUGIN_NAME)
        self.resize(640, 900)
        self._build()
        self._update_summary()

    # ================================================================== UI
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(self._build_reference())

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_match_tab(), "Match")
        self.tabs.addTab(self._build_manual_tab(), "Renumber by Hand")
        self.tabs.addTab(self._build_fit_tab(), "Superimpose")
        self.tabs.addTab(self._build_path_tab(), "Path Animation")
        tab = int(self.settings.get("tab", 0) or 0)
        if 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)
        layout.addWidget(self.tabs, 0)

        view_row = QHBoxLayout()
        self.chk_numbers = QCheckBox("Show atom numbers")
        self.chk_numbers.setToolTip("Label every atom in the 3D view with its number (1-based).")
        self.chk_numbers.toggled.connect(self._numbers_toggled)
        self.chk_overlay = QCheckBox("Overlay reference")
        self.chk_overlay.setToolTip(
            "Draw the reference as thin orange sticks in the 3D view, so the loaded "
            "molecule can be compared with it (best after Superimpose)."
        )
        self.chk_overlay.toggled.connect(self._overlay_toggled)
        self.chk_stick = QCheckBox("Stick style while overlaying")
        self.chk_stick.setToolTip(
            "Switch the 3D view to Stick while the overlay is on, so both structures "
            "stay visible; the previous style comes back when the overlay is turned off."
        )
        self.chk_stick.setChecked(bool(self.settings.get("overlay_stick", True)))
        self.chk_stick.toggled.connect(self._stick_toggled)
        self.btn_overlay_color = QPushButton()
        self.btn_overlay_color.setToolTip("Colour of the reference overlay.")
        self.btn_overlay_color.setFixedWidth(36)
        self.btn_overlay_color.clicked.connect(self._pick_overlay_color)
        self._set_overlay_color(self.settings.get("overlay_color") or overlay.COLOR)
        view_row.addWidget(self.chk_numbers)
        view_row.addWidget(self.chk_overlay)
        view_row.addWidget(self.btn_overlay_color)
        view_row.addWidget(self.chk_stick)
        view_row.addStretch(1)
        layout.addLayout(view_row)

        self.lbl_result = QLabel()
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_result)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["#", "Element", "Was #", "Deviation (Å)", "Bond change", "Stereo"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

        # The host has no selection or redraw signal for plugins; both are
        # looked at on a short timer while the window is shown.
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(POLL_MS)
        self._poll_timer.timeout.connect(self._poll)
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._next_frame)

    def _build_reference(self) -> QGroupBox:
        ref_box = QGroupBox("Reference structure (the order to follow)")
        ref_form = QFormLayout(ref_box)
        row = QHBoxLayout()
        self.edit_path = QLineEdit()
        self.edit_path.setReadOnly(True)
        self.edit_path.setPlaceholderText("XYZ, MOL, SDF, MOL2 or PDB file")
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.clicked.connect(self.browse)
        row.addWidget(self.edit_path, 1)
        row.addWidget(self.btn_browse)
        ref_form.addRow("File:", row)
        self.cmb_frame = QComboBox()
        self.cmb_frame.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.cmb_frame.setMinimumWidth(280)
        self.cmb_frame.currentIndexChanged.connect(self._frame_changed)
        ref_form.addRow("Structure:", self.cmb_frame)
        self.chk_perceive = QCheckBox("Take bonds from the geometry for both structures")
        self.chk_perceive.setToolTip(
            "XYZ files always get bonds from the geometry. Tick this when the loaded "
            "molecule's drawn bonds differ from what the geometry shows (metal contacts, "
            "a breaking bond drawn as a bond)."
        )
        self.chk_perceive.setChecked(bool(self.settings.get("perceive")))
        self.chk_perceive.toggled.connect(self._perceive_changed)
        ref_form.addRow(self.chk_perceive)
        self.lbl_summary = QLabel()
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setTextFormat(Qt.TextFormat.PlainText)
        ref_form.addRow(self.lbl_summary)
        return ref_box

    def _build_match_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.cmb_method = QComboBox()
        for key, label in METHOD_CHOICES:
            self.cmb_method.addItem(label, key)
        self._select(self.cmb_method, self.settings.get("method"))
        self.cmb_method.currentIndexChanged.connect(self._method_changed)
        form.addRow("Method:", self.cmb_method)
        self.lbl_method = QLabel()
        self.lbl_method.setWordWrap(True)
        self.lbl_method.setStyleSheet("color: palette(mid);")
        form.addRow(self.lbl_method)
        self.edit_pins = QLineEdit()
        self.edit_pins.setPlaceholderText("optional, e.g. 1:3, 5:8  (reference : loaded)")
        self.edit_pins.setToolTip(
            "Pairs that must be kept, as 1-based reference:loaded atom numbers."
        )
        form.addRow("Pinned pairs:", self.edit_pins)
        self.spin_candidates = QSpinBox()
        self.spin_candidates.setRange(1, 20)
        self.spin_candidates.setValue(int(self.settings.get("candidates", 5) or 5))
        self.spin_candidates.setToolTip("How many different mappings to list, cheapest first.")
        form.addRow("Candidates:", self.spin_candidates)
        layout.addLayout(form)
        self.btn_match = QPushButton("Match Indices")
        self.btn_match.setToolTip(
            "Renumber the loaded molecule into the reference's atom order (the best "
            "candidate); the other candidates are listed below."
        )
        self.btn_match.clicked.connect(self.match_indices)
        layout.addWidget(self.btn_match)

        self.cand_table = QTableWidget(0, 5)
        self.cand_table.setHorizontalHeaderLabels(
            ["#", "Bond changes", "Stereo inversions", "Bond/angle Δ (Å)", "RMSD (Å)"]
        )
        self.cand_table.verticalHeader().setVisible(False)
        self.cand_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cand_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.cand_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.cand_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.cand_table.horizontalHeader().setStretchLastSection(True)
        self.cand_table.setToolTip("Double-click a candidate to use it instead.")
        self.cand_table.setMaximumHeight(150)
        self.cand_table.itemSelectionChanged.connect(self._update_buttons)
        self.cand_table.cellDoubleClicked.connect(lambda row, _col: self.apply_candidate(row))
        layout.addWidget(self.cand_table)
        self.btn_candidate = QPushButton("Use Selected Candidate")
        self.btn_candidate.clicked.connect(lambda: self.apply_candidate())
        layout.addWidget(self.btn_candidate)
        self._method_changed()
        return page

    def _build_manual_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.chk_follow_h = QCheckBox("Hydrogens follow their atom")
        self.chk_follow_h.setToolTip(
            "When a heavy atom gets a new number, the hydrogens bonded to it are "
            "renumbered with it and come right after it."
        )
        self.chk_follow_h.setChecked(bool(self.settings.get("follow_h", True)))
        self.chk_follow_h.toggled.connect(self._update_selection)
        layout.addWidget(self.chk_follow_h)

        pick_box = QGroupBox("Number atoms by clicking them")
        pick_form = QFormLayout(pick_box)
        hint = QLabel(
            "Press Start Picking, then click atoms in the 3D view in the order you want "
            "them numbered. They get consecutive numbers from the first number; all other "
            "atoms keep their order."
        )
        hint.setWordWrap(True)
        pick_form.addRow(hint)
        self.btn_pick = QPushButton("Start Picking")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setToolTip("Turns on the 3D view's 3D Select mode.")
        self.btn_pick.toggled.connect(self._pick_toggled)
        pick_form.addRow(self.btn_pick)
        self.lbl_picked = QLabel()
        self.lbl_picked.setWordWrap(True)
        self.lbl_picked.setTextFormat(Qt.TextFormat.PlainText)
        pick_form.addRow("Picked:", self.lbl_picked)
        self.spin_first = QSpinBox()
        self.spin_first.setRange(1, 1)
        pick_form.addRow("First number:", self.spin_first)
        row = QHBoxLayout()
        self.btn_apply_picks = QPushButton("Apply Clicked Order")
        self.btn_apply_picks.clicked.connect(self.apply_picked_order)
        self.btn_clear_picks = QPushButton("Clear Picks")
        self.btn_clear_picks.clicked.connect(self._clear_picks)
        row.addWidget(self.btn_apply_picks)
        row.addWidget(self.btn_clear_picks)
        pick_form.addRow(row)
        layout.addWidget(pick_box)

        manual_box = QGroupBox("Change one number")
        manual_form = QFormLayout(manual_box)
        self.lbl_selected = QLabel()
        manual_form.addRow("Selected atom:", self.lbl_selected)
        self.spin_number = QSpinBox()
        self.spin_number.setRange(1, 1)
        manual_form.addRow("New number:", self.spin_number)
        self.radio_swap = QRadioButton("Swap with the atom that has that number")
        self.radio_move = QRadioButton("Move it there and shift the atoms between")
        self.radio_swap.setChecked(self.settings.get("manual") != "move")
        self.radio_move.setChecked(self.settings.get("manual") == "move")
        manual_form.addRow(self.radio_swap)
        manual_form.addRow(self.radio_move)
        self.btn_manual = QPushButton("Apply Number")
        self.btn_manual.setToolTip("Select one atom in the 3D view, type its new number, apply.")
        self.btn_manual.clicked.connect(self.apply_number)
        manual_form.addRow(self.btn_manual)
        layout.addWidget(manual_box)
        layout.addStretch(1)
        return page

    def _build_fit_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.cmb_fit = QComboBox()
        for key, label in FIT_CHOICES:
            self.cmb_fit.addItem(label, key)
        self._select(self.cmb_fit, self.settings.get("fit_on"))
        self.cmb_fit.setToolTip(
            "Selected atoms: pick them with 3D Select (or in the 2D editor), for example "
            "a framework that does not move during the reaction."
        )
        form.addRow("Fit on:", self.cmb_fit)
        layout.addLayout(form)
        hint = QLabel(
            "Rotates and moves the loaded molecule onto the reference, atom i onto atom i, "
            "at minimum RMSD. The shape is not changed. Tick Overlay reference below to "
            "see both structures together."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.btn_superpose = QPushButton("Superimpose")
        self.btn_superpose.setToolTip(
            "Rotate and move the loaded molecule onto the reference, atom i onto atom i, "
            "at minimum RMSD. The shape is not changed."
        )
        self.btn_superpose.clicked.connect(self.superimpose)
        layout.addWidget(self.btn_superpose)
        layout.addStretch(1)
        return page

    def _build_path_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()
        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(3, paths.MAX_FRAMES)
        self.spin_frames.setValue(int(self.settings.get("frames", 21) or 21))
        form.addRow("Frames:", self.spin_frames)
        self.cmb_interp = QComboBox()
        for key, label in INTERP_CHOICES:
            self.cmb_interp.addItem(label, key)
        self._select(self.cmb_interp, self.settings.get("interp"))
        self.cmb_interp.setToolTip(
            "IDPP keeps bond lengths sensible along the way (rotating groups rotate "
            "instead of passing through themselves). Linear is a straight line per atom."
        )
        form.addRow("Interpolation:", self.cmb_interp)
        self.cmb_direction = QComboBox()
        for key, label in DIRECTION_CHOICES:
            self.cmb_direction.addItem(label, key)
        self._select(self.cmb_direction, self.settings.get("direction"))
        form.addRow("Direction:", self.cmb_direction)
        self.chk_dynamic = QCheckBox("Bonds form and break with the geometry")
        self.chk_dynamic.setChecked(bool(self.settings.get("dynamic_bonds", True)))
        self.chk_dynamic.setToolTip(
            "Draw a bond that changes in the reaction only in frames where its atoms are "
            "within bonding distance."
        )
        form.addRow(self.chk_dynamic)
        layout.addLayout(form)
        self.btn_build = QPushButton("Build Path")
        self.btn_build.setToolTip(
            "Make the frames from the loaded molecule to the reference. Both must already "
            "have the same atom order (Match Indices first)."
        )
        self.btn_build.clicked.connect(self.build_path)
        layout.addWidget(self.btn_build)

        player = QGroupBox("Play in the 3D view")
        pl = QVBoxLayout(player)
        controls = QHBoxLayout()
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.btn_play.toggled.connect(self._play_toggled)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._show_frame)
        self.lbl_frame = QLabel("No path")
        controls.addWidget(self.btn_play)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.lbl_frame)
        pl.addLayout(controls)
        options = QHBoxLayout()
        options.addWidget(QLabel("Speed:"))
        self.spin_fps = QSpinBox()
        self.spin_fps.setRange(1, 60)
        self.spin_fps.setSuffix(" fps")
        self.spin_fps.setValue(int(self.settings.get("fps", 10) or 10))
        self.spin_fps.valueChanged.connect(self._fps_changed)
        options.addWidget(self.spin_fps)
        self.chk_bounce = QCheckBox("Back and forth")
        self.chk_bounce.setChecked(bool(self.settings.get("bounce", True)))
        options.addWidget(self.chk_bounce)
        options.addStretch(1)
        pl.addLayout(options)
        actions = QHBoxLayout()
        self.btn_export = QPushButton("Export XYZ...")
        self.btn_export.setToolTip("Save all frames as one multi-frame XYZ file (a NEB guess).")
        self.btn_export.clicked.connect(self.export_path)
        self.btn_keep = QPushButton("Use This Frame")
        self.btn_keep.setToolTip(
            "Give the loaded molecule the coordinates of the frame shown (for example as a "
            "transition-state guess). One undo step."
        )
        self.btn_keep.clicked.connect(self.keep_frame)
        self.btn_restore = QPushButton("Stop")
        self.btn_restore.setToolTip("Stop playing and show the loaded molecule again.")
        self.btn_restore.clicked.connect(self.stop_preview)
        actions.addWidget(self.btn_export)
        actions.addWidget(self.btn_keep)
        actions.addWidget(self.btn_restore)
        pl.addLayout(actions)
        layout.addWidget(player)
        layout.addStretch(1)
        return page

    @staticmethod
    def _select(combo: QComboBox, key) -> None:
        index = combo.findData(key)
        if index >= 0:
            combo.setCurrentIndex(index)

    # ============================================================ lifecycle
    def event(self, event):
        # The loaded molecule can change while the window stays open.
        if event.type() == QEvent.Type.WindowActivate:
            self._update_summary()
        return super().event(event)

    def showEvent(self, event):
        self._poll_timer.start()
        self._poll()
        super().showEvent(event)

    def hideEvent(self, event):
        self._poll_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event):
        self._poll_timer.stop()
        self.stop_preview()
        if self.btn_pick.isChecked():
            self.btn_pick.setChecked(False)
        if self.chk_overlay.isChecked():
            self.chk_overlay.setChecked(False)
        self._remember()
        super().closeEvent(event)

    def _remember(self) -> None:
        self.settings["method"] = self.cmb_method.currentData()
        self.settings["fit_on"] = self.cmb_fit.currentData()
        self.settings["perceive"] = self.chk_perceive.isChecked()
        self.settings["manual"] = "move" if self.radio_move.isChecked() else "swap"
        self.settings["follow_h"] = self.chk_follow_h.isChecked()
        self.settings["candidates"] = self.spin_candidates.value()
        self.settings["frames"] = self.spin_frames.value()
        self.settings["interp"] = self.cmb_interp.currentData()
        self.settings["direction"] = self.cmb_direction.currentData()
        self.settings["dynamic_bonds"] = self.chk_dynamic.isChecked()
        self.settings["fps"] = self.spin_fps.value()
        self.settings["bounce"] = self.chk_bounce.isChecked()
        self.settings["overlay_stick"] = self.chk_stick.isChecked()
        self.settings["overlay_color"] = self._overlay_color
        self.settings["tab"] = self.tabs.currentIndex()
        save_settings(self.settings)

    # ============================================================ host glue
    def _main_window(self):
        try:
            return self.context.get_main_window() if self.context is not None else None
        except Exception:  # pragma: no cover - host API guard
            logger.debug("%s: no main window", PLUGIN_NAME, exc_info=True)
            return None

    def _plotter(self):
        try:
            return getattr(self.context, "plotter", None)
        except (AttributeError, RuntimeError):  # pragma: no cover - host API guard
            return None

    def _view3d(self):
        return getattr(self._main_window(), "view_3d_manager", None)

    def _picked_atoms(self) -> list[int]:
        """Atoms picked in the 3D view (in click order), else the 2D selection."""
        picked: list[int] = []
        mgr = getattr(self._main_window(), "edit_3d_manager", None)
        if mgr is not None:
            picked = list(getattr(mgr, "selected_atoms_for_measurement", None) or [])
        if not picked and self.context is not None:
            try:
                picked = list(self.context.get_selected_atom_indices() or [])
            except Exception:  # pragma: no cover - host API guard
                logger.debug("%s: reading the selection failed", PLUGIN_NAME, exc_info=True)
        mol = self.context.current_molecule if self.context is not None else None
        count = mol.GetNumAtoms() if mol is not None else 0
        out: list[int] = []
        for i in picked:
            if isinstance(i, (int, np.integer)) and 0 <= int(i) < count and int(i) not in out:
                out.append(int(i))
        return out

    def _measurement_action(self):
        init = getattr(self._main_window(), "init_manager", None)
        return getattr(init, "measurement_action", None)

    def _pick_toggled(self, on: bool) -> None:
        action = self._measurement_action()
        if action is not None and action.isChecked() != on:
            if on and not action.isEnabled():
                self.btn_pick.blockSignals(True)
                self.btn_pick.setChecked(False)
                self.btn_pick.blockSignals(False)
                QMessageBox.warning(
                    self, PLUGIN_NAME, "3D Select is not available. Show the molecule in 3D first."
                )
                return
            self.stop_preview()
            action.trigger()
        self.btn_pick.setText("Stop Picking" if on else "Start Picking")
        self._update_selection()

    def _clear_picks(self) -> None:
        mgr = getattr(self._main_window(), "edit_3d_manager", None)
        if mgr is not None and hasattr(mgr, "clear_measurement_selection"):
            mgr.clear_measurement_selection()
            plotter = self._plotter()
            if plotter is not None:
                try:
                    plotter.render()
                except (AttributeError, RuntimeError):
                    logger.debug("render failed", exc_info=True)
        self._update_selection()

    def _numbers_toggled(self, on: bool) -> None:
        view = self._view3d()
        if view is None or not hasattr(view, "toggle_atom_info_display"):
            return
        if on:
            if hasattr(view, "set_atom_index_base"):
                view.set_atom_index_base(1)
            if getattr(view, "atom_info_display_mode", None) != "rdkit_index":
                view.toggle_atom_info_display("rdkit_index")
        elif getattr(view, "atom_info_display_mode", None) == "rdkit_index":
            view.toggle_atom_info_display("rdkit_index")

    def _overlay_toggled(self, on: bool) -> None:
        plotter = self._plotter()
        if on:
            if self.chk_stick.isChecked():
                self._use_stick(True)
            self._draw_overlay()
        else:
            overlay.remove(plotter)
            self._use_stick(False)

    def _set_overlay_color(self, color: str) -> None:
        if not QColor(color).isValid():
            color = overlay.COLOR
        self._overlay_color = QColor(color).name()
        self.btn_overlay_color.setStyleSheet(f"background-color: {self._overlay_color};")

    def _pick_overlay_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._overlay_color), self, "Overlay Colour")
        if chosen.isValid():
            self._set_overlay_color(chosen.name())
            self.settings["overlay_color"] = self._overlay_color
            self._draw_overlay()

    def _stick_toggled(self, on: bool) -> None:
        if self.chk_overlay.isChecked():
            self._use_stick(on)
            self._draw_overlay()

    def _use_stick(self, on: bool) -> None:
        view = self._view3d()
        if view is None or not hasattr(view, "set_3d_style"):
            return
        current = getattr(view, "current_3d_style", None)
        if on:
            if current != "stick":
                self._style_before_overlay = current
                view.set_3d_style("stick")
        elif self._style_before_overlay and current == "stick":
            view.set_3d_style(self._style_before_overlay)
            self._style_before_overlay = None

    def _draw_overlay(self) -> None:
        if not self.chk_overlay.isChecked():
            return
        try:
            ref = self.reference()
        except core.MappingError:
            return
        overlay.draw(self._plotter(), ref, self._overlay_color)

    def _poll(self) -> None:
        self._update_selection()
        if self.chk_overlay.isChecked() and self.references:
            overlay.ensure(self._plotter(), self.reference(), self._overlay_color)
        view = self._view3d()
        if view is not None:
            shown = getattr(view, "atom_info_display_mode", None) == "rdkit_index"
            if shown != self.chk_numbers.isChecked():
                self.chk_numbers.blockSignals(True)
                self.chk_numbers.setChecked(shown)
                self.chk_numbers.blockSignals(False)
        action = self._measurement_action()
        if action is not None and action.isChecked() != self.btn_pick.isChecked():
            self.btn_pick.blockSignals(True)
            self.btn_pick.setChecked(action.isChecked())
            self.btn_pick.setText("Stop Picking" if action.isChecked() else "Start Picking")
            self.btn_pick.blockSignals(False)

    # =============================================================== inputs
    def browse(self) -> None:
        start = self.settings.get("last_dir") or os.path.dirname(self.path)
        path, _ = QFileDialog.getOpenFileName(self, "Reference Structure", start or "", FILE_FILTER)
        if path:
            self.load_reference(path)

    def load_reference(self, path: str) -> bool:
        try:
            references = core.read_structures(path, perceive=self.chk_perceive.isChecked())
        except (core.MappingError, OSError) as exc:
            QMessageBox.warning(
                self, PLUGIN_NAME, f"Could not read {os.path.basename(path)}:\n{exc}"
            )
            return False
        self.path = path
        self.references = references
        self.settings["last_dir"] = os.path.dirname(path)
        self.edit_path.setText(path)
        self.edit_path.setToolTip(path)
        self.edit_path.setCursorPosition(len(path))
        self.cmb_frame.blockSignals(True)
        self.cmb_frame.clear()
        for label, structure in references:
            self.cmb_frame.addItem(f"{label}  ({len(structure)} atoms)")
        # The last frame of a trajectory is the optimised structure.
        self.cmb_frame.setCurrentIndex(len(references) - 1)
        self.cmb_frame.blockSignals(False)
        self.cmb_frame.setEnabled(len(references) > 1)
        self._remember()
        self._frame_changed()
        return True

    def _frame_changed(self) -> None:
        self._forget_candidates()
        self._forget_path()
        self._draw_overlay()
        self._update_summary()

    def _perceive_changed(self) -> None:
        if self.path:
            index = self.cmb_frame.currentIndex()
            if self.load_reference(self.path) and 0 <= index < self.cmb_frame.count():
                self.cmb_frame.setCurrentIndex(index)
        else:
            self._update_summary()

    def _method_changed(self) -> None:
        self.lbl_method.setText(METHOD_HELP.get(self.cmb_method.currentData(), ""))

    def _fps_changed(self) -> None:
        self._play_timer.setInterval(max(1, int(1000 / self.spin_fps.value())))

    def reference(self) -> core.Structure:
        index = self.cmb_frame.currentIndex()
        if not self.references or index < 0:
            raise core.MappingError("Choose a reference structure file first.")
        return self.references[index][1]

    def loaded_molecule(self):
        mol = self.context.current_molecule if self.context is not None else None
        if mol is None or mol.GetNumAtoms() == 0:
            raise core.MappingError("Load a molecule with 3D coordinates first.")
        return mol

    def current(self) -> core.Structure:
        return core.structure_from_mol(
            self.loaded_molecule(), perceive=self.chk_perceive.isChecked()
        )

    def _update_summary(self) -> None:
        lines = []
        try:
            cur = self.current()
            lines.append(f"Loaded: {cur.formula()}, {len(cur)} atoms")
        except core.MappingError as exc:
            cur = None
            lines.append(f"Loaded: {exc}")
        same_order = False
        if self.references and self.cmb_frame.currentIndex() >= 0:
            ref = self.reference()
            lines.append(f"Reference: {ref.formula()}, {len(ref)} atoms")
            if cur is not None:
                try:
                    core.check_same_atoms(ref, cur)
                    same_order = ref.numbers == cur.numbers
                    if not same_order:
                        lines.append("The atom orders differ: Match Indices first.")
                except core.MappingError as exc:
                    lines.append(str(exc))
        self.lbl_summary.setText("\n".join(lines))
        self._ready = bool(self.references) and cur is not None
        self._same_order = same_order
        self._update_buttons()

    def _update_buttons(self) -> None:
        ready = getattr(self, "_ready", False)
        self.btn_match.setEnabled(ready)
        self.btn_superpose.setEnabled(ready)
        self.btn_build.setEnabled(ready)
        has_path = bool(self._frames)
        for widget in (self.btn_play, self.slider, self.btn_export, self.btn_keep):
            widget.setEnabled(has_path)
        self.btn_restore.setEnabled(has_path and self._previewing)
        valid = self._candidates_valid()
        self.cand_table.setEnabled(valid)
        self.btn_candidate.setEnabled(valid and bool(self.cand_table.selectedItems()))

    # ======================================================= molecule marks
    @staticmethod
    def _mark(mol):
        """What identifies a molecule state: elements, bonds and coordinates."""
        if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
            return None
        coords = np.round(mol.GetConformer().GetPositions(), 4)
        symbols = tuple(a.GetSymbol() for a in mol.GetAtoms())
        bonds = tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()))
        return symbols, bonds, coords.tobytes()

    def _current_mark(self):
        mol = self.context.current_molecule if self.context is not None else None
        return self._mark(mol)

    # ============================================================== actions
    def match_indices(self) -> core.MappingResult | None:
        self.stop_preview()
        try:
            ref = self.reference()
            mol = self.loaded_molecule()
            cur = core.structure_from_mol(mol, perceive=self.chk_perceive.isChecked())
            pins = core.parse_pins(self.edit_pins.text(), len(ref), len(cur))
            results = core.find_mappings(
                ref,
                cur,
                self.cmb_method.currentData(),
                fixed=pins,
                count=self.spin_candidates.value(),
            )
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._remember()
        self._candidates = results
        self._candidate_base = Chem.Mol(mol)
        self._fill_candidates()
        self._use_result(0)
        return results[0]

    def apply_candidate(self, row: int | None = None) -> core.MappingResult | None:
        if row is None:
            rows = {i.row() for i in self.cand_table.selectedItems()}
            if not rows:
                return None
            row = min(rows)
        if not 0 <= row < len(self._candidates):
            return None
        if not self._candidates_valid():
            QMessageBox.warning(
                self,
                PLUGIN_NAME,
                "The molecule changed since these candidates were found. Match again.",
            )
            return None
        self.stop_preview()
        self._use_result(row)
        return self._candidates[row]

    def _use_result(self, row: int) -> None:
        result = self._candidates[row]
        ref = self.reference()
        base = self._candidate_base
        moved = sum(1 for new, old in enumerate(result.mapping) if new != old)
        text = [
            "Already in the reference's order."
            if moved == 0
            else f"Renumbered: {moved} of {len(result.mapping)} atoms changed number.",
        ]
        if len(self._candidates) > 1:
            text.append(f"Candidate {row + 1} of {len(self._candidates)}: {result.describe()}.")
        text.append(
            f"RMSD to the reference after superposition: {result.rmsd:.3f} Å; "
            f"bond lengths and angles differ by {result.local:.3f} Å (RMS)."
        )
        if result.formed or result.broken:
            text.append(
                "Bonds only in the reference: "
                + (_pairs(result.formed) or "none")
                + ". Only in the loaded molecule: "
                + (_pairs(result.broken) or "none")
                + "."
            )
        else:
            text.append("Every bond is the same in both.")
        if result.inverted or result.flipped:
            parts = []
            if result.inverted:
                parts.append("inverted centres " + ", ".join(str(a + 1) for a in result.inverted))
            if result.flipped:
                parts.append("cis/trans flipped double bonds " + _pairs(result.flipped))
            text.append("Stereo changes: " + "; ".join(parts) + ".")
        else:
            text.append("No stereocentre or double bond is inverted.")
        renumbered = core.renumber(base, result.mapping)
        if self._mark(renumbered) != self._current_mark():
            self._apply(renumbered, "Atoms renumbered to the reference order.")
        self._candidate_mark = self._current_mark()
        self.lbl_result.setText("\n".join(text))
        self._fill_table(result.mapping, result.displacement, ref, result)
        self.cand_table.blockSignals(True)
        self.cand_table.selectRow(row)
        self.cand_table.blockSignals(False)
        self._update_buttons()

    def _candidates_valid(self) -> bool:
        return (
            bool(self._candidates)
            and self._candidate_mark is not None
            and self._candidate_mark == self._current_mark()
        )

    def _forget_candidates(self) -> None:
        self._candidates = []
        self._candidate_base = None
        self._candidate_mark = None
        if hasattr(self, "cand_table"):
            self.cand_table.setRowCount(0)

    def _fill_candidates(self) -> None:
        self.cand_table.setRowCount(len(self._candidates))
        for row, result in enumerate(self._candidates):
            values = [
                str(row + 1),
                str(result.bond_changes),
                str(result.stereo_changes),
                f"{result.local:.3f}",
                f"{result.rmsd:.3f}",
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                item.setToolTip(result.describe())
                self.cand_table.setItem(row, col, item)

    # ---------------------------------------------------------- by hand
    def _selected_atom(self):
        """(index, molecule) of the one selected atom, or (None, molecule)."""
        try:
            mol = self.loaded_molecule()
        except core.MappingError:
            return None, None
        picked = self._picked_atoms()
        return (picked[0] if len(picked) == 1 else None), mol

    def _hydrogens(self, mol) -> dict:
        """Heavy atom -> bonded hydrogens, or {} when they should not follow."""
        if not self.chk_follow_h.isChecked() or mol is None:
            return {}
        structure = core.structure_from_mol(mol, perceive=self.chk_perceive.isChecked())
        return core.attached_hydrogens(structure.numbers, structure.bonds)

    def _numbered_atoms(self, mol, picked) -> list[int]:
        """The atoms that get numbers: the picks, each followed by its hydrogens."""
        return core.with_hydrogens(picked, self._hydrogens(mol))

    def _update_selection(self) -> None:
        try:
            mol = self.loaded_molecule()
        except core.MappingError:
            mol = None
        count = mol.GetNumAtoms() if mol is not None else 0
        for spin in (self.spin_number, self.spin_first):
            if spin.maximum() != max(count, 1):
                spin.setRange(1, max(count, 1))
        picked = self._picked_atoms() if mol is not None else []
        if picked:
            shown = ", ".join(f"{i + 1} {mol.GetAtomWithIdx(i).GetSymbol()}" for i in picked[:12])
            if len(picked) > 12:
                shown += f", ... ({len(picked)} atoms)"
            numbered = self._numbered_atoms(mol, picked)
            extra = len(numbered) - len(picked)
            first = self.spin_first.value()
            last = first + len(numbered) - 1
            with_h = f" (with {extra} H)" if extra else ""
            self.lbl_picked.setText(
                f"{shown}\n→ numbers {first}-{last}{with_h}"
                if last <= count
                else f"{shown}\n→ too many{with_h}"
            )
        else:
            self.lbl_picked.setText("none")
        self.btn_apply_picks.setEnabled(bool(picked))
        self.btn_clear_picks.setEnabled(bool(picked))
        index = picked[0] if len(picked) == 1 else None
        if index is None:
            self.lbl_selected.setText(
                "none - select one atom in the 3D view (3D Select)"
                if not picked
                else f"{len(picked)} atoms - select one"
            )
            self.btn_manual.setEnabled(False)
            self._shown_selection = None
            return
        symbol = mol.GetAtomWithIdx(index).GetSymbol()
        self.lbl_selected.setText(f"{index + 1} ({symbol})")
        self.btn_manual.setEnabled(True)
        if self._shown_selection != index:
            # A new pick starts the number box from its current number.
            self._shown_selection = index
            self.spin_number.setValue(index + 1)

    def apply_number(self):
        self.stop_preview()
        index, mol = self._selected_atom()
        if index is None:
            QMessageBox.warning(self, PLUGIN_NAME, "Select exactly one atom in the 3D view.")
            return None
        target = self.spin_number.value() - 1
        count = mol.GetNumAtoms()
        hydrogens = self._hydrogens(mol)
        try:
            if self.radio_move.isChecked():
                order = core.unit_move_order(count, index, target, hydrogens)
            else:
                order = core.unit_swap_order(count, index, target, hydrogens)
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._remember()
        if target == index:
            self.lbl_result.setText(f"Atom {index + 1} already has that number.")
            return order
        symbol = mol.GetAtomWithIdx(index).GetSymbol()
        moved_h = len(hydrogens.get(index, []))
        if self.radio_move.isChecked():
            text = f"Atom {index + 1} ({symbol}) moved to {target + 1}; the atoms between shifted."
            if moved_h:
                text += (
                    f" Its {moved_h} hydrogen(s) follow it as {target + 2}-{target + 1 + moved_h}."
                )
        else:
            other = mol.GetAtomWithIdx(target).GetSymbol()
            text = f"Atoms {index + 1} ({symbol}) and {target + 1} ({other}) swapped numbers."
            if moved_h or hydrogens.get(target):
                text += " Their hydrogens swapped numbers with them."
        self._apply_order(mol, order, text)
        return order

    def apply_picked_order(self):
        self.stop_preview()
        try:
            mol = self.loaded_molecule()
            picked = self._picked_atoms()
            numbered = self._numbered_atoms(mol, picked)
            order = core.picked_order(mol.GetNumAtoms(), numbered, self.spin_first.value() - 1)
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        first = self.spin_first.value()
        extra = len(numbered) - len(picked)
        text = (
            f"{len(picked)} picked atom(s) numbered in click order"
            + (f", each followed by its hydrogens ({extra} H)" if extra else "")
            + f": numbers {first}-{first + len(numbered) - 1}; the others kept their order."
        )
        self._apply_order(mol, order, text)
        # The next run continues where this one ended.
        self.spin_first.setValue(min(first + len(numbered), mol.GetNumAtoms()))
        return order

    def _apply_order(self, mol, order, text) -> None:
        count = mol.GetNumAtoms()
        self._apply(core.renumber(mol, order), text)
        self._clear_picks()
        self._shown_selection = None
        self.lbl_result.setText(text)
        structure = core.structure_from_mol(self.context.current_molecule)
        self._fill_table(order, [0.0] * count, structure, None)

    # ---------------------------------------------------------- superimpose
    def superimpose(self):
        self.stop_preview()
        try:
            ref = self.reference()
            mol = self.loaded_molecule()
            cur = core.structure_from_mol(mol)
            fit = self.cmb_fit.currentData()
            atoms = None
            if fit == "selected":
                atoms = self._picked_atoms()
                if len(atoms) < 3:
                    raise core.MappingError(
                        "Select at least three atoms to fit on (3D Select in the 3D view)."
                    )
            result = core.superpose_by_index(cur, ref, atoms=atoms, heavy_only=fit == "heavy")
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._remember()
        self._apply(
            core.with_coordinates(mol, result.coords),
            "Superimposed onto the reference.",
            moved=True,
        )
        self.lbl_result.setText(
            f"Superimposed using {result.fitted_on} atoms. RMSD over all atoms: "
            f"{result.rmsd_before:.3f} → {result.rmsd_after:.3f} Å."
        )
        deviation = np.linalg.norm(result.coords - ref.coords, axis=1).tolist()
        self._fill_table(list(range(len(ref))), deviation, ref, None)
        return result

    # ---------------------------------------------------------- path
    def build_path(self):
        self.stop_preview()
        try:
            ref = self.reference()
            mol = self.loaded_molecule()
            cur = core.structure_from_mol(mol)
            core.check_same_atoms(ref, cur)
            if ref.numbers != cur.numbers:
                raise core.MappingError(
                    "The loaded molecule is not in the reference's atom order. Match Indices first."
                )
            start, end = cur.coords, ref.coords
            start_bonds = {tuple(sorted(b)) for b in cur.bonds}
            end_bonds = set(ref.bonds)
            if self.cmb_direction.currentData() == "backward":
                start, end = end, start
                start_bonds, end_bonds = end_bonds, start_bonds
            frames = paths.build_path(
                start, end, self.spin_frames.value(), self.cmb_interp.currentData()
            )
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._remember()
        dynamic = self.chk_dynamic.isChecked()
        self._frames = frames
        self._frame_mols = [
            _frame_molecule(
                mol,
                coords,
                paths.frame_bonds(cur.numbers, coords, start_bonds, end_bonds) if dynamic else None,
            )
            for coords in frames
        ]
        self._frame_mark = self._current_mark()
        self._frame_symbols = cur.symbols
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(frames) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.lbl_frame.setText(f"Frame 1 / {len(frames)}")
        changed = len(start_bonds ^ end_bonds)
        self.lbl_result.setText(
            f"Path of {len(frames)} frames built ({self.cmb_interp.currentText()}). "
            + (f"{changed} bond(s) change along it. " if changed else "")
            + "Press Play to watch it in the 3D view."
        )
        self._update_buttons()
        return frames

    def _forget_path(self) -> None:
        if not hasattr(self, "slider"):
            return
        self.stop_preview()
        self._frames = []
        self._frame_mols = []
        self._frame_mark = None
        self.slider.blockSignals(True)
        self.slider.setRange(0, 0)
        self.slider.blockSignals(False)
        self.lbl_frame.setText("No path")
        self._update_buttons()

    def _path_valid(self) -> bool:
        if not self._frames:
            return False
        if self._previewing:
            return True
        if self._frame_mark != self._current_mark():
            # The loaded molecule changed (renumbered, moved, replaced).
            self._forget_path()
            return False
        return True

    def _show_frame(self, k: int) -> None:
        if not self._path_valid() or not 0 <= k < len(self._frame_mols):
            return
        self.lbl_frame.setText(f"Frame {k + 1} / {len(self._frames)}")
        try:
            self.context.draw_molecule_3d(self._frame_mols[k])
        except Exception:  # pragma: no cover - host drawing guard
            logger.warning("%s: drawing a frame failed", PLUGIN_NAME, exc_info=True)
            return
        if not self._previewing:
            self._previewing = True
            self._update_buttons()
        if self.chk_overlay.isChecked():
            overlay.ensure(self._plotter(), self.reference(), self._overlay_color)

    def _play_toggled(self, on: bool) -> None:
        if on:
            if not self._path_valid():
                self.btn_play.setChecked(False)
                return
            self._fps_changed()
            self.btn_play.setText("Pause")
            if self.slider.value() >= self.slider.maximum() and not self.chk_bounce.isChecked():
                self.slider.setValue(0)
            self._show_frame(self.slider.value())
            self._play_timer.start()
        else:
            self._play_timer.stop()
            self.btn_play.setText("Play")

    def _next_frame(self) -> None:
        last = self.slider.maximum()
        k = self.slider.value()
        if self.chk_bounce.isChecked():
            if k + self._bounce_dir > last or k + self._bounce_dir < 0:
                self._bounce_dir = -self._bounce_dir
            k = k + self._bounce_dir
        else:
            k = k + 1 if k < last else 0
        self.slider.setValue(k)

    def stop_preview(self) -> None:
        """Stop playing and draw the loaded molecule again."""
        if not hasattr(self, "_play_timer"):
            return
        self._play_timer.stop()
        if self.btn_play.isChecked():
            self.btn_play.blockSignals(True)
            self.btn_play.setChecked(False)
            self.btn_play.setText("Play")
            self.btn_play.blockSignals(False)
        if self._previewing:
            self._previewing = False
            try:
                mol = self.context.current_molecule
                if mol is not None:
                    self.context.draw_molecule_3d(mol)
            except Exception:  # pragma: no cover - host drawing guard
                logger.debug("%s: redraw failed", PLUGIN_NAME, exc_info=True)
            if self.chk_overlay.isChecked():
                self._draw_overlay()
        self._update_buttons()

    def export_path(self):
        if not self._frames:
            return None
        start = self.settings.get("last_dir") or os.path.dirname(self.path)
        default = os.path.join(start or "", "path.xyz")
        path, _ = QFileDialog.getSaveFileName(self, "Export Path", default, "XYZ (*.xyz)")
        if not path:
            return None
        if not path.lower().endswith(".xyz"):
            path += ".xyz"
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(paths.frames_xyz(self._frame_symbols, self._frames, "path"))
        except OSError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, f"Could not write {path}:\n{exc}")
            return None
        self.lbl_result.setText(f"Wrote {len(self._frames)} frames to {path}.")
        return path

    def keep_frame(self):
        if not self._path_valid():
            return None
        k = self.slider.value()
        coords = self._frames[k]
        self.stop_preview()
        try:
            mol = self.loaded_molecule()
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._apply(core.with_coordinates(mol, coords), f"Loaded molecule set to frame {k + 1}.")
        self.lbl_result.setText(
            f"The loaded molecule now has the coordinates of frame {k + 1} of "
            f"{len(self._frames)} (undo to go back)."
        )
        self._forget_path()
        return coords

    # ---------------------------------------------------------- commit
    def _apply(self, mol, message: str, moved: bool = False) -> None:
        self.context.current_molecule = mol
        self.context.push_undo_checkpoint()
        try:
            self.context.mark_project_modified()
            if moved:
                # The molecule now sits in the reference's frame, possibly
                # far from where the camera was looking.
                self.context.reset_3d_camera()
            self.context.show_status_message(message, 4000)
        except Exception:  # pragma: no cover - older hosts
            logger.debug("%s: status update failed", PLUGIN_NAME, exc_info=True)
        if self.chk_overlay.isChecked():
            self._draw_overlay()
        self._update_summary()

    # ================================================================ table
    @staticmethod
    def _bond_changes(result: core.MappingResult) -> dict:
        changes: dict = {}
        for a, b in result.formed:
            changes.setdefault(a, []).append(f"+{b + 1}")
            changes.setdefault(b, []).append(f"+{a + 1}")
        for a, b in result.broken:
            changes.setdefault(a, []).append(f"−{b + 1}")
            changes.setdefault(b, []).append(f"−{a + 1}")
        return changes

    @staticmethod
    def _stereo_notes(result: core.MappingResult) -> dict:
        notes: dict = {}
        for a in result.inverted:
            notes.setdefault(a, []).append("inverted")
        for a, b in result.flipped:
            notes.setdefault(a, []).append(f"cis/trans {a + 1}={b + 1}")
            notes.setdefault(b, []).append(f"cis/trans {a + 1}={b + 1}")
        return notes

    def _fill_table(self, order, deviation, ref: core.Structure, result) -> None:
        changes = self._bond_changes(result) if result is not None else {}
        notes = self._stereo_notes(result) if result is not None else {}
        self.table.setRowCount(len(order))
        for row, old in enumerate(order):
            values = [
                str(row + 1),
                ref.symbols[row],
                str(old + 1),
                f"{deviation[row]:.3f}",
                " ".join(changes.get(row, [])),
                ", ".join(notes.get(row, [])),
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col in (0, 2, 3):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.table.setItem(row, col, item)


def _frame_molecule(mol, coords, bonds=None):
    """A copy of ``mol`` at ``coords``; with ``bonds``, only those bonds drawn.

    Bonds the molecule already has keep their order; a bond that only exists in
    the other endpoint is added as single.
    """
    out = core.with_coordinates(mol, coords)
    if bonds is None:
        return out
    rw = Chem.RWMol(out)
    present = {
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in rw.GetBonds()
    }
    wanted = {(min(a, b), max(a, b)) for a, b in bonds}
    for a, b in sorted(present - wanted, reverse=True):
        rw.RemoveBond(a, b)
    for a, b in sorted(wanted - present):
        rw.AddBond(int(a), int(b), Chem.BondType.SINGLE)
    frame = rw.GetMol()
    frame.UpdatePropertyCache(strict=False)
    try:
        Chem.FastFindRings(frame)
    except RuntimeError:  # pragma: no cover - drawing works without ring info
        logger.debug("ring perception failed for a frame", exc_info=True)
    return frame


def _pairs(pairs) -> str:
    return ", ".join(f"{a + 1}-{b + 1}" for a, b in pairs)
