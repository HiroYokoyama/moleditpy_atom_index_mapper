"""The mapper window. The decisions live in ``core``, ``barrier`` and ``path``."""

from __future__ import annotations

import logging
import os

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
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
from .barrier import CostModel

logger = logging.getLogger(__name__)

FILE_FILTER = "Structures (*.xyz *.mol *.sdf *.sd *.mol2 *.pdb);;All files (*)"
FIT_CHOICES = [
    ("all", "All atoms"),
    ("heavy", "Heavy atoms"),
    ("selected", "Selected atoms"),
]
PATH_ALIGN_CHOICES = [
    ("all", "All atoms (Kabsch)"),
    ("heavy", "Heavy atoms (Kabsch)"),
    ("selected", "Selected atoms (Kabsch)"),
    ("none", "None (keep current positions)"),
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
# Pairs listed by name under the 3D view options before "..." is used.
LISTED_PAIRS = 10
OVERLAY_STYLES = [
    ("model", "Same model as the molecule"),
    ("thin", "Thin translucent sticks"),
]
STATUS_STEPS = ("reference", "order", "fit", "path")
STATUS_COLORS = {
    "done": ("#d6f5dd", "#13652a"),
    "warn": ("#ffe6c7", "#8a4b00"),
    "todo": ("#e8e8ea", "#55565c"),
    "busy": ("#dbe9ff", "#1d4f9c"),
}
# Superimposed when a fit would lower the RMSD by less than this (A).
FIT_TOLERANCE = 0.005


REFERENCE_TITLE = "Reference structure (the order to follow)"
DROP_TITLE = "Drop the file to use it as the reference"


def dropped_structures(mime_data) -> list[str]:
    """Readable structure files among the local files of a drag, in order."""
    out = []
    if mime_data is None or not mime_data.hasUrls():
        return out
    for url in mime_data.urls():
        path = url.toLocalFile()
        if (
            path
            and os.path.isfile(path)
            and os.path.splitext(path)[1].lower() in core.READABLE_EXTENSIONS
        ):
            out.append(path)
    return out


def accept_drop_as_copy(event) -> bool:
    """Accept a file drag as a copy; refuse it if the source cannot copy.

    Never acceptProposedAction(): a Shift-drag from a file manager proposes a
    move, and accepting that tells it the file now lives here, so it deletes
    the original. A dropped file is only ever read.
    """
    if not event.possibleActions() & Qt.DropAction.CopyAction:
        event.ignore()
        return False
    event.setDropAction(Qt.DropAction.CopyAction)
    event.accept()
    return True


def _has_focus(widget) -> bool:
    return widget.hasFocus()


class WheelGuard(QObject):
    """Keeps the mouse wheel from changing a value the user is only scrolling past.

    Spin boxes, combo boxes and sliders take the wheel only once they have
    focus (a click); otherwise the wheel scrolls the page they sit on.
    """

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and not _has_focus(obj):
            area = obj.parent()
            while area is not None and not isinstance(area, QScrollArea):
                area = area.parent()
            if area is not None:
                QApplication.sendEvent(area.verticalScrollBar(), event)
            event.ignore()
            return True
        return super().eventFilter(obj, event)


def guard_wheel(root, guard: WheelGuard) -> None:
    """Install ``guard`` on every value widget under ``root`` (not on scroll bars)."""
    for widget in root.findChildren(QWidget):
        if isinstance(widget, (QAbstractSpinBox, QComboBox, QSlider)):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(guard)


class PathWorker(QThread):
    """Builds the frames off the GUI thread (IDPP on a large molecule takes seconds).

    Results come back through signals, so widgets are only touched by the
    dialog's own slots on the GUI thread. ``run()`` may also be called
    directly, which delivers the same signals synchronously (used by tests).
    """

    progressed = Signal(int, str)
    built = Signal(object, object)
    failed = Signal(str)

    def __init__(self, job: dict, parent=None):
        super().__init__(parent)
        self.job = job
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def _relax_progress(self, step: int, total: int) -> bool:
        self.progressed.emit(int(90 * step / max(total, 1)), "Relaxing the path")
        return not self._cancel

    def run(self) -> None:
        job = self.job
        try:
            frames = paths.build_path(
                job["start"],
                job["end"],
                job["count"],
                job["method"],
                align=job.get("align", True),
                fit_atoms=job.get("fit_atoms"),
                progress=self._relax_progress,
                constraints=job.get("constraints"),
                numbers=job.get("numbers"),
            )
            mols = []
            for k, coords in enumerate(frames):
                if self._cancel:
                    raise paths.Cancelled()
                bonds = (
                    paths.frame_bonds(job["numbers"], coords, job["start_bonds"], job["end_bonds"])
                    if job["dynamic"]
                    else None
                )
                mols.append(_frame_molecule(job["mol"], coords, bonds))
                self.progressed.emit(90 + int(10 * (k + 1) / len(frames)), "Preparing frames")
        except paths.Cancelled:
            self.failed.emit("")
            return
        except core.MappingError as exc:
            self.failed.emit(str(exc))
            return
        except Exception as exc:  # worker boundary: report instead of dying silently
            logger.warning("%s: building the path failed", PLUGIN_NAME, exc_info=True)
            self.failed.emit(f"Building the path failed: {exc}")
            return
        self.built.emit(frames, mols)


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
        # The mapping of the candidate in use.
        self._used_mapping: list[int] | None = None
        # Elements, bonds and reference of the last match (see _order_key).
        self._matched_key: tuple | None = None
        # Path animation state.
        self._frames: list[np.ndarray] = []
        self._frame_mols: list = []
        self._frame_mark = None
        self._previewing = False
        self._path_doubt = ""
        self._bounce_dir = 1
        self._shown_selection = None
        self._style_before_overlay = None
        # 3D decorations and colour overrides currently on screen.
        self._drawn_signature = None
        self._colored: dict[int, str] = {}
        self._far: list[tuple[int, float]] = []
        self._worker: PathWorker | None = None
        # Whether the host currently shows loaded + reference as one molecule.
        self._scene_combined = False
        self._ref_mol_cache: tuple | None = None
        self._job: dict | None = None
        self._closing = False
        self.setWindowTitle(PLUGIN_NAME)
        self.setAcceptDrops(True)
        self.resize(660, 820)
        self._build()
        self._wheel_guard = WheelGuard(self)
        guard_wheel(self, self._wheel_guard)
        self._update_summary()

    # ================================================================== UI
    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(self._build_reference())
        layout.addLayout(self._build_status())

        self.tabs = QTabWidget()
        # Pages scroll, so the window fits a laptop screen whatever tab is tallest.
        for page, title in (
            (self._build_match_tab(), "Match"),
            (self._build_manual_tab(), "Renumber by Hand"),
            (self._build_fit_tab(), "Superimpose"),
            (self._build_path_tab(), "Path Animation"),
            (self._build_table_tab(), "Atoms"),
        ):
            scroll = QScrollArea()
            scroll.setWidget(page)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            self.tabs.addTab(scroll, title)
        tab = int(self.settings.get("tab", 0) or 0)
        if 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)
        layout.addWidget(self.tabs, 1)

        layout.addWidget(self._build_view_box())

        self.lbl_result = QLabel()
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.lbl_result)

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

    def _build_table_tab(self) -> QWidget:
        """One row per atom after the last action (numbers, deviations, changes)."""
        page = QWidget()
        layout = QVBoxLayout(page)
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
        return page

    def _build_status(self) -> QHBoxLayout:
        """Where the work stands: reference, atom order, superposition, path."""
        row = QHBoxLayout()
        row.setSpacing(6)
        self.status_chips: dict[str, QLabel] = {}
        for key in STATUS_STEPS:
            chip = QLabel()
            chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chip.setTextFormat(Qt.TextFormat.PlainText)
            chip.setMinimumWidth(110)
            self.status_chips[key] = chip
            row.addWidget(chip, 1)
        return row

    def _set_chip(self, key: str, state: str, text: str, tip: str = "") -> None:
        chip = self.status_chips[key]
        mark = {"done": "✓", "warn": "!", "todo": "·", "busy": "…"}[state]
        background, foreground = STATUS_COLORS[state]
        chip.setText(f"{mark} {text}")
        chip.setToolTip(tip or text)
        chip.setProperty("state", state)
        chip.setStyleSheet(
            f"QLabel {{ background: {background}; color: {foreground}; border-radius: 9px;"
            " padding: 3px 8px; font-weight: 600; }"
        )

    def status(self) -> dict[str, str]:
        """{step: state} as shown in the status row (for scripts and tests)."""
        return {key: chip.property("state") for key, chip in self.status_chips.items()}

    def _update_status(self) -> None:
        if not hasattr(self, "status_chips"):
            return
        ref = None
        if self.references and self.cmb_frame.currentIndex() >= 0:
            ref = self.reference()
        try:
            cur = self.current()
        except core.MappingError:
            cur = None
        if ref is None:
            self._set_chip("reference", "todo", "Reference", "Choose a reference file.")
        else:
            self._set_chip(
                "reference", "done", f"Reference {ref.formula()}", f"{self.path}\n{len(ref)} atoms"
            )
        same = False
        if ref is None or cur is None:
            self._set_chip("order", "todo", "Atom order", "Load both structures first.")
        else:
            try:
                core.check_same_atoms(ref, cur)
            except core.MappingError as exc:
                self._set_chip("order", "warn", "Different atoms", str(exc))
            else:
                same = ref.numbers == cur.numbers
                doubt = self._order_doubt(ref, cur) if same else ""
                if doubt:
                    self._set_chip(
                        "order",
                        "warn",
                        "Same elements, not matched yet",
                        f"Atom i is the same element in both, but {doubt} between atoms of the "
                        "same number. Match Indices, unless this is the change you study.",
                    )
                elif same:
                    self._set_chip(
                        "order", "done", "Order matched", "Atom i is the same atom in both."
                    )
                else:
                    self._set_chip("order", "warn", "Order differs", "Match Indices first.")
        if not same:
            self._set_chip("fit", "todo", "Fit", "Match the atom order first.")
        else:
            raw = core.rmsd(cur.coords, ref.coords)
            best = core.fitted_rmsd(cur.coords, ref.coords)
            if raw - best < FIT_TOLERANCE:
                self._set_chip(
                    "fit",
                    "done",
                    f"Fitted {raw:.2f} Å",
                    f"In the reference's frame. RMSD {raw:.3f} Å.",
                )
            else:
                self._set_chip(
                    "fit",
                    "todo",
                    "Not fitted",
                    f"RMSD now {raw:.3f} Å; {best:.3f} Å after Superimpose.",
                )
        if self._worker is not None:
            self._set_chip("path", "busy", "Building...", "Building the frames...")
        elif self._frames and getattr(self, "_path_file_order", False):
            self._set_chip(
                "path",
                "warn",
                f"{len(self._frames)} frames (file order)",
                self._path_doubt or "Built with the atom numbers of the files, before matching.",
            )
        elif self._frames:
            self._set_chip(
                "path",
                "done",
                f"{len(self._frames)} frames",
                "Play it on the Path Animation tab.",
            )
        else:
            self._set_chip("path", "todo", "Path", "Build a path on the Path Animation tab.")

    def _build_view_box(self) -> QGroupBox:
        box = QGroupBox("3D view")
        grid = QGridLayout(box)
        grid.setColumnStretch(3, 1)
        self.chk_numbers = QCheckBox("Show atom numbers")
        self.chk_numbers.setToolTip(
            "Label atoms with their numbers (1-based); with the overlay on, the "
            "reference's numbers are shown too, in the overlay colour."
        )
        self.chk_numbers.setChecked(bool(self.settings.get("numbers", False)))
        self.chk_numbers.toggled.connect(lambda _on: self._refresh_view(force=True))
        self.chk_hide_h = QCheckBox("Ignore hydrogens")
        self.chk_hide_h.setToolTip(
            "Leave hydrogens out of the atom numbers, the reference overlay and the "
            "connecting lines (the loaded molecule itself is still drawn complete)."
        )
        self.chk_hide_h.setChecked(bool(self.settings.get("hide_h", False)))
        self.chk_hide_h.toggled.connect(lambda _on: self._refresh_view(force=True))
        grid.addWidget(self.chk_numbers, 0, 0)
        grid.addWidget(self.chk_hide_h, 0, 1, 1, 2)

        self.chk_overlay = QCheckBox("Overlay reference")
        self.chk_overlay.setToolTip(
            "Draw the reference as thin translucent sticks in the 3D view, so the loaded "
            "molecule can be compared with it (best after Superimpose)."
        )
        self.chk_overlay.toggled.connect(self._overlay_toggled)
        self.btn_overlay_color = QPushButton()
        self.btn_overlay_color.setToolTip("Colour of the reference.")
        self.btn_overlay_color.setFixedWidth(36)
        self.btn_overlay_color.clicked.connect(self._pick_overlay_color)
        self._set_overlay_color(self.settings.get("overlay_color") or overlay.COLOR)
        self.chk_stick = QCheckBox("Stick style while comparing")
        self.chk_stick.setToolTip(
            "Switch the 3D view to Stick while the overlay is on or a path plays with its "
            "start and end, so every structure stays visible; the previous style comes "
            "back afterwards."
        )
        self.chk_stick.setChecked(bool(self.settings.get("overlay_stick", True)))
        self.chk_stick.toggled.connect(self._stick_toggled)
        self.cmb_overlay_style = QComboBox()
        for key, label in OVERLAY_STYLES:
            self.cmb_overlay_style.addItem(label, key)
        self._select(self.cmb_overlay_style, self.settings.get("overlay_style"))
        self.cmb_overlay_style.setToolTip(
            "Same model: the reference is drawn by MoleditPy together with the loaded "
            "molecule, in the same style (as Molecule Comparator does). Thin sticks: the "
            "reference is drawn as thin translucent lines on top."
        )
        self.cmb_overlay_style.currentIndexChanged.connect(
            lambda _i: self._refresh_view(force=True)
        )
        grid.addWidget(self.chk_overlay, 1, 0)
        grid.addWidget(self.btn_overlay_color, 1, 1)
        grid.addWidget(self.cmb_overlay_style, 1, 2)

        self.chk_carbon = QCheckBox("Colour carbons only")
        self.chk_carbon.setToolTip(
            "Give each molecule's carbon skeleton its own colour and keep heteroatoms "
            "(and hydrogens) in their element colours. Off: the reference is drawn in one "
            "colour and the loaded molecule keeps its normal colours."
        )
        self.chk_carbon.setChecked(bool(self.settings.get("carbon_only", True)))
        self.chk_carbon.toggled.connect(lambda _on: self._refresh_view(force=True))
        self.btn_loaded_color = QPushButton()
        self.btn_loaded_color.setToolTip("Colour of the loaded molecule's carbons.")
        self.btn_loaded_color.setFixedWidth(36)
        self.btn_loaded_color.clicked.connect(self._pick_loaded_color)
        self._set_loaded_color(self.settings.get("loaded_color") or overlay.LOADED_COLOR)
        grid.addWidget(self.chk_carbon, 2, 0)
        grid.addWidget(self.btn_loaded_color, 2, 1)
        grid.addWidget(self.chk_stick, 2, 2)

        self.chk_links = QCheckBox("Connect corresponding atoms")
        self.chk_links.setToolTip(
            "Join atom i of the loaded molecule to atom i of the reference with a dotted "
            "line. Pairs farther apart than the threshold are drawn thicker in red."
        )
        self.chk_links.setChecked(bool(self.settings.get("links", True)))
        self.chk_links.toggled.connect(lambda _on: self._refresh_view(force=True))
        self.spin_threshold = QDoubleSpinBox()
        self.spin_threshold.setRange(0.01, 20.0)
        self.spin_threshold.setSingleStep(0.1)
        self.spin_threshold.setDecimals(2)
        self.spin_threshold.setSuffix(" Å")
        self.spin_threshold.setValue(float(self.settings.get("threshold", 0.5) or 0.5))
        self.spin_threshold.setToolTip("Pairs farther apart than this are highlighted.")
        self.spin_threshold.valueChanged.connect(lambda _v: self._refresh_view(force=True))
        grid.addWidget(self.chk_links, 3, 0)
        grid.addWidget(QLabel("Highlight beyond:"), 3, 1, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self.spin_threshold, 3, 2, Qt.AlignmentFlag.AlignLeft)

        self.lbl_pairs = QLabel()
        self.lbl_pairs.setWordWrap(True)
        self.lbl_pairs.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_pairs.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        grid.addWidget(self.lbl_pairs, 4, 0, 1, 4)
        self._overlay_widgets_enabled()
        return box

    def _build_reference(self) -> QGroupBox:
        ref_box = QGroupBox(REFERENCE_TITLE)
        self.ref_box = ref_box
        ref_form = QFormLayout(ref_box)
        row = QHBoxLayout()
        self.edit_path = QLineEdit()
        self.edit_path.setReadOnly(True)
        self.edit_path.setPlaceholderText("XYZ, MOL, SDF, MOL2 or PDB file - or drop one here")
        # Drops anywhere on the window are handled by the window itself.
        self.edit_path.setAcceptDrops(False)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.clicked.connect(self.browse)
        row.addWidget(self.edit_path, 1)
        row.addWidget(self.btn_browse)
        ref_form.addRow("File:", row)
        self.cmb_frame = QComboBox()
        self.cmb_frame.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.cmb_frame.setMinimumWidth(220)
        self.cmb_frame.currentIndexChanged.connect(self._frame_changed)
        frame_row = QHBoxLayout()
        frame_row.addWidget(self.cmb_frame, 1)
        self.chk_perceive = QCheckBox("Bonds from geometry")
        self.chk_perceive.setToolTip(
            "Take bonds from the geometry for both structures. XYZ files always get bonds "
            "from the geometry. Tick this when the loaded "
            "molecule's drawn bonds differ from what the geometry shows (metal contacts, "
            "a breaking bond drawn as a bond)."
        )
        self.chk_perceive.setChecked(bool(self.settings.get("perceive")))
        self.chk_perceive.toggled.connect(self._perceive_changed)
        frame_row.addWidget(self.chk_perceive)
        ref_form.addRow("Structure:", frame_row)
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
        self.chk_superpose_after = QCheckBox("Superimpose after matching (Kabsch)")
        self.chk_superpose_after.setChecked(bool(self.settings.get("superpose_after_match", False)))
        self.chk_superpose_after.setToolTip(
            "Also rotate and move the loaded molecule onto the reference after renumbering, "
            "using the Fit on choice from the Superimpose tab. Leave off to keep the current "
            "coordinate frame."
        )
        form.addRow(self.chk_superpose_after)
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
        self.cand_table.setMaximumHeight(120)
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
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(3, paths.MAX_FRAMES)
        self.spin_frames.setValue(int(self.settings.get("frames", 21) or 21))
        grid.addWidget(QLabel("Frames:"), 0, 0)
        grid.addWidget(self.spin_frames, 0, 1)
        self.cmb_interp = QComboBox()
        for key, label in INTERP_CHOICES:
            self.cmb_interp.addItem(label, key)
        self._select(self.cmb_interp, self.settings.get("interp"))
        self.cmb_interp.setToolTip(
            "IDPP keeps bond lengths sensible along the way (rotating groups rotate "
            "instead of passing through themselves). Linear is a straight line per atom."
        )
        grid.addWidget(QLabel("Interpolation:"), 0, 2)
        grid.addWidget(self.cmb_interp, 0, 3)
        self.cmb_direction = QComboBox()
        for key, label in DIRECTION_CHOICES:
            self.cmb_direction.addItem(label, key)
        self._select(self.cmb_direction, self.settings.get("direction"))
        grid.addWidget(QLabel("Direction:"), 1, 0)
        grid.addWidget(self.cmb_direction, 1, 1)
        self.cmb_path_align = QComboBox()
        for key, label in PATH_ALIGN_CHOICES:
            self.cmb_path_align.addItem(label, key)
        self._select(self.cmb_path_align, self.settings.get("path_align", "all"))
        self.cmb_path_align.setToolTip(
            "Align the start onto the end before interpolating (Kabsch). Choose None to keep "
            "the current coordinate frame (for example a surface or a previous Selected-atoms "
            "superposition)."
        )
        grid.addWidget(QLabel("Align:"), 1, 2)
        grid.addWidget(self.cmb_path_align, 1, 3)
        self.chk_dynamic = QCheckBox("Bonds form and break with the geometry")
        self.chk_dynamic.setChecked(bool(self.settings.get("dynamic_bonds", True)))
        self.chk_dynamic.setToolTip(
            "Draw a bond that changes in the reaction only in frames where its atoms are "
            "within bonding distance."
        )
        grid.addWidget(self.chk_dynamic, 2, 0, 1, 2)
        self.chk_constrain = QCheckBox("Keep bond lengths and angles")
        self.chk_constrain.setChecked(bool(self.settings.get("constrain", True)))
        self.chk_constrain.setToolTip(
            "Hold every bond and angle that exists at both ends at lengths interpolated "
            "between them, so no atom drifts away mid-path. Bonds that form or break move "
            "freely."
        )
        grid.addWidget(self.chk_constrain, 2, 2, 1, 2)
        ends_row = QHBoxLayout()
        self.chk_endpoints = QCheckBox("Show start and end while playing")
        self.chk_endpoints.setChecked(bool(self.settings.get("endpoints", True)))
        self.chk_endpoints.setToolTip(
            "Draw the first and the last frame in their own colours, so the molecule is "
            "seen moving from one to the other."
        )
        self.chk_endpoints.toggled.connect(self._endpoints_toggled)
        self.btn_start_color = QPushButton()
        self.btn_start_color.setToolTip(
            "Colour of the start structure (the end uses the reference colour)."
        )
        self.btn_start_color.setFixedWidth(36)
        self.btn_start_color.clicked.connect(self._pick_start_color)
        self._set_start_color(self.settings.get("start_color") or overlay.START_COLOR)
        self.cmb_ends_style = QComboBox()
        for key, label in OVERLAY_STYLES:
            self.cmb_ends_style.addItem(label, key)
        self._select(self.cmb_ends_style, self.settings.get("ends_style", "thin"))
        self.cmb_ends_style.setToolTip(
            "How the start and end are drawn while the path plays: thin translucent sticks "
            "(the moving molecule stays in front) or the same model as the molecule."
        )
        self.cmb_ends_style.currentIndexChanged.connect(lambda _i: self._refresh_view(force=True))
        ends_row.addWidget(self.chk_endpoints)
        ends_row.addWidget(self.btn_start_color)
        ends_row.addWidget(self.cmb_ends_style)
        ends_row.addStretch(1)
        grid.addLayout(ends_row, 3, 0, 1, 4)
        layout.addLayout(grid)
        self.btn_build = QPushButton("Build Path")
        self.btn_build.setToolTip(
            "Make the frames from the loaded molecule to the reference, atom i to atom i. "
            "Before matching, this follows the files' own numbering."
        )
        self.btn_build.clicked.connect(self._build_clicked)
        layout.addWidget(self.btn_build)
        progress_row = QHBoxLayout()
        self.lbl_building = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        progress_row.addWidget(self.lbl_building)
        progress_row.addWidget(self.progress, 1)
        self.lbl_building.hide()
        self.progress.hide()
        layout.addLayout(progress_row)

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
        options.addWidget(self.btn_export)
        options.addWidget(self.btn_keep)
        options.addWidget(self.btn_restore)
        pl.addLayout(options)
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
        # The window is reopened from the menu after being closed.
        self._closing = False
        self._poll_timer.start()
        self._poll()
        super().showEvent(event)

    def hideEvent(self, event):
        self._poll_timer.stop()
        super().hideEvent(event)

    # ----------------------------------------------------------- drag and drop
    def dragEnterEvent(self, event):
        if dropped_structures(event.mimeData()) and accept_drop_as_copy(event):
            self._show_drop_target(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if dropped_structures(event.mimeData()):
            accept_drop_as_copy(event)
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._show_drop_target(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._show_drop_target(False)
        paths = dropped_structures(event.mimeData())
        if not paths or not accept_drop_as_copy(event):
            event.ignore()
            return
        # Load after the drop returns: a warning box opened inside the drop
        # handler would keep the file manager waiting for the drag to end.
        QTimer.singleShot(0, self, lambda: self._load_dropped(paths))

    def _show_drop_target(self, on: bool) -> None:
        self.ref_box.setTitle(DROP_TITLE if on else REFERENCE_TITLE)
        self.ref_box.setStyleSheet(
            "QGroupBox { border: 2px dashed palette(highlight); border-radius: 6px; }" if on else ""
        )

    def _load_dropped(self, paths: list[str]) -> bool:
        if self._closing:
            return False
        loaded = self.load_reference(paths[0])
        if loaded and len(paths) > 1:
            self.lbl_result.setText(
                f"Using {os.path.basename(paths[0])} as the reference; "
                f"{len(paths) - 1} other dropped file(s) ignored."
            )
        return loaded

    def closeEvent(self, event):
        self._closing = True
        self._poll_timer.stop()
        self._cancel_build(wait=True)
        self.stop_preview()
        if self.btn_pick.isChecked():
            self.btn_pick.setChecked(False)
        if self.chk_overlay.isChecked():
            self.chk_overlay.setChecked(False)
        # Labels, colour overrides and the combined scene belong to this window.
        self._set_colors({})
        if self._scene_combined:
            self._draw_scene()
        overlay.remove(self._plotter())
        self._drawn_signature = None
        self._remember()
        super().closeEvent(event)

    def _remember(self) -> None:
        self.settings["method"] = self.cmb_method.currentData()
        self.settings["fit_on"] = self.cmb_fit.currentData()
        self.settings["perceive"] = self.chk_perceive.isChecked()
        self.settings["superpose_after_match"] = self.chk_superpose_after.isChecked()
        self.settings["manual"] = "move" if self.radio_move.isChecked() else "swap"
        self.settings["follow_h"] = self.chk_follow_h.isChecked()
        self.settings["candidates"] = self.spin_candidates.value()
        self.settings["frames"] = self.spin_frames.value()
        self.settings["interp"] = self.cmb_interp.currentData()
        self.settings["direction"] = self.cmb_direction.currentData()
        self.settings["path_align"] = self.cmb_path_align.currentData()
        self.settings["dynamic_bonds"] = self.chk_dynamic.isChecked()
        self.settings["fps"] = self.spin_fps.value()
        self.settings["bounce"] = self.chk_bounce.isChecked()
        self.settings["overlay_stick"] = self.chk_stick.isChecked()
        self.settings["overlay_color"] = self._overlay_color
        self.settings["loaded_color"] = self._loaded_color
        self.settings["overlay_style"] = self.cmb_overlay_style.currentData()
        self.settings["constrain"] = self.chk_constrain.isChecked()
        self.settings["endpoints"] = self.chk_endpoints.isChecked()
        self.settings["ends_style"] = self.cmb_ends_style.currentData()
        self.settings["start_color"] = self._start_color
        self.settings["carbon_only"] = self.chk_carbon.isChecked()
        self.settings["hide_h"] = self.chk_hide_h.isChecked()
        self.settings["numbers"] = self.chk_numbers.isChecked()
        self.settings["links"] = self.chk_links.isChecked()
        self.settings["threshold"] = round(self.spin_threshold.value(), 3)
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

    def _overlay_widgets_enabled(self) -> None:
        on = self.chk_overlay.isChecked()
        self.chk_stick.setEnabled(on or self.chk_endpoints.isChecked())
        for widget in (
            self.chk_carbon,
            self.btn_loaded_color,
            self.chk_links,
        ):
            widget.setEnabled(on)
        self.spin_threshold.setEnabled(on and self.chk_links.isChecked())

    def _overlay_toggled(self, on: bool) -> None:
        self._overlay_widgets_enabled()
        self._sync_stick()
        self._refresh_view(force=True)

    def _sync_stick(self) -> None:
        """Stick style exactly while comparing (if asked for)."""
        self._use_stick(self._comparing() and self.chk_stick.isChecked())

    def _set_overlay_color(self, color: str) -> None:
        if not QColor(color).isValid():
            color = overlay.COLOR
        self._overlay_color = QColor(color).name()
        self.btn_overlay_color.setStyleSheet(f"background-color: {self._overlay_color};")

    def _set_loaded_color(self, color: str) -> None:
        if not QColor(color).isValid():
            color = overlay.LOADED_COLOR
        self._loaded_color = QColor(color).name()
        self.btn_loaded_color.setStyleSheet(f"background-color: {self._loaded_color};")

    def _pick_overlay_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._overlay_color), self, "Reference Colour")
        if chosen.isValid():
            self._set_overlay_color(chosen.name())
            self.settings["overlay_color"] = self._overlay_color
            self._refresh_view(force=True)

    def _endpoints_toggled(self, _on: bool) -> None:
        self._overlay_widgets_enabled()
        self._sync_stick()
        self._refresh_view(force=True)

    def _set_start_color(self, color: str) -> None:
        if not QColor(color).isValid():
            color = overlay.START_COLOR
        self._start_color = QColor(color).name()
        self.btn_start_color.setStyleSheet(f"background-color: {self._start_color};")

    def _pick_start_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._start_color), self, "Start Colour")
        if chosen.isValid():
            self._set_start_color(chosen.name())
            self.settings["start_color"] = self._start_color
            self._refresh_view(force=True)

    def _pick_loaded_color(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._loaded_color), self, "Loaded Carbon Colour")
        if chosen.isValid():
            self._set_loaded_color(chosen.name())
            self.settings["loaded_color"] = self._loaded_color
            self._refresh_view(force=True)

    def _comparing(self) -> bool:
        return self.chk_overlay.isChecked() or self._showing_endpoints()

    def _stick_toggled(self, on: bool) -> None:
        if self._comparing():
            self._use_stick(on)
            self._refresh_view(force=True)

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

    # ------------------------------------------------- colours and decorations
    def _model_overlay(self) -> bool:
        """True when the reference is drawn by the host as part of the scene."""
        return (
            self.chk_overlay.isChecked()
            and self.cmb_overlay_style.currentData() == "model"
            and bool(self.references)
            and self.cmb_frame.currentIndex() >= 0
        )

    def _ref_atoms(self) -> list[int]:
        ref = self.reference()
        return [
            i for i, z in enumerate(ref.numbers) if not (self.chk_hide_h.isChecked() and z == 1)
        ]

    def _ref_mol(self):
        """The reference as an RDKit molecule for the host to draw (cached)."""
        ref = self.reference()
        atoms = self._ref_atoms()
        key = (id(ref), tuple(atoms))
        if self._ref_mol_cache is None or self._ref_mol_cache[0] != key:
            self._ref_mol_cache = (key, core.structure_to_mol(ref, atoms))
        return self._ref_mol_cache[1]

    def _shown_mol(self):
        """The molecule the 3D view shows for the loaded side (a frame while previewing)."""
        if self._previewing and self._frame_mols:
            k = self.slider.value()
            if 0 <= k < len(self._frame_mols):
                return self._frame_mols[k]
        return self.context.current_molecule if self.context is not None else None

    def _showing_endpoints(self) -> bool:
        return self._previewing and self.chk_endpoints.isChecked() and len(self._frame_mols) > 1

    def _ghost(self, mol):
        """A copy of ``mol`` without hydrogens when they are being ignored."""
        if not self.chk_hide_h.isChecked():
            return mol
        rw = Chem.RWMol(mol)
        for atom in sorted(
            (a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1), reverse=True
        ):
            rw.RemoveAtom(atom)
        out = rw.GetMol()
        out.UpdatePropertyCache(strict=False)
        return out

    def _scene_extras(self) -> list:
        """(molecule, colour) drawn by the host after the loaded side, in order."""
        if self._showing_endpoints():
            if self.cmb_ends_style.currentData() != "model":
                return []
            return [
                (self._ghost(self._frame_mols[0]), self._start_color),
                (self._ghost(self._frame_mols[-1]), self._overlay_color),
            ]
        if self._model_overlay():
            return [(self._ref_mol(), self._overlay_color)]
        return []

    def _wanted_colors(self) -> dict[int, str]:
        """Colour overrides the drawn scene should have right now."""
        overlaying = self.chk_overlay.isChecked() or self._showing_endpoints()
        if not overlaying:
            return {}
        mol = self.context.current_molecule if self.context is not None else None
        if mol is None:
            return {}
        carbon_only = self.chk_carbon.isChecked()
        wanted: dict[int, str] = {}
        if carbon_only and self.chk_overlay.isChecked():
            wanted.update(
                {a.GetIdx(): self._loaded_color for a in mol.GetAtoms() if a.GetAtomicNum() == 6}
            )
        offset = mol.GetNumAtoms()
        for extra, color in self._scene_extras():
            for atom in extra.GetAtoms():
                if not carbon_only or atom.GetAtomicNum() == 6:
                    wanted[offset + atom.GetIdx()] = color
            offset += extra.GetNumAtoms()
        return wanted

    def _set_colors(self, wanted: dict[int, str]) -> None:
        """Bring the host's atom colour overrides to ``wanted`` in one batch call."""
        changes: dict[int, str | None] = {i: None for i in self._colored if i not in wanted}
        changes.update({i: c for i, c in wanted.items() if self._colored.get(i) != c})
        if not changes:
            return
        try:
            controller = self.context.get_3d_controller()
        except Exception:  # pragma: no cover - host API guard
            logger.debug("%s: no 3D controller", PLUGIN_NAME, exc_info=True)
            return
        if controller is None:
            return
        if hasattr(controller, "set_atom_colors"):
            controller.set_atom_colors(changes)
        else:  # hosts before the batch API
            for index, color in changes.items():
                controller.set_atom_color(index, color)
        self._colored = dict(wanted)
        # The override call redrew the plain molecule and wiped our actors.
        self._drawn_signature = None
        self._scene_combined = False

    def _shown_coords(self):
        """Coordinates of what the 3D view shows for the loaded molecule."""
        mol = self._shown_mol()
        if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
            return None
        return mol.GetConformer().GetPositions()

    def _picture(self):
        """The overlay/labels/links to draw, or None for nothing."""
        overlay_on = self.chk_overlay.isChecked()
        labels = self.chk_numbers.isChecked()
        ends = self._showing_endpoints()
        if not (overlay_on or labels or ends):
            return None
        mol = self._shown_mol()
        cur = self._shown_coords()
        cur_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()] if cur is not None else None
        hide_h = self.chk_hide_h.isChecked()
        thin = self.cmb_overlay_style.currentData() == "thin"
        if ends and cur is not None:
            thin = self.cmb_ends_style.currentData() == "thin"
            # While a path plays: the moving frame between its start and end.
            first, last = self._frame_mols[0], self._frame_mols[-1]
            atoms = [i for i, z in enumerate(cur_numbers) if not (hide_h and z == 1)]
            return overlay.Picture(
                ref_coords=np.asarray(self._frames[-1]),
                ref_numbers=cur_numbers,
                ref_bonds=_bonds_of(last),
                atoms=atoms,
                color=self._overlay_color,
                carbon_only=self.chk_carbon.isChecked(),
                show_reference=thin,
                labels=labels,
                ref_labels=False,
                cur_coords=cur,
                second={
                    "coords": np.asarray(self._frames[0]),
                    "numbers": cur_numbers,
                    "bonds": _bonds_of(first),
                    "color": self._start_color,
                }
                if thin
                else None,
                extra={"endpoints": True},
            )
        ref = None
        if overlay_on and self.references and self.cmb_frame.currentIndex() >= 0:
            ref = self.reference()
        if ref is None and cur is None:
            return None
        numbers = ref.numbers if ref is not None else cur_numbers
        atoms = [i for i, z in enumerate(numbers) if not (hide_h and z == 1)]
        if ref is None:
            return overlay.Picture(
                ref_coords=cur,
                ref_numbers=cur_numbers,
                ref_bonds=[],
                atoms=atoms,
                show_reference=False,
                labels=labels,
                cur_coords=cur,
            )
        same = cur is not None and cur_numbers == ref.numbers
        # Labels need one coordinate per reference atom; links need the same order.
        cur_for_pic = cur if cur is not None and len(cur) == len(ref) else None
        return overlay.Picture(
            ref_coords=ref.coords,
            ref_numbers=ref.numbers,
            ref_bonds=ref.bonds,
            atoms=atoms,
            color=self._overlay_color,
            carbon_only=self.chk_carbon.isChecked(),
            show_reference=thin,
            labels=labels,
            ref_labels=labels,
            cur_coords=cur_for_pic,
            links=self.chk_links.isChecked() and same and not self._previewing,
            threshold=self.spin_threshold.value(),
            extra={"model": self._model_overlay()},
        )

    def _draw_scene(self) -> None:
        """Have the host draw the loaded side, with the reference when it is part of it."""
        mol = self._shown_mol()
        if mol is None:
            return
        extras = self._scene_extras()
        combined = bool(extras)
        try:
            scene = mol
            for extra, _color in extras:
                scene = Chem.CombineMols(scene, extra)
            self.context.draw_molecule_3d(scene)
        except Exception:  # pragma: no cover - host drawing guard
            logger.warning("%s: drawing the 3D view failed", PLUGIN_NAME, exc_info=True)
            return
        self._scene_combined = combined

    def _refresh_view(self, force: bool = False) -> None:
        """Make colours, the reference, labels and links match the options."""
        if not hasattr(self, "lbl_pairs"):
            return
        self._overlay_widgets_enabled()
        self._set_colors(self._wanted_colors())
        plotter = self._plotter()
        pic = self._picture()
        model = bool(self._scene_extras())
        if pic is None:
            if self._scene_combined:
                self._draw_scene()
            if self._drawn_signature is not None:
                overlay.remove(plotter)
                self._drawn_signature = None
            self._far = []
            self._update_pairs_label(pic)
            return
        signature = pic.signature()
        wiped = not overlay.is_drawn(plotter)
        if force or wiped or signature != self._drawn_signature:
            # After its own redraws the host shows the plain molecule: put the
            # reference back when it belongs in the scene, take it out when not.
            if model or self._scene_combined or (wiped and self._previewing):
                self._draw_scene()
            overlay.draw(plotter, pic)
            self._drawn_signature = signature
        self._far = (
            overlay.far_pairs(pic.cur_coords, pic.ref_coords, pic.atoms, pic.threshold)
            if pic.links
            else []
        )
        self._update_pairs_label(pic)

    def _update_pairs_label(self, pic) -> None:
        self._write_pairs_label(pic)
        self.lbl_pairs.setVisible(bool(self.lbl_pairs.text()))

    def _write_pairs_label(self, pic) -> None:
        if not (self.chk_overlay.isChecked() and self.chk_links.isChecked()):
            self.lbl_pairs.setText("")
            return
        if pic is None or not self.references or pic.cur_coords is None:
            self.lbl_pairs.setText("Load a molecule and a reference to connect their atoms.")
            return
        if not pic.links:
            self.lbl_pairs.setText(
                "The atom orders differ: Match Indices first to connect corresponding atoms."
            )
            return
        threshold = pic.threshold
        if not self._far:
            self.lbl_pairs.setText(
                f"{len(pic.atoms)} pairs connected; none farther apart than {threshold:.2f} Å."
            )
            return
        listed = ", ".join(f"{i + 1} ({d:.2f} Å)" for i, d in self._far[:LISTED_PAIRS])
        if len(self._far) > LISTED_PAIRS:
            listed += ", ..."
        self.lbl_pairs.setText(
            f"{len(self._far)} of {len(pic.atoms)} pairs farther apart than {threshold:.2f} Å "
            f"(shown in red): {listed}"
        )

    def far_pairs(self) -> list[tuple[int, float]]:
        """(atom, distance) of the highlighted pairs, as listed under the 3D view."""
        return list(self._far)

    def _poll(self) -> None:
        self._update_selection()
        if self._previewing:
            self._path_valid()
        self._refresh_view()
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
        # Qt hands over "C:/..." on Windows (dialogs and drops alike); show and
        # remember the platform's own form.
        path = os.path.normpath(path)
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

    def _current_reference(self):
        if not self.references or self.cmb_frame.currentIndex() < 0:
            return None
        return self.reference()

    def _frame_changed(self) -> None:
        # A path being built belongs to the old reference.
        self._cancel_build(wait=True)
        self._forget_candidates()
        self._forget_path()
        self._update_summary()
        self._refresh_view(force=True)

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

    @staticmethod
    def _order_key(ref, cur) -> tuple:
        return id(ref), tuple(cur.numbers), tuple(cur.bonds)

    def _order_doubt(self, ref: core.Structure, cur: core.Structure) -> str:
        """Why equal elements do not mean equal atoms here; "" after matching."""
        if ref.numbers != cur.numbers or self._order_key(ref, cur) == self._matched_key:
            return ""
        parts = []
        bonds = len(set(ref.bonds) ^ set(cur.bonds))
        if bonds:
            parts.append(f"{bonds} bond(s) differ")
        stereo = len(CostModel(ref, cur).stereo_changes(range(len(ref))))
        if stereo:
            parts.append(f"{stereo} stereocentre(s) or double bond(s) invert")
        return " and ".join(parts)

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
                    elif self._order_doubt(ref, cur):
                        lines.append("The atoms are not matched yet: Match Indices first.")
                except core.MappingError as exc:
                    lines.append(str(exc))
        self.lbl_summary.setText("  ·  ".join(lines))
        self._ready = bool(self.references) and cur is not None
        self._same_order = same_order
        self._update_buttons()
        self._update_status()

    def _update_buttons(self) -> None:
        ready = getattr(self, "_ready", False)
        building = self._worker is not None
        self.btn_match.setEnabled(ready and not building)
        self.btn_superpose.setEnabled(ready and not building)
        self.btn_build.setEnabled(ready or building)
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
        self._used_mapping = None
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
        if result.truncated:
            text.append(
                f"There are more than {core.MAX_SYMMETRIC_MATCHES} symmetric placements and only "
                "a part was tried: a stereo change or a rotated group may be avoidable. "
                "Pin a few atoms to be certain."
            )
        renumbered = core.renumber(base, result.mapping)
        deviation = list(result.displacement)
        applied_mol = renumbered
        applied_msg = "Atoms renumbered to the reference order."
        moved_coords = False
        if self.chk_superpose_after.isChecked():
            fit = self.cmb_fit.currentData()
            fit_atoms = None
            can_superpose = True
            if fit == "selected":
                old_to_new = {old: new for new, old in enumerate(result.mapping)}
                fit_atoms = [old_to_new[i] for i in self._picks_before_match() if i in old_to_new]
                if len(fit_atoms) < 3:
                    can_superpose = False
                    text.append(
                        "Not superimposed: select at least three atoms for 'Selected atoms' fit."
                    )
            if can_superpose:
                renumbered_struct = core.structure_from_mol(
                    renumbered, perceive=self.chk_perceive.isChecked()
                )
                sup = core.superpose_by_index(
                    renumbered_struct, ref, atoms=fit_atoms, heavy_only=fit == "heavy"
                )
                applied_mol = core.with_coordinates(renumbered, sup.coords)
                deviation = np.linalg.norm(sup.coords - ref.coords, axis=1).tolist()
                applied_msg = "Atoms renumbered and superimposed onto the reference."
                moved_coords = True
                text.append(
                    f"Superimposed using {sup.fitted_on} atoms "
                    f"(RMSD {sup.rmsd_before:.3f} → {sup.rmsd_after:.3f} Å)."
                )
        max_dev = _max_deviation_text(deviation, ref.symbols)
        if max_dev:
            text.append(max_dev)
        order = None
        if result.mapping != (self._used_mapping or list(range(len(ref)))):
            position = {old: new for new, old in enumerate(self._used_mapping or range(len(ref)))}
            order = [position[old] for old in result.mapping]
        self._used_mapping = list(result.mapping)
        self._matched_key = self._order_key(
            ref, core.structure_from_mol(applied_mol, perceive=self.chk_perceive.isChecked())
        )
        if self._mark(applied_mol) != self._current_mark():
            self._apply(applied_mol, applied_msg, moved=moved_coords, order=order)
        else:
            self._update_summary()
        self._candidate_mark = self._current_mark()
        self.lbl_result.setText("\n".join(text))
        self._fill_table(result.mapping, deviation, ref, result)
        self.cand_table.blockSignals(True)
        self.cand_table.selectRow(row)
        self.cand_table.blockSignals(False)
        self._update_buttons()

    def _picks_before_match(self) -> list[int]:
        """The picked atoms, in the numbers the molecule had before matching."""
        used, picked = self._used_mapping, self._picked_atoms()
        return [used[i] for i in picked] if used else picked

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
        self._apply(core.renumber(mol, order), text, order=order)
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
        deviation = np.linalg.norm(result.coords - ref.coords, axis=1).tolist()
        max_dev = _max_deviation_text(deviation, ref.symbols)
        summary = (
            f"Superimposed using {result.fitted_on} atoms. RMSD over all atoms: "
            f"{result.rmsd_before:.3f} → {result.rmsd_after:.3f} Å."
        )
        if max_dev:
            summary = f"{summary}\n{max_dev}"
        self.lbl_result.setText(summary)
        self._fill_table(list(range(len(ref))), deviation, ref, None)
        return result

    # ---------------------------------------------------------- path
    def _build_clicked(self) -> None:
        if self._worker is not None:
            self._cancel_build()
        else:
            self.build_path()

    def build_path(self, wait: bool = False):
        """Start building the frames; with ``wait`` build them before returning them."""
        self.stop_preview()
        self._cancel_build(wait=True)
        try:
            ref = self.reference()
            mol = self.loaded_molecule()
            cur = core.structure_from_mol(mol)
            if len(ref) != len(cur):
                raise core.MappingError(
                    f"The reference has {len(ref)} atoms but the loaded molecule has {len(cur)}."
                )
            if not 2 <= self.spin_frames.value() <= paths.MAX_FRAMES:
                raise core.MappingError(f"Choose between 2 and {paths.MAX_FRAMES} frames.")
            align_mode = self.cmb_path_align.currentData()
            selected_atoms = None
            if align_mode == "selected":
                selected_atoms = self._picked_atoms()
                if len(selected_atoms) < 3:
                    raise core.MappingError(
                        "Select at least three atoms to align on (3D Select in the 3D view)."
                    )
        except core.MappingError as exc:
            QMessageBox.warning(self, PLUGIN_NAME, str(exc))
            return None
        self._remember()
        start, end = cur.coords, ref.coords
        start_bonds = {tuple(sorted(b)) for b in cur.bonds}
        end_bonds = set(ref.bonds)
        start_numbers = cur.numbers
        if self.cmb_direction.currentData() == "backward":
            start, end = end, start
            start_bonds, end_bonds = end_bonds, start_bonds
            start_numbers = ref.numbers
        align = align_mode != "none"
        fit_atoms = None
        if align_mode == "heavy":
            fit_atoms = [i for i, z in enumerate(start_numbers) if z != 1] or None
        elif align_mode == "selected":
            fit_atoms = selected_atoms
        self._job = {
            "start": start,
            "end": end,
            "count": self.spin_frames.value(),
            "method": self.cmb_interp.currentData(),
            "align": align,
            "fit_atoms": fit_atoms,
            "numbers": cur.numbers,
            "start_bonds": start_bonds,
            "end_bonds": end_bonds,
            "dynamic": self.chk_dynamic.isChecked(),
            "constraints": paths.rigid_pairs(len(cur), start_bonds, end_bonds)
            if self.chk_constrain.isChecked()
            else None,
            "mol": Chem.Mol(mol),
            "mark": self._current_mark(),
            "reference": ref,
            "symbols": cur.symbols,
            "label": self.cmb_interp.currentText(),
            "doubt": self._order_doubt(ref, self.current()),
            # Without matching, atom i goes to atom i as numbered in the files.
            "file_order": ref.numbers != cur.numbers,
            "mismatched": sum(1 for a, b in zip(ref.numbers, cur.numbers) if a != b),
        }
        self._forget_path()
        worker = PathWorker(self._job, parent=self)
        worker.progressed.connect(self._build_progress)
        worker.built.connect(self._path_built)
        worker.failed.connect(self._build_failed)
        self._worker = worker
        self._set_building(True)
        if wait:
            worker.run()
            return self._frames or None
        worker.finished.connect(worker.deleteLater)
        worker.start()
        return None

    def _set_building(self, on: bool) -> None:
        self.btn_build.setText("Cancel" if on else "Build Path")
        self.btn_build.setToolTip(
            "Stop building the path."
            if on
            else "Make the frames from the loaded molecule to the reference, atom i to atom "
            "i. Before matching, this follows the files' own numbering."
        )
        self.lbl_building.setVisible(on)
        self.progress.setVisible(on)
        if on:
            self.progress.setValue(0)
            self.lbl_building.setText("Building path...")
            self.lbl_result.setText("Building path...")
            try:
                self.context.show_status_message("Atom Index Mapper: building path...", 0)
            except Exception:  # pragma: no cover - older hosts
                logger.debug("%s: status update failed", PLUGIN_NAME, exc_info=True)
        for widget in (
            self.spin_frames,
            self.cmb_interp,
            self.cmb_direction,
            self.cmb_path_align,
            self.chk_dynamic,
            self.chk_constrain,
        ):
            widget.setEnabled(not on)
        self._update_buttons()
        self._update_status()

    def _build_progress(self, percent: int, what: str) -> None:
        self.progress.setValue(max(0, min(100, percent)))
        self.lbl_building.setText(f"{what}...")

    def _cancel_build(self, wait: bool = False) -> None:
        worker = self._worker
        if worker is None:
            return
        worker.cancel()
        if wait and worker.isRunning():
            worker.wait(10000)

    def _finish_build(self) -> None:
        self._worker = None
        self._set_building(False)
        self._update_summary()

    def _build_failed(self, message: str) -> None:
        self._finish_build()
        self._job = None
        self.lbl_result.setText("Path building cancelled." if not message else message)
        if message:
            QMessageBox.warning(self, PLUGIN_NAME, message)

    def _path_built(self, frames, mols) -> None:
        job = self._job or {}
        self._finish_build()
        if job.get("mark") != self._current_mark():
            self.lbl_result.setText(
                "The molecule changed while the path was being built. Build it again."
            )
            return
        if job.get("reference") is not self._current_reference():
            self.lbl_result.setText(
                "The reference changed while the path was being built. Build it again."
            )
            return
        self._frames = list(frames)
        self._frame_mols = list(mols)
        self._frame_mark = job["mark"]
        self._frame_symbols = job["symbols"]
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(frames) - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.lbl_frame.setText(f"Frame 1 / {len(frames)}")
        changed = len(job["start_bonds"] ^ job["end_bonds"])
        doubt = job.get("doubt", "")
        self._path_file_order = job.get("file_order", False) or bool(doubt)
        self._path_doubt = f"Built before matching: {doubt}." if doubt else ""
        text = (
            f"Path of {len(frames)} frames built ({job['label']}). "
            + (f"{changed} bond(s) change along it. " if changed else "")
            + "Press Play to watch it in the 3D view."
        )
        if doubt:
            text += (
                f"\nThe atoms were not matched: {doubt} between atoms of the same number. "
                "Match Indices first, unless this is the change you study."
            )
        elif self._path_file_order:
            text += (
                "\nThe atom orders differ: atom i moves to atom i as numbered in the two "
                "files (what a NEB program would do with them)"
                + (
                    f"; {job['mismatched']} position(s) even hold different elements"
                    if job.get("mismatched")
                    else ""
                )
                + ". Match Indices first for a meaningful path."
            )
        self.lbl_result.setText(text)
        try:
            self.context.show_status_message("Atom Index Mapper: path built.", 3000)
        except Exception:  # pragma: no cover - older hosts
            logger.debug("%s: status update failed", PLUGIN_NAME, exc_info=True)
        self._update_buttons()
        self._update_status()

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
        self._update_status()

    def _path_valid(self) -> bool:
        if not self._frames:
            return False
        if self._frame_mark != self._current_mark():
            # The loaded molecule changed (renumbered, moved, replaced, undone).
            self._forget_path()
            return False
        return True

    def _show_frame(self, k: int) -> None:
        if not self._path_valid() or not 0 <= k < len(self._frame_mols):
            return
        self.lbl_frame.setText(f"Frame {k + 1} / {len(self._frames)}")
        if not self._previewing:
            self._previewing = True
            self._update_buttons()
            self._sync_stick()
        self._draw_scene()
        self._drawn_signature = None
        self._refresh_view()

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
            self._sync_stick()
            self._draw_scene()
            self._drawn_signature = None
            self._refresh_view()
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
        had_path = bool(self._frames)
        if not self._path_valid():
            if had_path:
                self.lbl_result.setText(
                    "The loaded molecule changed since the path was built. Build it again."
                )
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
    def _renumber_host(self, order) -> None:
        """Take the host's saved constraints and its 2D-3D atom map along."""
        mw = self._main_window()
        if mw is None or not hasattr(mw, "get_constraints_3d"):
            return
        position = {old: new for new, old in enumerate(order)}
        constraints = []
        for kind, atoms, *rest in mw.get_constraints_3d() or []:
            atoms = type(atoms)(position.get(i, i) for i in atoms)
            constraints.append([kind, atoms, *rest])
        if constraints:
            mw.set_constraints_3d(constraints)
        mw.compute_manager.create_atom_id_mapping()

    def _apply(self, mol, message: str, moved: bool = False, order=None) -> None:
        """Make ``mol`` the loaded molecule; ``order[new] = old`` if renumbered."""
        # A built path describes the molecule as it was.
        self._forget_path()
        self.context.current_molecule = mol
        if order is not None:
            self._renumber_host(order)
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
        self._update_summary()
        # A renumbered molecule needs its carbon colours on the new indices.
        self._drawn_signature = None
        self._refresh_view()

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


def _bonds_of(mol) -> list[tuple[int, int]]:
    return sorted(
        (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        for b in mol.GetBonds()
    )


def _pairs(pairs) -> str:
    return ", ".join(f"{a + 1}-{b + 1}" for a, b in pairs)


def _max_deviation_text(deviation, symbols) -> str:
    if not deviation:
        return ""
    idx = int(np.argmax(deviation))
    return f"Max deviation: {deviation[idx]:.3f} Å (atom {idx + 1}, {symbols[idx]})."
