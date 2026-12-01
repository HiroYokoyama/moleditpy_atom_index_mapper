"""Comparison graphics drawn on top of the host's 3D view.

Everything here is extra actors on ``context.plotter`` (the documented way to
add custom 3D content): the reference as thin translucent sticks, atom-number
labels for both structures, and dotted lines joining atom *i* of the loaded
molecule to atom *i* of the reference, with pairs farther apart than a
threshold drawn thicker in a warning colour.

The host clears its plotter on every redraw, so the dialog calls ``ensure`` on
a timer and after each change; actors are only rebuilt when they are missing
or the picture changed. pyvista is imported lazily: it belongs to the host,
not to this plugin's own test environment.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

PREFIX = "atom_index_mapper_"
BOND_ACTOR = PREFIX + "overlay_bonds"
ATOM_ACTOR = PREFIX + "overlay_atoms"
START_BOND_ACTOR = PREFIX + "start_bonds"
START_ATOM_ACTOR = PREFIX + "start_atoms"
REF_LABELS = PREFIX + "ref_labels"
CUR_LABELS = PREFIX + "cur_labels"
LINK_NEAR = PREFIX + "links_near"
LINK_FAR = PREFIX + "links_far"
FAR_MARKERS = PREFIX + "far_markers"
COUNT_TEXT = PREFIX + "far_count"
# An empty text actor added with every picture: when a host redraw clears the
# plotter it disappears, which is how a redraw is noticed.
SENTINEL = PREFIX + "sentinel"
ALL_ACTORS = (
    BOND_ACTOR,
    ATOM_ACTOR,
    START_BOND_ACTOR,
    START_ATOM_ACTOR,
    REF_LABELS,
    CUR_LABELS,
    LINK_NEAR,
    LINK_FAR,
    FAR_MARKERS,
    COUNT_TEXT,
    SENTINEL,
)

COLOR = "#ff8c1a"  # reference
LOADED_COLOR = "#2e86de"  # loaded molecule's carbons when only carbons are coloured
START_COLOR = "#27ae60"  # first frame of a path, shown while it plays
LINK_COLOR = "#5a5a5a"
FAR_COLOR = "#e0002a"
LABEL_COLOR = "#10204a"
OPACITY = 0.55
LINE_WIDTH = 7
POINT_SIZE = 12
DASH = 0.12  # A
GAP = 0.09  # A
LINK_WIDTH = 2
FAR_WIDTH = 5
FAR_MARKER_SIZE = 34
# Reference labels sit this far (A) from their atom so a label on the loaded
# atom at the same place stays readable.
REF_LABEL_OFFSET = np.array([0.22, 0.22, 0.0])

# Jmol-like element colours for the parts of the reference that keep their
# element colour (heteroatoms when only carbons are recoloured).
ELEMENT_COLORS = {
    1: "#ffffff",
    5: "#ffb5b5",
    6: "#909090",
    7: "#3050f8",
    8: "#ff0d0d",
    9: "#90e050",
    11: "#ab5cf2",
    12: "#8aff00",
    14: "#f0c8a0",
    15: "#ff8000",
    16: "#ffff30",
    17: "#1ff01f",
    19: "#8f40d4",
    20: "#3dff00",
    26: "#e06633",
    29: "#c88033",
    30: "#7d80b0",
    35: "#a62929",
    53: "#940094",
}
DEFAULT_ELEMENT_COLOR = "#ff1493"


def element_color(z: int) -> str:
    return ELEMENT_COLORS.get(int(z), DEFAULT_ELEMENT_COLOR)


def rgb(color: str) -> tuple[int, int, int]:
    color = color.lstrip("#")
    if len(color) != 6:
        return (255, 140, 26)
    return tuple(int(color[i : i + 2], 16) for i in (0, 2, 4))


@dataclass
class Picture:
    """What to draw. ``atoms`` limits everything (e.g. no hydrogens)."""

    ref_coords: np.ndarray
    ref_numbers: list[int]
    ref_bonds: list[tuple[int, int]]
    atoms: list[int]
    color: str = COLOR
    carbon_only: bool = True
    show_reference: bool = True
    labels: bool = False
    # Reference labels also when the reference itself is drawn by the host.
    ref_labels: bool | None = None
    cur_coords: np.ndarray | None = None
    links: bool = False
    threshold: float = 0.5
    far_color: str = FAR_COLOR
    # A second thin structure (the start of a path): coords, numbers, bonds, color.
    second: dict | None = None
    extra: dict = field(default_factory=dict)

    def wants_ref_labels(self) -> bool:
        if not self.labels:
            return False
        return self.show_reference if self.ref_labels is None else bool(self.ref_labels)

    def signature(self) -> tuple:
        cur = None if self.cur_coords is None else np.round(self.cur_coords, 4).tobytes()
        return (
            np.round(self.ref_coords, 4).tobytes(),
            tuple(self.atoms),
            self.color,
            self.carbon_only,
            self.show_reference,
            self.labels,
            self.wants_ref_labels(),
            cur,
            self.links,
            round(float(self.threshold), 4),
            self.far_color,
            None
            if self.second is None
            else (np.round(self.second["coords"], 4).tobytes(), self.second["color"]),
        )


# ---------------------------------------------------------------- geometry


def far_pairs(
    cur_coords: np.ndarray, ref_coords: np.ndarray, atoms: Sequence[int], threshold: float
) -> list[tuple[int, float]]:
    """(atom, distance) for every atom farther from its reference partner than threshold."""
    if cur_coords is None or len(atoms) == 0:
        return []
    idx = np.asarray(list(atoms), dtype=int)
    d = np.linalg.norm(np.asarray(cur_coords)[idx] - np.asarray(ref_coords)[idx], axis=1)
    return [(int(i), float(x)) for i, x in zip(idx, d) if x > threshold]


def dashes(p: np.ndarray, q: np.ndarray, dash: float = DASH, gap: float = GAP) -> np.ndarray:
    """Start/end points of the dashes of a dotted segment, shape (k, 2, 3)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    length = float(np.linalg.norm(q - p))
    if length < 1e-6:
        return np.zeros((0, 2, 3))
    step = dash + gap
    count = max(1, int(np.ceil(length / step)))
    direction = (q - p) / length
    starts = np.arange(count) * step
    ends = np.minimum(starts + dash, length)
    return np.stack([p + starts[:, None] * direction, p + ends[:, None] * direction], axis=1)


def _dash_mesh(pv, segments: list[tuple[np.ndarray, np.ndarray]]):
    pieces = [dashes(p, q) for p, q in segments]
    pieces = [x for x in pieces if len(x)]
    if not pieces:
        return None
    pts = np.concatenate(pieces).reshape(-1, 3)
    n = len(pts) // 2
    lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)])
    return pv.PolyData(pts, lines=lines.ravel().astype(np.int64))


# ---------------------------------------------------------------- drawing


# pyvista stores point labels under "<name>-labels" (and their points under
# "<name>-points"), so those spellings are looked for and removed too.
LABEL_SUFFIXES = ("", "-labels", "-points")


def _remove(plotter, name: str) -> None:
    for full in (name + suffix for suffix in LABEL_SUFFIXES):
        try:
            plotter.remove_actor(full, render=False)
        except TypeError:  # pyvista without the render keyword
            plotter.remove_actor(full)
        except (AttributeError, KeyError, RuntimeError, ValueError):
            logger.debug("overlay actor %s was not there", full)


def remove(plotter) -> None:
    if plotter is None:
        return
    for name in ALL_ACTORS:
        _remove(plotter, name)
    try:
        plotter.render()
    except (AttributeError, RuntimeError):
        logger.debug("render after overlay removal failed", exc_info=True)


def _has_actor(plotter, name: str) -> bool:
    actors = getattr(plotter, "actors", None)
    try:
        return actors is not None and any(name + suffix in actors for suffix in LABEL_SUFFIXES)
    except TypeError:  # pragma: no cover - unusual plotter
        return False


def _thin(
    pv,
    plotter,
    coords,
    numbers,
    bonds,
    atoms,
    color: str,
    carbon_only: bool,
    bond_name: str = BOND_ACTOR,
    atom_name: str = ATOM_ACTOR,
) -> None:
    """A structure as thin translucent sticks, carbons (or everything) in ``color``."""
    coords = np.asarray(coords, dtype=float)
    shown = set(atoms)
    atom_ids = list(atoms)
    if carbon_only:
        atom_rgb = [
            rgb(color) if numbers[i] == 6 else rgb(element_color(numbers[i])) for i in atom_ids
        ]
    else:
        atom_rgb = [rgb(color)] * len(atom_ids)
    colour_of = dict(zip(atom_ids, atom_rgb))
    kept = [(a, b) for a, b in bonds if a in shown and b in shown]
    if kept:
        # Each bond as two halves, each in its own atom's colour.
        pts, cols = [], []
        for a, b in kept:
            mid = (coords[a] + coords[b]) / 2
            pts.extend([coords[a], mid, mid, coords[b]])
            cols.extend([colour_of[a], colour_of[b]])
        pts = np.asarray(pts)
        n = len(cols)
        lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)])
        mesh = pv.PolyData(pts, lines=lines.ravel().astype(np.int64))
        mesh.cell_data["colors"] = np.asarray(cols, dtype=np.uint8)
        plotter.add_mesh(
            mesh,
            scalars="colors",
            rgb=True,
            opacity=OPACITY,
            line_width=LINE_WIDTH,
            render_lines_as_tubes=True,
            name=bond_name,
            pickable=False,
            reset_camera=False,
        )
    points = pv.PolyData(coords[atom_ids].copy() if atom_ids else np.zeros((0, 3)))
    points.point_data["colors"] = np.asarray(atom_rgb, dtype=np.uint8).reshape(-1, 3)
    plotter.add_mesh(
        points,
        scalars="colors",
        rgb=True,
        opacity=OPACITY,
        point_size=POINT_SIZE,
        render_points_as_spheres=True,
        name=atom_name,
        pickable=False,
        reset_camera=False,
    )


def _reference(pv, plotter, pic: Picture) -> None:
    _thin(
        pv,
        plotter,
        pic.ref_coords,
        pic.ref_numbers,
        pic.ref_bonds,
        pic.atoms,
        pic.color,
        pic.carbon_only,
    )
    if pic.second is not None:
        second = pic.second
        _thin(
            pv,
            plotter,
            second["coords"],
            second["numbers"],
            second["bonds"],
            pic.atoms,
            second["color"],
            pic.carbon_only,
            START_BOND_ACTOR,
            START_ATOM_ACTOR,
        )


def _labels(plotter, name: str, coords: np.ndarray, atoms: Sequence[int], color: str) -> None:
    if not len(atoms):
        return
    plotter.add_point_labels(
        np.asarray(coords, dtype=float)[list(atoms)],
        [str(i + 1) for i in atoms],
        name=name,
        font_size=14,
        bold=True,
        text_color=color,
        show_points=False,
        shape=None,
        always_visible=True,
        pickable=False,
        reset_camera=False,
    )


def draw(plotter, pic: Picture) -> list[tuple[int, float]]:
    """Draw the picture (replacing an earlier one). Returns the far pairs."""
    if plotter is None or pic is None:
        return []
    far = []
    if pic.links and pic.cur_coords is not None:
        far = far_pairs(pic.cur_coords, pic.ref_coords, pic.atoms, pic.threshold)
    try:
        import pyvista as pv
    except ImportError:
        logger.debug("pyvista is not available; no overlay")
        return far
    for name in ALL_ACTORS:
        _remove(plotter, name)
    try:
        if pic.show_reference:
            _reference(pv, plotter, pic)
        if pic.labels:
            if pic.wants_ref_labels():
                _labels(
                    plotter,
                    REF_LABELS,
                    np.asarray(pic.ref_coords) + REF_LABEL_OFFSET,
                    pic.atoms,
                    pic.color,
                )
            if pic.cur_coords is not None:
                _labels(plotter, CUR_LABELS, pic.cur_coords, pic.atoms, LABEL_COLOR)
        if pic.links and pic.cur_coords is not None:
            far_set = {i for i, _ in far}
            cur = np.asarray(pic.cur_coords)
            ref = np.asarray(pic.ref_coords)
            near = _dash_mesh(pv, [(cur[i], ref[i]) for i in pic.atoms if i not in far_set])
            if near is not None:
                plotter.add_mesh(
                    near,
                    color=LINK_COLOR,
                    line_width=LINK_WIDTH,
                    name=LINK_NEAR,
                    pickable=False,
                    reset_camera=False,
                )
            if far:
                strong = _dash_mesh(pv, [(cur[i], ref[i]) for i, _ in far])
                if strong is not None:
                    plotter.add_mesh(
                        strong,
                        color=pic.far_color,
                        line_width=FAR_WIDTH,
                        render_lines_as_tubes=True,
                        name=LINK_FAR,
                        pickable=False,
                        reset_camera=False,
                    )
                ends = np.concatenate([cur[[i for i, _ in far]], ref[[i for i, _ in far]]])
                plotter.add_mesh(
                    pv.PolyData(ends),
                    color=pic.far_color,
                    opacity=0.45,
                    point_size=FAR_MARKER_SIZE,
                    render_points_as_spheres=True,
                    name=FAR_MARKERS,
                    pickable=False,
                    reset_camera=False,
                )
            plotter.add_text(
                f"{len(far)} of {len(pic.atoms)} pairs > {pic.threshold:.2f} Å",
                position="lower_right",
                font_size=7,
                color=pic.far_color if far else LINK_COLOR,
                name=COUNT_TEXT,
            )
        plotter.add_text("", position="upper_right", font_size=1, name=SENTINEL)
        plotter.render()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.warning("Could not draw the comparison overlay", exc_info=True)
    return far


def is_drawn(plotter) -> bool:
    """False once a host redraw has cleared the picture."""
    return plotter is not None and _has_actor(plotter, SENTINEL)


def ensure(plotter, pic: Picture, drawn_signature=None) -> bool:
    """True if the picture had to be drawn again (wiped by a host redraw or changed)."""
    if plotter is None or pic is None:
        return False
    if drawn_signature == pic.signature() and is_drawn(plotter):
        return False
    draw(plotter, pic)
    return True
