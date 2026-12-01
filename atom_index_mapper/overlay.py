"""The reference drawn as thin translucent sticks on top of the host's 3D view.

The host clears its plotter on every redraw, so the dialog calls ``ensure``
on a timer and after each change; it only adds actors when they are missing
or the reference changed. pyvista is imported lazily: it is part of the host,
not of this plugin's own test environment.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

BOND_ACTOR = "atom_index_mapper_overlay_bonds"
ATOM_ACTOR = "atom_index_mapper_overlay_atoms"
COLOR = "#ff8c1a"
OPACITY = 0.55
LINE_WIDTH = 5
POINT_SIZE = 9


def _has_actor(plotter, name: str) -> bool:
    actors = getattr(plotter, "actors", None)
    try:
        return actors is not None and name in actors
    except TypeError:  # pragma: no cover - unusual plotter
        return False


def remove(plotter) -> None:
    if plotter is None:
        return
    for name in (BOND_ACTOR, ATOM_ACTOR):
        try:
            plotter.remove_actor(name, render=False)
        except TypeError:  # older pyvista without the render keyword
            plotter.remove_actor(name)
        except (AttributeError, KeyError, RuntimeError, ValueError):
            logger.debug("overlay actor %s was not there", name)
    try:
        plotter.render()
    except (AttributeError, RuntimeError):
        logger.debug("render after overlay removal failed", exc_info=True)


def draw(plotter, structure, color: str = COLOR) -> bool:
    """Draw ``structure`` (a core.Structure) as the overlay; False if not possible."""
    if plotter is None or structure is None or len(structure) == 0:
        return False
    try:
        import pyvista as pv
    except ImportError:
        logger.debug("pyvista is not available; no overlay")
        return False
    coords = np.asarray(structure.coords, dtype=float)
    try:
        if structure.bonds:
            lines = np.array([[2, a, b] for a, b in structure.bonds], dtype=np.int64).ravel()
            mesh = pv.PolyData(coords.copy(), lines=lines)
            plotter.add_mesh(
                mesh,
                color=color,
                opacity=OPACITY,
                line_width=LINE_WIDTH,
                render_lines_as_tubes=True,
                name=BOND_ACTOR,
                pickable=False,
                reset_camera=False,
            )
        points = pv.PolyData(coords.copy())
        plotter.add_mesh(
            points,
            color=color,
            opacity=OPACITY,
            point_size=POINT_SIZE,
            render_points_as_spheres=True,
            name=ATOM_ACTOR,
            pickable=False,
            reset_camera=False,
        )
        plotter.render()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        logger.warning("Could not draw the reference overlay", exc_info=True)
        return False
    return True


def ensure(plotter, structure, color: str = COLOR) -> bool:
    """Draw the overlay again if the host's last redraw removed it."""
    if plotter is None or structure is None:
        return False
    if _has_actor(plotter, ATOM_ACTOR):
        return True
    return draw(plotter, structure, color)
