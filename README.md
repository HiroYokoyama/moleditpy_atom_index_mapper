# Atom Index Mapper Plugin

[![CI](https://github.com/HiroYokoyama/moleditpy_atom_index_mapper/actions/workflows/ci.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_atom_index_mapper/actions/workflows/ci.yml)
[![GitHub tag](https://img.shields.io/github/v/tag/HiroYokoyama/moleditpy_atom_index_mapper?label=version)](https://github.com/HiroYokoyama/moleditpy_atom_index_mapper/tags)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_atom_index_mapper/total)](https://github.com/HiroYokoyama/moleditpy_atom_index_mapper/releases)

![Atom Index Mapper](img/main.png)

## Overview

A NEB or IRC calculation needs its two endpoints in the same atom order. Reactant and
product optimised separately almost never are: each was built or converted on its own,
and atom 7 in one file is atom 12 in the other.

Atom Index Mapper renumbers the molecule loaded in MoleditPy into the atom order of
another structure file, superimposes the two, and animates the path between them in the
3D view.

The default **Minimal change** mapping looks for the order that crosses the fewest energy
barriers: it keeps every bond the two structures share, and never inverts a stereocentre
or flips a double bond from E to Z unless the structures really differ there. Rotations
about single bonds, whole-segment rotations and other conformational differences cost
nothing, so they never decide the numbering.

**Full instructions: [User Manual](docs/MANUAL.md).**

## Features

- **Match Indices**: renumber the loaded molecule into the reference file's order.
  - *Minimal change* (default) ranks mappings by bonds formed/broken, then stereo
    inversions (tetrahedral centres, cis/trans double bonds), then the change in bond
    lengths and angles, and only then the overall RMSD. A CH2 or a methyl never ends up
    with inverted handedness, and the two oxygens of a COOH are never swapped into a fake
    proton transfer.
  - The cheapest alternatives are listed as candidates; double-click one to use it.
  - *Closest shape* (the earlier behaviour) and *Distance* (frames already overlaid) are
    still available, and *Pinned pairs* (`1:3, 5:8`, reference:loaded) force a choice.
  - The report lists the bonds that exist only in one structure (the bonds the reaction
    forms and breaks), every stereo change, the RMSD, the maximum-deviation atom and the
    deviation of every atom.
  - Optional *Superimpose after matching (Kabsch)* checkbox (off by default) renumbers and
    superimposes in one undo step using the *Fit on* choice from the Superimpose tab.
- **Renumber by hand in the 3D view**: turn on picking and click atoms in the order you
  want them numbered, or give one picked atom a new number (*Swap* or *Move*). With
  *Hydrogens follow their atom* (default), a heavy atom's hydrogens are renumbered with it
  and placed right after it.
- **Superimpose**: rotate and move the loaded molecule onto the reference, atom *i* onto
  atom *i* (Kabsch), fitting all atoms, heavy atoms or picked atoms.
- **Compare in 3D**: overlay the reference either as the same model as the loaded
  molecule (drawn by MoleditPy as one scene, like Molecule Comparator) or as thin
  translucent sticks. By default only each molecule's carbon skeleton is recoloured and
  heteroatoms keep their element colours. Atom numbers for both structures, dotted lines
  joining atom *i* to atom *i* with pairs beyond a threshold highlighted in red and
  counted, and an option to leave hydrogens out of all of it.
- **Path animation**: build 3-500 frames by IDPP or linear interpolation in the
  background (progress bar, cancel), with selectable pre-alignment (*All atoms*, *Heavy
  atoms*, *Selected atoms* or *None* to keep the current coordinate frame) and bond lengths
  and angles held so no atom drifts away. Play them in the 3D view between the start (green)
  and end (orange), with bonds forming and breaking; scrub with a slider, export a
  multi-frame XYZ as a NEB initial path, or take any frame as the new coordinates (a
  transition-state guess). Before matching, the path follows the files' own numbering, to
  see what a NEB program would do with them.
- **Status at a glance**: badges show whether the reference is loaded, the atom order
  matches, the molecule is fitted (with its RMSD) and a path is built.
- Reads XYZ (including multi-frame trajectories, defaulting to the last frame), MOL,
  SDF, MOL2 and PDB, chosen with **Browse...** or dropped on the window. XYZ bonds come from the geometry; other formats use the file's
  bonds and bond orders unless *Take bonds from the geometry* is ticked.
- Every change is a single undo step. The renumbered order is what MoleditPy exports,
  saves in the project, and passes to input generators.

## Screenshots

| Match: candidates ranked by bond and stereo changes | Renumber by clicking atoms in 3D |
| --- | --- |
| ![Match](img/main.png) | ![Renumber by hand](img/pick.png) |
| **Same-model overlay: carbons coloured, far pairs in red** | **Path between its start (green) and end (orange)** |
| ![Superimpose](img/superimpose.png) | ![Path animation](img/path.png) |

## Usage

1. Load one endpoint in MoleditPy with 3D coordinates.
2. Open **3D Edit > Atom Index Mapper...** and choose the other endpoint with
   **Browse...**, or drag the file onto the window.
3. **Match**: click **Match Indices**. The loaded molecule now has the reference's atom
   order. Check the bond and stereo changes; pick another candidate or fix numbers in
   **Renumber by Hand** if needed.
4. **Superimpose** to bring it into the reference's frame, and tick **Overlay reference**
   (and **Connect corresponding atoms**) to compare the two by eye.
5. **Path Animation**: **Build Path**, then **Play** to watch it, or **Export XYZ...** for
   the NEB input.
6. Export the structure (for example **File > Export > XYZ**) for the calculation.

See the [User Manual](docs/MANUAL.md) for every option and how the minimal-change
mapping works.

## Requirements

Only what MoleditPy already provides: RDKit, numpy, PySide6 (and PyVista for the
labels, lines and thin overlay). SciPy is used for the assignment step when it is installed, and a built-in
implementation otherwise.

## Development and testing

```bash
python -m pytest tests/ -v
ruff format atom_index_mapper tests && ruff check atom_index_mapper tests
```

The logic has no Qt dependency and is tested on real RDKit molecules:
`tests/test_core.py` (mapping, renumbering, superposition, hydrogens following),
`tests/test_barrier.py` (stereo and double-bond perception, the minimal-change ranking
on many conformer pairs), and `tests/test_path.py` (IDPP and linear paths, constraints,
cancelling). The window is tested with a real Qt and a fake host context
(`tests/test_dialog.py`, `tests/test_dialog_features.py`: overlay styles, colours via the
batch colour API, labels, lines, the background build, the status badges, the wheel
guard), and `tests/test_api.py` checks every host API call against the MoleditPy source
when it is checked out beside this repository.

## Licensing scope

First-party code is LGPL-3.0-or-later. See [LICENSE](LICENSE), [COPYING](COPYING) and
[dependency/provenance terms](LICENSING.md). Third-party components retain their own
terms.
