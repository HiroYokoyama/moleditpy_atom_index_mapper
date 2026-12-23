# Atom Index Mapper — User Manual

Atom Index Mapper puts two structures of the same atoms into the same atom order,
superimposes them, and builds an animated path between them. It is meant for
preparing the endpoints of NEB, IRC or string calculations, where atom *i* in the
reactant must be atom *i* in the product.

This manual covers version 0.3.1.

- [1. Opening the window](#1-opening-the-window)
- [2. Choosing the reference](#2-choosing-the-reference)
- [3. Match: renumber automatically](#3-match-renumber-automatically)
- [4. Renumber by hand in the 3D view](#4-renumber-by-hand-in-the-3d-view)
- [5. Superimpose and compare in 3D](#5-superimpose-and-compare-in-3d)
- [6. Path animation](#6-path-animation)
- [7. The Atoms tab](#7-the-atoms-tab)
- [8. A complete NEB preparation](#8-a-complete-neb-preparation)
- [9. How the minimal-change mapping works](#9-how-the-minimal-change-mapping-works)
- [10. Troubleshooting](#10-troubleshooting)

---

## 1. Opening the window

1. Load one endpoint in MoleditPy with 3D coordinates (for example **File > Import > XYZ**).
   This is the *loaded molecule*: the one that gets renumbered.
2. Open **3D Edit > Atom Index Mapper...**.

The window can stay open while you work. Everything it changes in the loaded molecule
is a single undo step (**Edit > Undo**), and the renumbered order is what MoleditPy
saves, exports and passes to input generators.

### Where the work stands

The row of four badges under the reference file tells you at a glance what is done:

| Badge | Green (✓) | Orange (!) | Grey (·) |
| --- | --- | --- | --- |
| **Reference** | a reference is loaded (its formula) | | no reference yet |
| **Atom order** | *Order matched*: atom *i* is the same atom in both, by its bonds and stereo or because you matched | *Order differs* (match first), *Same elements, not matched yet* (atom *i* is the same element, but bonds or stereo between equal numbers differ) or *Different atoms* | |
| **Fit** | *Fitted* with the current RMSD: the loaded molecule sits in the reference's frame | | *Not fitted*: Superimpose would still lower the RMSD |
| **Path** | *N frames* built for the current molecule | *N frames (file order)*: built before matching | none yet; blue *Building...* while it is being made |

Hover over a badge for details.

The tabs scroll when the window is small. The mouse wheel only changes a number box,
drop-down list or slider after you have clicked it, so scrolling a tab never changes a
setting by accident.

## 2. Choosing the reference

The *reference* is the structure whose atom order you want to follow.

| Control | What it does |
| --- | --- |
| **Browse...** | Choose an XYZ, MOL, SDF, MOL2 or PDB file. You can also **drag a file from your file manager and drop it anywhere on the window**; the reference box is outlined while you drag. |
| **Structure** | For multi-frame XYZ or multi-record SDF files, the frame to use. The last frame (usually the optimised one) is chosen by default. |
| **Bonds from geometry** | Take bonds from the geometry for both structures. XYZ bonds always come from the geometry. Tick this when the loaded molecule's drawn bonds differ from what its geometry shows (metal contacts, a breaking bond drawn as a bond). |

Dropping several files uses the first one that can be read and says how many were
ignored. Other kinds of files and folders cannot be dropped. A dropped file is only read,
never moved.

The line under it shows both formulas. If the two do not contain the same atoms, it
lists the difference and nothing can be matched. If they contain the same atoms in a
different order, it says **The atom orders differ: Match Indices first.**

## 3. Match: renumber automatically

![Match tab](../img/main.png)

1. Pick a **Method** (see below).
2. Optionally enter **Pinned pairs** such as `1:3, 5:8`: reference atom 1 must become
   loaded atom 3, and so on (1-based, *reference : loaded*).
3. Set how many **Candidates** to list.
4. Optionally tick **Superimpose after matching (Kabsch)** (off by default) to also rotate
   and move the loaded molecule onto the reference in the same undo step, using the
   **Fit on** setting from the **Superimpose** tab. Leave it off when you want to keep the
   current coordinate frame (for example a surface, crystal or constrained axis).
5. Click **Match Indices**.

The loaded molecule is renumbered with the best mapping straight away. The candidate
table lists the alternatives, cheapest first:

| Column | Meaning |
| --- | --- |
| Bond changes | Bonds that exist in only one of the two structures (the bonds the reaction forms or breaks). |
| Stereo inversions | Tetrahedral centres whose handedness differs, plus double bonds whose substituents are cis in one structure and trans in the other. |
| Bond/angle Δ (Å) | RMS difference of all 1-2 and 1-3 distances (bond lengths and angles). Rotations about bonds do not change it. |
| RMSD (Å) | Overall RMSD after superposition. |

Double-click a candidate (or select it and click **Use Selected Candidate**) to use it
instead. Switching candidates is one undo step each. If the molecule changes after
matching (you edit or move it), the list goes grey; match again.

### Methods

**Minimal change (recommended)**
: Finds the mapping that crosses the fewest energy barriers. Bonds kept in common come
  first, then stereo: a centre is never inverted and a double bond is never turned from
  E to Z unless the two structures really differ there. Rotating a methyl group, rotating
  a whole segment about a single bond, flipping a ring or changing the conformation costs
  nothing. Use this for reaction endpoints optimised separately.

**Closest shape**
: The previous behaviour. Keeps shared bonds, then chooses between symmetric options by
  the overall superposition. When the two conformations differ, it can swap equivalent
  atoms (the two oxygens of a carboxylic acid, the two hydrogens of a CH2), which shows up
  as fake stereo inversions or a fake proton transfer.

**Distance (already overlaid)**
: Pairs every atom with the nearest atom of the same element without moving anything.
  For frames of one trajectory that already lie on top of each other.

The result text below the tabs states how many atoms changed number, the RMSD, the
maximum-deviation atom (to spot mapping mistakes at a glance), the bonds only in the
reference or only in the loaded molecule, and any stereo changes.

## 4. Renumber by hand in the 3D view

![Renumber by Hand tab](../img/pick.png)

Manual renumbering uses MoleditPy's **3D Select** mode: you click atoms directly in the
3D view.

**Hydrogens follow their atom** (on by default): when a heavy atom gets a new number,
the hydrogens bonded to it are renumbered with it and placed right after it. Turn it off
to move single atoms only. A hydrogen bonded to two heavy atoms (a bridging or moving
proton) never follows.

### Number atoms by clicking them

1. Click **Start Picking**. This turns on 3D Select (the button reads **Stop Picking**
   while it is on).
2. Click atoms in the 3D view in the order you want them numbered. MoleditPy marks them
   1, 2, 3... in red. Click an atom again to unpick it.
3. Set **First number** (default 1). The *Picked* line shows which numbers they will get,
   including the hydrogens that follow.
4. Click **Apply Clicked Order**.

The picked atoms get consecutive numbers starting at the first number, each followed by
its hydrogens when *Hydrogens follow their atom* is on. Every other atom keeps its order
relative to the others. The first number then moves on, so you can number a molecule a
piece at a time. **Clear Picks** forgets the current picks.

Example (ethanol, hydrogens following): picking O then C2 from number 1 gives
`1 O, 2 H(O), 3 C2, 4-5 H(C2)`, then the rest in their old order.

### Change one number

1. With 3D Select on, click exactly one atom. *Selected atom* shows its current number.
2. Type the **New number**.
3. Choose:
   - **Swap with the atom that has that number**: the two atoms exchange numbers. With
     hydrogens following, their hydrogens exchange numbers too (if one carries more
     hydrogens than the other, the extra ones take the numbers left over, lowest first).
   - **Move it there and shift the atoms between**: the atom (and its hydrogens) takes the
     new number and the atoms in between shift.
4. Click **Apply Number**.

Turn on **Show atom numbers** (below the tabs) to see the current numbering while you work.

## 5. Superimpose and compare in 3D

![Superimpose with the reference overlay](../img/superimpose.png)

### Superimpose

1. Choose **Fit on**:
   - **All atoms**, or **Heavy atoms**.
   - **Selected atoms**: pick at least three atoms with 3D Select, for example a
     framework that does not move during the reaction.
2. Click **Superimpose**.

The loaded molecule is rotated and moved onto the reference, atom *i* onto atom *i*, at
minimum RMSD (Kabsch algorithm, proper rotations only — never a mirror inversion). Its
shape never changes. The *Fit* badge turns green with the RMSD, the result text reports the
before/after RMSD and maximum-deviation atom, and the Atoms tab lists each atom's
deviation. Superimposing needs the two structures in the same order: match first.

### The 3D view options

The **3D view** group below the tabs controls what is drawn in MoleditPy's 3D view. None
of it changes the molecule.

| Option | What it does |
| --- | --- |
| **Show atom numbers** | Labels every atom with its number (1-based). With the overlay on, the reference's numbers appear too, in the reference colour, slightly offset. |
| **Ignore hydrogens** | Leaves hydrogens out of the numbers, the reference and the connecting lines. The loaded molecule itself is still drawn complete. |
| **Overlay reference** | Shows the reference together with the loaded molecule. The button next to it sets the reference colour (default orange). |
| **Overlay style** | **Same model as the molecule** (default): MoleditPy draws the reference with the loaded molecule as one scene, in the same style, the way Molecule Comparator does. **Thin translucent sticks**: the reference is drawn as thin see-through lines on top. Either way, clicking atoms with 3D Select only picks atoms of the loaded molecule. |
| **Colour carbons only** (default on) | Each molecule's carbon skeleton gets its own colour — the loaded molecule's carbons the colour of the second button (default blue), the reference's the reference colour — and heteroatoms and hydrogens keep their element colours. Off: the whole reference is drawn in the reference colour and the loaded molecule keeps its normal colours. |
| **Stick style while comparing** | Switches the view to Stick while the overlay is on (or a path plays with its start and end), and back to the previous style afterwards. |
| **Connect corresponding atoms** | Joins atom *i* of the loaded molecule to atom *i* of the reference with a dotted line. |
| **Highlight beyond** | Pairs farther apart than this distance are drawn as thick red dotted lines with red halos on both atoms. Their count is shown in the lower right corner of the 3D view, and below the options with each pair's distance (for example `4 (0.88 Å)`). |

Lines are only drawn when the two structures are in the same atom order; before matching
the line below the options says so. Colours, labels and lines are put back automatically
after MoleditPy redraws its view, and everything is removed when the window closes.

## 6. Path animation

![Path Animation tab](../img/path.png)

Builds frames between the loaded molecule and the reference and plays them in
MoleditPy's 3D view, atom *i* moving to atom *i*.

| Control | What it does |
| --- | --- |
| **Frames** | Number of frames including both endpoints (3-500). |
| **Interpolation** | **IDPP** (image dependent pair potential, recommended): every frame's interatomic distances are pulled towards the interpolated endpoint distances, with springs keeping the frames evenly spaced, so a rotating group rotates instead of collapsing through itself. **Linear**: a straight line for every atom. |
| **Direction** | Loaded → reference, or the reverse. |
| **Align** | How the start is aligned onto the end before interpolating (Kabsch): **All atoms** (default), **Heavy atoms**, **Selected atoms** (pick at least three in 3D Select), or **None (keep current positions)** to preserve a surface, constrained frame or previous superposition. |
| **Bonds form and break with the geometry** | A bond that changes in the reaction is drawn only in frames where its two atoms are within bonding distance. |
| **Keep bond lengths and angles** (default on) | Holds every bond and angle that exists at both ends at a length interpolated between the two ends, so no atom drifts away in the middle of the path. Bonds that form or break, and angles across them, move freely. |
| **Show start and end while playing** (default on) | Draws the first frame (in the start colour, default green, set with the button) and the last frame (in the reference colour) while the path plays, so the molecule is seen moving from one to the other. The list next to it chooses how: **Thin translucent sticks** (default; the moving molecule stays in front) or **Same model as the molecule**. |
| **Build Path** | Makes the frames in the background: a progress bar shows how far it is, the button turns into **Cancel**, and the window stays responsive. |
| **Play / Pause**, slider | Plays the frames in the 3D view, or scrubs to any frame. |
| **Speed**, **Back and forth** | Frames per second; play forwards and backwards in a loop instead of restarting. |
| **Export XYZ...** | Saves all frames as one multi-frame XYZ file, the format NEB tools read as an initial path (for example ASE, or ORCA's NEB restart path). |
| **Use This Frame** | Gives the loaded molecule the coordinates of the frame shown, for example as a transition-state guess. One undo step. |
| **Stop** | Stops playing and shows the loaded molecule again. |

**Before matching.** A path can be built before the atoms are matched: atom *i* then
moves to atom *i* as numbered in the two files, exactly what a NEB program would do with
those files. The result line and the orange *file order* badge say so, and how many
positions even hold different elements, or how many bonds differ when the elements agree. This is a quick way to see why a pair of files
needs matching.

Showing frames never changes the loaded molecule or the undo history; any other action
in the window stops the preview first. Changing the loaded molecule (matching,
renumbering, superimposing, undo, opening a file...) drops the path, which must then be built again.

## 7. The Atoms tab

One row per atom after the last action:

| Column | Meaning |
| --- | --- |
| # | New number. |
| Element | Element. |
| Was # | Number before the action. |
| Deviation (Å) | Distance to the same atom of the reference after superposition. |
| Bond change | `+n` a bond to atom *n* only in the reference; `−n` only in the loaded molecule. |
| Stereo | `inverted` for a centre with opposite handedness; `cis/trans a=b` for a flipped double bond. |

All choices (method, frames, colours, overlay style, threshold, last tab...) are
remembered between sessions in `settings.json` next to the plugin.

## 8. A complete NEB preparation

1. Import the reactant XYZ in MoleditPy.
2. Open Atom Index Mapper and browse to the product XYZ (or drop it on the window).
3. **Match** with *Minimal change*. Check the result: the bond changes should be exactly
   the bonds your reaction forms and breaks, and there should be no stereo inversions
   unless the reaction really inverts a centre. If not, look at the other candidates,
   pin a pair or fix a number by hand.
4. **Superimpose** (all atoms, or a fixed framework) and tick **Overlay reference** to
   check the fit by eye. With **Connect corresponding atoms**, the red pairs are the atoms
   that move most.
5. **Path Animation**: build an IDPP path (keeping bond lengths and angles) and play it
   between its green start and orange end. A sensible path shows bonds forming and
   breaking only where you expect them.
6. Export the renumbered reactant (**File > Export > XYZ**), and either the product file
   you already have or the whole path with **Export XYZ...** as the initial guess.

## 9. How the minimal-change mapping works

Two endpoints differ in cheap ways (rotations about single bonds, ring flips, rigid motion)
and in expensive ways (making or breaking bonds, inverting a tetrahedral centre, turning a
double bond from E to Z). A mapping is scored on the expensive changes first:

1. the number of bonds formed or broken;
2. the number of stereo inversions:
   - tetrahedral centres (four neighbours, or three for P, S, As and Se) whose signed
     volume changes sign under the mapping; amines are left out because they invert freely;
   - double bonds (bond orders from the file, or for XYZ a bond clearly shorter than single
     between two planar atoms) whose substituents go from cis to trans;
3. the RMS change in 1-2 and 1-3 distances, which rotations about bonds leave untouched;
4. the overall RMSD after superposition, only to break ties (it picks the methyl rotamer).

The search starts from every symmetric placement of the largest common bonded framework
of the heavy atoms, completes each one (hydrogens follow their heavy atom), then swaps
pairs of same-element atoms while that lowers the score. Swapping two hydrogens on one
carbon is always tried, so a CH2 or CH3 group never ends up with inverted handedness.
The best results become the candidates.

An inversion that is still reported is real: the two structures are different
stereoisomers there (or the reaction inverts that centre). The exception is a molecule
with more than 2000 symmetric placements (several tBu or aryl groups, two PtBu3
ligands): only a part of them is tried, whole equivalent groups are then exchanged as
well, and the result line says so. Pin a few atoms if an inversion remains there.

## 10. Troubleshooting

**"The two structures are not the same atoms"**
: The element counts differ. Check that both files contain all hydrogens.

**Unexpected bond changes**
: Bonds come from the file or, for XYZ, from distances (covalent radii × 1.25). A very
  long bond in a transition state may be missing; a close contact may be counted as a
  bond. Tick *Take bonds from the geometry* to treat both structures the same way, or pin
  the atoms concerned.

**3D Select is not available**
: The molecule must be shown in the 3D view. Leave any 3D drag or edit mode first.

**The overlay does not appear**
: The thin overlay, labels and lines are drawn with PyVista, which MoleditPy provides.
  They are redrawn automatically after MoleditPy redraws the view; toggle *Overlay
  reference* off and on if they were lost.

**Building the path takes long**
: IDPP on a large molecule with many frames takes a while. It runs in the background:
  watch the progress bar, or press **Cancel** and try fewer frames or *Linear*.

**Matching is slow**
: Molecules with many equivalent heavy atoms (fullerenes, large symmetric clusters) have
  very many symmetric placements; the search is capped, but pins make it faster and more
  certain.
