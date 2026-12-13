"""FELT run template: MD trajectories (DCD) -> conformational states.

What you need
  1. Python 3.10+ with numpy, scipy, matplotlib       (pip install -r requirements.txt)
  2. This file in the code folder, next to the FELT_py package folder   (python run_felt.py from the repository root)
  3. One or more DCD files (CHARMM/NAMD format)

Fill in the REQUIRED section. The OPTIONAL settings have working defaults and can stay as they are; the grid (gs)
is chosen from your data by default (see "Choosing the grid" below).
All results go to out_dir; every setting used is written there too (pca_info.txt, map_info.txt).

Choosing the grid (gs)
  The free energy map is a 2D histogram of PC1/PC2, and gs sets how many bins it has per axis.
  - Default 'auto': the bins are chosen from your data. The total number of bins is 65 x log2(n) (n = number of
    frames), divided between PC1 and PC2 by how broadly each axis is occupied (its standard deviation relative to the
    distance from its median that holds 95% of the frames). The grid it picks is printed and saved in map_info.txt.
  - 'scott' = 2D Scott rule; a number, e.g. 30 = 30 x 30 bins; or a pair (nx, ny).
  - Finer grid (more bins): resolves smaller or closely spaced basins, but each bin holds fewer frames, so the
    free energies get noisier and noise can create false basins.
  - Coarser grid (fewer bins): smoother map, but shallow neighboring basins can merge into one.
  - The default is a starting value: check that your basins stay the same at a few grids around it
    (for example the Scott grid and about 1.5x and 2x finer).
  The manuscript examples use a 30 x 30 grid for PR65 and LeuT and fixed 10-unit edges for direct-PCA spike.
"""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here if os.path.isdir(os.path.join(_here, "FELT_py")) else os.path.dirname(_here))   # package folder
from FELT_py.pipeline import run_dcd

# ============================== REQUIRED ==============================
# Trajectories, stacked in the order listed (order only affects frame numbering).
# Each entry is either a path (all frames) or (path, first, last) with 0-based VMD frame numbers,
# last included; last = None means to the end of the file.
dcd_files = [
    'path/to/run1.dcd',
    'path/to/run2.dcd',
    # ('path/to/run3.dcd', 100, None),     # example: skip the first 100 frames
]

# Output folder (created if missing; outputs with the same name are overwritten)
out_dir = os.path.join(_here, 'felt_outputs', 'my_system')

# ============================== OPTIONAL ==============================
topology      = None     # PSF or PDB matching the DCDs. Supply it to export structures as PDB files.
                         # Frame memberships and representative frame numbers are available without it.
atoms         = None     # 1-based atom indices to use, e.g. list(range(1, 498)); None = all atoms in the DCD
align         = 'none'   # 'none' = lab recipe (coordinates as written); 'first' = fit every frame onto frame 1
gs            = 'auto'   # map bins per axis: 'auto' = chosen from the data; 'scott'; a number, e.g. 30 = 30 x 30;
                         #   or a pair (nx, ny). See "Choosing the grid" at the top
sf            = 2        # empty padding bins on each side of the map
size_upsample = 1000     # FELT upsampling size (pixels)
threshold     = 0.5      # starting intensity on the normalized -G image
core_distance = 2.0      # retain two resolved core minima when their projected separation D exceeds this value
T             = None     # None = free energy in kBT; a temperature in K = kcal/mol

# =============================== RUN ==================================
res, lab = run_dcd(dcd_files, out_dir, atoms=atoms, align=align, topology=topology,
                   gs=gs, sf=sf, size_upsample=size_upsample, threshold=threshold, T=T,
                   core_distance=core_distance)

# What you get in out_dir:
#   felt_fig1-7.png                 FELT steps (map, segmentation, local/global clusters, transition states)
#   felt_fig8.png, felt_fig9.png    free energy landscape (fig9 also marks the representative frames)
#   frames.csv                      basin and transition-state label of every frame
#   representatives.csv / .pdb      one representative structure per basin
#   basin\basin_<k>\                basin_<k>.pdb + frames.csv (every frame in that basin)
#   transition_states_summary.csv   which basins each transition state connects, barriers, TS frame
#   TS\TS_<k>\                      TS_<k>.pdb + frames.csv
#   map_info.txt                    the grid used and how it was chosen (grid rule), bin edges, FELT settings
#   pcs.csv, pca_info.txt, map.csv, cluster grids (.csv)
