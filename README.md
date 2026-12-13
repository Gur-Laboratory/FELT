# FELT

FELT clusters molecular dynamics trajectories into conformational basins and identifies transition regions on two-dimensional free-energy maps. With projected frame coordinates, FELT uses the separation between resolved basin cores to decide whether neighboring regions should merge.

## Install and test

Use Python 3.10 or newer. The GitHub release includes the [PR65 trajectory](tests/PR65/PR65.dcd) and [topology](tests/PR65/H3.psf). From the repository root, install the dependencies and run the two PR65 tests.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p test_felt.py -k pr65 -v
```

## Reproduce the PR65 analysis

The [PR65 example](tests/PR65/README.md) combines three trajectories of the 37-atom ligand ATUX-8385 bound to PR65. The combined file contains 21,123 frames in H1, H2 and H3 order. Run the following command to regenerate the figures, tables and representative structures.

```bash
python manuscript_runs/run_pr65.py --data-dir tests/PR65
```

The manuscript grid has 30 × 30 bins with two padding bins on each side. FELT identifies three basins and one sampled crossing. Compare the output in `felt_outputs/PR65_fixed/` with the [saved landscape](tests/PR65/results/felt_fig9.png) and [reference results](tests/PR65/results/).

Add `--grid auto` to use the automatic 32 × 29 grid or `--out-dir PATH` to choose a different output directory. The [segment index](tests/PR65/segments.csv) maps combined frames to their original trajectories using zero-based, inclusive frame ranges.

## Analyze your own trajectories

In [run_felt.py](run_felt.py), set `dcd_files` to your DCD paths in the order you want them analyzed. Use `align = "first"` to fit frames to the first frame, or keep `align = "none"` for previously aligned trajectories. The template selects a grid automatically. The default output directory is `felt_outputs/my_system/`.

Atom numbers start at 1. Source frame numbers start at 0 and include both endpoints. For example, `("run.dcd", 100, 199)` selects 100 frames. Use `None` as the last frame to read through the end. FELT raises an error for out-of-range indices or reversed ranges.

```bash
python run_felt.py
```

From Python, use `run_dcd` for DCDs, `run_frames` for projected coordinates, or `run_map` for an existing map CSV. All three functions are in [FELT_py/pipeline.py](FELT_py/pipeline.py). Map-only runs use boundary energy to merge basins because the map contains no within-bin frame coordinates. For a boundary-only comparison using the same trajectory or projected frames, pass `core_distance=None`.

## Outputs

- `frames.csv` gives the basin and transition-state assignment for each projected frame.
- `map.csv` and the cluster grids record the map and its segmentation. `map_info.txt` records the grid and clustering settings.
- `felt_fig1.png` through `felt_fig7.png` show the map, segmentation, clusters, and transition regions. Frame-based runs also produce `felt_fig8.png` for the free-energy landscape.
- DCD analyses write `representatives.csv`, `transition_states_summary.csv`, and frame lists under `basin/` and `TS/`. When representative frames are available, `felt_fig9.png` marks them on the landscape. Supply a matching PSF or PDB topology to export the representative structures as PDB files.

A crossing requires two occupied neighboring cells in different basins within the same transition region. FELT chooses the pair with the lowest maximum free energy and measures each barrier from the corresponding basin minimum. If a region has no sampled crossing, FELT warns, retains the region in the grid and frame labels, and omits its saddle marker, summary row and representative. The other regions keep their original IDs.

Use a separate output directory for each analysis you want to keep. On a DCD rerun, FELT replaces the previous results and removes generated frame lists and structures from obsolete numbered basin and transition-state folders.

## Basin merging

1. **Check the shared boundary.** A neighboring pair is eligible when the mean normalized −G intensity of the shared boundary bins exceeds the mean intensity in either region. The boundary includes bins on both sides. Each bin contributes equally to these means.
2. **Locate a minimum in each core.** Remove interbasin boundary bins from each region. A core has a resolved minimum if an occupied bin and its eight neighbors all belong to the occupied core, and the central bin has free energy at most that of every neighbor and strictly below at least one. If either core lacks such a minimum, the eligible pair merges.
3. **Compare the core ensembles.** Compute the mean PC1–PC2 position and sample covariance of all frames in each core. With Δ equal to the difference between the two means and S equal to the arithmetic mean of the two covariance matrices, the squared distance is `D² = Δᵀ S⁺ Δ`. The cores remain separate when `D > 2`. At `D = 2` the eligible pair merges. After a merge, the next decision uses the updated regions and boundaries.

The code standardizes the two PCs across in-grid frames before accumulating moments. This makes the check insensitive to PC units and sign for a fixed grid membership. It treats eigenvalues of S at or below `max(1, largest eigenvalue) × 10⁻¹²` as zero. A mean difference above `10⁻⁷` along any such eigenvector gives infinite separation. Other zero-variance directions contribute zero.

## Automatic grid

For each PC, `q = sample SD / 95th percentile of |PC − median(PC)|`. For M finite projected frames, set `K = 65 log₂(M)`. The PC1 and PC2 bin counts are `√(K q₁/q₂)` and `√(K q₂/q₁)`, respectively, rounded half-up to at least one bin. Edges span the full data range. Explicit edges take precedence. The Python pipeline functions use 30 bins per axis by default. Pass `gs="auto"` to request the automatic rule.

## Reference

[FELT preprint on bioRxiv, version 1](https://www.biorxiv.org/content/10.64898/2026.11.25.769211v1) · DOI `10.64898/2026.11.25.769211`

## Terms of use

See [COPYRIGHT](COPYRIGHT) for the limited permission to run the software, adjust documented settings and publish analysis results.
