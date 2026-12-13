# PR65 ligand concatenated trajectory

[PR65.dcd](PR65.dcd) combines the manuscript inputs for this system. [H3.psf](H3.psf) gives the atom order. [segments.csv](segments.csv) maps the combined frames to the original files using zero-based, inclusive ranges.

The DCD contains all 21,123 frames from H1, H2 and H3 in that order, with 7,041 frames per trajectory. The 37 ATUX-8385 atoms are already aligned to PR65. FELT fits PCA to the combined coordinates without further alignment, then adds two padding bins per side to the 30 × 30 grid.

After [installing the dependencies](../../README.md#install-and-test), run the test from the repository root.

```bash
python -m unittest discover -s tests -p test_felt.py -k test_pr65_trajectory -v
```

The test uses a temporary directory. To save all figures, tables and structures in `felt_outputs/PR65_fixed/`, run the manuscript script.

```bash
python manuscript_runs/run_pr65.py --data-dir tests/PR65
```

## Saved results

![PR65 ligand free-energy landscape with representative frames and sampled crossings](results/felt_fig9.png)

The [results folder](results/) contains the fixed-grid run. See the [frame assignments](results/frames.csv), [basin representatives](results/representatives.csv), [representative structures](results/representatives.pdb) and [crossing summary](results/transition_states_summary.csv). The [basin](results/basin/) and [transition-state](results/TS/) folders contain individual structures and frame lists.

| Assignment | Frames | Representative frame (1-based) | Combined VMD frame (0-based) |
| --- | ---: | ---: | ---: |
| Unassigned (0) | 1,862 | — | — |
| Basin 1 | 2,535 | 2,936 | 2,935 |
| Basin 2 | 12,282 | 10,754 | 10,753 |
| Basin 3 | 4,444 | 19,268 | 19,267 |

| Sampled crossing | Representative frame (1-based) | Combined VMD frame (0-based) |
| --- | ---: | ---: |
| TS1 | 2,745 | 2,744 |
