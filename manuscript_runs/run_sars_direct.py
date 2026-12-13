"""Reproduce the spike manuscript analysis by fitting PCA to the MD trajectories."""

import argparse
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from FELT_py.dcd import read_dcd
from FELT_py.pca import pca_from_dcds
from FELT_py.pipeline import run_frames
from FELT_py.fsio import fresh
from FELT_py.plots import plot_all, plot_free_energy, plot_pca
from FELT_py.reps import (
    representatives, transition_state_reps, write_representatives, write_transition_states,
)
from FELT_py.topology import read_topology


# First and last frame numbers are zero-based and inclusive.
# The selections preserve the frame order and sampling weights of the archived input.
MD_SLICES = (
    ("U_up_set1_chB_ca",       2, 9001),
    ("U_up_set2_chB_ca",     233, 9232),
    ("U_up_set3_chB_ca",       0, 8999),
    ("D_down_set1_ca",         1, 9000),
    ("D_down_set2_ca",         1, 9000),
    ("D_down_set3_ca",         1, 9000),
    ("U_up_set1_smd_chB_ca",   1, 6000),
    ("U_up_set2_smd_chB_ca",   1, 5941),
    ("U_up_set3_smd_chB_ca",   1, 6000),
    ("D_down_set1_smd_chB_ca", 1, 10000),
    ("D_down_set2_smd_chB_ca", 1, 10000),
    ("D_down_set3_smd_chB_ca", 2, 10001),
)
REFERENCES = ("chb_crystal", 0, 1)   # Open and closed structures, respectively.
FIGURE3_YLIM = (-100, 160)
AXIS_NAMES = ("PC1 (Å)", "PC2 (Å)")


def input_slices(data_dir):
    """Keep the two reference structures outside the MD fit in both layouts."""
    if (data_dir / "SARS.dcd").is_file():
        return (("SARS", 0, 101940), ("SARS", 101941, 101942))
    return (*MD_SLICES, REFERENCES)


def project_spike(data_dir):
    """Fit both axes on MD alone and project the two crystal structures afterward."""
    slices = input_slices(data_dir)
    md = [(data_dir / f"{name}.dcd", a, b) for name, a, b in slices[:-1]]
    scores, fit = pca_from_dcds(md, align="none", fix_sign=True)
    n_md, n_coords = fit["coords"].shape
    if (n_md, n_coords) != (101941, 3 * 466):
        raise ValueError(f"Expected 101941 MD frames of 466 Cα atoms, got {n_md} × {n_coords} coordinates")

    # For mean-centered X and scores Xv, X.T @ (Xv) = n_md * eigenvalue * v.
    # This recovers the signed loadings from the package's PCA result.
    axes = (fit["coords"].T @ scores) / (n_md * fit["eigenvalues"][:2])
    name, a, b = slices[-1]
    refs = read_dcd(data_dir / f"{name}.dcd", first=a, last=b)
    if refs.shape != (2, n_coords):
        raise ValueError("Expected two reference structures with the same atoms as the MD trajectories")
    xy = np.vstack((scores, (refs - fit["coords_offset"]) @ axes))
    return xy, dict(axes=axes, center=fit["coords_offset"], eigenvalues=fit["eigenvalues"],
                    var_explained=fit["var_explained"])


def plot_figure3a(out, info, energy, cores, references, labels):
    """Reproduce the fixed-grid spike panel and population bars of Figure 3a."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from scipy.ndimage import gaussian_filter, zoom

    # Reflect the existing cells and coordinates together, after fitting and clustering.
    ex, ey = info["edgesX"], -info["edgesY"][::-1]
    x, y = (ex[:-1] + ex[1:]) / 2, (ey[:-1] + ey[1:]) / 2
    energy, cores = energy[::-1], cores[::-1]
    ink = "#172f3e"
    fine = 12
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8.3,
                         "axes.linewidth": 0.55, "axes.edgecolor": "#52636c",
                         "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": "#52636c", "ytick.color": "#52636c"}):
        fig = plt.figure(figsize=(6.6, 2.85), facecolor="white")
        fig.text(.085, .915, "a   SARS-CoV-2 spike", fontsize=10.1, weight="bold")
        ax = fig.add_axes([.085, .275, .410, .575])
        bars = fig.add_axes([.641, .275, .328, .575])
        surface = zoom(np.nan_to_num(energy), fine, order=1, mode="nearest")
        image = ax.imshow(surface, origin="lower", extent=(x[0], x[-1], y[0], y[-1]),
                          aspect="auto", cmap="jet", vmin=np.nanmin(energy), vmax=0,
                          interpolation="bilinear")
        ax.set_facecolor(image.cmap(1.0))
        ux = np.linspace(x[0], x[-1], surface.shape[1])
        uy = np.linspace(y[0], y[-1], surface.shape[0])
        halo = [patheffects.withStroke(linewidth=1.7, foreground=ink)]
        for basin in np.unique(cores[cores > 0]):
            mask = cores == basin
            outline = gaussian_filter(zoom(mask.astype(float), fine, order=1), fine * .35)
            line = ax.contour(ux, uy, outline, levels=[.5], colors="white", linewidths=.75)
            line.set(path_effects=halo)
            row, col = np.unravel_index(np.nanargmin(np.where(mask, energy, np.nan)), energy.shape)
            ax.text(x[col], y[row], str(basin), ha="center", va="center", color="white",
                    fontsize=7.6, weight="bold", path_effects=halo)
        for (pc1, pc2), marker, label in zip(references[::-1], ("v", "^"),
                                             ("Closed reference", "Open reference")):
            ax.plot(pc1, -pc2, marker=marker, mfc="white", mec=ink, mew=.65, ms=4.4,
                    ls="none", label=label)
        ax.set(xlabel=AXIS_NAMES[0], ylabel=AXIS_NAMES[1], xticks=[-150, -50, 50, 150],
               yticks=[-50, 0, 50, 100, 150], ylim=FIGURE3_YLIM)
        scale = fig.colorbar(image, cax=fig.add_axes([.507, .275, .012, .575]),
                             ticks=[int(np.ceil(image.norm.vmin)), -3, 0])
        scale.set_label(r"$G$ ($k_{\mathrm{B}}T$)", labelpad=2)
        scale.ax.tick_params(labelsize=7, length=2, pad=2)

        counts = np.bincount(labels)
        heights = 100 * np.r_[counts[1:], counts[0]] / counts.sum()
        ticks = np.arange(len(heights))
        bars.bar(ticks, heights, width=.64, color=["#39657d"] * (len(ticks) - 1) + ["#8c9ca4"], zorder=3)
        bars.set(xticks=ticks, xticklabels=[str(i) for i in ticks[1:]] + ["U"], xlabel="Basin",
                 ylabel="Input records (%)", ylim=(0, 69), yticks=[0, 20, 40, 60])
        bars.grid(axis="y", lw=.5, color="#e3e9ec")
        bars.spines[["right", "top"]].set_visible(False)
        for tick, height in zip(ticks, heights):
            bars.text(tick, height + 1.23, f"{height:.1f}", ha="center", fontsize=7)
        fig.legend(loc="center left", bbox_to_anchor=(.076, .048), frameon=False, ncols=2,
                   handletextpad=.35, columnspacing=1.4, fontsize=8)
        fresh(out / "figure3a.png", lambda path: fig.savefig(path, dpi=450))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=CODE / "data" / "SARS",
                        help="Directory containing the spike DCDs and sars.psf")
    parser.add_argument("--out-dir", type=Path, help="Destination for the results")
    parser.add_argument("--grid", choices=("fixed", "auto"), default="fixed",
                        help="Use the manuscript's fixed edges (default) or the automatic grid rule")
    args = parser.parse_args()
    out = args.out_dir or CODE / "felt_outputs" / f"SARS_direct_{args.grid}"
    run_spike(args.data_dir, out, args.grid)


def run_spike(data_dir, out, grid="fixed"):
    topo = read_topology(data_dir / "sars.psf")
    if len(topo) != 466:
        raise ValueError("Expected a spike topology containing the 466 selected Cα atoms")
    slices = input_slices(data_dir)
    lengths = [b - a + 1 for _, a, b in slices]
    first = [a for _, a, _ in slices]
    files = [str(data_dir / f"{name}.dcd") for name, _, _ in slices]
    sources = np.repeat([name for name, _, _ in slices], lengths)

    xy, fit = project_spike(data_dir)
    edges = ((np.arange(-180., 221., 10.), np.arange(-105., 166., 10.))
             if grid == "fixed" else None)
    ref_name, opened, closed = slices[-1]
    settings = ("PCA fit      : 101941 MD records, 466 C-alpha atoms, no additional alignment\n"
                "PC signs     : largest absolute loading positive, both axes\n"
                "display      : PC1 and -PC2 as in Figure 3a. CSVs and PCA fit use fitted PC2.\n"
                f"references   : {ref_name}.dcd frames {opened} (open), {closed} (closed), projected after PCA fit\n"
                "input slices : zero-based first and last frame (inclusive)\n")
    settings += "".join(f"  {name}.dcd {a} {b}\n" for name, a, b in slices)
    res, lab = run_frames(xy, str(out), "Direct spike MD PCA with projected crystal references",
                          gs="auto", edges=edges, sf=0, size_upsample=1000, threshold=0.5,
                          source=sources, names=("PC1", "PC2"), extra_info=settings, figures=False)
    np.savez_compressed(out / "pca_fit.npz", **fit)

    # Reload coordinates for structure selection after releasing the centered PCA matrix.
    coords = np.empty((len(xy), 466 * 3))
    start = 0
    for path, (_, a, b), length in zip(files, slices, lengths):
        coords[start:start + length] = read_dcd(path, first=a, last=b)
        start += length
    reps = representatives(coords, lab["global_"], lab["ts"], nframes_per_file=lengths,
                           files=files, first_frame=first)
    write_representatives(reps, str(out), topo)
    # Figure 3a shows -PC2. Keep all numerical outputs in fitted coordinates.
    plot_all(res, out, origin="upper")
    ylim = FIGURE3_YLIM if grid == "fixed" else None
    plot_pca(xy, lab["info"], lab["global_"], lab["ts"], out, AXIS_NAMES, reflect_y=True, ylim=ylim)
    energy = plot_free_energy(res, lab["info"], len(xy), out, reps, None, xy, AXIS_NAMES,
                              reflect_y=True, ylim=ylim)
    if grid == "fixed":
        plot_figure3a(out, lab["info"], energy, res[7], xy[-2:], lab["global_"])
    crossings = transition_state_reps(coords, None, lab["info"], res, len(xy), lengths, files, first)
    write_transition_states(crossings, str(out), topology=topo)
    return res, lab


if __name__ == "__main__":
    main()
