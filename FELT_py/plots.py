"""Plot FELT segmentation, basin assignments, and free-energy landscapes."""
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import binary_fill_holes
from .fsio import fresh
from .maps import bin_centres

def _n(a): u = np.unique(a); return int((u != 0).sum())

def _ax(inches):
    fig, ax = plt.subplots(figsize=(inches, inches))
    return fig, ax

def _show(ax, img, origin='upper'):
    ax.imshow(np.asarray(img, float), cmap='bwr', interpolation='nearest', origin=origin)

def _labels(ax, seg):
    for l in np.unique(seg):
        if l == 0: continue
        for r, c in np.argwhere(seg == l):
            ax.text(c, r, str(int(l)), fontsize=7, ha='center', va='center', color='k')

def plot_all(res, out_dir, inches=6, origin='upper'):
    """origin='upper': row 0 at the top. origin='lower': row 0 at the bottom,
    so the y axis increases upward like a PCA plot. Display only; the data are unchanged."""
    img, up, mask, seg, att, loc, glob, wots, ts = res
    figs = []
    for data, title in [(img, 'Original Image'), (up, 'Upsampled Image'), (mask, 'Binary Segmentation')]:
        f, a = _ax(inches); _show(a, data, origin); a.set_title(title); figs.append(f)
    f, a = _ax(inches); _show(a, up, origin)
    for l in np.unique(seg):
        if l == 0: continue
        m = binary_fill_holes(seg == l)
        a.contour(m.astype(float), levels=[0.5], colors=[(0, 1, 0)], linewidths=2)
    pts = np.array([p for g in att for p in g]).reshape(-1, 2)
    if len(pts): a.plot(pts[:, 1], pts[:, 0], '.', ms=3, color='k')
    a.set_title(f'{len(att)} Local  Attractors form {_n(seg)} Basins of Attraction'); figs.append(f)
    for data, title in [(loc, f'{_n(loc)} Local Clusters'), (glob, f'{_n(glob)} Global Clusters')]:
        f, a = _ax(inches); _show(a, img, origin); _labels(a, data); a.set_title(title); figs.append(f)
    f, a = _ax(inches); _show(a, img, origin); _labels(a, wots)
    rr, cc = np.nonzero(ts > 0); a.plot(cc, rr, 'x', ms=10, color='tab:green')
    a.set_title(f'{_n(wots)} Global Clusters with {_n(ts)} Transition States'); figs.append(f)
    for k, f in enumerate(figs, 1):
        fresh(f'{out_dir}/felt_fig{k}.png', lambda q: f.savefig(q, dpi=300, bbox_inches='tight')); plt.close(f)

def plot_pca(xy, info, frame_global, frame_ts, out_dir, names=('PC1', 'PC2'), inches=6,
             *, reflect_y=False, ylim=None):
    """PCA figures in PC units: density (lab pcolor style) and frames colored by FELT basin."""
    ex, ey = info['edgesX'], info['edgesY']
    ok = np.isfinite(xy).all(1)
    N, _, _ = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[ex, ey])
    cx, cy = (ex[:-1] + ex[1:]) / 2, (ey[:-1] + ey[1:]) / 2
    # Reflect after binning to preserve membership for points exactly on an edge.
    if reflect_y:
        cy = -cy[::-1]
        N = N[:, ::-1]
        xy = xy[:, :2] * [1, -1]
    f, a = plt.subplots(figsize=(inches * 1.2, inches))
    m = a.pcolormesh(cx, cy, (N / len(xy)).T, cmap='jet', shading='gouraud')
    if ylim is not None:
        a.set_ylim(ylim)
        a.set_facecolor(m.cmap(0.0))
    f.colorbar(m, ax=a, label='Probability per bin')
    a.set_xlabel(names[0]); a.set_ylabel(names[1]); a.set_title(f'PCA density ({len(xy)} frames)')
    fresh(f'{out_dir}/pca_density.png', lambda q: f.savefig(q, dpi=300, bbox_inches='tight')); plt.close(f)

    f, a = plt.subplots(figsize=(inches * 1.2, inches))
    labs = [k for k in np.unique(frame_global) if k > 0]
    cmap = plt.get_cmap('tab10')
    u = (frame_global == 0)
    a.scatter(xy[u, 0], xy[u, 1], s=2, c='lightgray', lw=0, label=f'unassigned ({u.sum()})')
    for i, k in enumerate(labs):
        s = frame_global == k
        a.scatter(xy[s, 0], xy[s, 1], s=2, color=cmap(i % 10), lw=0, label=f'basin {k} ({s.sum()})')
    t = frame_ts == 1
    if t.any(): a.scatter(xy[t, 0], xy[t, 1], s=5, marker='x', color='k', lw=0.4, alpha=0.6, label=f'on transition state ({t.sum()})')
    if ylim is not None:
        a.set_ylim(ylim)
    a.set_xlabel(names[0]); a.set_ylabel(names[1]); a.set_title('Frames colored by FELT basin')
    a.legend(markerscale=4, fontsize=8, frameon=False, loc='best')
    fresh(f'{out_dir}/pca_basins.png', lambda q: f.savefig(q, dpi=300, bbox_inches='tight')); plt.close(f)

KB_KCAL = 0.0019872041   # Boltzmann constant, kcal/(mol K)

def free_energy_grid(info, nframes, shape, T=None):
    """G = -kB T ln P(x) per map cell, P = frames in cell / all frames, shifted so the lowest G is 0.
    T=None gives G in units of kBT; a temperature in K gives kcal/mol. Empty cells are NaN (undefined)."""
    N = np.zeros(shape)
    ok = info['map_row'] > 0
    np.add.at(N, (info['map_row'][ok] - 1, info['map_col'][ok] - 1), 1)
    with np.errstate(divide='ignore'):
        G = -np.log(N / nframes)
    G[N == 0] = np.nan
    G = G - np.nanmin(G)
    return G * (1.0 if T is None else KB_KCAL * T)

def find_saddles(res, G):
    """Discrete saddle for each transition region with a sampled crossing.
    For every pair of 8-neighbouring TS cells that belong to two different global basins, the crossing height is
    the higher G of the two; the saddle is the pair with the lowest crossing height (the lowest pass between the
    basins), and the marked cell is the higher cell of that pair. Barriers measured from it are never negative."""
    g, ts = res[6], res[8]
    H, W = G.shape; out = []
    for t in sorted(v for v in np.unique(ts) if v > 0):
        best = None
        for r, c in zip(*np.nonzero(ts == t)):
            if not np.isfinite(G[r, c]) or g[r, c] == 0: continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < H and 0 <= cc < W and ts[rr, cc] == t and g[rr, cc] not in (0, g[r, c]) \
                            and np.isfinite(G[rr, cc]):
                        h = max(G[r, c], G[rr, cc]); top = (r, c) if G[r, c] >= G[rr, cc] else (rr, cc)
                        if best is None or h < best[0]: best = (h, top, tuple(sorted((int(g[r, c]), int(g[rr, cc])))))
        if best is None:
            warnings.warn(f'TS{t} has no sampled crossing between adjacent basins. '
                          'Omitting its saddle, barrier and representative.', RuntimeWarning)
            continue
        out.append(dict(ts=int(t), row=int(best[1][0]), col=int(best[1][1]), G=float(best[0]), pair=best[2]))
    return out

def plot_free_energy(res, info, nframes, out_dir, reps=None, T=None, xy=None, names=('PC1', 'PC2'), inches=6,
                     cmap='jet', outlines=True, up=12, ts_band=False, *, reflect_y=False, ylim=None):
    """fig8: free energy landscape G = -kB T ln P in PC units, drawn like the lab's pca_all panels
    (MATLAB pcolor + shading interp = bilinear interpolation between cell centres; jet family).
    Plots G with the manuscript's zero (equation 3): G = 0 at the least-populated occupied bin, so the wells are
    negative (blue) and the zero reference is red; unsampled cells are drawn at the zero reference (red) too. Basins: smooth outline + number at the basin minimum. Transition states: one marker
    per sampled crossing at the higher-energy cell of the lowest pass.
    fig9: fig8 plus a marker at the PC1/PC2 of each basin's representative frame.
    reflect_y changes display coordinates only. Resolve ties and return G in the fitted grid."""
    from scipy.ndimage import zoom, gaussian_filter
    import matplotlib.patheffects as pe
    wots, ts = res[7], res[8]
    G = free_energy_grid(info, nframes, wots.shape, T)
    G = G - np.nanmax(G)                                               # equation 3: least-populated occupied bin = 0, wells < 0
    cx = bin_centres(info['edgesX'], info['sf'])
    cy = bin_centres(info['edgesY'], info['sf'])
    if reflect_y:
        cy = -cy
        if xy is not None:
            xy = xy[:, :2] * [1, -1]
    gmin = np.nanmin(G); Gf = np.where(np.isnan(G), 0.0, G)          # unsampled cells at the zero reference
    Gu = zoom(Gf, up, order=1, mode='nearest', grid_mode=False)   # G itself (wells blue, high/unsampled red); bilinear like shading interp
    ext = (cx[0], cx[-1], cy[0], cy[-1])
    ux = zoom(cx, up, order=1)
    uy = zoom(cy, up, order=1)
    uniform = all(np.allclose(np.diff(axis), axis[1] - axis[0]) for axis in (cx, cy) if len(axis) > 1)
    unit = 'k$_B$T' if T is None else f'kcal/mol, T = {T:g} K'
    labs = [k for k in np.unique(wots[np.isfinite(G)]) if k > 0]
    ink, edge = 'white', 'black'                                       # overlay style is the same for every colormap
    halo = [pe.withStroke(linewidth=1.8, foreground=edge)]
    saddles = [(cx[s['col']], cy[s['row']], s['ts']) for s in find_saddles(res, G)]   # lowest pass between basins
    def base(numbers=True, legend_space=False):
        height = inches * .61 if ylim is not None else inches
        f, a = plt.subplots(figsize=(inches * 1.25, height))
        if uniform:
            m = a.imshow(Gu, extent=ext, origin='lower', aspect='auto', cmap=cmap, vmin=gmin, vmax=0,
                         interpolation='bilinear')
        else:
            m = a.pcolormesh(ux, uy, Gu, shading='nearest', cmap=cmap, vmin=gmin, vmax=0)
        if ylim is not None:
            a.set_ylim(ylim)
            a.set_facecolor(m.cmap(m.norm(0.0)))
        elif reflect_y:
            a.set_ylim(cy[-1], cy[0])
        a._fe_mappable = m
        if not legend_space:                                            # fig9 adds its colour bar under the legend
            cb = f.colorbar(m, ax=a); cb.set_label(f'$G$  ({unit})')
        for k in labs:
            if outlines:
                mk = gaussian_filter(zoom((wots == k).astype(float), up, order=1, grid_mode=False), up * 0.35)
                cs = a.contour(ux, uy, mk, levels=[0.5], colors=ink, linewidths=1.05, zorder=3)
                cs.set(path_effects=[pe.withStroke(linewidth=2.3, foreground=edge)])   # white line, black edge
            if not numbers: continue
            sel = np.where(wots == k, G, np.nan); r, c = np.unravel_index(np.nanargmin(sel), G.shape)
            a.text(cx[c], cy[r], str(int(k)), ha='center', va='center', fontsize=12, fontweight='bold',
                   color=ink, path_effects=halo, zorder=5)
        if ts_band and saddles:                                         # TS cells as one soft translucent stripe
            tb = gaussian_filter(zoom((ts > 0).astype(float), up, order=1, grid_mode=False), up * 0.3)
            a.contourf(ux, uy, tb, levels=[0.35, 1.01], colors=[ink], alpha=0.28, zorder=3)
            a.contour(ux, uy, tb, levels=[0.35], colors=[ink], linewidths=0.8, linestyles='--', alpha=0.9, zorder=3)
        for x0, y0, t in saddles:
            a.plot(x0, y0, marker='X', ms=4.5, color=ink, mec=edge, mew=0.5, zorder=5)
            offset = (5, 3)
            if reflect_y:
                offset = (-24, 4 if y0 >= 0 else -12)
            a.annotate(f'TS{t}', (x0, y0), xytext=offset, textcoords='offset points', fontsize=8.5,
                       fontweight='bold', color=ink, path_effects=halo, zorder=6)   # same style as R labels
        a.set_xlabel(names[0]); a.set_ylabel(names[1])
        return f, a
    f, a = base()
    a.set_title(f"Free energy landscape: {len(labs)} basin{'s' * (len(labs) != 1)}, "
                f"{len(saddles)} transition state{'s' * (len(saddles) != 1)}")
    fresh(f'{out_dir}/felt_fig8.png', lambda q: f.savefig(q, dpi=300, bbox_inches='tight')); plt.close(f)
    if reps and xy is not None:
        f, a = base(numbers=False, legend_space=True)                   # R<k> already names basin k
        for r in reps:
            x0, y0 = xy[r['rep_frame'] - 1]
            a.plot(x0, y0, marker='s', ms=5, mfc=ink, mec=edge, mew=0.8, zorder=6)          # solid square
            a.annotate(f"R{r['basin']}", (x0, y0), xytext=(5, 3), textcoords='offset points', fontsize=8.5,
                       fontweight='bold', color=ink, path_effects=halo, zorder=6)
        nb, nt = len(labs), len(saddles)
        a.set_title(f"{nb} Global Cluster{'s' * (nb != 1)} with {nt} Transition State{'s' * (nt != 1)}")
        from matplotlib.lines import Line2D
        hl = [Line2D([], [], color='white', lw=1.05, path_effects=[pe.withStroke(linewidth=2.3, foreground='black')],
                     label='Global cluster'),
              Line2D([], [], ls='none', marker='s', ms=5, mfc='white', mec='black', mew=0.8, label='Representative\nframe'),
              Line2D([], [], ls='none', marker='X', ms=5.5, mfc='white', mec='black', mew=0.5, label='Transition state')]
        leg = a.legend(handles=hl, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=False,
                       fontsize=8.5, handlelength=1.6, labelspacing=0.8)
        f.canvas.draw()                                                 # colour bar fills the space under the legend
        lb = leg.get_window_extent().transformed(f.transFigure.inverted()); ap = a.get_position()
        cax = f.add_axes([ap.x1 + 0.025, ap.y0, 0.028, (lb.y0 - 0.035) - ap.y0])
        cb = f.colorbar(a._fe_mappable, cax=cax); cb.set_label(f'$G$  ({unit})')
        a.text(0.5, 1.12 if ylim is not None else 1.075, 'Free Energy Landscape', transform=a.transAxes, ha='center', va='bottom',
               fontsize=13, fontweight='bold')                       # centred over the plot, above the subtitle
        fresh(f'{out_dir}/felt_fig9.png', lambda q: f.savefig(q, dpi=300, bbox_inches='tight')); plt.close(f)
    return G
