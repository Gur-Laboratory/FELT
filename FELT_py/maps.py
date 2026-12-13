"""Free energy map from per-frame coordinates, lab recipe plot_kt.m (MATLAB histcounts2 bins)."""
import math
import numpy as np


def binpicker(xmin, xmax, nbins):
    """MATLAB histcounts 'nice' edges for a fixed number of bins (matlab.internal.math.binpicker)."""
    raw = (xmax - xmin) / nbins
    xscale = max(abs(xmin), abs(xmax))
    raw = max(raw, np.spacing(xscale))
    if not (xmax - xmin) > max(math.sqrt(np.spacing(xscale)), np.finfo(float).tiny):
        raise ValueError('degenerate data range')
    p = 10.0 ** math.floor(math.log10(raw))
    bw = p * math.floor(raw / p)
    left = max(min(bw * math.floor(xmin / bw), xmin), -np.finfo(float).max)
    if nbins > 1:
        ll = (xmax - left) / nbins
        ul = (xmax - left) / (nbins - 1)
        p10 = 10.0 ** math.floor(math.log10(ul - ll))
        bw = p10 * math.ceil(ll / p10)
    right = max(left + nbins * bw, xmax)
    return np.concatenate([[left], left + np.arange(1, nbins) * bw, [right]])


def _bin_index(v, edges):
    """1-based bin like histcounts: [e_k, e_k+1), last bin closed; 0 = outside / NaN."""
    b = np.searchsorted(edges, v, side='right')
    b[v == edges[-1]] = len(edges) - 1
    b[(v < edges[0]) | (v > edges[-1]) | ~np.isfinite(v)] = 0
    return b


def grid_bins(xy, gs):
    """bins per axis from gs: a number (gs x gs), a pair (nx, ny), or 'scott' = 2D Scott rule with square bins (Scott 1979,
    Biometrika 66:605; Scott 1992, Multivariate Density Estimation): one bin width h = 3.5 * sqrt(sd1 * sd2) * n^(-1/4) for
    both axes (PC1 and PC2 share units), bins = ceil(range_k / h). Returns (nx, ny, text describing the rule).
    'auto' = automatic bin counts: q_k = SD(PC_k) / 95th percentile of |PC_k - median|, K = 65*log2(n),
    bins = round(sqrt(K*q1/q2)) x round(sqrt(K*q2/q1)), edges spanning the data as for a number."""
    if isinstance(gs, str) and gs.lower() == 'auto':
        n = len(xy)
        if n < 2:
            raise ValueError("Automatic grid selection needs at least two finite pairs of PC coordinates.")
        axes = (xy[:, 0], xy[:, 1])
        widths = np.array([np.percentile(np.abs(axis - np.median(axis)), 95) for axis in axes])
        if np.any(widths == 0):
            raise ValueError("Automatic grid selection needs a positive 95th-percentile deviation on both PCs. "
                             "Supply explicit bin edges for this projection.")
        q = np.array([axis.std(ddof=1) for axis in axes]) / widths
        if not np.all(np.isfinite(q) & (q > 0)):
            raise ValueError("The normalized PC spread is undefined. Supply explicit bin edges.")
        K = 65 * np.log2(n)
        nx = max(1, int(np.floor(np.sqrt(K * q[0] / q[1]) + 0.5))); ny = max(1, int(np.floor(np.sqrt(K * q[1] / q[0]) + 0.5)))
        return nx, ny, (f'automatic (n = {n}; K = 65*log2(n) = {K:.0f} bins in total; q = sd / 95th percentile of |PC - median| '
                        f'= {q[0]:.3f} x {q[1]:.3f}; bins = round(sqrt(K*q1/q2)) x round(sqrt(K*q2/q1)) = {nx} x {ny})')
    if isinstance(gs, str):
        if gs.lower() != 'scott': raise ValueError(f"gs must be a number, a pair (nx, ny), 'auto' or 'scott', not {gs!r}")
        n = len(xy); sd = xy.std(0, ddof=1); rng = xy.max(0) - xy.min(0)
        h = scott_width(xy); nb = np.maximum(1, np.ceil(rng / h)).astype(int)
        return int(nb[0]), int(nb[1]), (f'2D Scott rule, square bins (n = {n}, sd = {sd[0]:.4g} x {sd[1]:.4g}, '
                                        f'bin width 3.5*sqrt(sd1*sd2)*n^(-1/4) = {h:.4g} on both axes)')
    if np.ndim(gs) == 1:
        nx, ny = (int(v) for v in gs); return nx, ny, f'{nx} x {ny} bins (given)'
    return int(gs), int(gs), f'{int(gs)} x {int(gs)} bins (given)'


def scott_width(xy):
    """one bin width for both axes: 3.5 * sqrt(sd1 * sd2) * n^(-1/4) (2D Scott rule with square bins)"""
    sd = xy.std(0, ddof=1); return float(3.5 * np.sqrt(sd[0] * sd[1]) * len(xy) ** (-0.25))


def scott_edges(xy):
    """square bins of the Scott width, centered on the data range of each axis"""
    h = scott_width(xy); out = []
    for k in (0, 1):
        lo, hi = xy[:, k].min(), xy[:, k].max(); nb = max(1, int(np.ceil((hi - lo) / h)))
        out.append(lo - (nb * h - (hi - lo)) / 2 + h * np.arange(nb + 1))
    return out[0], out[1]


def bin_centres(edges, padding):
    """Use actual bin midpoints and extend each end at its adjacent bin width."""
    widths = np.diff(edges)
    centres = edges[:-1] + widths / 2
    steps = np.arange(1, padding + 1)
    return np.concatenate((centres[0] - widths[0] * steps[::-1], centres,
                           centres[-1] + widths[-1] * steps))


def map_from_frames(xy, gs=30, sf=2, edges=None):
    """Returns the map (rows = y bins bottom-first, like nn1_pad') and info.
    Default: gs x gs bins spanning the data (MATLAB histcounts2 edges) plus an sf-bin empty border.
    edges=(edgesX, edgesY): use these bin edges instead (e.g. the SARS 10-unit grid); gs is then ignored."""
    x, y = xy[:, 0], xy[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    if edges is None:
        gx, gy, rule = grid_bins(np.column_stack([x[ok], y[ok]]), gs)
        if isinstance(gs, str) and gs.lower() == 'scott': ex, ey = scott_edges(np.column_stack([x[ok], y[ok]]))   # exact Scott widths
        else: ex = binpicker(x[ok].min(), x[ok].max(), gx); ey = binpicker(y[ok].min(), y[ok].max(), gy)
    else:
        rule = 'fixed bin edges (given)'
        ex, ey = (np.asarray(e, dtype=float) for e in edges)
        for axis in (ex, ey):
            if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                    or np.any(np.diff(axis) <= 0)):
                raise ValueError('Each axis needs at least two finite, strictly increasing bin edges')
        out = ok & ((x < ex[0]) | (x > ex[-1]) | (y < ey[0]) | (y > ey[-1]))
        if out.any():
            raise ValueError(
                f'{int(out.sum())} frames fall outside the given bin edges')
    nx, ny = len(ex) - 1, len(ey) - 1
    N, _, _ = np.histogram2d(x[ok], y[ok], bins=[ex, ey])
    with np.errstate(divide='ignore'):
        nn = np.log(N / len(xy))
    z = nn < -1e10
    nn[z] = 0
    nn[z] = nn.min()
    nn = nn - nn.min()
    P = np.zeros((nx + 2 * sf, ny + 2 * sf))
    P[sf:sf + nx, sf:sf + ny] = nn
    bx, by = _bin_index(x, ex), _bin_index(y, ey)
    row = np.where((bx > 0) & (by > 0), by + sf, 0)
    col = np.where((bx > 0) & (by > 0), bx + sf, 0)
    return P.T, dict(edgesX=ex, edgesY=ey, binX=bx, binY=by, map_row=row, map_col=col, gs=gs if edges is None else None, sf=sf,
                     grid_rule=rule)
