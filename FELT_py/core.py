"""Gradient-flow segmentation and global merging of free-energy image regions."""
import math
import numpy as np
from .core_separation import CoreSeparation
POLE = -0.267949192431122706472553658494127633  # scipy literal (NOT sqrt(3)-2)

def spline_filter1d_mirror(c):
    c = c.astype(np.float64).copy(); n = len(c)
    if n == 1: return c
    z = POLE
    gain = (1.0 - z) * (1.0 - 1.0 / z)
    c *= gain
    # causal init (mirror)
    z_i = z; z_n_1 = z ** (n - 1)
    c0 = c[0] + z_n_1 * c[n-1]
    for i in range(1, n-1):
        c0 += z_i * (c[i] + z_n_1 * c[n-1-i]); z_i *= z
    c[0] = c0 / (1 - z_n_1 * z_n_1)
    for j in range(1, n): c[j] += z * c[j-1]
    c[n-1] = (z * c[n-2] + c[n-1]) * z / (z * z - 1)
    for j in range(n-2, -1, -1): c[j] = z * (c[j+1] - c[j])
    return c

def weights3(x):
    y = x - math.floor(x)
    z = 1.0 - y
    w = [0.0]*4
    w[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0
    w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
    w[0] = z * z * z / 6.0
    w[3] = 1.0 - w[0] - w[1] - w[2]
    return w

def pyround(x):  # numpy/python round-half-even
    r = math.floor(x + 0.5)
    if (x + 0.5) == r and (r % 2 != 0): r -= 1
    return r

def mirror_coord(cc, n):
    if n == 1: return 0.0
    sz2 = 2*n - 2
    if cc < 0:
        if cc < -sz2: cc = sz2*int(-cc/sz2) + cc
        cc = cc + sz2 if cc < -n + 1 else -cc
    elif cc > n - 1:
        if cc > sz2: cc -= sz2*int(cc/sz2)
        if cc > n - 1: cc = sz2 - cc
    return cc

def mirror_idx(i, n):
    if n == 1: return 0
    sz2 = 2*n - 2
    i = i % sz2
    return i if i < n else sz2 - i

def axis_setup(n_in, n_out):
    zoom = n_in / n_out
    idx = np.zeros((n_out,4), int); w = np.zeros((n_out,4))
    for k in range(n_out):
        cc = ((k + 0.5) * zoom) - 0.5
        cc = mirror_coord(cc, n_in)
        start = math.floor(cc) - 1
        for t in range(4): idx[k,t] = mirror_idx(start+t, n_in)
        w[k] = weights3(cc)
    return idx, w

def rescale3(img, scale):
    h, w = img.shape
    # rescale -> output shape; resize -> zoom factor 1/(in/out); zoom -> round(in*zoom)
    oh0 = max(pyround(scale*h),1); ow0 = max(pyround(scale*w),1)
    oh = int(pyround(h*(1/(h/oh0)))); ow = int(pyround(w*(1/(w/ow0))))
    if oh == h and ow == w and (1/(h/oh0))==1 and (1/(w/ow0))==1:
        return img.copy()
    c = img.astype(np.float64)
    for j in range(w): c[:,j] = spline_filter1d_mirror(c[:,j])
    for i in range(h): c[i,:] = spline_filter1d_mirror(c[i,:])
    iy, wy = axis_setup(h, oh); ix, wx = axis_setup(w, ow)
    out = np.zeros((oh,ow), np.float32)
    for r in range(oh):
        for q in range(ow):
            t = 0.0
            for a in range(4):
                for b in range(4):
                    t += (c[iy[r,a], ix[q,b]] * wy[r,a]) * wx[q,b]
            out[r,q] = np.float32(t)
    np.clip(out, img.min(), img.max(), out=out)
    return out

# ---------- generic helpers (as they will be in MATLAB) ----------
def nb8(r, c, H, W):
    out = []
    for i in (-1,0,1):
        for j in (-1,0,1):
            if i==0 and j==0: continue
            rr, cc = r+i, c+j
            if 0 <= rr < H and 0 <= cc < W: out.append((rr,cc))
    return out

def sk_label(img, background=0, conn=8):
    """connected components of equal-valued non-background pixels; labels in raster (row-major) order"""
    H, W = img.shape; L = np.zeros((H,W), np.int64); n = 0
    offs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)] if conn==8 else [(-1,0),(0,-1),(0,1),(1,0)]
    for r in range(H):
        for c in range(W):
            if img[r,c] == background or L[r,c]: continue
            n += 1; v = img[r,c]; L[r,c] = n; stack = [(r,c)]
            while stack:
                y, x = stack.pop()
                for dy, dx in offs:
                    yy, xx = y+dy, x+dx
                    if 0<=yy<H and 0<=xx<W and not L[yy,xx] and img[yy,xx]==v and img[yy,xx]!=background:
                        L[yy,xx] = n; stack.append((yy,xx))
    return L

def _minmax(img, conn8, fn):
    H, W = img.shape; out = img.copy()
    offs = [(i,j) for i in (-1,0,1) for j in (-1,0,1)] if conn8 else [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
    P = np.pad(img, 1, mode='edge')   # reflect mode == ignore out-of-bounds for min/max
    stack = [P[1+i:1+i+H, 1+j:1+j+W] for i,j in offs]
    return fn(np.stack(stack), axis=0)

def sk_find_boundaries_outer(lab, quirk):
    lab = lab.astype(np.int64)
    b = _minmax(lab, False, np.max) != _minmax(lab, False, np.min)
    bg = lab == 0
    # scipy: separable min filter via double; window min == int64 max -> INT64_MIN (x86)
    INF = np.inf
    inv = lab.astype(np.float64); inv[bg] = INF
    P = np.pad(inv, ((1,1),(0,0)), mode='edge'); v = np.minimum(np.minimum(P[:-2], P[1:-1]), P[2:])
    if quirk: v[v == INF] = -INF   # SciPy int64 erosion overflow on x86, reproduced
    P = np.pad(v, ((0,0),(1,1)), mode='edge'); ero = np.minimum(np.minimum(P[:,:-2], P[:,1:-1]), P[:,2:])
    adj = (_minmax(lab, True, np.max).astype(np.float64) != ero) & ~bg
    return b & (bg | adj)

def np_mean_f32(a):
    """numpy pairwise float32 summation, then float32 division"""
    a = np.asarray(a, np.float32)
    def pw(x):
        n = len(x)
        if n < 8:
            res = np.float32(-0.0)
            for v in x: res = np.float32(res + v)
            return res
        elif n <= 128:
            r = [np.float32(v) for v in x[:8]]
            i = 8
            while i < n - (n % 8):
                for j in range(8): r[j] = np.float32(r[j] + x[i+j])
                i += 8
            res = np.float32(np.float32(np.float32(r[0]+r[1]) + np.float32(r[2]+r[3])) + np.float32(np.float32(r[4]+r[5]) + np.float32(r[6]+r[7])))
            while i < n: res = np.float32(res + x[i]); i += 1
            return res
        else:
            n2 = n // 2; n2 -= n2 % 8
            return np.float32(pw(x[:n2]) + pw(x[n2:]))
    return np.float32(pw(a) / np.float32(len(a)))

def rint(x): return pyround(x)
def round_dec(x, dec): return np.round(x, dec)  # MATLAB: rint(x*10^dec)/10^dec  (checked separately)

def rescale0(img, scale):
    h, w = img.shape
    oh0 = max(pyround(scale*h),1); ow0 = max(pyround(scale*w),1)
    zy = 1/(h/oh0); zx = 1/(w/ow0)
    oh = int(pyround(h*zy)); ow = int(pyround(w*zx))
    if zy == 1 and zx == 1: return img.copy()
    def ax(n_in, n_out):
        z = n_in/n_out; out = []
        for k in range(n_out):
            cc = mirror_coord(((k+0.5)*z)-0.5, n_in)
            out.append(mirror_idx(math.floor(cc+0.5), n_in))
        return out
    iy = ax(h, oh); ix = ax(w, ow)
    return img[np.ix_(iy, ix)].copy()

def dgf(img, mask, d, nt=21, mu=0.05, lam=0.01):
    img0 = img.astype(np.float64); mn, mx = img0.min(), img0.max()
    if mx - mn > 0: img0 = (img0 - mn)/(mx - mn)
    fx = np.diff(img0, n=1, axis=1, append=img0[:,-1:]); fy = np.diff(img0, n=1, axis=0, append=img0[-1:,:])
    ny, nx = img.shape
    q = np.ones((ny,nx)); vx = fx.copy(); vy = fy.copy(); vxn = np.zeros((ny,nx)); vyn = np.zeros((ny,nx))
    for n in range(nt):
        vxn[1:ny-1,1:nx-1] = vx[1:ny-1,1:nx-1] + mu*(vx[1:ny-1,2:nx]+vx[1:ny-1,0:nx-2]+vx[2:ny,1:nx-1]+vx[0:ny-2,1:nx-1]-4*vx[1:ny-1,1:nx-1]) + \
            (mu+lam)*(vx[1:ny-1,2:nx]+vx[1:ny-1,0:nx-2]-2*vx[1:ny-1,1:nx-1]+vy[2:ny,2:nx]-vy[2:ny,1:nx-1]-vy[1:ny-1,2:nx]+vy[1:ny-1,1:nx-1]) + \
                mu*q[1:ny-1,1:nx-1]*(fx[1:ny-1,1:nx-1]-vx[1:ny-1,1:nx-1])
        vyn[1:ny-1,1:nx-1] = vy[1:ny-1,1:nx-1] + mu*(vy[1:ny-1,2:nx]+vy[1:ny-1,0:nx-2]+vy[2:ny,1:nx-1]+vy[0:ny-2,1:nx-1]-4*vy[1:ny-1,1:nx-1]) + \
            (mu+lam)*(vy[2:ny,1:nx-1]+vy[0:ny-2,1:nx-1]-2*vy[1:ny-1,1:nx-1]+vx[2:ny,2:nx]-vx[1:ny-1,2:nx]-vx[2:ny,1:nx-1]+vx[1:ny-1,1:nx-1]) + \
                mu*q[1:ny-1,1:nx-1]*(fy[1:ny-1,1:nx-1]-vy[1:ny-1,1:nx-1])
        vx[1:-1,1:-1] = vxn[1:-1,1:-1]; vy[1:-1,1:-1] = vyn[1:-1,1:-1]
    h, w = ny, nx
    visited = ~mask.copy()
    owner = -np.ones((h,w), int)      # attractor index each pixel flows to
    att_index = {}; att_pts = []
    for y0 in range(h):
        for x0 in range(w):
            if visited[y0,x0]: continue
            xi, yj = x0, y0; path = []
            while True:
                visited[yj,xi] = True
                v1x = vx[yj,xi]; v1y = vy[yj,xi]; nv1 = math.sqrt(v1x*v1x + v1y*v1y)
                if nv1 > 0: v1x = v1x/nv1; v1y = v1y/nv1
                xip = xi + int(rint(v1x)); yjp = yj + int(rint(v1y))
                if xip >= w or yjp >= h: raise IndexError('index out of bounds (same as Python)')
                v2x = vx[yjp % h, xip % w]; v2y = vy[yjp % h, xip % w]; nv2 = math.sqrt(v2x*v2x + v2y*v2y)
                if nv2 > 0: v2x = v2x/nv2; v2y = v2y/nv2
                dot = v1x*v2x + v1y*v2y
                theta = math.nan if (dot > 1 or dot < -1) else math.acos(dot)*180/math.pi
                if theta >= 90 or (xip == xi and yjp == yj) or xip < 0 or xip == w or yjp < 0 or yjp == h:
                    key = (yj, xi)
                    if key not in att_index: att_index[key] = len(att_pts); att_pts.append([yj, xi])
                    a = att_index[key]
                    for (py, px) in path: owner[py, px] = a
                    owner[yj, xi] = a
                    break
                path.append((yj, xi)); xi = xip; yj = yjp
    # grouping (BFS identical to original)
    if not att_pts:
        return np.zeros((h, w), dtype=np.int64), []
    P = np.array(att_pts); na = len(att_pts)
    adj = ((P[:,None,0]-P[None,:,0])**2 + (P[:,None,1]-P[None,:,1])**2) <= d*d
    np.fill_diagonal(adj, False)
    done = np.zeros(na, bool); groups = []; gid = np.zeros(na, int)
    for s in range(na):
        if done[s]: continue
        inds = [s]; ii = 0
        while ii < len(inds):
            for k in np.where(adj[:, inds[ii]])[0]:
                if k not in inds: inds.append(int(k))
            ii += 1
        for k in inds: done[k] = True; gid[k] = len(groups) + 1
        groups.append([att_pts[k] for k in inds])
    seg = np.zeros((h,w), np.int64); m = owner >= 0
    seg[m] = gid[owner[m]]
    return seg, groups

def regionprops_labels(seg):
    labs = np.unique(seg); labs = labs[labs > 0]
    return [(int(l), int((seg==l).sum())) for l in labs]

def mode_smallest(vals):
    v, c = np.unique(np.asarray(vals), return_counts=True)
    return v[np.argmax(c)]

def merge_small_regions(seg, d):
    a_min = max(25, int(d*d/3)); small = [l for l,a in regionprops_labels(seg) if a < a_min]
    if small:
        pass
        new = seg.copy()
        for l in small:
            mk = seg == l
            vals = [v for v in seg[sk_find_boundaries_outer(mk.astype(np.uint8), False)] if v not in small]
            new[mk] = 0 if len(vals) == 0 else mode_smallest(vals)
        seg = sk_label(new)
    return seg

def inner_boundaries(seg):
    b = sk_find_boundaries_outer(seg, True); H, W = seg.shape
    out = np.zeros((H,W), np.int64)
    for r, c in zip(*np.where(b)):
        l0 = seg[r,c]; ll = set(seg[y,x] for y,x in nb8(r,c,H,W)) - {0, l0}
        if ll: out[r,c] = l0
    return out

def merge_local(img, seg, large, n_local, separation=None):
    bi = inner_boundaries(seg); H, W = seg.shape
    cl1 = None; max_area = 0
    for l, a in regionprops_labels(seg):
        if a > max_area and l not in large: max_area = a; cl1 = l
    if cl1 is None: return False, seg, large, n_local
    c1 = seg == cl1
    inds = [l for l in np.unique(seg) if l != 0 and l != cl1]
    for cl2 in inds:
        c2 = seg == cl2; bc = np.zeros((H,W), bool)
        for r, c in zip(*np.where(bi > 0)):
            if seg[r,c] == cl1:
                for y, x in nb8(r,c,H,W):
                    if seg[y,x] == cl2: bc[r,c] = True; bc[y,x] = True
        mu1 = np_mean_f32(img[c1]) if c1.any() else np.nan
        mu2 = np_mean_f32(img[c2]) if c2.any() else np.nan
        mu0 = np_mean_f32(img[bc]) if bc.any() else np.nan
        if mu0 > mu1 or mu0 > mu2:
            if separation is not None and separation.vetoes_merge(c1 & (bi == 0), c2 & (bi == 0)):
                continue
            seg[seg == cl2] = cl1; return True, seg, large, n_local + 1
    large.append(cl1); return True, seg, large, n_local

def merge_single(seg):
    n = 0; H, W = seg.shape
    props = [(l, a, tuple(map(int, np.argwhere(seg == l)[0]))) for l, a in regionprops_labels(seg)]  # coords fixed up front
    for l, a, (r, c) in props:
        if a == 1:
            ll = [seg[y,x] for y,x in nb8(r,c,H,W) if seg[y,x] != 0]
            if not ll: continue
            seg[r,c] = mode_smallest(ll); n += 1
    return seg, n

def merge_coreless(g):
    """A basin that has no core bins (every bin lies on a shared boundary) and borders only one other basin is the edge
    of that basin, not a separate state: merge it into that basin and relabel; repeat until no such basin is left.
    Coreless basins between two or more basins (e.g. a narrow valley) are kept."""
    H, W = g.shape; n = 0
    while True:
        b = inner_boundaries(g) > 0; target = None
        for l in np.unique(g):
            if l <= 0 or np.any((g == l) & ~b): continue
            nbrs = {int(g[y, x]) for r, c in np.argwhere(g == l) for y, x in nb8(r, c, H, W)} - {0, int(l)}
            if len(nbrs) == 1: target = (l, nbrs.pop()); break
        if target is None: return g, n
        g = g.copy(); g[g == target[0]] = target[1]; g = sk_label(g); n += 1


def cmdc(image, size_upsample=1000, threshold=0.5, coreless=True, *,
         xy=None, rows=None, cols=None, core_distance=2.0):
    """Segment a map and return the nine original arrays/groups in the same order.

    For trajectory data, xy contains continuous PC coordinates for in-grid frames;
    rows and cols are their zero-based indices in the input image. Among regions
    eligible by boundary intensity, a pair with resolved core minima stays separate
    when its standardized core distance exceeds core_distance. Map-only calls use
    boundary intensity alone. Set core_distance=None or infinity to disable the
    frame-based check explicitly.
    """
    x = np.abs(image).astype(np.float32); mn, mx = x.min(), x.max()
    img_norm = (x - mn)/(mx - mn) if mx - mn > 0 else x
    supplied = (xy is not None, rows is not None, cols is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("supply xy, rows, and cols together for the core separation check")
    if core_distance is not None and (np.isnan(core_distance) or core_distance < 0):
        raise ValueError("core_distance must be nonnegative, infinity, or None")
    separation = None
    if all(supplied) and core_distance is not None and np.isfinite(core_distance):
        separation = CoreSeparation(img_norm, xy, rows, cols, core_distance)
    h, w = img_norm.shape
    if max(h,w) >= size_upsample: sf = 1
    elif h >= w: sf = round_dec(size_upsample/h, 2)
    else: sf = round_dec(size_upsample/w, 2)
    img_up = rescale3(img_norm, sf); mask = img_up > threshold
    d = max(5, int(round_dec(sf, 0)))
    seg, att = dgf(img_up, mask, d)
    seg = merge_small_regions(seg, d)
    loc = sk_label(rescale0(seg, 1/sf))
    g = loc.copy(); large = []; go = True; nl = 0
    while go: go, g, large, nl = merge_local(img_norm, g, large, nl, separation)
    g, ns = merge_single(g); g = sk_label(g)
    if coreless: g, nc = merge_coreless(g)                         # coreless basins bordering one basin join it
    ts = inner_boundaries(g) > 0; wots = g.copy(); wots[ts] = 0
    ts = sk_label(ts, background=False)
    return img_norm, img_up, mask, seg, att, loc, g, wots, ts
