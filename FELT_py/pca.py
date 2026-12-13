"""Alignment (Kabsch) and PCA, lab recipe (dcd_process_mg_final_atux_b2.m)."""
import numpy as np
from .dcd import read_dcd, trajectory_specs

def align_frames(X, ref_frame=0):
    """Least-squares rigid fit (translation + rotation, no scaling) of every frame onto one frame."""
    n = X.shape[1] // 3
    F = X.reshape(len(X), n, 3)
    ref = F[ref_frame]; rc = ref.mean(0); Rc = ref - rc
    out = np.empty_like(F)
    for i, P in enumerate(F):
        Pc = P - P.mean(0)
        U, _, Vt = np.linalg.svd(Pc.T @ Rc)
        d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
        R = Vt.T @ np.diag([1, 1, d]) @ U.T
        out[i] = Pc @ R.T + rc
    return out.reshape(X.shape)

def pca_from_dcds(dcd_files, atoms=None, npc=2, align='first', fix_sign=True, sign_reference=None):
    """Stack frames in the order given, (align), mean-center, eigendecompose the covariance.
    Returns pcs (frames x npc) and info. fix_sign: largest-|component| of each eigenvector > 0.
    sign_reference: optional frames x npc array (e.g. a lab's earlier PCs); each PC is flipped to
    correlate positively with it. Use this only to reproduce an existing result exactly."""
    # each entry: 'file.dcd' (all frames) or ('file.dcd', first, last) with 0-based frames, last included
    specs = trajectory_specs(dcd_files)
    parts_len = [len(read_dcd(f, atoms, first=a, last=b)) for f, a, b in specs]
    tot = None; i = 0
    for (f, a, b), length in zip(specs, parts_len):  # copy one DCD at a time
        X = read_dcd(f, atoms, first=a, last=b)
        if len(X) != length:
            raise ValueError(f'{f}: frame count changed while reading the trajectories')
        if tot is None: tot = np.empty((sum(parts_len), X.shape[1]))
        tot[i:i + len(X)] = X; i += len(X); del X
    if align == 'first':
        tot = align_frames(tot, 0)
    elif align != 'none':
        raise ValueError("align must be 'first' or 'none'")
    mu = tot.mean(0)
    tot -= mu                                   # centred in place (tm = t - mean(t))
    R = tot.T @ tot / len(tot)
    w, V = np.linalg.eigh(R)
    o = np.argsort(w)[::-1]; w = w[o]; V = V[:, o]
    if fix_sign:
        s = np.sign(V[np.argmax(np.abs(V), 0), np.arange(V.shape[1])]); s[s == 0] = 1; V = V * s
    pcs = tot @ V[:, :npc]                      # same as (V' * tm')' rows 1..npc
    if sign_reference is not None:
        ref = np.asarray(sign_reference)[:, :npc]
        for k in range(npc):
            if pcs[:, k] @ ref[:, k] < 0: pcs[:, k] *= -1
    info = dict(files=[s[0] for s in specs], first_frame=[s[1] for s in specs], nframes_per_file=parts_len,
                source=np.repeat(np.arange(len(parts_len)), parts_len),
                eigenvalues=w, var_explained=100 * w / w.sum(), align=align,
                fix_sign='reference' if sign_reference is not None else fix_sign, coords=tot, coords_offset=mu)   # coords are centred; add coords_offset for absolute positions
    return pcs, info
