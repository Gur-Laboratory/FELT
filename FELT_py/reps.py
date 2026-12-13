"""Representative conformation of each basin: the frame closest (lowest RMSD) to the basin's average structure."""
import os, csv
from pathlib import Path
import numpy as np
from .fsio import fresh
from .maps import bin_centres
from .topology import atom_line

def _fit(P, ref):
    """Rigidly superpose P (n x 3) onto ref (n x 3): translation + rotation (Kabsch), no scaling."""
    Pc = P - P.mean(0); Rc = ref - ref.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Rc)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    return Pc @ (Vt.T @ np.diag([1, 1, d]) @ U.T).T + ref.mean(0)

def _fit_all(F, ref, chunk=5000):
    """Superpose every frame of F (m x n x 3) onto ref (batched Kabsch, in chunks to bound memory).
    Returns the RMSD of each superposed frame to ref and the mean of the superposed frames."""
    rc = ref.mean(0); Rc = ref - rc
    rmsd = np.empty(len(F)); total = np.zeros_like(ref, dtype=float)
    for s in range(0, len(F), chunk):
        C = F[s:s + chunk] - F[s:s + chunk].mean(1, keepdims=True)
        U, _, Vt = np.linalg.svd(np.einsum('mni,nj->mij', C, Rc))
        D = np.ones((len(C), 3)); D[:, 2] = np.sign(np.linalg.det(U @ Vt))
        Rot = np.einsum('mji,mj,mkj->mik', Vt, D, U)       # Vt' diag(d) U' per frame
        A = np.einsum('mnj,mij->mni', C, Rot) + rc          # new array: never written over its input
        rmsd[s:s + chunk] = np.sqrt(((A - ref) ** 2).sum(2).mean(1)); total += A.sum(0)
    return rmsd, total / len(F)

def basin_average(F, tol=1e-6, max_iter=50):
    """Average structure of frames F (m x n x 3): superpose all frames on the current average, re-average,
    repeat until the average moves less than tol (A RMSD). Starts from the first frame."""
    avg = F[0]
    for _ in range(max_iter):
        _, new = _fit_all(F, avg); new = _fit(new, avg)
        moved = np.sqrt(((new - avg) ** 2).sum(1).mean()); avg = new
        if moved < tol: break
    rmsd, _ = _fit_all(F, avg)
    return avg, rmsd                                       # average, RMSD of every frame to it

def representatives(X, frame_global, frame_ts, source=None, nframes_per_file=None, files=None, first_frame=None, offset=None):
    """offset: the average structure (per coordinate) that was subtracted from X in the PCA. It is not a rigid
    shift, so it is added back to every basin frame before any superposition or RMSD."""
    """X: frames x 3N coordinates (as read from the DCDs). Returns one dict per basin."""
    n = X.shape[1] // 3; F = X.reshape(len(X), n, 3); out = []
    off = 0 if offset is None else np.asarray(offset).reshape(n, 3)
    starts = np.cumsum([0] + list(nframes_per_file or [len(X)]))
    first = list(first_frame or [0] * (len(starts) - 1))     # frame offset of each block inside its DCD
    for k in sorted(v for v in np.unique(frame_global) if v > 0):
        idx = np.where((frame_global == k) & (frame_ts != 1))[0]        # core frames: in basin k, not on TS cells
        if len(idx) == 0: idx = np.where(frame_global == k)[0]
        avg, rmsd = basin_average(F[idx] + off)                     # real structures, not deviations
        j = int(np.argmin(rmsd)); fr = int(idx[j]); fi = int(np.searchsorted(starts, fr, side='right') - 1)
        out.append(dict(basin=int(k), frames_in_basin=int((frame_global == k).sum()), core_frames=len(idx),
                        rep_frame=fr + 1, source=(files[fi] if files else ''), frame_in_source_vmd=fr - int(starts[fi]) + first[fi],
                        rmsd_to_average=float(rmsd[j]), mean_rmsd_in_basin=float(rmsd.mean()), coords=F[fr] + off,
                        members=np.where(frame_global == k)[0], core=set(idx.tolist()), rmsd_core=dict(zip(idx.tolist(), rmsd.tolist())),
                        starts=starts, first=first, files=list(files or [''])))
    return out

NO_TOPOLOGY = ('no topology given: basin and TS PDBs not written (a DCD has no atom or residue names). '
               'Open a structure in VMD from its source DCD and VMD frame in the CSVs, or rerun with topology=<PSF/PDB>.')


def _remove_stale(paths):
    """Remove obsolete files produced by the structure writers."""
    for q in paths:
        if os.path.isfile(q): os.remove(q)


def _remove_old_groups(out_dir, group, current):
    """Retire only FELT's files in obsolete numbered folders, preserving user files."""
    root = Path(out_dir).resolve() / group
    if not root.is_dir() or root.is_symlink() or root.resolve() != root:
        return
    for folder in root.glob(f'{group}_*'):
        number = folder.name.removeprefix(f'{group}_')
        if not number.isdecimal() or int(number) in current:
            continue
        if not folder.is_dir() or folder.is_symlink() or folder.resolve() != folder:
            continue
        _remove_stale([folder / 'frames.csv', folder / f'{folder.name}.pdb'])
        if not any(folder.iterdir()):
            folder.rmdir()


def _check(topology, items):
    if topology is not None and items and len(topology) != len(items[0]['coords']):
        raise ValueError(f"topology has {len(topology)} atoms but the trajectory frames have {len(items[0]['coords'])}; "
                         "use the PSF/PDB that matches the DCDs (and the same atom selection)")


def write_representatives(reps, out_dir, topology=None):
    """representatives.csv and basin/basin_<k>/frames.csv always; representatives.pdb and basin_<k>.pdb only with a
    topology (list from topology.read_topology), since a DCD alone has no atom or residue names."""
    _check(topology, reps)
    cols = ['basin', 'frames_in_basin', 'core_frames', 'rep_frame', 'source', 'frame_in_source_vmd', 'rmsd_to_average', 'mean_rmsd_in_basin']
    def csv_(q):
        with open(q, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(cols)
            for x in reps:
                w.writerow([f'{x[k]:.4f}' if isinstance(x[k], float) else x[k] for k in cols])
    fresh(f'{out_dir}/representatives.csv', csv_)
    if topology is None: print('\t ' + NO_TOPOLOGY)
    def model(fh, r):
        fh.write(f"REMARK basin {r['basin']}: frame {r['rep_frame']} ({r['source']}, VMD frame {r['frame_in_source_vmd']}), "
                 f"RMSD to basin average {r['rmsd_to_average']:.3f} A\n")
        for i, xyz in enumerate(r['coords'], 1):
            fh.write(atom_line(i, xyz, topology[i - 1]))
    def pdb_all(q):                                      # all basins in one file, one MODEL per basin
        with open(q, 'w') as fh:
            for r in reps:
                fh.write(f"MODEL     {r['basin']:4d}\n"); model(fh, r); fh.write("ENDMDL\n")
            fh.write("END\n")
    if topology is not None and reps: fresh(f'{out_dir}/representatives.pdb', pdb_all)
    else: _remove_stale([f'{out_dir}/representatives.pdb'])
    for r in reps:                                       # one folder per basin: basin/basin_<k>/
        d = os.path.join(out_dir, 'basin', f"basin_{r['basin']}"); os.makedirs(d, exist_ok=True)
        def pdb_one(q, r=r):
            with open(q, 'w') as fh:
                model(fh, r); fh.write("END\n")
        if topology is not None: fresh(os.path.join(d, f"basin_{r['basin']}.pdb"), pdb_one)
        else: _remove_stale([os.path.join(d, f"basin_{r['basin']}.pdb")])
        def frames_csv(q, r=r):
            with open(q, 'w', newline='') as fh:
                w = csv.writer(fh); w.writerow(['frame', 'source', 'frame_in_source_vmd', 'core', 'rmsd_to_average', 'representative'])
                for fr in r['members']:
                    fi = int(np.searchsorted(r['starts'], fr, side='right') - 1); core = fr in r['core']
                    w.writerow([fr + 1, r['files'][fi], fr - int(r['starts'][fi]) + r['first'][fi], int(core),
                                f"{r['rmsd_core'][fr]:.4f}" if core else '', int(fr + 1 == r['rep_frame'])])
        fresh(os.path.join(d, 'frames.csv'), frames_csv)
    _remove_old_groups(out_dir, 'basin', {r['basin'] for r in reps})
    if not reps:
        _remove_stale([Path(out_dir) / 'felt_fig9.png'])


def transition_state_reps(X, offset, info, res, nframes, nframes_per_file, files, first_frame=None, T=None):
    """One entry per transition region with a sampled crossing.
    The saddle is the higher-energy cell of the lowest pass. Representative = the frame in the saddle cell
    closest to the average structure of the saddle-cell frames (same rule as the basin representatives).
    Also reports the basins each TS connects and the barrier dG = G(saddle) - G(basin minimum)."""
    from .plots import free_energy_grid, find_saddles
    g, ts = res[6], res[8]
    n = X.shape[1] // 3; F = X.reshape(len(X), n, 3)
    off = 0 if offset is None else np.asarray(offset).reshape(n, 3)
    G = free_energy_grid(info, nframes, ts.shape, T)
    G = G - np.nanmax(G)                                               # equation 3: least-populated occupied bin = 0 (barriers unchanged)
    starts = np.cumsum([0] + list(nframes_per_file)); first = list(first_frame or [0] * len(nframes_per_file))
    ok = info['map_row'] > 0
    r, c = info['map_row'] - 1, info['map_col'] - 1
    frame_ts = np.where(ok, ts[r.clip(0), c.clip(0)], 0)
    cx = bin_centres(info['edgesX'], info['sf'])
    cy = bin_centres(info['edgesY'], info['sf'])
    out = []
    for s in find_saddles(res, G):
        t, sr, sc = s['ts'], s['row'], s['col']
        members = np.where(frame_ts == t)[0]
        in_saddle = np.where(ok & (r == sr) & (c == sc))[0]
        avg, rmsd = basin_average(F[in_saddle] + off)
        j = int(np.argmin(rmsd)); fr = int(in_saddle[j]); fi = int(np.searchsorted(starts, fr, side='right') - 1)
        basins = list(s['pair'])
        bmin = {b: float(np.nanmin(np.where(g == b, G, np.nan))) for b in basins}
        out.append(dict(ts=int(t), basins=basins, frames_on_ts=len(members), frames_in_saddle_cell=len(in_saddle),
                        saddle_pc1=float(cx[sc]), saddle_pc2=float(cy[sr]),
                        G_saddle=s['G'], barrier={b: s['G'] - bmin[b] for b in basins},
                        rep_frame=fr + 1, source=files[fi], frame_in_source_vmd=fr - int(starts[fi]) + first[fi],
                        rmsd_to_average=float(rmsd[j]), coords=F[fr] + off,
                        members=members, saddle=set(in_saddle.tolist()), rmsd_saddle=dict(zip(in_saddle.tolist(), rmsd.tolist())),
                        starts=starts, first=first, files=list(files)))
    return out

def write_transition_states(tsr, out_dir, unit='kBT', topology=None):
    """transition_states_summary.csv and TS/TS_<k>/frames.csv always; TS_<k>.pdb only with a topology."""
    _check(topology, tsr)
    def summary(q):
        with open(q, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['ts', 'connects_basins', 'frames_on_ts', 'frames_in_crossing_cell', 'crossing_PC1', 'crossing_PC2',
                        f'G_crossing_{unit}', f'barrier_from_basins_{unit}', 'rep_frame', 'source', 'frame_in_source_vmd',
                        'rmsd_to_crossing_average'])
            for t in tsr:
                w.writerow([t['ts'], ' '.join(map(str, t['basins'])), t['frames_on_ts'], t['frames_in_saddle_cell'],
                            f"{t['saddle_pc1']:.4f}", f"{t['saddle_pc2']:.4f}", f"{t['G_saddle']:.4f}",
                            ' '.join(f"{b}:{v:.3f}" for b, v in t['barrier'].items()), t['rep_frame'], t['source'],
                            t['frame_in_source_vmd'], f"{t['rmsd_to_average']:.4f}"])
    fresh(f'{out_dir}/transition_states_summary.csv', summary)
    for t in tsr:
        d = os.path.join(out_dir, 'TS', f"TS_{t['ts']}"); os.makedirs(d, exist_ok=True)
        def pdb(q, t=t):
            with open(q, 'w') as fh:
                fh.write(f"REMARK TS {t['ts']} (basins {' '.join(map(str, t['basins']))}): frame {t['rep_frame']} "
                         f"({t['source']}, VMD frame {t['frame_in_source_vmd']}), crossing point G {t['G_saddle']:.3f} {unit}\n")
                for i, xyz in enumerate(t['coords'], 1):
                    fh.write(atom_line(i, xyz, topology[i - 1]))
                fh.write("END\n")
        if topology is not None: fresh(os.path.join(d, f"TS_{t['ts']}.pdb"), pdb)
        else: _remove_stale([os.path.join(d, f"TS_{t['ts']}.pdb")])
        def frames_csv(q, t=t):
            with open(q, 'w', newline='') as fh:
                w = csv.writer(fh); w.writerow(['frame', 'source', 'frame_in_source_vmd', 'in_crossing_cell', 'rmsd_to_crossing_average', 'representative'])
                for fr in t['members']:
                    fi = int(np.searchsorted(t['starts'], fr, side='right') - 1); s = fr in t['saddle']
                    w.writerow([fr + 1, t['files'][fi], fr - int(t['starts'][fi]) + t['first'][fi], int(s),
                                f"{t['rmsd_saddle'][fr]:.4f}" if s else '', int(fr + 1 == t['rep_frame'])])
        fresh(os.path.join(d, 'frames.csv'), frames_csv)
    _remove_old_groups(out_dir, 'TS', {t['ts'] for t in tsr})
