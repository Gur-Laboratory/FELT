"""End-to-end runs. Every run writes all settings next to its results, so it can be repeated exactly."""
import os, csv
import numpy as np
from .core import cmdc
from .maps import map_from_frames
from .pca import pca_from_dcds
from .dcd import read_dcd, trajectory_specs
from .plots import plot_all, plot_pca, plot_free_energy
from .fsio import fresh
from .reps import representatives, write_representatives, transition_state_reps, write_transition_states
from .topology import read_topology

def _w(path, M): fresh(path, lambda q: np.savetxt(q, M, delimiter=',', fmt='%.15g'))

def _open(path):
    """Text file for writing in a synced folder: remove the old copy first."""
    fresh(path, lambda q: open(q, 'w').close())
    return open(path, 'w', newline='')

def _save_clusters(res, out):
    _, _, _, _, _, loc, glob, wots, ts = res
    for name, M in [('clusters_local', loc), ('clusters_global', glob), ('clusters_global_wots', wots), ('transition_states', ts)]:
        _w(f'{out}/{name}.csv', M)

def _report(res):
    _, _, _, _, att, loc, glob, _, ts = res
    n = lambda a: int((np.unique(a) != 0).sum())
    print(f'\t {n(loc)} local clusters -> {n(glob)} global clusters, {n(ts)} transition states')

def run_map(map_csv, out_dir, size_upsample=1000, threshold=0.5):
    """Cluster an image using boundary energy. A map alone lacks the frame coordinates for core separation."""
    os.makedirs(out_dir, exist_ok=True)
    image = np.loadtxt(map_csv, delimiter=',', ndmin=2)
    res = cmdc(image, size_upsample, threshold); _report(res)
    plot_all(res, out_dir); _save_clusters(res, out_dir)
    print(f'Saved to {out_dir}'); return res

def run_frames(xy, out_dir, input_desc, gs=30, sf=2, size_upsample=1000, threshold=0.5,
               source=None, names=('x', 'y'), extra_info='', figures=True, edges=None, T=None,
               *, core_distance=2.0):
    """Mode B core: per-frame 2-D coordinates -> map -> FELT -> per-frame labels."""
    os.makedirs(out_dir, exist_ok=True)
    xy = np.asarray(xy, dtype=float)
    M, info = map_from_frames(xy, gs, sf, edges)
    nbx, nby = len(info['edgesX']) - 1, len(info['edgesY']) - 1
    print(f'{len(xy)} frames -> {M.shape[0]} x {M.shape[1]} map ({nbx} x {nby} bins + {sf} padding' + (', fixed edges)' if edges is not None else ')'))
    print(f'\t grid: {info["grid_rule"]}')
    ok = (info['map_row'] > 0) & (info['map_col'] > 0)
    r, c = info['map_row'] - 1, info['map_col'] - 1
    res = cmdc(M, size_upsample, threshold, xy=xy[ok, :2], rows=r[ok], cols=c[ok],
               core_distance=core_distance)
    _report(res)
    loc, glob, ts = res[5], res[6], res[8]
    lab = lambda G: np.where(ok, G[r.clip(0), c.clip(0)], -1)
    fl, fg, ft = lab(loc), lab(glob), np.where(ok, (ts[r.clip(0), c.clip(0)] > 0).astype(int), -1)
    for k in np.unique(fg[ok]): print(f'\t global cluster {k}: {(fg == k).sum()} frames')
    print(f'\t on transition-state cells: {(ft == 1).sum()} frames')
    if figures:
        plot_all(res, out_dir, origin='lower')      # Mode B: y axis (PC2 bins) increases upward
        plot_pca(xy, info, fg, ft, out_dir, names)
        plot_free_energy(res, info, len(xy), out_dir, None, T, xy, names)   # fig8 (fig9 needs representatives)
    _save_clusters(res, out_dir); _w(f'{out_dir}/map.csv', M)
    with _open(f'{out_dir}/frames.csv') as fh:
        w = csv.writer(fh)
        hdr = ['frame'] + (['source'] if source is not None else []) + [names[0], names[1], 'bin_x', 'bin_y', 'map_row', 'map_col',
               'local_cluster', 'global_cluster', 'transition_state']
        w.writerow(hdr)
        for i in range(len(xy)):
            row = [i + 1] + ([source[i]] if source is not None else []) + [f'{xy[i,0]:.15g}', f'{xy[i,1]:.15g}',
                   int(info['binX'][i]), int(info['binY'][i]), int(info['map_row'][i]), int(info['map_col'][i]),
                   int(fl[i]), int(fg[i]), int(ft[i])]
            w.writerow(row)
    with _open(f'{out_dir}/map_info.txt') as fh:
        fh.write(f'input        : {input_desc}\nframes       : {len(xy)}\nrecipe       : ' + ('plot_kt.m (histcounts2 edges)' if edges is None else 'fixed bin edges (given)') + '\n')
        fh.write(f'bins         : {nbx} x {nby} (PC1 x PC2)\ngrid rule    : {info["grid_rule"]}\npadding (sf) : {sf}\nmap size     : {M.shape[0]} x {M.shape[1]} (rows = y bins, bottom first)\n')
        fh.write(f'edgesX       : {np.array2string(info["edgesX"], precision=10, max_line_width=10**6)}\n')
        fh.write(f'edgesY       : {np.array2string(info["edgesY"], precision=10, max_line_width=10**6)}\n')
        fh.write(f'FELT         : size_upsample = {size_upsample}, threshold = {threshold}\n')
        if core_distance is None or np.isposinf(core_distance):
            fh.write('core separation: disabled (boundary-energy merging only)\n')
        else:
            fh.write(f'core separation: retain two resolved minima when D > {core_distance:g}\n')
        fh.write(extra_info)
    print(f'Saved to {out_dir}')
    return res, dict(local=fl, global_=fg, ts=ft, map=M, info=info)

def run_dcd(dcd_files, out_dir, atoms=None, align='first', fix_sign=True, sign_reference=None,
            gs=30, sf=2, size_upsample=1000, threshold=0.5, edges=None, T=None, topology=None,
            *, core_distance=2.0):
    """DCD route: DCDs -> (align) -> PCA -> map -> FELT -> per-frame labels.
    topology: optional PSF or PDB matching the DCDs; gives the output PDBs real atom names, residues and chains."""
    os.makedirs(out_dir, exist_ok=True)
    topo = None if topology is None else read_topology(topology, atoms)
    print(f'Reading {len(dcd_files)} DCD files' + (' and aligning onto frame 1' if align == 'first' else ''))
    pcs, p = pca_from_dcds(dcd_files, atoms, 2, align, fix_sign, sign_reference)
    if topo is not None and len(topo) * 3 != p['coords'].shape[1]:
        raise ValueError(f"{topology} has {len(topo)} atoms (after the atom selection) but the DCDs have "
                         f"{p['coords'].shape[1] // 3}; use the PSF/PDB that matches the DCDs")
    names = [os.path.splitext(os.path.basename(f))[0] for f in p['files']]
    src = [names[k] for k in p['source']]
    print(f'PC1 {p["var_explained"][0]:.1f}%, PC2 {p["var_explained"][1]:.1f}% of variance')
    with _open(f'{out_dir}/pcs.csv') as fh:
        w = csv.writer(fh); w.writerow(['frame', 'source', 'PC1', 'PC2'])
        for i in range(len(pcs)): w.writerow([i + 1, src[i], f'{pcs[i,0]:.15g}', f'{pcs[i,1]:.15g}'])
    with _open(f'{out_dir}/pca_info.txt') as fh:
        for k, f in enumerate(p['files']):
            a = p['first_frame'][k]; fh.write(f'file {k+1}       : {f} (frames {a}-{a + p["nframes_per_file"][k] - 1}, 0-based; {p["nframes_per_file"][k]} frames)\n')
        fh.write(f'alignment    : {align}\nPC signs     : {p["fix_sign"]}\natoms        : {"all" if atoms is None else list(atoms)}\n')
        fh.write(f'topology     : {topology or "none (structures identified by source file and frame number)"}\n')
        fh.write(f'coordinates  : {len(p["eigenvalues"])}\neigenvalues  : {np.round(p["eigenvalues"][:10], 6).tolist()}\n')
        fh.write(f'% variance   : {np.round(p["var_explained"][:10], 4).tolist()}\n')
    res, lab = run_frames(pcs, out_dir, ', '.join(os.path.basename(f) for f in p['files']), gs, sf, size_upsample, threshold, src, ('PC1', 'PC2'), edges=edges, T=T, core_distance=core_distance)
    reps = representatives(p['coords'], lab['global_'], lab['ts'], src, p['nframes_per_file'], p['files'], p['first_frame'], p['coords_offset'])
    write_representatives(reps, out_dir, topo)
    plot_free_energy(res, lab['info'], len(pcs), out_dir, reps, T, pcs, ('PC1', 'PC2'))   # fig8 + fig9
    for r in reps:
        print(f"\t basin {r['basin']}: representative = frame {r['rep_frame']} ({os.path.basename(r['source'])}, VMD frame "
              f"{r['frame_in_source_vmd']}), RMSD to basin average {r['rmsd_to_average']:.2f} A (basin mean {r['mean_rmsd_in_basin']:.2f} A)")
    tsr = transition_state_reps(p['coords'], p['coords_offset'], lab['info'], res, len(pcs), p['nframes_per_file'],
                                p['files'], p['first_frame'], T)
    write_transition_states(tsr, out_dir, 'kBT' if T is None else 'kcal_mol', topo)
    for t in tsr:
        print(f"\t TS{t['ts']} (basins {'-'.join(map(str, t['basins']))}): representative = frame {t['rep_frame']} "
              f"({os.path.basename(t['source'])}, VMD frame {t['frame_in_source_vmd']}), barrier "
              + ', '.join(f"{v:.2f} from basin {b}" for b, v in t['barrier'].items()))
    lab['representatives'] = reps
    return res, lab


def run_dcd_projected(dcd_files, out_dir, reference_pcs, edges=None, gs=30, sf=2, size_upsample=1000, threshold=0.5,
                      T=None, topology=None, atoms=None, tol=1e-6, *, core_distance=2.0):
    """DCD route onto an existing, published landscape.

    Use this when the published PC1/PC2 cannot be recomputed by a new PCA (their axes came from other data), but the
    frames themselves are these DCDs. The linear projection PC = x . W + c is recovered from reference_pcs (the published
    PC1/PC2 of the same frames, in the same order) and checked on every frame; the run stops if any frame is off by more
    than tol. After that, the same steps as run_dcd: map -> FELT -> labels -> representatives, transition states, figures.
    dcd_files: paths, or (path, first, last) with 0-based frames, last included (None = to the end).
    """
    os.makedirs(out_dir, exist_ok=True)
    topo = None if topology is None else read_topology(topology, atoms)
    specs = trajectory_specs(dcd_files)
    parts = [read_dcd(f, atoms, first=a, last=b) for f, a, b in specs]
    files, first, lens = [f for f, _, _ in specs], [a for _, a, _ in specs], [len(x) for x in parts]
    X = np.vstack(parts); del parts
    if topo is not None and len(topo) * 3 != X.shape[1]:
        raise ValueError(f"{topology} has {len(topo)} atoms but the DCDs have {X.shape[1] // 3}; use the PSF/PDB that matches the DCDs")
    ref = np.asarray(reference_pcs, float)[:, :2]
    if len(ref) < len(X): raise ValueError(f'reference_pcs has {len(ref)} rows but the DCD frames listed are {len(X)}')
    ref = ref[:len(X)]

    # recover the projection from an evenly spaced subset of frames, then check it on every frame
    sub = np.linspace(0, len(X) - 1, 6000).astype(int)
    W = np.linalg.lstsq(np.hstack([X[sub], np.ones((len(sub), 1))]), ref[sub], rcond=None)[0]
    pcs = X @ W[:-1] + W[-1]
    err = np.abs(pcs - ref).max()
    print(f'{len(X)} frames from {len(files)} DCDs; published projection reproduced to {err:.2e} PC units')
    if err > tol: raise RuntimeError('the frames do not reproduce reference_pcs; check the DCD files and frame ranges')

    src = np.repeat([os.path.splitext(os.path.basename(f))[0] for f in files], lens)
    res, lab = run_frames(pcs, out_dir, 'DCDs projected onto the published PC1/PC2 (reference_pcs)', gs, sf, size_upsample,
                          threshold, src, ('PC1', 'PC2'), edges=edges, T=T, core_distance=core_distance)
    reps = representatives(X, lab['global_'], lab['ts'], src, lens, files, first)
    write_representatives(reps, out_dir, topo)
    plot_free_energy(res, lab['info'], len(pcs), out_dir, reps, T, pcs, ('PC1', 'PC2'))   # fig8 + fig9
    for r in reps:
        print(f"\t basin {r['basin']}: representative = frame {r['rep_frame']} ({os.path.basename(r['source'])}, VMD frame "
              f"{r['frame_in_source_vmd']}), RMSD to basin average {r['rmsd_to_average']:.2f} A (basin mean {r['mean_rmsd_in_basin']:.2f} A)")
    tsr = transition_state_reps(X, None, lab['info'], res, len(pcs), lens, files, first, T)
    write_transition_states(tsr, out_dir, 'kBT' if T is None else 'kcal_mol', topo)
    for t in tsr:
        print(f"\t TS{t['ts']} (basins {'-'.join(map(str, t['basins']))}): representative = frame {t['rep_frame']} "
              f"({os.path.basename(t['source'])}, VMD frame {t['frame_in_source_vmd']}), barrier "
              + ', '.join(f"{v:.2f} from basin {b}" for b, v in t['barrier'].items()))
    lab['representatives'] = reps
    return res, lab
