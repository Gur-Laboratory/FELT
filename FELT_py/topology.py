"""Atom names, residues and chains for the output PDBs, read from the PSF or PDB that matches the DCDs.

DCD files store coordinates only. Structure export requires a matching topology."""
import os

from .dcd import atom_indices

_MASS = [(1.008, 'H'), (12.011, 'C'), (14.007, 'N'), (15.999, 'O'), (18.998, 'F'), (22.990, 'NA'),
         (24.305, 'MG'), (30.974, 'P'), (32.06, 'S'), (35.45, 'CL'), (39.098, 'K'), (40.078, 'CA'),
         (55.845, 'FE'), (65.38, 'ZN')]


def _element_from_mass(m):
    return min(_MASS, key=lambda e: abs(e[0] - m))[1] if m > 0.5 else ''


def _element_from_name(name):
    s = name.strip().lstrip('0123456789')
    return s[:1].upper() if s else ''


def _chain_from_segid(seg):
    """PSF files have segment IDs, not chains. CHARMM-GUI names protein/nucleic segments PROA, PROB, DNAA, RNAB ...,
    where the last letter is the chain; a one-letter segment ID is the chain itself; anything else (ions, water,
    ligands) gets a blank chain. The full segment ID
    is always kept in PDB columns 73-76."""
    if len(seg) == 1 and seg.isalpha():
        return seg                                   # one-letter segment ID (e.g. VMD 'B') is the chain
    return seg[3] if len(seg) == 4 and seg[:3] in ('PRO', 'PRT', 'DNA', 'RNA') else ' '


def read_topology(path, atoms=None):
    """Per-atom labels from a PSF (CHARMM/NAMD) or PDB file, in file order.

    atoms : the same 1-based atom indices passed to the run (None = all atoms).
    Returns a list of dicts: name, resname, resid, chain, segid, element."""
    low = os.fspath(path).lower()
    rows = []
    with open(path, encoding='utf-8', errors='replace') as fh:
        lines = fh.read().splitlines()
    if low.endswith('.psf'):
        ext = 'EXT' in lines[0].upper()
        # fixed columns (CHARMM/VMD): id, segid, resid, resname, name, type, then charge and mass.
        # The segment ID can be blank (VMD-written PSFs), so the line cannot be split on whitespace.
        w = (10, 8, 8, 8, 8, 6) if ext else (8, 4, 4, 4, 4, 4)
        i = next(k for k, l in enumerate(lines) if '!NATOM' in l)
        n = int(lines[i].split()[0])
        for l in lines[i + 1:i + 1 + n]:
            f, pos = [], 0
            for width in w:
                f.append(l[pos:pos + width].strip()); pos += width + 1
            rest = l[pos:].split()                    # charge, mass, imove ...
            seg, rid = f[1], f[2]
            digits = ''.join(c for c in rid if c.isdigit() or c == '-')
            if not digits or len(rest) < 2:
                raise ValueError(f'{path}: cannot read atom line: {l!r}')
            rows.append(dict(name=f[4], resname=f[3], resid=int(digits), chain=_chain_from_segid(seg),
                             segid=seg[:4], element=_element_from_mass(float(rest[1]))))
    else:
        for l in lines:
            if l.startswith(('ATOM', 'HETATM')):
                l = l.ljust(80)
                name = l[12:16].strip()
                el = l[76:78].strip() or _element_from_name(name)
                rows.append(dict(name=name, resname=l[17:21].strip(), resid=int(l[22:26] or 0), chain=l[21].strip() or 'A',
                                 segid=l[72:76].strip(), element=el.upper()))
            elif l.startswith('ENDMDL'):
                break          # first model only
    if not rows:
        raise ValueError(f'{path}: no atoms found')
    if atoms is not None:
        idx = atom_indices(atoms, len(rows), path)
        rows = [rows[k] for k in idx]
    return rows


def atom_line(i, xyz, a=None):
    """One PDB ATOM record (serial i, 1-based). a = a row from read_topology, or None for placeholders."""
    x, y, z = xyz
    if a is None:
        return f"ATOM  {i % 100000:5d}  CA  UNK A{i % 10000:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n"
    nm = a['name']
    nm = nm if len(nm) >= 4 or (len(a['element']) == 2 and nm.upper().startswith(a['element'])) else ' ' + nm
    return (f"ATOM  {i % 100000:5d} {nm[:4]:<4s} {a['resname'][:4]:<4s}{a['chain'][:1]}{a['resid'] % 10000:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00      {a['segid'][:4]:<4s}{a['element'][:2]:>2s}\n")
