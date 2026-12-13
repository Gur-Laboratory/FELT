"""CHARMM/NAMD DCD reader. Same layout as matdcd readdcd: frames x 3N, [x1 y1 z1 x2 ...]."""
import os
import struct
import numpy as np


def _is_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def atom_indices(atoms, count, path):
    """Convert a nonempty selection of 1-based atom numbers to array indices."""
    # Keep booleans distinct from integers even in mixed selections such as [True, 2].
    indices = np.asarray(atoms, dtype=object)
    if (indices.ndim != 1 or not indices.size
            or any(not _is_integer(i) or not 1 <= i <= count for i in indices)):
        raise ValueError(f'{path}: atom indices must be a nonempty list of integers from 1 to {count}')
    return indices.astype(np.intp) - 1


def trajectory_specs(dcd_files):
    """Normalize paths and (path, first, last) triples for both PCA routes."""
    specs = []
    for item in dcd_files:
        if isinstance(item, (str, os.PathLike)):
            item = (item, 0, None)
        path, first, last = item
        specs.append((os.fspath(path), first, last))
    if not specs:
        raise ValueError('Provide at least one DCD file')
    return specs


def read_dcd(path, atoms=None, *, first=0, last=None):
    """Read 1-based atoms and an inclusive, zero-based range of frames."""
    if not _is_integer(first) or first < 0:
        raise ValueError(f'{path}: first frame must be a nonnegative integer')
    if last is not None and (not _is_integer(last) or last < 0):
        raise ValueError(f'{path}: last frame must be a nonnegative integer or None')
    if last is not None and first > last:
        raise ValueError(f'{path}: first frame {first} exceeds last frame {last}')
    with open(path, 'rb') as f:
        b = f.read()
    e = '<' if struct.unpack('<i', b[:4])[0] == 84 else '>'
    if struct.unpack(e + 'i', b[:4])[0] != 84:
        raise ValueError(f'{path} is not a DCD file')
    off = 0
    def rec():
        nonlocal off
        n = struct.unpack(e + 'i', b[off:off + 4])[0]
        d = b[off + 4:off + 4 + n]
        if struct.unpack(e + 'i', b[off + 4 + n:off + 8 + n])[0] != n:
            raise ValueError(f'{path}: bad record marker')
        off += 8 + n
        return d
    h = rec()
    if h[:4] != b'CORD':
        raise ValueError(f'{path}: missing CORD header')
    ic = struct.unpack(e + '20i', h[4:84])
    if ic[8] != 0:
        raise ValueError(f'{path}: fixed atoms not supported')
    charmm = ic[19] != 0
    unitcell = charmm and ic[10] != 0
    four_d = charmm and ic[11] != 0
    rec()                                            # title
    natom = struct.unpack(e + 'i', rec())[0]
    sel = np.arange(natom) if atoms is None else atom_indices(atoms, natom, path)
    frames = []
    count = 0
    while off < len(b):
        if unitcell: rec()
        axes = [rec() for _ in range(3)]
        if four_d: rec()
        if first <= count and (last is None or count <= last):
            xyz = [np.frombuffer(axis, e + 'f4')[sel] for axis in axes]
            frames.append(np.stack(xyz, 1).ravel())
        count += 1
    if first >= count or (last is not None and last >= count):
        raise ValueError(f'{path}: requested frames {first} through {last if last is not None else "end"} '
                         f'exceed the {count} available frames (zero-based)')
    return np.array(frames, dtype=np.float64)
