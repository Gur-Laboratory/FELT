"""Cluster the three PR65-aligned ATUX-8385 trajectories of 37 ligand atoms in manuscript frame order."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from FELT_py.pipeline import run_dcd

DCD_FILES = [
    'H1.dcd', 'H2.dcd', 'H3.dcd',
]


def run_pr65(data_dir, output, grid='fixed'):
    combined = data_dir / 'PR65.dcd'
    files = [combined] if combined.is_file() else [data_dir / name for name in DCD_FILES]
    return run_dcd(files, output, align='none', topology=data_dir / 'H3.psf',
                   gs=30 if grid == 'fixed' else 'auto', sf=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'PR65')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--grid', choices=('fixed', 'auto'), default='fixed')
    args = parser.parse_args()
    output = args.out_dir or ROOT / 'felt_outputs' / f'PR65_{args.grid}'
    run_pr65(args.data_dir, output, args.grid)
