"""Cluster the 24 LeuT trajectories of 497 C-alpha atoms in manuscript frame order."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from FELT_py.pipeline import run_dcd

DCD_FILES = [
    '3TT1/3TT1_Leu_Na_CA_1_A.dcd', '3TT1/3TT1_Leu_Na_CA_1_B.dcd',
    '3TT1/3TT1_Leu_Na_CA_2_A.dcd', '3TT1/3TT1_Leu_Na_CA_2_B.dcd',
    '3TT1/3TT1_Leu_Na_CA_3_A.dcd', '3TT1/3TT1_Leu_Na_CA_3_B.dcd',
    '3TT1/3TT1_Na_CA_A.dcd',       '3TT1/3TT1_Na_CA_B.dcd',
    '3TT1/3TT1_ALA_Na_CA_A.dcd',   '3TT1/3TT1_ALA_Na_CA_B.dcd',
    '3TT3/3TT3_1_A.dcd', '3TT3/3TT3_1_B.dcd', '3TT3/3TT3_2_A.dcd', '3TT3/3TT3_2_B.dcd',
    '3F3E/3F3E_Leu_Na_1_A.dcd', '3F3E/3F3E_Leu_Na_1_B.dcd',
    '3F3E/3F3E_Leu_Na_2_A.dcd', '3F3E/3F3E_Leu_Na_2_B.dcd',
    '3F3E/3F3E_Leu_Na_3_A.dcd', '3F3E/3F3E_Leu_Na_3_B.dcd',
    '3F3E/3F3E_Ala_Na_A.dcd',   '3F3E/3F3E_Ala_Na_B.dcd',
    '3F3E/3F3E_Apo_A.dcd',      '3F3E/3F3E_Apo_B.dcd',
]


def run_leut(data_dir, output, grid='fixed'):
    combined = data_dir / 'LeuT.dcd'
    files = [combined] if combined.is_file() else [data_dir / name for name in DCD_FILES]
    return run_dcd(files, output, align='none', topology=data_dir / '3TT3.psf',
                   gs=30 if grid == 'fixed' else 'auto', sf=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data' / 'LeuT')
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--grid', choices=('fixed', 'auto'), default='fixed')
    args = parser.parse_args()
    output = args.out_dir or ROOT / 'felt_outputs' / f'LeuT_{args.grid}'
    run_leut(args.data_dir, output, args.grid)
