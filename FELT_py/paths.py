"""Find reference data and output folders independent of the folder a script is run from.

Works both in the flat package folder and in the paper layout (tests/reference/, data/PR65/).
ROOT is the folder that contains the FELT_py package."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIRS = ['', 'ref', os.path.join('tests', 'reference'), os.path.join('data', 'PR65')]


def data(name):
    """Full path of a reference or input file, e.g. data('pr65_pc12.csv'), data('H1.dcd')."""
    for d in _DIRS:
        p = os.path.join(ROOT, d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{name} not found under {ROOT} (looked in: {', '.join(d or '.' for d in _DIRS)})")


def out(name):
    """Output folder felt_outputs/<name> next to the package."""
    return os.path.join(ROOT, 'felt_outputs', name)
