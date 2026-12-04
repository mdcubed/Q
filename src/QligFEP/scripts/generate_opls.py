import argparse
import glob
from pathlib import Path
from typing import Optional, Sequence

from QligFEP.opls2Q import Run as Opls2QRun
from QligFEP.settings.settings import ROOT_DIR


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Batch-convert *.pdb ligands using opls2Q.')
    parser.add_argument('-FF', '--forcefield', default='OPLS2015', help='Forcefield name (default: OPLS2015)')
    parser.add_argument('pdbs', nargs='*', help='Input PDB files (defaults to *.pdb in cwd)')
    args = parser.parse_args(argv)
    _ = ROOT_DIR  # retained for compatibility checks
    pdb_files = list(args.pdbs) if args.pdbs else sorted(glob.glob('*.pdb'))
    for pdb in pdb_files:
        name = Path(pdb).stem
        run = Opls2QRun(lig=name, FF=args.forcefield, merge=False, vs=False, AA=False, resname='LIG')
        run.get_parameters()
        run.read_log()
        run.convert_toQ()
        run.write_lib_Q()
        run.write_prm_Q()
        run.rename_pdb()


if __name__ == '__main__':
    main()
