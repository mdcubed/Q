import argparse
import glob
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from QligFEP.charmm2Q import Run as Charmm2QRun


def readprm(prmfile):
    block = 0
    nonbonded = {}
    with open(prmfile) as infile:
        for line in infile:
            line1 = line.split()
            if len(line1) < 1:
                continue
            if line1[0] == 'ATOMS':
                block = 1

            if line1[0] == 'NONBONDED':
                block = 2

            if block == 1:
                if line1[0] == 'MASS':
                    nonbonded[line1[2]] = [line]

            if block == 2:
                if len(line1) < 4:
                    continue
                try:
                    nonbonded[line1[0]].append(line)
                except KeyError:
                    continue

    return nonbonded


def CGenFF(molecules, nonbonded, cgenff_exe='cgenff'):
    for molecule in molecules:
        block = 0
        lig = Path(molecule).stem
        atomtypes = []
        str_file = '{}.str'.format(lig)
        res = subprocess.run([cgenff_exe, str(molecule), '-a'], check=True, text=True, capture_output=True)
        Path(str_file).write_text(res.stdout)
        prm_file = '{}.prm'.format(lig)
        prm_file2 = '{}.merge.prm'.format(lig)
        tpr_file = '{}.rtf'.format(lig)
        with open(str_file) as infile, open(prm_file, 'w') as outfile1, open(tpr_file, 'w') as outfile2:
            for line in infile:
                if line == 'read rtf card append\n':
                    block = 1
                    continue

                if line == 'read param card flex append\n':
                    block = 2
                    continue

                if block == 1:
                    line_split = line.split()
                    if len(line_split) < 1:
                        continue
                    if line_split[0] == 'ATOM' and line_split[2] not in atomtypes:
                        atomtypes.append(line_split[2])
                    outfile2.write(line)

                if block == 2:
                    outfile1.write(line)

        with open(prm_file) as infile, open(prm_file2, 'w') as outfile:
            for line in infile:
                outfile.write(line)
                if len(line.split()) > 0:
                    if line.split()[-1] == 'validation/optimization.':
                        outfile.write('\n')
                        for at in atomtypes:
                            outfile.write(nonbonded[at][0])
                    if line.split()[-1].strip() == 'RETURN':
                        outfile.write('NONBONDED\n')
                        outfile.write('cutnb 14.0 ctofnb 12.0 ctonnb 10.0 eps 1.0 e14fac 1.0 wmin 1.5\n')
                        for at in atomtypes:
                            outfile.write(nonbonded[at][1])


def mol2pdb(molecules, obabel_exe='obabel'):
    for molecule in molecules:
        lig = Path(molecule).stem
        exe = obabel_exe if shutil.which(obabel_exe) else 'babel'
        subprocess.run([exe, '-imol2', str(molecule), '-opdb', f'{lig}.pdb'], check=True)


def charmm2Q(molecules, forcefield='CHARMM36'):
    for molecule in molecules:
        lig = Path(molecule).stem
        shutil.move('{}.merge.prm'.format(lig), '{}.prm'.format(lig))
        Charmm2QRun(lig=lig, merge=False, forcefield=forcefield).toplevel()


def movefiles(molecules):
    for molecule in molecules:
        lig = Path(molecule).stem
        for extension in ['.pdb', '.lib', '.prm']:
            if extension == '.pdb':
                src = lig + extension
                tgt = lig + extension
            else:
                src = 'Q' + lig + extension
                tgt = lig + extension
            if Path(src).resolve() != Path(tgt).resolve():
                shutil.move(src, tgt)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description='Generate Q CHARMM parameter files from *.mol2 inputs.')
    parser.add_argument('--cgenff', default=os.environ.get('CGENFF_EXE', 'cgenff'), help='Path/name of cgenff executable')
    parser.add_argument(
        '--cgenff-prm',
        default=os.environ.get('CGENFF_PRM', 'par_all36_cgenff.prm'),
        help='Path to CHARMM CGenFF parameter file (par_all36_cgenff.prm)',
    )
    parser.add_argument('-FF', '--forcefield', default='CHARMM36', help='Target Q forcefield name (default: CHARMM36)')
    parser.add_argument('molecules', nargs='*', help='Input .mol2 files (defaults to *.mol2 in cwd)')
    args = parser.parse_args(argv)
    molecules = list(args.molecules) if args.molecules else sorted(glob.glob('*.mol2'))
    if not molecules:
        raise FileNotFoundError('No .mol2 files found to parametrize')
    nonbonded = readprm(args.cgenff_prm)
    CGenFF(molecules, nonbonded, cgenff_exe=args.cgenff)
    mol2pdb(molecules)
    charmm2Q(molecules, forcefield=args.forcefield)
    movefiles(molecules)


if __name__ == '__main__':
    main()
