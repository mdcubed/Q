"""OPLS_2005 ligand parameters from Schrodinger ffld_server, written as Q .lib/.prm (qparams_ffld).

  qparams_ffld LIG [LIG ...] [-d DIR] [--schrodinger PATH]
  qparams_ffld --batch DIR        # every LIG.sdf in DIR that has a LIG.pdb
Reads LIG.sdf (bond orders and formal charges) and LIG.pdb (the Q atom names, same atom order),
both in DIR, and writes LIG.lib, LIG.prm and LIG_ffld.out (the raw ffld_server output) there. An
existing LIG.lib/LIG.prm is kept as LIG.lib.orig/LIG.prm.orig. Use it for the OPLS force fields
(OPLSAAM, OPLS2005, OPLS2015), whose vdw_rule is geometric.

Unit conversions follow QligFEP/opls2Q.py and match OPLSAAM.prm:
  A = sqrt(4 eps) sigma^6, B = sqrt(4 eps) sigma^3, 1-4 columns = A/sqrt(2), B/sqrt(2) (scale 0.5);
  Q k_bond = 2 k_OPLS, Q k_angle = 2 k_OPLS; torsion K_n = V_n / 2 with phase 0 (n odd) or 180
  (n even); improper (periodic) K = V2 / 2, phase 180, central atom moved to position 2.
Atom type names are the lowercase atom names (one type per atom), as qparams writes them, so the
files replace qparams/qligfep_setup output one to one. Needs a Schrodinger installation ($SCHRODINGER).
"""
import argparse
import glob
import math
import os
import shutil
import subprocess
import sys


DEFAULT_SCHRODINGER = os.environ.get('SCHRODINGER')
MASS = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.9994, 'F': 19.00, 'P': 30.97, 'S': 32.06,
        'Cl': 35.45, 'Br': 79.90, 'I': 126.90}


def run_ffld(lig, sch, version):
    subprocess.check_call([os.path.join(sch, 'utilities', 'structconvert'), lig + '.sdf', lig + '.mae'],
                          stdout=subprocess.DEVNULL)
    out = subprocess.check_output([os.path.join(sch, 'utilities', 'ffld_server'), '-imae', lig + '.mae',
                                   '-print_parameters', '-version', str(version)],
                                  universal_newlines=True)
    with open(lig + '_ffld.out', 'w') as fh:
        fh.write(out)
    return out


def parse_ffld(out):
    atoms, bonds, angles, tors, imps = [], [], [], [], []
    block = None
    for line in out.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == 'atom' and 'sigma' in f:
            block = 'atoms'
            continue
        if f[0] in ('Stretch', 'Bending', 'proper', 'improper'):
            block = {'Stretch': 'bonds', 'Bending': 'angles', 'proper': 'tors',
                     'improper': 'imps'}[f[0]]
            continue
        if f[0].startswith('---'):
            continue
        if block == 'atoms' and len(f) >= 7:
            atoms.append((f[0], float(f[4]), float(f[5]), float(f[6])))
        elif block == 'bonds' and len(f) >= 4:
            bonds.append((f[0], f[1], float(f[2]), float(f[3])))
        elif block == 'angles' and len(f) >= 5:
            angles.append((f[0], f[1], f[2], float(f[3]), float(f[4])))
        elif block == 'tors' and len(f) >= 8:
            tors.append((f[0:4], [float(v) for v in f[4:8]]))
        elif block == 'imps' and len(f) >= 5:
            imps.append((f[0:4], float(f[4])))
    return atoms, bonds, angles, tors, imps


def elem(name):
    return name[:2] if name[:2] in ('Cl', 'Br') else name[0]


def write_q(lig, atoms, bonds, angles, tors, imps, version):
    t = str.lower
    qtot = sum(a[1] for a in atoms)
    nbonds = {}
    for a, b, _, _ in bonds:
        nbonds.setdefault(a, set()).add(b)
        nbonds.setdefault(b, set()).add(a)
    q_imps = []  # ffld lists i j CENTRE l; Q wants the central atom second
    for (i, j, k, l), v2 in imps:
        if not all(x in nbonds.get(k, ()) for x in (i, j, l)):
            raise SystemExit('%s: improper %s has no central atom at position 3' % (lig, [i, j, k, l]))
        q_imps.append(((i, k, j, l), v2 / 2.0))
    for ext in ('.lib', '.prm'):
        if os.path.exists(lig + ext) and not os.path.exists(lig + ext + '.orig'):
            shutil.copy2(lig + ext, lig + ext + '.orig')
    with open(lig + '.lib', 'w') as fh:
        fh.write('{LIG}    ! atoms no %d   total charge %.3f   OPLS (ffld_server -version %s)\n\n'
                 % (len(atoms), qtot, version))
        fh.write('[info] \n SYBYLtype RESIDUE \n\n[atoms] \n')
        for n, (name, q, _, _) in enumerate(atoms, 1):
            fh.write('%4d   %-9s %-12s %9.4f\n' % (n, name, t(name), q))
        fh.write('\n[bonds]\n')
        for a, b, _, _ in bonds:
            fh.write('%-9s %s\n' % (a, b))
        fh.write('\n[impropers]\n')
        for (a, b, c, d), _ in q_imps:
            fh.write('%-9s %-9s %-9s %s\n' % (a, b, c, d))
        fh.write('\n')
    with open(lig + '.prm', 'w') as fh:
        fh.write('! %s: OPLS from ffld_server -version %s, A/B form for vdw_rule geometric\n'
                 % (lig, version))
        fh.write('[options]\n\n[atom_types]\n! Ligand vdW parameters\n')
        for name, _, sig, eps in atoms:
            a_ = math.sqrt(4 * eps) * sig ** 6
            b_ = math.sqrt(4 * eps) * sig ** 3
            fh.write('%-9s %10.4f %10.4f %9.4f %10.4f %9.4f %8.3f\n'
                     % (t(name), a_, a_, b_, a_ / math.sqrt(2), b_ / math.sqrt(2), MASS[elem(name)]))
        fh.write('! End ligand vdW parameters\n\n[bonds]\n! Ligand bond parameters\n')
        for a, b, k, r0 in bonds:
            fh.write('%-12s %-12s %10.1f %10.4f\n' % (t(a), t(b), 2 * k, r0))
        fh.write('! End ligand bond parameters\n\n[angles]\n! Ligand angle parameters\n')
        for a, b, c, k, th in angles:
            fh.write('%-12s %-12s %-12s %10.2f %10.3f\n' % (t(a), t(b), t(c), 2 * k, th))
        fh.write('! End ligand angle parameters\n\n[torsions]\n! Ligand torsion parameters\n')
        for quad, vs in tors:
            terms = [(v / 2.0, n, 0.0 if n % 2 else 180.0) for n, v in enumerate(vs, 1) if v != 0.0]
            if not terms:
                terms = [(0.0, 3, 0.0)]
            for i, (k, n, ph) in enumerate(terms):
                per = n if i == len(terms) - 1 else -n  # Q: negative period = more terms follow
                fh.write('%-12s %-12s %-12s %-12s %10.4f %5.1f %10.1f   1.0\n'
                         % (t(quad[0]), t(quad[1]), t(quad[2]), t(quad[3]), k, per, ph))
        fh.write('! End Ligand torsion parameters\n\n[impropers]\n! Ligand improper parameters\n')
        for (a, b, c, d), k in q_imps:
            fh.write('%-12s %-12s %-12s %-12s %10.3f %10.1f\n' % (t(a), t(b), t(c), t(d), k, 180.0))
        fh.write('! End ligand improper parameters\n')
    return qtot, len(q_imps)


def parameterise(lig, directory, sch, version):
    cwd = os.getcwd()
    os.chdir(directory)
    try:
        for ext in ('.sdf', '.pdb'):
            if not os.path.isfile(lig + ext):
                raise SystemExit('%s: %s%s not found' % (directory, lig, ext))
        atoms, bonds, angles, tors, imps = parse_ffld(run_ffld(lig, sch, version))
        pdb_names = [l[12:16].strip() for l in open(lig + '.pdb') if l.startswith(('ATOM', 'HETATM'))]
        names = [a[0] for a in atoms]
        if names != pdb_names:
            raise SystemExit('%s: atom names/order differ between ffld_server and %s.pdb:\n%s\n%s'
                             % (directory, lig, names, pdb_names))
        qtot = sum(a[1] for a in atoms)
        if abs(qtot - round(qtot)) > 1e-3:
            raise SystemExit('%s: non-integer total charge %.4f' % (lig, qtot))
        qtot, nimp = write_q(lig, atoms, bonds, angles, tors, imps, version)
        print('%s: %d atoms, charge %+.3f, %d bonds, %d angles, %d torsions, %d impropers -> '
              '%s.lib/.prm' % (os.path.join(directory, lig), len(atoms), qtot, len(bonds),
                               len(angles), len(tors), nimp, lig))
    finally:
        os.chdir(cwd)


def main(argv=None):
    p = argparse.ArgumentParser(description='OPLS ligand parameters from Schrodinger ffld_server, '
                                            'written as Q .lib/.prm (A/B form, geometric rule).')
    p.add_argument('ligands', nargs='*', help='ligand names: LIG.sdf and LIG.pdb in --dir')
    p.add_argument('-d', '--dir', default='.', help='folder with the ligand files (default: current)')
    p.add_argument('--batch', metavar='DIR',
                   help='parameterise every LIG.sdf in DIR that has a matching LIG.pdb')
    p.add_argument('--schrodinger', default=DEFAULT_SCHRODINGER,
                   help='Schrodinger installation (default: $SCHRODINGER)')
    p.add_argument('--version', default='14',
                   help='ffld_server force-field version (default 14 = OPLS_2005, the only one '
                        'tested; others need a licence that allows printing parameters)')
    args = p.parse_args(argv)
    if not args.schrodinger:
        p.error('set $SCHRODINGER or pass --schrodinger')
    if args.batch:
        ligs = sorted(os.path.basename(s)[:-4] for s in glob.glob(os.path.join(args.batch, '*.sdf'))
                      if os.path.isfile(s[:-4] + '.pdb'))
        if not ligs:
            raise SystemExit('%s: no LIG.sdf with a matching LIG.pdb' % args.batch)
        for lig in ligs:
            parameterise(lig, args.batch, args.schrodinger, args.version)
        return 0
    if not args.ligands:
        p.error('give ligand names, or --batch DIR')
    for lig in args.ligands:
        parameterise(lig, args.dir, args.schrodinger, args.version)
    return 0


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
