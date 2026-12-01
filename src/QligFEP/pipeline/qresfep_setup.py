"""Prepare QresFEP amino-acid mutation calculations from a full-system PDB, in one command (qresfep_setup).

With a ligand (--ligands, optional --cofactor), three legs are built in one sphere centred on the
ligand (as for mutations around a binding site):
  legs/holo/FEP_<MUT>        receptor + ligand (as setup_resFEP cofactor)   -> dG_holo
  legs/apo/FEP_<MUT>         receptor without the ligand                    -> dG_apo
  legs/tripeptide/FEP_<MUT>  capped X-<res>-X peptide in water              -> dG_tripeptide
  ddG_bind = dG_holo - dG_apo (ligand binding change caused by the mutation)
  ddG_fold = dG_apo - dG_tripeptide (stability change)
Without a ligand, each mutation gets a sphere centred on its own residue (the published protocol),
with legs/protein and legs/tripeptide (ddG_fold = dG_protein - dG_tripeptide).

Steps (each logged with its command in <out>/qresfep_setup.log; --dry-run prints them only):
  1 prep/          qligfep_setup: input names -> Q library names (--keep-numbering, so S242 stays
                   242), and with a ligand also its parameters (OpenFF/NAGL, A/B form for OPLS)
  2 ligand_ffld/   (--ligand-params ffld) OPLS_2005 parameters from Schrodinger ffld_server
  3 setup/<leg>/   setup_resFEP per leg (validated with -n first)
  4 legs/          the FEP_* folders sorted by leg, then checked: one ligand copy in the holo
                   complex, `! Zero order` blocks in the merged parameters, no qprep error
Then submit with `qfep_workflow <out>/legs` and analyse with `qfep_analysis resfep <out>/legs`.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys


QLIGFEP_SETUP = [sys.executable, '-m', 'QligFEP.pipeline.qligfep_setup']
FFLD = [sys.executable, '-m', 'QligFEP.pipeline.ffld_params']
THREE = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN', 'E': 'GLU',
         'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE',
         'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}
SAME_RESIDUE = {'HIS': ('HIS', 'HIE', 'HID', 'HIP'), 'ASP': ('ASP', 'ASH'), 'GLU': ('GLU', 'GLH'),
                'LYS': ('LYS', 'LYN'), 'CYS': ('CYS', 'CYX')}


class Runner(object):
    """Runs (or, dry, only prints) the commands of one setup and logs them."""

    def __init__(self, out, dry):
        self.out, self.dry, self.log = out, dry, None

    def note(self, text):
        line = '[{}] {}'.format(datetime.datetime.now().strftime('%H:%M:%S'), text)
        print(line)
        if self.log:
            self.log.write(line + '\n')
            self.log.flush()

    def run(self, cmd, cwd):
        self.note('$ (cd {} && {})'.format(cwd, ' '.join(shlex.quote(c) for c in cmd)))
        if self.dry:
            return ''
        proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True)
        text = re.sub(r'\x1b\[[0-9;]*m', '', proc.stdout)
        if self.log:
            self.log.write(text)
        if proc.returncode:
            raise RuntimeError('command failed ({}):\n{}'.format(proc.returncode,
                                                                 '\n'.join(text.splitlines()[-15:])))
        return text


# --------------------------------------------------------------------------------- helpers

def parse_mutation(text):
    m = re.match(r'^([A-Za-z]{3}|[A-Za-z])(-?\d+)([A-Za-z]{3}|[A-Za-z])$', text.strip())
    if not m:
        raise ValueError('mutation {!r}: expected e.g. S242A or SER242ALA'.format(text))
    wt, pos, mut = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
    wt, mut = THREE.get(wt, wt), THREE.get(mut, mut)
    return wt, pos, mut


def read_mutations(args):
    items = list(args.mutations or [])
    if args.mutations_file:
        for line in open(args.mutations_file):
            line = line.split('#')[0].strip()
            if line:
                items.extend(line.split())
    if not items:
        raise ValueError('no mutations given (--mutations or --mutations-file)')
    return [parse_mutation(m) for m in items]


def residue_anchor(pdb, chain, pos):
    """(resname, CB or CA coordinates) of a residue in a PDB, or None."""
    found, name = {}, None
    for line in open(pdb):
        if line.startswith(('ATOM', 'HETATM')) and line[21] == chain:
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            if resid == pos:
                name = line[17:21].strip()
                found[line[12:16].strip()] = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
    if name is None:
        return None
    return name, found.get('CB') or found.get('CA') or list(found.values())[0]


def check_residues(pdb, chain, mutations, runner):
    anchors = []
    for wt, pos, mut in mutations:
        hit = residue_anchor(pdb, chain, pos)
        if hit is None:
            raise ValueError('{}: no residue {} in chain {}'.format(pdb, pos, chain))
        name, xyz = hit
        if name not in SAME_RESIDUE.get(wt, (wt,)):
            raise ValueError('{}{}{}: residue {} of chain {} is {} in {}'.format(
                wt, pos, mut, pos, chain, name, os.path.basename(pdb)))
        anchors.append(xyz)
        runner.note('{}{}{}: chain {} residue {} is {} - ok'.format(wt, pos, mut, chain, pos, name))
    return anchors


def ligand_names(sdf):
    names, new = [], True
    for line in open(sdf):
        if new:
            names.append(line.strip())
        new = line.startswith('$$$$')
    return [n for n in names if n]


def is_hydrogen(name):
    return name[0] in 'Hh' and not (len(name) > 1 and name[1].islower())  # not Hg, He, Hf, Ho


def add_charge_groups(lib):
    """Write a [charge_groups] block into a ligand .lib that has none: one group per heavy atom
    with its hydrogens, the heavy atom first (the switch atom). Returns the number of groups.

    Without it qprep makes the whole ligand one charge group. Under switch_atoms on
    the solute-solute cutoff is then decided by one ligand atom, so a residue in contact with the
    far end of the ligand drops out of the pair list, slides in without vdW repulsion and blows
    up at the list update that brings the pair back (the S242A holo eq5 crashes on Ser159).
    In QligFEP the ligand is all Q-atoms (cutoff 99 A) and is not affected.
    """
    text = open(lib).read()
    if re.search(r'^\s*\[charge_groups\]', text, re.M):
        return 0
    atoms, bonds, block = [], [], None
    for line in text.splitlines():
        f = line.split('!')[0].split()
        if f and f[0].startswith('['):
            block = f[0]
        elif block == '[atoms]' and len(f) >= 4:
            atoms.append(f[1])
        elif block == '[bonds]' and len(f) >= 2:
            bonds.append((f[0], f[1]))
    hydrogens = {}
    for a, b in bonds:
        if is_hydrogen(a) != is_hydrogen(b):
            heavy, h = (b, a) if is_hydrogen(a) else (a, b)
            hydrogens.setdefault(heavy, []).append(h)
    groups = [[a] + hydrogens.get(a, []) for a in atoms if not is_hydrogen(a)]
    grouped = set(a for g in groups for a in g)
    groups += [[a] for a in atoms if a not in grouped]
    with open(lib, 'w') as fh:
        fh.write(text.rstrip('\n') + '\n\n[charge_groups]\n')
        for g in groups:
            fh.write(' '.join('{:<9}'.format(a) for a in g).rstrip() + '\n')
        fh.write('\n')
    return len(groups)


def resfep_options(args, timestep, center):
    is_manuscript = getattr(args, 'manuscript_settings', False) or getattr(args, 'protocol', 'custom') == 'manuscript'
    opts = ['-mc', args.chain, '-FF', args.ff, '-r', str(args.radius), '-c', args.cluster]
    if is_manuscript:
        opts += ['--manuscript-settings']
    else:
        opts += ['-w', str(args.windows), '-s', args.sampling, '-l', args.start, '-ts', timestep,
                 '-T', args.temperature, '-R', str(args.replicates), '-t', args.tripeptide]
        eq5, prod = args.eq5_steps, args.production_steps  # None: setup_resFEP's own defaults
        if eq5:
            opts += ['-eqs', str(eq5)]
        if prod:
            opts += ['-ps', str(prod)]
    softcore = getattr(args, 'softcore_method', 'standard')
    if softcore and softcore != 'standard':
        opts += ['-sc', softcore]
    if getattr(args, 'mbar', False):
        opts += ['--mbar']
    if getattr(args, 'hmr_mass', 0.0) > 0.0:
        opts += ['--hmr-mass', str(args.hmr_mass)]
    if getattr(args, 'fast_nonbond', None) is not None:
        opts += ['--fast-nonbond', args.fast_nonbond]
    if getattr(args, 'nb_precision', None) is not None:
        opts += ['--nb-precision', args.nb_precision]
    if getattr(args, 'thermostat', None) is not None:
        opts += ['--thermostat', args.thermostat]
    if getattr(args, 'tau_t', None) is not None:
        opts += ['--tau-t', str(args.tau_t)]
    if getattr(args, 'compact_outputs', None) is True:
        opts += ['--compact-outputs']
    elif getattr(args, 'compact_outputs', None) is False:
        opts += ['--no-compact-outputs']
    if getattr(args, 'scratch_dir', None) is not None:
        opts += ['--scratch-dir', str(args.scratch_dir)]
    if center:
        opts += ['-cog'] + ['{:.3f}'.format(c) if isinstance(c, (int, float)) else str(c) for c in center]
    if args.clean:
        opts += ['-clean'] + args.clean
    return opts + shlex.split(args.resfep_args or '')


def check_leg(fep_dir, ligand_atoms):
    """Problems found in one prepared FEP_* folder (empty list = fine)."""
    inp = os.path.join(fep_dir, 'inputfiles')
    problems = []
    if not glob.glob(os.path.join(inp, 'run*.sh')):
        problems.append('no run script')
    merged = glob.glob(os.path.join(inp, '*_merged.prm'))
    if not merged or not any('Zero order' in open(m).read() for m in merged):
        problems.append('no "! Zero order" block in the merged parameters')
    qprep = os.path.join(inp, 'qprep.out')
    if os.path.isfile(qprep) and re.search(r'ERROR|[Mm]issing (parameter|bond|angle|torsion|improper)', open(qprep).read()):
        problems.append('qprep.out reports an error or missing parameters')
    if ligand_atoms is not None:
        n = sum(1 for l in open(os.path.join(inp, 'complex.pdb')) if l.startswith(('ATOM', 'HETATM'))
                and l[17:21].strip() == 'LIG')
        if n != ligand_atoms:
            problems.append('{} LIG atoms in complex.pdb, expected {} (one copy)'.format(n, ligand_atoms))
        switch = any(re.search(r'^\s*switch_atoms\s+on', open(m).read(), re.M) for m in merged)
        for lib in glob.glob(os.path.join(inp, '*.lib')):
            text = open(lib).read()
            if switch and text.lstrip().startswith('{LIG}') and '[charge_groups]' not in text:
                problems.append('{}: no [charge_groups] under switch_atoms on (the whole ligand is '
                                'one charge group)'.format(os.path.basename(lib)))
    return problems


# --------------------------------------------------------------------------------- one setup

def setup(args):
    out = os.path.abspath(args.out)
    if os.path.exists(out) and os.listdir(out) and not args.dry_run:
        if not args.overwrite:
            raise ValueError('{} exists and is not empty (use --overwrite)'.format(out))
        shutil.rmtree(out)
    runner = Runner(out, args.dry_run)
    if not args.dry_run:
        os.makedirs(out)
        runner.log = open(os.path.join(out, 'qresfep_setup.log'), 'w')
    mutations = read_mutations(args)
    names = ['{}{}{}'.format(*m) for m in mutations]
    holo = bool(args.ligands)
    runner.note('{} mutation(s) {} in chain {}; force field {}; {}'.format(
        len(names), ' '.join(names), args.chain, args.ff,
        'holo/apo/tripeptide legs (ligand {})'.format(args.ligands) if holo else 'protein/tripeptide legs'))
    from QligFEP.forcefields.registry import default_forcefield, get_forcefield, list_forcefields
    ff_spec = get_forcefield(args.ff)
    if 'qresfep' not in ff_spec.supports:
        raise ValueError(
            f"Force field {args.ff!r} does not support qresfep; expected one of {list_forcefields('qresfep')}"
        )
    if args.ligand_params == 'ffld' and ff_spec.vdw_rule != 'geometric':
        raise ValueError(
            f"--ligand-params ffld gives OPLS parameters; use it with --ff {default_forcefield('qresfep')}"
        )
    source = os.path.abspath(args.system_q or args.system)
    anchors = check_residues(source, args.chain, mutations, runner)

    # 1. conversion (and ligand parameters)
    prep = os.path.join(out, 'prep')
    cofactor, center = None, list(args.center) if args.center else None
    if args.system_q:
        system_q = source
        runner.note('using the prepared Q-named structure {} (no conversion)'.format(source))
    else:
        cmd = QLIGFEP_SETUP + ['--system', source, '--out', prep, '--ff', args.ff, '-c', args.cluster,
                               '--radius', str(args.radius), '--keep-numbering']
        for res in args.remove_resname or []:
            cmd += ['--ligand-resname', res]
        if holo:
            ligs = ligand_names(args.ligands)
            cofactor = args.cofactor or (ligs[0] if len(ligs) == 1 else None)
            if cofactor not in ligs:
                raise ValueError('--cofactor: choose one of {} in {}'.format(ligs, args.ligands))
            cmd += ['--ligands', os.path.abspath(args.ligands), '--stop-after', 'ligands']
            if center:
                cmd += ['--center'] + [str(c) for c in center]
        else:
            # conversion only: keep everything within reach of every mutated residue's sphere
            mid = [sum(a[i] for a in anchors) / len(anchors) for i in range(3)]
            reach = max(sum((a[i] - mid[i]) ** 2 for i in range(3)) ** 0.5 for a in anchors)
            conv_center = center or mid
            cmd += ['--stop-after', 'convert', '--center'] + ['{:.3f}'.format(c) for c in conv_center]
            cmd[cmd.index('--radius') + 1] = '{:.1f}'.format(args.radius + (0 if center else reach))
        cmd += shlex.split(args.qligfep_setup_args or '')
        runner.run(cmd, out)
        system_q = os.path.join(prep, '1_convert', 'system_q.pdb')
        if holo and not args.dry_run:
            center = center or json.load(open(os.path.join(prep, 'manifest.json')))['center']
    if holo and not center and args.dry_run:
        center = ['<ligand', 'centre', 'from prep/manifest.json>']

    # 2. ligand parameters
    lig_files = None
    if holo:
        lig_src = os.path.join(prep, '3_ligands')
        if args.ligand_params == 'ffld':
            ffld_dir = os.path.join(out, 'ligand_ffld')
            if not args.dry_run:
                os.makedirs(ffld_dir)
                for ext in ('.sdf', '.pdb'):
                    shutil.copy(os.path.join(lig_src, cofactor + ext), ffld_dir)
            runner.run(FFLD + [cofactor, '-d', ffld_dir], out)
            lig_src = ffld_dir
        lig_files = [os.path.join(lig_src, cofactor + ext) for ext in ('.pdb', '.lib', '.prm')]
        runner.note('ligand {}: {} parameters from {}'.format(
            cofactor, 'OPLS_2005 (ffld_server)' if args.ligand_params == 'ffld' else 'OpenFF/NAGL', lig_src))

    # 3. setup_resFEP per leg
    mfile = os.path.join(out, 'mutations.txt')
    if not args.dry_run:
        with open(mfile, 'w') as fh:
            fh.write('\n'.join(names) + '\n')
    runs = []  # (setup folder, extra options, timestep, {setup_resFEP leg: our leg})
    if holo:
        runs.append(('holo', ['-cof', cofactor, '--legs', 'protein'], args.holo_timestep or args.timestep,
                     {'protein': 'holo'}))
        runs.append(('apo', [], args.timestep, {'protein': 'apo', 'tripeptide': 'tripeptide'}))
    else:
        runs.append(('protein', [], args.timestep, {'protein': 'protein', 'tripeptide': 'tripeptide'}))
    for name, extra, timestep, legs in runs:
        sdir = os.path.join(out, 'setup', name)
        if not args.dry_run:
            os.makedirs(sdir)
            shutil.copy(system_q, os.path.join(sdir, 'system_q.pdb'))
            if '-cof' in extra:
                for f in lig_files:
                    shutil.copy(f, sdir)
                n = add_charge_groups(os.path.join(sdir, os.path.basename(lig_files[1])))
                if n:
                    runner.note('{}.lib: {} charge groups (one per heavy atom)'.format(cofactor, n))
        cmd = ['setup_resFEP', '-i', 'system_q.pdb', '-M', mfile] + extra + \
            resfep_options(args, timestep, center if holo else args.center)
        runner.note('leg(s) {} at {}'.format(' + '.join(legs.values()), timestep))
        runner.run(cmd + ['-n'], sdir)
        runner.run(cmd, sdir)

    # 4. sort into legs/ and check
    if args.dry_run:
        runner.note('dry run: nothing written')
        return 0
    lig_atoms = None
    if holo:
        lig_atoms = sum(1 for l in open(lig_files[0]) if l.startswith(('ATOM', 'HETATM')))
    bad = 0
    for name, _, _, legs in runs:
        for src_leg, leg in legs.items():
            for fep in sorted(glob.glob(os.path.join(out, 'setup', name, src_leg, 'FEP_*'))):
                dest = os.path.join(out, 'legs', leg)
                os.makedirs(dest, exist_ok=True)
                target = os.path.join(dest, os.path.basename(fep))
                shutil.move(fep, target)
                problems = check_leg(target, lig_atoms if leg == 'holo' else None)
                bad += bool(problems)
                runner.note('legs/{}/{}: {}'.format(leg, os.path.basename(fep),
                                                     '; '.join(problems) if problems else 'ok'))
    manifest = {'created': datetime.datetime.now().isoformat(timespec='seconds'), 'command': sys.argv,
                'mutations': names, 'chain': args.chain, 'force_field': args.ff,
                'ligand': cofactor, 'ligand_params': args.ligand_params if holo else None,
                'center': center, 'legs': sorted(os.listdir(os.path.join(out, 'legs'))),
                'timestep': args.timestep, 'holo_timestep': args.holo_timestep}
    with open(os.path.join(out, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2)
    runner.note('{0} problem(s). Next:\n  qfep_workflow {1}/legs -r 1 --dry-run   # smoke test preview\n'
                '  qfep_workflow {1}/legs -r 1             # submit replicate 1, read its eq*.log, then\n'
                '  qfep_workflow {1}/legs                  # all replicates\n'
                '  qfep_analysis resfep {1}/legs           # when they are done'.format(bad, out))
    return 1 if bad else 0


# ------------------------------------------------------------------------------------- main

def parse_args(argv=None):
    from QligFEP.forcefields.registry import default_forcefield, list_forcefields
    from QligFEP.resfep_protocols import RESFEP_PROTOCOLS, apply_protocol
    from QligFEP.settings.settings import CLUSTER_DICT
    p = argparse.ArgumentParser(
        description='Prepare QresFEP mutation legs (holo/apo/tripeptide with a ligand, '
                    'protein/tripeptide without) from a full-system PDB in one command.')
    g = p.add_argument_group('input')
    src = g.add_mutually_exclusive_group()
    src.add_argument('--system', help='PDB of the whole system, any naming (converted here by qligfep_setup)')
    src.add_argument('--system-q', help='structure already in Q library names (e.g. a prepared '
                                        'crystal structure); no conversion, no ligand')
    g.add_argument('--mutations', nargs='+', help='mutations, e.g. S242A or SER242ALA (input numbering)')
    g.add_argument('--mutations-file', help='file with one mutation per line (# comments allowed)')
    g.add_argument('--chain', required=True, help='chain of the mutated residues, e.g. R')
    g.add_argument('--ligands', help='SDF with the bound ligand pose(s): builds holo, apo and tripeptide legs')
    g.add_argument('--cofactor', help='ligand (SDF title) kept in the holo leg (default: the only one)')
    g.add_argument('--remove-resname', nargs='+', help='residue names removed from the system '
                                                       '(e.g. a bound ligand UNK when there is no SDF)')
    g.add_argument('--out', help='output folder')
    g.add_argument('--overwrite', action='store_true', help='replace an existing output folder')
    f = p.add_argument_group('force field')
    default_ff = default_forcefield('qresfep')
    qresfep_ffs = list_forcefields('qresfep')
    f.add_argument('--ff', default=default_ff, choices=qresfep_ffs,
                   help=f'protein force field ({", ".join(qresfep_ffs)}; default: {default_ff})')
    f.add_argument('--ligand-params', default='openff', choices=('openff', 'ffld'),
                   help='ligand parameters: openff (qligfep_setup, OpenFF/NAGL) or ffld (OPLS_2005 '
                        f'from Schrodinger ffld_server; {default_ff} only)')
    s = p.add_argument_group('sphere and protocol (setup_resFEP)')
    s.add_argument('--radius', type=float, default=25.0, help='sphere radius, A (default 25)')
    s.add_argument('--center', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='one sphere centre for all mutations (default: the ligand centre with '
                        '--ligands, else one sphere per mutated residue)')
    s.add_argument('--timestep', default='2fs', choices=('1fs', '2fs', '3fs', '4fs'),
                   help='timestep (default 2fs; 4fs requires --hmr-mass > 0)')
    s.add_argument('--holo-timestep', choices=('1fs', '2fs', '3fs', '4fs'),
                   help='a different timestep for the holo leg only')
    s.add_argument('--hmr-mass', type=float, default=0.0,
                   help='target H mass (amu) for HMR (0.0 disables; e.g. 3.024 for 4fs)')
    s.add_argument('--fast-nonbond', choices=('on', 'off'), default=None,
                   help='Q6 [MD] fast_nonbond (on/off; omitted uses engine default)')
    s.add_argument('--nb-precision', choices=('double', 'mixed'), default=None,
                   help='Q6 [MD] nb_precision (double/mixed; defaults to double with --fast-nonbond on)')
    s.add_argument('--thermostat', choices=('berendsen', 'csvr'), default=None,
                   help='Q6 [MD] thermostat (berendsen or csvr; omitted uses engine default berendsen)')
    s.add_argument('--tau-t', type=float, default=None,
                   help='thermostat relaxation time tau_T in fs for eq5/production (default 100.0 for csvr)')
    s.add_argument('--compact-outputs', action=argparse.BooleanOptionalAction, default=None,
                   help='archive logs and compact bulky outputs on completion (default: cluster profile)')
    s.add_argument('--scratch-dir', type=str, default=None,
                   help='node-local scratch base directory (e.g. /scratch, or off; default: cluster profile)')
    s.add_argument('--eq5-steps', type=int,
                   help='eq5 length in steps (setup_resFEP -eqs; default: setup_resFEP\'s own)')
    s.add_argument('--production-steps', type=int,
                   help='steps per lambda window (setup_resFEP -ps; default: setup_resFEP\'s own)')
    s.add_argument('--windows', type=int, default=25, help='lambda windows per stage (default 25)')
    s.add_argument('--sampling', default='exponential', help='lambda spacing (default exponential)')
    s.add_argument('--start', default='1', choices=('1', '0.5', '0'), help='lambda start (default 1)')
    s.add_argument('--replicates', type=int, default=10, help='replicates (default 10)')
    s.add_argument('--temperature', default='298', help='temperature(s), K (default 298)')
    s.add_argument('--protocol', default='custom', choices=RESFEP_PROTOCOLS,
                   help='protocol preset: qresfep2 (-w 50 -s sigmoidal -t Z -ps 10000), '
                        'manuscript, or custom (default custom)')
    s.add_argument('--manuscript-settings', action='store_true',
                   help='force the residue-FEP manuscript protocol settings')
    s.add_argument('-sc', '--softcore-method', default='standard',
                   choices=('standard', 'gapsys', 'beutler'),
                   help='soft-core method passed to setup_resFEP (default standard)')
    s.add_argument('--mbar', action='store_true',
                   help='archive energies.npz per replicate for MBAR/pybar analysis (WP-06)')
    s.add_argument('--tripeptide', default='A', choices=('A', 'G', 'X', 'Z'),
                   help='flanking residues of the reference peptide (default A)')
    s.add_argument('-c', '--cluster', required=True, choices=list(CLUSTER_DICT.keys()),
                   help='cluster profile from QligFEP settings.py; it writes the run scripts')
    s.add_argument('--clean', nargs='*', default=['dcd'], help='files removed after the run (default dcd)')
    x = p.add_argument_group('pass-through')
    x.add_argument('--resfep-args', help='extra setup_resFEP options, quoted')
    x.add_argument('--qligfep-setup-args', help='extra qligfep_setup options, quoted '
                                                '(e.g. "--pose-from-system UNK=2cb")')
    p.add_argument('--dry-run', action='store_true', help='print the commands only')
    args = p.parse_args(argv)
    if args.manuscript_settings and args.protocol not in ('custom', 'manuscript'):
        p.error('--manuscript-settings cannot be combined with --protocol {}'.format(args.protocol))
    if args.manuscript_settings:
        args.protocol = 'manuscript'
    if args.protocol != 'custom':
        apply_protocol(args, args.protocol, include_preparation=(args.protocol == 'manuscript'))
    if not (args.system or args.system_q) or not args.out:
        p.error('give --system (or --system-q) and --out')
    if args.system_q and args.ligands:
        p.error('--ligands needs --system (the ligand is parameterised during the conversion)')
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return setup(args)
    except (OSError, RuntimeError, ValueError) as error:
        print('ERROR: {}'.format(error), file=sys.stderr)
        return 1


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
