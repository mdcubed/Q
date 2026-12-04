"""Prepare QligFEP relative binding free energy calculations from a full-system PDB (qligfep_setup).

Input: one PDB of the prepared or equilibrated system (protein, membrane, waters, ions; the bound
ligand may be present), for example a Maestro/Desmond export, a Protein Preparation result or a
GROMACS / CHARMM-GUI frame, and one SDF with all ligands (explicit hydrogens, formal charges; poses
from the SDF, from --align-to or from --pose-from-system). Residues are recognised by their atoms
and bonds, not their names. Output: a ready-to-submit QligFEP directory (1.water/, 2.protein/) plus
every intermediate file, reports and a manifest.

Stages (each in its own sub-directory of --out):
  0_align    (--align-to) the other ligands placed on a reference pose
  1_convert  input names -> Q force-field library names, by molecular-graph isomorphism
  2_sphere   qprep_prot: spherical boundary system that keeps the supplied waters and lipids
  3_ligands  normalised ligand SDFs + qparams (OpenFF) parameters, checked atom by atom
  4_fep      perturbation network + setupFEP (windowed, or NEQ2 with --neq)
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from QligFEP.forcefields.registry import default_forcefield, get_forcefield, list_forcefields

STAGES = ('align', 'convert', 'sphere', 'ligands', 'network', 'fep')
FORCE_FIELDS = list_forcefields('qligfep')
QPREP_MISSING_PARAM_RE = re.compile(
    r'missing improper|missing torsion|missing bond|missing angle|not found|>{5}\s*ERROR|missing parameters',
    re.IGNORECASE,
)


def check_qprep_output(qprep_out_path):
    """Return any missing-parameter or fatal error lines in a qprep output file."""
    text = Path(qprep_out_path).read_text(encoding='utf-8', errors='replace')
    return [line.strip() for line in text.splitlines() if QPREP_MISSING_PARAM_RE.search(line)]


def resolve_ligand_offxml(ff, ligand_ff=None):
    """Return explicit ``--ligand-ff`` or the registry ``ligand_offxml`` for ``ff``."""
    if ligand_ff:
        return str(ligand_ff)
    return get_forcefield(ff).ligand_offxml
JOB_FILES = ('qligfep_setup.slurm',)
# --neq: the NEQ2 protocol of the tutorials (5 forward + 5 reverse 100 ps switches per replicate)
NEQ_ARGS = ['--neq', '--neq-reps', '5', '--neq-steps', '50000', '--neq-eq-steps', '1000',
            '--neq-relax-steps', '5000', '-L', '8', '--neq-schedule', 'sigmoidal']

# Input residue name -> candidate library residues, tried in order. Amino acids are also tried
# with Q's N-/C-terminal prefixes. Protonation states are decided by the graph, not by the name.
ALIASES = {
    'HIS': ['HIE', 'HID', 'HIP'], 'HSD': ['HID'], 'HSE': ['HIE'], 'HSP': ['HIP'],
    'HID': ['HID'], 'HIE': ['HIE'], 'HIP': ['HIP'],
    'CYS': ['CYS', 'CYX', 'CYM'], 'CYX': ['CYX', 'CYS'], 'CYM': ['CYM', 'CYX'],
    'LYS': ['LYS', 'LYN'], 'LYN': ['LYN', 'LYS'],
    'ASP': ['ASP', 'ASH'], 'ASH': ['ASH', 'ASP'],
    'GLU': ['GLU', 'GLH'], 'GLH': ['GLH', 'GLU'],
    'ARG': ['ARG', 'ARN'], 'ARN': ['ARN', 'ARG'],
    'ACE': ['ACE'], 'NMA': ['NME', 'NMA'], 'NME': ['NME', 'NMA'], 'NHE': ['NHE'], 'NH2': ['NHE'],
    'T3P': ['HOH', 'TIP3', 'WAT', 'SOL'], 'TIP3': ['HOH', 'TIP3'], 'WAT': ['HOH', 'WAT'],
    'HOH': ['HOH'], 'SOL': ['HOH', 'SOL'], 'SPC': ['HOH'], 'H2O': ['HOH'],
    'NA': ['SOD', 'Na+'], 'NA+': ['SOD', 'Na+'], 'SOD': ['SOD', 'Na+'],
    'CL': ['CHL', 'CLA', 'Cl-'], 'CL-': ['CHL', 'CLA', 'Cl-'], 'CLA': ['CHL', 'CLA', 'Cl-'],
    'K': ['K'], 'POT': ['K'], 'MG': ['MG2', 'MAG', 'MG'], 'ZN': ['ZN', 'ZIN'],
    'POPC': ['POP', 'POPC'], 'POP': ['POP', 'POPC'],
}
WATER_LIB = {'HOH', 'TIP3', 'WAT', 'SOL'}
AMINO = {'ALA', 'ARG', 'ARN', 'ASN', 'ASP', 'ASH', 'CYS', 'CYX', 'CYM', 'GLN', 'GLU', 'GLH', 'GLY', 'HID',
         'HIE', 'HIP', 'ILE', 'LEU', 'LYS', 'LYN', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
MASSES = {'H': 1.008, 'C': 12.011, 'N': 14.007, 'O': 15.999, 'F': 18.998, 'Na': 22.99, 'Mg': 24.305,
          'P': 30.974, 'S': 32.06, 'Cl': 35.45, 'K': 39.098, 'Ca': 40.078, 'Zn': 65.38, 'Br': 79.904,
          'I': 126.904}
COVALENT = {'H': 0.31, 'C': 0.76, 'N': 0.71, 'O': 0.66, 'F': 0.57, 'P': 1.07, 'S': 1.05, 'Cl': 1.02,
            'Br': 1.20, 'I': 1.39, 'Se': 1.20}


# ----------------------------------------------------------------------------- command line
def parser():
    from QligFEP.settings.settings import CLUSTER_DICT
    p = argparse.ArgumentParser(description=(
        'Prepare QligFEP inputs (windowed, or NEQ2 with --neq) from a full-system PDB and a ligand SDF. '
        'Runs directly; with --slurm, writes and submits a SLURM job instead.'))
    p.add_argument('--system', type=Path, required=True,
                   help='PDB of the whole prepared or equilibrated system (Maestro, GROMACS, CHARMM-GUI ...)')
    p.add_argument('--ligands', type=Path, help='SDF with all ligands (explicit H); optional only '
                   'with --stop-after convert and --center (name conversion alone, e.g. QresFEP without a ligand)')
    p.add_argument('--out', type=Path, required=True, help='output directory (created; see --overwrite)')
    p.add_argument('--slurm', action='store_true', help='write <out>/qligfep_setup.slurm and submit it instead of running here')
    g = p.add_argument_group('system')
    g.add_argument('--ff', default=default_forcefield('qligfep'), choices=FORCE_FIELDS,
                   help=f"protein/lipid/water force field (default: {default_forcefield('qligfep')} = ff14SB + Lipid21 all-atom POPC + TIP3P)")
    g.add_argument('--radius', type=float, default=25.0, help='simulation sphere radius in Å (default: 25)')
    g.add_argument('--water-radius', type=float, default=None,
                   help='simulation sphere radius in Å for the water leg (neutral edges only; defaults to --radius)')
    g.add_argument('--center', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='sphere centre (default: centre of geometry of all ligand poses)')
    g.add_argument('--ligand-resname', action='append', default=[],
                   help='residue name of a bound ligand in the system PDB to remove (repeatable; '
                        'residues overlapping a ligand pose are removed automatically)')
    g.add_argument('--water-margin', type=float, default=2.0,
                   help='keep supplied waters whose oxygen lies within radius + margin Å (default: 2)')
    g.add_argument('--molecule-margin', type=float, default=5.0,
                   help='drop non-protein molecules (lipids, ions, other) with no atom within radius + margin Å (default: 5)')
    g.add_argument('--strip-waters', action='store_true', help='discard the supplied waters; qprep fills the sphere instead')
    g.add_argument('--keep-numbering', action='store_true',
                   help='protein chains keep the input residue numbers in system_q.pdb instead of 1..N, so '
                        'QresFEP mutations can be named as in the input (e.g. S242A); other molecules stay sequential')
    g = p.add_argument_group('ligands and network')
    g.add_argument('--align-to', metavar='LIGAND',
                   help='re-place every other ligand on this reference ligand\'s pose: maximum common substructure '
                        'pinned to the reference coordinates, the rest sampled and chosen by fewest receptor clashes')
    g.add_argument('--pose-from-system', metavar='RESNAME=LIGAND',
                   help='take LIGAND\'s pose from residue RESNAME of the system frame (e.g. UNK=2cb for a frame '
                        'extracted from an MD trajectory); chemistry stays the SDF entry\'s, atoms are matched by '
                        'bond graph, a different molecule stops the run; implies --ligand-resname RESNAME')
    g.add_argument('--align-confs', type=int, default=30, help='conformers tried per core match with --align-to (default: 30)')
    g.add_argument('--allow-misaligned', action='store_true',
                   help='continue when an edge\'s poses share fewer than half of their core atoms within 0.95 Å')
    g.add_argument('--am1bcc', action='store_true', help='AM1-BCC charges instead of NAGL (slower; for unusual chemistry)')
    g.add_argument('--ligand-ff', default=None, metavar='OFFXML',
                   help='OpenFF .offxml for ligand parameterization (defaults to the selected --ff registry ligand_offxml)')
    g.add_argument('--edges', nargs='+', metavar='A:B',
                   help='perturbations as FROM:TO ligand names (default: the single edge for two ligands, LOMAP otherwise)')
    g.add_argument('--network', type=Path, help='existing QligFEP mapping JSON (lomap.json/mapping.json) to use as is')
    g.add_argument('--exp-key', help='SDF property with experimental binding dG in kcal/mol (stored as dg_value/ddg_value)')
    g.add_argument('--intermediates-smi', type=Path,
                   help='SMILES file (SMILES name [parentA parentB]) of IMERGE-FEP intermediates to align and include')
    g.add_argument('--chain-intermediate-poses', action='store_true',
                   help='emit post-A->I pose-extraction hooks to seed I->B from equilibrated A->I endpoint poses')
    g = p.add_argument_group('FEP protocol (passed to setupFEP)')
    g.add_argument('-c', '--cluster', required=True, choices=list(CLUSTER_DICT.keys()),
                   help='cluster profile from QligFEP settings.py; it writes the run scripts')
    g.add_argument('--replicates', type=int, default=10, help='replicates per leg (default: 10)')
    g.add_argument('--windows', type=int, default=100, help='lambda windows (default: 100)')
    g.add_argument('--sampling', default='sigmoidal',
                   choices=['linear', 'sigmoidal', 'exponential', 'reverse_exponential', 'custom'],
                   help='lambda spacing (default: sigmoidal)')
    g.add_argument('--lambda-file', default=None, help='custom lambda schedule file (used with --sampling custom)')
    g.add_argument('--parallel-chains', action='store_true', default=False,
                   help='run lambda->1 and lambda->0 chains concurrently after md_0500_0500 (default: off)')
    g.add_argument('--timestep', default='2fs', choices=['1fs', '2fs', '3fs', '4fs'])
    g.add_argument('--hmr-mass', type=float, default=0.0,
                   help='Target H mass (amu) for HMR (0.0 disables; e.g. 3.024 for 4fs)')
    g.add_argument('--fast-nonbond', choices=['on', 'off'], default=None,
                   help='Q6 [MD] fast_nonbond (on/off; omitted uses engine default)')
    g.add_argument('--nb-precision', choices=['double', 'mixed'], default=None,
                   help='Q6 [MD] nb_precision (double/mixed; defaults to double with --fast-nonbond on)')
    g.add_argument('--thermostat', choices=['berendsen', 'csvr'], default=None,
                   help='Q6 [MD] thermostat (berendsen or csvr; omitted uses engine default berendsen)')
    g.add_argument('--tau-t', type=float, default=None,
                   help='thermostat relaxation time tau_T in fs for eq5/production (default 100.0 for csvr)')
    g.add_argument('--compact-outputs', action=argparse.BooleanOptionalAction, default=None,
                   help='archive logs and compact bulky outputs on completion (default: cluster profile)')
    g.add_argument('--scratch-dir', type=str, default=None,
                   help='node-local scratch base directory (e.g. /scratch, or off; default: cluster profile)')
    g.add_argument('--temperature', default='298', help='temperature(s) in K (default: 298)')
    g.add_argument('--seed', type=int, default=42, help='setupFEP random state for reproducible replicate seeds (default: 42)')
    g.add_argument('--restraint', default='heavyatom_p', help='setupFEP --restraint_method (default: heavyatom_p)')
    g.add_argument('--clean', nargs='*', default=['dcd'], help='file suffixes removed after each job (default: dcd)')
    g.add_argument('--neq', action='store_true',
                   help='NEQ2 instead of windowed: ' + ' '.join(NEQ_ARGS) + ' (override with --setupfep-args)')
    g.add_argument('--setupfep-args', default='', help='extra setupFEP arguments, quoted, e.g. "--neq --neq-reps 10"')
    g = p.add_argument_group('execution')
    g.add_argument('--stop-after', choices=STAGES, help='stop after this stage (e.g. "convert" to inspect the renaming)')
    g.add_argument('--overwrite', action='store_true', help='replace stage directories of an existing output')
    g.add_argument('--nproc', type=int, default=4, help='processes for qparams (default: 4)')
    g.add_argument('--dry-run', action='store_true', help='with --slurm: write the job script and print the sbatch command only')
    g.add_argument('--partition', help='with --slurm: SLURM partition (default: the cluster default)')
    g.add_argument('--qos', help='with --slurm: SLURM QoS')
    g.add_argument('--account', help='with --slurm: SLURM account')
    g.add_argument('--cpus', type=int, default=4, help='with --slurm: CPUs for the job (default: 4)')
    g.add_argument('--mem', default='16G', help='with --slurm: memory (default: 16G)')
    g.add_argument('--walltime', default='04:00:00', help='with --slurm: time limit (default: 04:00:00)')
    return p


# ----------------------------------------------------------------------------- small helpers
def log(message):
    print('[{}] {}'.format(datetime.datetime.now().strftime('%H:%M:%S'), message), flush=True)


def run(command, cwd, logfile):
    """Run a QligFEP CLI in cwd, tee-free: full output to logfile, failure raises with the tail."""
    log('$ (cd {} && {})'.format(cwd, ' '.join(shlex.quote(str(c)) for c in command)))
    with open(logfile, 'w') as handle:
        result = subprocess.run([str(c) for c in command], cwd=str(cwd), stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        tail = ''.join(Path(logfile).read_text(errors='replace').splitlines(True)[-25:])
        raise RuntimeError('{} failed (exit {}); see {}\n{}'.format(command[0], result.returncode, logfile, tail))
    return re.sub(r'\x1b\[[0-9;]*m', '', Path(logfile).read_text(errors='replace'))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def element_from_name(name):
    letters = re.sub(r'[^A-Za-z]', '', name)
    for size in (2, 1):
        candidate = letters[:size].capitalize()
        if candidate in MASSES:
            return candidate
    return None


# ----------------------------------------------------------------------------- force-field library
class Library:
    """Residues of a Q .lib with elements inferred from the .prm masses."""

    def __init__(self, ff):
        spec = get_forcefield(ff)
        self.ff = ff
        self.lib_path, self.prm_path = spec.lib, spec.prm
        masses, section = {}, None
        for line in self.prm_path.read_text().splitlines():
            text = line.split('!')[0].strip()
            if text.startswith('['):
                section = text
            elif section == '[atom_types]' and text and not text.startswith('*'):
                parts = text.split()
                try:
                    masses[parts[0]] = float(parts[6])
                except (IndexError, ValueError):
                    pass
        self.residues, current, section = {}, None, None
        for line in self.lib_path.read_text().splitlines():
            text = line.split('!')[0].strip()
            match = re.match(r'^\{(\S+)\}', text)
            if match:
                current = self.residues[match.group(1)] = {'atoms': [], 'bonds': [], 'head': None, 'tail': None}
                section = None
            elif current is None or not text or text.startswith('*'):
                continue
            elif text.startswith('['):
                section = text
            elif section == '[atoms]':
                parts = text.split()
                if len(parts) >= 4:
                    current['atoms'].append((parts[1], parts[2], float(parts[3])))
            elif section == '[bonds]':
                parts = text.split()
                if len(parts) >= 2:
                    current['bonds'].append((parts[0], parts[1]))
            elif section == '[connections]':
                parts = text.split()
                if len(parts) >= 2 and parts[0] in ('head', 'tail'):
                    current[parts[0]] = parts[1]
        self.masses = masses
        self._graphs = {}

    def element(self, name, atom_type):
        """Element from the type's mass; the atom name decides for united atoms (CH2 ~ N by mass)."""
        mass = self.masses.get(atom_type)
        if mass is None:
            return element_from_name(name)
        letters = re.sub(r'[^A-Za-z]', '', name)
        for size in (2, 1):  # "CA1" is a carbon, not calcium: the mass must agree with the name
            candidate = letters[:size].capitalize()
            if candidate in MASSES and 0 <= mass - MASSES[candidate] < 3.1:
                return candidate
        return min(MASSES, key=lambda e: abs(MASSES[e] - mass))

    def graph(self, resname):
        import networkx as nx
        if resname not in self._graphs:
            residue = self.residues[resname]
            g = nx.Graph()
            for name, atom_type, charge in residue['atoms']:
                g.add_node(name, el=self.element(name, atom_type), type=atom_type, charge=charge)
            for a, b in residue['bonds']:
                if a in g and b in g and not (g.nodes[a]['el'] == 'H' and g.nodes[b]['el'] == 'H'):
                    g.add_edge(a, b)  # H-H "bonds" in water entries are SHAKE constraints only
            g.graph['ambiguous'] = self._ambiguous(g)
            self._graphs[resname] = g
        return self._graphs[resname]

    @staticmethod
    def _ambiguous(g):
        """Graph-equivalent atom groups that nevertheless carry different types/charges."""
        import networkx as nx
        # Enough iterations to see the whole residue: long lipid chains need more than a few.
        iterations = max(4, min(60, g.number_of_nodes()))
        hashes = nx.weisfeiler_lehman_subgraph_hashes(g, node_attr='el', iterations=iterations)
        groups = collections.defaultdict(list)
        for node, values in hashes.items():
            groups[values[-1]].append(node)
        return [sorted(names) for names in groups.values()
                if len(names) > 1 and len({(g.nodes[n]['type'], round(g.nodes[n]['charge'], 4)) for n in names}) > 1]

    def candidates(self, resname):
        base = ALIASES.get(resname.upper(), [resname])
        names = []
        for name in base:
            variants = [name]
            if name in AMINO:
                variants += ['N' + name, 'C' + name]
            names += [v for v in variants if v in self.residues and v not in names]
        return names


# ----------------------------------------------------------------------------- stage 1: conversion
def is_virtual_site(name, element_field):
    """Massless sites of OPLS3e/OPLS4 Desmond runs (S lone pairs, halogen sigma holes): 'pseu', no element."""
    return name.lower() == 'pseu' or (not element_field.strip() and name.upper().startswith(('LP', 'EP', 'VS')))


def read_pdb(path):
    atoms, virtual = [], 0
    for line in Path(path).read_text().splitlines():
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        name = line[12:16].strip()
        if is_virtual_site(name, line[76:78]):
            virtual += 1  # without this, element_from_name('pseu') would make them phosphorus
            continue
        element = re.sub(r'[^A-Za-z]', '', line[76:78]).capitalize() or element_from_name(line[12:14]) or element_from_name(name)
        atoms.append({'name': name, 'resname': line[17:21].strip(), 'chain': line[21], 'resid': line[22:27],
                      'xyz': (float(line[30:38]), float(line[38:46]), float(line[46:54])), 'el': element})
    if not atoms:
        raise ValueError('no ATOM/HETATM records in ' + str(path))
    if virtual and path not in read_pdb.reported:
        read_pdb.reported.add(path)
        log('{}: dropped {} virtual site(s) (pseu/lone pairs; Q force fields have none)'.format(Path(path).name, virtual))
    atoms, caps = split_charmm_caps(atoms)
    if caps and path not in read_pdb.reported_caps:
        read_pdb.reported_caps.add(path)
        log('{}: {} CHARMM terminal patch(es) split into cap residues ({})'.format(
            Path(path).name, sum(caps.values()), ', '.join('{} {}'.format(n, c) for c, n in sorted(caps.items()))))
    return atoms


read_pdb.reported = set()
read_pdb.reported_caps = set()

# CHARMM (CHARMM-GUI, GROMACS charmm36 ports) writes terminal caps as patch atoms inside the first or last
# residue. ACE: CAY/HY1-3/CY/OY; CT3 (N-methylamide): NT/HNT/CAT/HT1-3; CT2 (amide): NT/HT1-2. The H names
# HT1-3 also belong to the charged N-terminus (NTER), so cap hydrogens are assigned by distance.
CHARMM_N_CAP = ('CAY', 'CY', 'OY')
CHARMM_C_CAP = ('NT', 'HNT', 'CAT')


def split_charmm_caps(atoms):
    """Move CHARMM patch caps into their own residues (ACE before, NMA/NH2 after); returns (atoms, counts)."""
    groups = collections.OrderedDict()
    for index, atom in enumerate(atoms):
        groups.setdefault((atom['chain'], atom['resid'], atom['resname']), []).append(index)
    taken = {(a['chain'], a['resid'][:4].strip()) for a in atoms}
    before, after, caps = {}, {}, collections.Counter()

    def near(i, j):
        return sum((p - q) ** 2 for p, q in zip(atoms[i]['xyz'], atoms[j]['xyz'])) < 1.3 ** 2

    def cap_atoms(members, heavy_names, h_anchor_names):
        heavy = [i for i in members if atoms[i]['name'] in heavy_names]
        anchors = [i for i in heavy if atoms[i]['name'] in h_anchor_names]
        hydrogens = [i for i in members if atoms[i]['el'] == 'H' and i not in heavy and any(near(i, a) for a in anchors)]
        return heavy + hydrogens

    def new_resid(chain, number):
        # One number below/above the parent; an insertion code if the input already uses it.
        return '{:>4} '.format(number) if (chain, str(number)) not in taken else '{:>4}{}'.format(number, 'C')

    for (chain, resid, resname), members in groups.items():
        names = {atoms[i]['name'] for i in members}
        if resname not in AMINO and resname not in ('HSD', 'HSE', 'HSP', 'HIS'):
            continue
        number = int(resid[:4])
        if {'CAY', 'CY', 'OY'} <= names:
            cap = cap_atoms(members, CHARMM_N_CAP, ('CAY',))
            for i in cap:
                atoms[i] = dict(atoms[i], resname='ACE', resid=new_resid(chain, number - 1))
            before[members[0]] = cap
            caps['ACE'] += 1
        if {'NT', 'HNT', 'CAT'} <= names:
            cap = cap_atoms(members, CHARMM_C_CAP, ('NT', 'CAT'))
            for i in cap:
                atoms[i] = dict(atoms[i], resname='NMA', resid=new_resid(chain, number + 1))
            after[members[-1]] = cap
            caps['NMA (CT3)'] += 1
        elif 'NT' in names and 'CAT' not in names:
            cap = cap_atoms(members, ('NT',), ('NT',))
            for i in cap:
                atoms[i] = dict(atoms[i], resname='NH2', resid=new_resid(chain, number + 1))
            after[members[-1]] = cap
            caps['NH2 (CT2)'] += 1
    if not caps:
        return atoms, caps
    moved = {i for cap in list(before.values()) + list(after.values()) for i in cap}
    order = []
    for index in range(len(atoms)):
        order += before.get(index, [])
        if index not in moved:
            order.append(index)
        order += after.get(index, [])
    return [atoms[i] for i in order], caps


def residues_with_bonds(atoms):
    """Residues as connected components within each (chain, number, name) group, plus intra bonds."""
    import networkx as nx
    import numpy as np
    from scipy.spatial import cKDTree
    xyz = np.array([a['xyz'] for a in atoms])
    groups = collections.OrderedDict()
    for index, atom in enumerate(atoms):
        groups.setdefault((atom['chain'], atom['resid'], atom['resname']), []).append(index)
    key_of = {i: k for k, members in groups.items() for i in members}
    graph = nx.Graph()
    graph.add_nodes_from(range(len(atoms)))
    for i, j in cKDTree(xyz).query_pairs(2.6, output_type='ndarray'):
        if key_of[i] != key_of[j]:
            continue
        ei, ej = atoms[i]['el'], atoms[j]['el']
        if ei == 'H' and ej == 'H':
            continue
        if ei not in COVALENT or ej not in COVALENT:
            continue  # monatomic ions and metals: no covalent bonds
        if np.linalg.norm(xyz[i] - xyz[j]) < COVALENT[ei] + COVALENT[ej] + 0.45:
            graph.add_edge(int(i), int(j))
    residues = []
    for key, members in groups.items():
        components = sorted(nx.connected_components(graph.subgraph(members)), key=min)
        for component in components:
            residues.append({'key': key, 'atoms': sorted(component), 'split': len(components) > 1})
    return residues, graph, xyz


def match_residue(residue, atoms, graph, library, xyz):
    """(library name, {atom index: library atom name}, dropped H indices) or None."""
    import networkx as nx
    from networkx.algorithms import isomorphism
    members = residue['atoms']
    sub = nx.Graph()
    for i in members:
        sub.add_node(i, el=atoms[i]['el'])
    sub.add_edges_from(graph.subgraph(members).edges())
    resname = residue['key'][2]
    candidates = library.candidates(resname)
    hits = []
    for candidate in candidates:
        target = library.graph(candidate)
        query, dropped = sub, []
        n_h_target = sum(1 for n in target if target.nodes[n]['el'] == 'H')
        if n_h_target == 0 and any(atoms[i]['el'] == 'H' for i in members):
            dropped = [i for i in members if atoms[i]['el'] == 'H']  # united-atom library entry
            query = sub.subgraph([i for i in members if atoms[i]['el'] != 'H'])
        if query.number_of_nodes() != target.number_of_nodes() or query.number_of_edges() != target.number_of_edges():
            continue
        matcher = isomorphism.GraphMatcher(query, target, node_match=lambda a, b: a['el'] == b['el'])
        if matcher.is_isomorphic():
            hits.append((candidate, dict(matcher.mapping), dropped))
    if not hits:
        return None
    if len(hits) > 1 and {h[0].lstrip('NC') for h in hits} >= {'CYX', 'CYM'}:
        # CYX and CYM have the same residue graph: a disulfide partner decides.
        sulfur = [i for i in members if atoms[i]['el'] == 'S']
        bonded = any(atoms[j]['el'] == 'S' and j not in members and
                     sum((xyz[i] - xyz[j]) ** 2) ** 0.5 < 2.3 for i in sulfur for j in range(len(atoms)))
        hits.sort(key=lambda h: (h[0].endswith('CYX') != bonded))
    return hits[0]


def ligand_overlap(residue, atoms, poses):
    """Fraction of the residue's heavy atoms within 0.5 Å of an atom of one ligand pose."""
    import numpy as np
    heavy = [i for i in residue['atoms'] if atoms[i]['el'] != 'H']
    if not heavy:
        return 0.0
    coords = np.array([atoms[i]['xyz'] for i in heavy])
    best = 0.0
    for pose in poses:
        distances = np.linalg.norm(coords[:, None, :] - pose[None, :, :], axis=2).min(axis=1)
        best = max(best, float((distances < 0.5).mean()))
    return best


def format_atom(serial, name, resname, chain, resseq, xyz, element):
    padded = name if len(name) == 4 or len(element) == 2 else ' ' + name
    return '{:<6}{:>5} {:<4} {:<4}{}{:>4}    {:8.3f}{:8.3f}{:8.3f}{:6.2f}{:6.2f}          {:>2}'.format(
        'ATOM', serial, padded, resname, chain if chain.strip() else ' ', resseq, xyz[0], xyz[1], xyz[2],
        1.0, 0.0, element.upper() if len(element) == 1 else element)


def stage_convert(args, out, center, poses):
    import numpy as np
    stage = out / '1_convert'
    stage.mkdir()
    library = Library(args.ff)
    atoms = read_pdb(args.system)
    residues, graph, xyz = residues_with_bonds(atoms)
    log('{}: {} atoms, {} residues/molecules'.format(args.system.name, len(atoms), len(residues)))
    center = np.array(center)
    remove_names = {n.upper() for n in args.ligand_resname}
    report, kept, problems = [], [], []
    counts = collections.Counter()
    ambiguous_used = {}
    for residue in residues:
        chain, resid, resname = residue['key']
        members = residue['atoms']
        coords = xyz[members]
        nearest = float(np.linalg.norm(coords - center, axis=1).min())
        row = {'chain': chain.strip(), 'resid': resid.strip(), 'resname': resname, 'atoms': len(members),
               'min_dist_center': round(nearest, 2)}
        if resname.upper() in remove_names or ligand_overlap(residue, atoms, poses) >= 0.8:
            row.update(action='removed', reason='bound ligand (ligands enter through the SDF)')
            report.append(row)
            counts['removed ligand'] += 1
            continue
        hit = match_residue(residue, atoms, graph, library, xyz)
        is_polymer = bool(hit) and (library.residues[hit[0]]['head'] or library.residues[hit[0]]['tail'])
        if hit and hit[0] in WATER_LIB:
            oxygen = [i for i in members if atoms[i]['el'] == 'O']
            if args.strip_waters or float(np.linalg.norm(xyz[oxygen[0]] - center)) > args.radius + args.water_margin:
                counts['water dropped (outside sphere)' if not args.strip_waters else 'water stripped'] += 1
                continue
        elif not is_polymer and nearest > args.radius + args.molecule_margin:
            counts['{} dropped (outside sphere)'.format(hit[0] if hit else resname)] += 1
            continue
        if not hit:
            row.update(action='UNMATCHED', reason='no {} library residue matches its atoms/bonds'.format(args.ff))
            report.append(row)
            problems.append('{} {}{} ({} atoms, {:.1f} Å from centre)'.format(resname, chain.strip(), resid.strip(),
                                                                            len(members), nearest))
            continue
        lib_name, mapping, dropped = hit
        if library.graph(lib_name).graph['ambiguous']:
            ambiguous_used[lib_name] = library.graph(lib_name).graph['ambiguous']
        row.update(action='converted' if lib_name != resname or dropped else 'kept', q_resname=lib_name,
                   united_atom_h_dropped=len(dropped), split_from_shared_number=residue['split'])
        report.append(row)
        counts['{} -> {}'.format(resname, lib_name)] += 1
        kept.append((residue, lib_name, mapping, bool(is_polymer)))
    if problems:
        raise RuntimeError('residues near the sphere that the {} library cannot represent:\n  {}\n'
                           'Fix their atoms/protonation in the structure preparation, parameterise them as cofactors, '
                           'or use --ligand-resname if they are the bound ligand.'.format(args.ff, '\n  '.join(problems)))
    # Order: polymer chains and other solutes as in the input, waters last (setupFEP strips them).
    kept.sort(key=lambda item: item[1] in WATER_LIB)
    lines, serial, breaks = [], 0, []
    used_numbers, last_number = {}, {}  # --keep-numbering, per chain
    previous = None
    for number, (residue, lib_name, mapping, is_polymer) in enumerate(kept, start=1):
        entry = library.residues[lib_name]
        if previous is not None and previous[3] and is_polymer and library.residues[previous[1]]['tail'] and entry['head']:
            tail_index = [i for i, n in previous[2].items() if n == library.residues[previous[1]]['tail']]
            head_index = [i for i, n in mapping.items() if n == entry['head']]
            if tail_index and head_index and np.linalg.norm(xyz[tail_index[0]] - xyz[head_index[0]]) > 2.0:
                lines.append('TER')
                breaks.append(number - 1)
        by_name = {n: i for i, n in mapping.items()}
        chain = residue['key'][0] if is_polymer else ' '
        resseq = number
        if args.keep_numbering and is_polymer:
            # Non-polymers are written with a blank chain, so they cannot collide with a named chain's numbers.
            if not chain.strip():
                raise RuntimeError('--keep-numbering needs a chain ID on every protein residue (residue {!r})'
                                   .format(residue['key'][1]))
            resseq = int(residue['key'][1][:4])
            if residue['key'][1][4:].strip():
                # Insertion codes (Maestro gives caps one, e.g. NMA 400A) cannot be written: take the next number.
                resseq = last_number.get(chain, resseq - 1) + 1
            if resseq in used_numbers.setdefault(chain, set()):
                raise RuntimeError('--keep-numbering: residue number {} occurs twice in chain {}'.format(resseq, chain))
            used_numbers[chain].add(resseq)
            last_number[chain] = resseq
        for name, atom_type, charge in entry['atoms']:
            if name in by_name:
                serial += 1
                i = by_name[name]
                lines.append(format_atom(serial, name, lib_name, chain, resseq, xyz[i], atoms[i]['el']))
        previous = (residue, lib_name, mapping, is_polymer)
    if serial > 99999 or len(kept) > 9999:
        raise RuntimeError('converted system too large for PDB numbering ({} atoms, {} residues); '
                           'reduce --water-margin/--molecule-margin'.format(serial, len(kept)))
    lines.append('END')
    converted = stage / 'system_q.pdb'
    converted.write_text('\n'.join(lines) + '\n')
    with open(stage / 'conversion_report.tsv', 'w') as handle:
        columns = ['chain', 'resid', 'resname', 'atoms', 'min_dist_center', 'action', 'q_resname',
                   'united_atom_h_dropped', 'split_from_shared_number', 'reason']
        handle.write('\t'.join(columns) + '\n')
        for row in report:
            handle.write('\t'.join(str(row.get(c, '')) for c in columns) + '\n')
    for name, groups in ambiguous_used.items():
        log('NOTE {}: graph-equivalent atoms with different parameters {}; names follow the input geometry '
            'arbitrarily within each group'.format(name, groups))
    if breaks:
        log('WARNING: {} uncapped chain break(s) after residue(s) {}; TER inserted. Cap gaps with ACE/NMA caps '
            'for a physical model.'.format(len(breaks), breaks))
    summary = dict(sorted(counts.items()))
    for key, value in summary.items():
        log('  {:>6}  {}'.format(value, key))
    log('wrote {} ({} atoms, {} residues)'.format(converted, serial, len(kept)))
    return {'file': str(converted), 'atoms': serial, 'residues': len(kept), 'counts': summary,
            'chain_breaks_after_residue': breaks, 'ambiguous_library_groups': ambiguous_used}


# ----------------------------------------------------------------------------- ligands
def read_ligands(path, exp_key, posed=None, unposed=()):
    """Ligands from the SDF; `posed` limits the 3D-pose requirement to these names (None: all), `unposed`
    exempts names whose pose comes from elsewhere (--pose-from-system)."""
    from rdkit import Chem
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    ligands, names = [], set()
    for index, mol in enumerate(supplier, start=1):
        if mol is None:
            raise ValueError('ligand #{} in {} could not be read/sanitised by RDKit'.format(index, path))
        name = mol.GetProp('_Name').strip() if mol.HasProp('_Name') else ''
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name or ''):
            raise ValueError('ligand #{} has title {!r}; give every ligand a unique title of letters, digits, _ or - '
                             '(the SDF title line; in Maestro, the entry title)'.format(index, name))
        if name in names:
            raise ValueError('duplicate ligand title ' + name)
        names.add(name)
        heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        if any(a.GetTotalNumHs(includeNeighbors=False) - a.GetNumExplicitHs() > 0 for a in heavy) or \
                not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            raise ValueError('ligand {} lacks explicit hydrogens; export it with hydrogens'.format(name))
        if (posed is None or name in posed) and name not in unposed and \
                (mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D()):
            raise ValueError('ligand {} has no 3D pose'.format(name))
        if mol.GetNumConformers() and mol.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(mol)  # stereo of the pose is kept when re-placing
        # Q and QligFEP expect hydrogens after the heavy atoms; reorder once here so the SDF given to
        # setupFEP (restraints, by atom index) and the qparams PDB share one atom order.
        order = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1] + \
                [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
        renumbered = Chem.RenumberAtoms(mol, order)
        for key, value in mol.GetPropsAsDict(includePrivate=False, includeComputed=False).items():
            renumbered.SetProp(key, str(value))  # RenumberAtoms drops the title and SDF properties
        renumbered.SetProp('_Name', name)
        mol = renumbered
        experimental = None
        if exp_key:
            if not mol.HasProp(exp_key):
                raise ValueError('ligand {} has no SDF property {!r}'.format(name, exp_key))
            experimental = float(mol.GetProp(exp_key))
        ligands.append({'name': name, 'mol': mol, 'charge': Chem.GetFormalCharge(mol),
                        'smiles': Chem.MolToSmiles(Chem.RemoveHs(mol)), 'dg_exp': experimental})
    if len(ligands) < 2:
        raise ValueError('need at least two ligands in ' + str(path))
    return ligands


def _rdkit_constrained_embed(smiles, ref_ligands, seed=42):
    """Pure-RDKit ConstrainedEmbed fallback when BiasedConformerGenerator deps (openff) are absent."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdFMCS

    mol_no_h = Chem.RemoveHs(Chem.MolFromSmiles(smiles))
    best_ref = None
    best_mcs = None
    for ref in ref_ligands:
        ref_no_h = Chem.RemoveHs(ref['mol'])
        mcs = rdFMCS.FindMCS(
            [ref_no_h, mol_no_h],
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
            ringMatchesRingOnly=True,
            timeout=10,
        )
        if mcs is None or mcs.numAtoms < 3:
            mcs = rdFMCS.FindMCS(
                [ref_no_h, mol_no_h],
                atomCompare=rdFMCS.AtomCompare.CompareAny,
                bondCompare=rdFMCS.BondCompare.CompareAny,
                ringMatchesRingOnly=True,
                timeout=10,
            )
        if mcs is not None and (best_mcs is None or mcs.numAtoms > best_mcs.numAtoms):
            best_mcs = mcs
            best_ref = ref

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if best_ref is not None and best_mcs is not None and best_mcs.numAtoms >= 3:
        ref_no_h = Chem.RemoveHs(best_ref['mol'])
        ref_conf = best_ref['mol'].GetConformer()
        core = Chem.MolFromSmarts(best_mcs.smartsString)
        ref_match = ref_no_h.GetSubstructMatch(core) if core is not None else ()
        if ref_match:
            rw = Chem.RWMol(core)
            conf = Chem.Conformer(rw.GetNumAtoms())
            heavy_idxs = [a.GetIdx() for a in best_ref['mol'].GetAtoms() if a.GetAtomicNum() != 1]
            for i, ri in enumerate(ref_match):
                conf.SetAtomPosition(i, ref_conf.GetAtomPosition(heavy_idxs[ri]))
            rw.AddConformer(conf)
            try:
                AllChem.ConstrainedEmbed(mol, rw.GetMol(), randomseed=seed)
                return mol
            except (ValueError, RuntimeError):
                pass
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    return mol


def load_and_align_intermediates(smi_path, ligands, seed=42):
    """Load IMERGE-FEP intermediates from SMILES file and align 3D conformers to parent poses."""
    import tempfile
    from rdkit import Chem
    from ..restraints.intermediates import parse_intermediates_smi

    entries = parse_intermediates_smi(smi_path)
    if not entries:
        return []

    by_name = {l['name']: l for l in ligands}
    added = []

    try:
        from ..conformer_generator import BiasedConformerGenerator
    except ImportError:
        BiasedConformerGenerator = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for entry in entries:
            name = entry['name']
            if name in by_name:
                continue
            smiles = entry['smiles']
            parent_a = entry.get('parent_a')
            parent_b = entry.get('parent_b')

            ref_ligands = []
            for p_name in (parent_a, parent_b):
                if p_name and p_name in by_name:
                    ref_ligands.append(by_name[p_name])
            if not ref_ligands:
                ref_ligands = list(ligands)

            mol = None
            if BiasedConformerGenerator is not None:
                ref_sdf = tmp / f'refs_{name}.sdf'
                writer = Chem.SDWriter(str(ref_sdf))
                for ref in ref_ligands:
                    writer.write(ref['mol'])
                writer.close()

                gen = BiasedConformerGenerator(str(ref_sdf), random_seed=seed)
                gen.add(name, smiles)
                gen.generate()
                by_gen_name = dict(zip(gen.lig_names, gen.molecules))
                raw_mol = by_gen_name.get(name)
                if raw_mol is not None:
                    mol = raw_mol.to_rdkit() if hasattr(raw_mol, 'to_rdkit') else raw_mol
            if mol is None:
                mol = _rdkit_constrained_embed(smiles, ref_ligands, seed=seed)
            if mol is None:
                raise RuntimeError(f'failed to generate 3D conformer for intermediate {name} ({smiles})')

            # Optional fkcombu refinement when both fkcombu binary and openff are installed
            if ref_ligands and shutil.which('fkcombu'):
                try:
                    from ..lig_aligner import fkcombuLigandAligner
                    _ = fkcombuLigandAligner
                except ImportError:
                    pass

            if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
                mol = Chem.AddHs(mol, addCoords=True)
            mol.SetProp('_Name', name)

            lig_dict = {
                'name': name,
                'mol': mol,
                'charge': int(Chem.GetFormalCharge(mol)),
                'smiles': Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True),
                'dg_exp': None,
                'is_intermediate': True,
                'parents': [p for p in (parent_a, parent_b) if p],
            }
            ligands.append(lig_dict)
            by_name[name] = lig_dict
            added.append(lig_dict)

    if added:
        log('aligned {} intermediate(s) from {}: {}'.format(
            len(added), smi_path, ', '.join(a['name'] for a in added)))
    return added


def force_field_vdw_rule(ff):
    """'geometric' or 'arithmetic' from the force-field registry or .prm [options]."""
    return get_forcefield(ff).vdw_rule


def lj_to_geometric(prm):
    """Rewrite a qparams .prm's [atom_types] from R*/eps to the A/B form a geometric force field reads.

    qparams always writes `R* 0 eps R*_14 eps_14 mass` (arithmetic form). Under vdw_rule geometric, Q
    reads the same columns as `A1 A2 B1 A3 B2&3` with E = A_i A_j / r^12 - B_i B_j / r^6, so unconverted
    ligands get almost no repulsion. For a self pair, eps[(2R*/r)^12 - 2(2R*/r)^6] gives
    A = sqrt(eps) (2R*)^6 and B = sqrt(2 eps) (2R*)^3 (checked: OPLS CT sigma 3.5, eps 0.066 -> 944.52/22.03,
    as atom type C135 in geometric OPLS .prm files).
    """
    import math
    original = prm.with_name(prm.name + '.rstar_eps')
    if not original.exists():
        shutil.copy2(str(prm), str(original))
    lines, section, converted = [], None, 0
    for line in original.read_text().splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith('['):
            section = stripped
        fields = line.split()
        if section == '[atom_types]' and len(fields) >= 7 and not stripped.startswith(('!', '*', '[')):
            name, r, _, eps, r14, eps14, mass = fields[:7]
            r, eps, r14, eps14 = float(r), float(eps), float(r14), float(eps14)
            a, b = math.sqrt(eps) * (2 * r) ** 6, math.sqrt(2 * eps) * (2 * r) ** 3
            a14, b14 = math.sqrt(eps14) * (2 * r14) ** 6, math.sqrt(2 * eps14) * (2 * r14) ** 3
            lines.append('{:<8}{:>11.4f}{:>11.4f}{:>10.4f}{:>11.4f}{:>10.4f}{:>9}\n'.format(name, a, a, b, a14, b14, mass))
            converted += 1
        else:
            lines.append(line)
    if not converted:
        raise RuntimeError('no [atom_types] converted in {}'.format(prm))
    prm.write_text('! [atom_types] converted from R*/eps (qparams) to A/B for vdw_rule geometric\n' + ''.join(lines))


def stage_ligands(args, out, ligands, center):
    import numpy as np
    from rdkit import Chem
    stage = out / '3_ligands'
    stage.mkdir()
    combined = stage / 'ligands_q.sdf'
    writer = Chem.SDWriter(str(combined))
    for ligand in ligands:
        writer.write(ligand['mol'])
        single = Chem.SDWriter(str(stage / (ligand['name'] + '.sdf')))
        single.write(ligand['mol'])
        single.close()
    writer.close()
    spec = get_forcefield(args.ff)
    ligand_offxml = resolve_ligand_offxml(args.ff, getattr(args, 'ligand_ff', None))
    command = ['qparams', '-i', combined.name, '-p', args.nproc]
    if ligand_offxml:
        command += ['-ff', ligand_offxml]
    if args.am1bcc:
        command += ['-am1bcc']
    run(command, stage, stage / 'qparams.log')
    geometric = spec.vdw_rule == 'geometric'
    if geometric:
        for ligand in ligands:
            lj_to_geometric(stage / (ligand['name'] + '.prm'))
        log('ligand LJ parameters converted from R*/eps (qparams) to A/B for the geometric rule of {}; '
            'originals kept as <ligand>.prm.rstar_eps'.format(args.ff))
    checks = []
    for ligand in ligands:
        name = ligand['name']
        pdb = [l for l in (stage / (name + '.pdb')).read_text().splitlines() if l.startswith(('ATOM', 'HETATM'))]
        coords = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in pdb])
        reference = ligand['mol'].GetConformer().GetPositions()
        if len(coords) != len(reference):
            raise RuntimeError('{}: qparams wrote {} atoms, SDF has {}'.format(name, len(coords), len(reference)))
        deviation = float(np.abs(coords - reference).max())
        if deviation > 0.01:
            raise RuntimeError('{}: qparams atom order differs from the SDF (max deviation {:.3f} Å); restraints '
                               'would be wrong'.format(name, deviation))
        lib_text = (stage / (name + '.lib')).read_text()
        match = re.search(r'total charge\s+(-?[0-9.]+)', lib_text)
        lib_charge = float(match.group(1)) if match else None
        if lib_charge is not None and abs(lib_charge - ligand['charge']) > 1e-3:
            raise RuntimeError('{}: library charge {} differs from SDF formal charge {}'.format(name, lib_charge, ligand['charge']))
        distance = float(np.linalg.norm(reference - np.array(center), axis=1).max())
        checks.append({'name': name, 'atoms': len(reference), 'formal_charge': ligand['charge'], 'smiles': ligand['smiles'],
                       'max_dist_from_center': round(distance, 2), 'order_deviation': deviation,
                       'lj_form': 'A/B (converted)' if geometric else 'R*/eps',
                       'ligand_ff': ligand_offxml})
        if distance > args.radius - 5.0:
            log('WARNING: ligand {} reaches {:.1f} Å from the centre (sphere radius {}): too close to the boundary'
                .format(name, distance, args.radius))
    log('ligand parameters written and checked: ' + ', '.join(c['name'] for c in checks))
    return checks


def ligand_contacts(ligands, converted_pdb):
    """Closest heavy-atom contact of each pose with the converted (non-water) environment."""
    import numpy as np
    from scipy.spatial import cKDTree
    env = []
    for line in Path(converted_pdb).read_text().splitlines():
        if line.startswith('ATOM') and line[17:21].strip() not in WATER_LIB and line[76:78].strip() != 'H':
            env.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    tree = cKDTree(np.array(env))
    result = {}
    for ligand in ligands:
        heavy = [a.GetIdx() for a in ligand['mol'].GetAtoms() if a.GetAtomicNum() > 1]
        distances, _ = tree.query(ligand['mol'].GetConformer().GetPositions()[heavy])
        result[ligand['name']] = round(float(distances.min()), 2)
        if distances.min() < 2.2:
            log('WARNING: ligand {} heavy atom {:.2f} Å from a receptor/lipid heavy atom (clash?)'
                .format(ligand['name'], distances.min()))
    return result


# ----------------------------------------------------------------------------- stage 0: alignment
def core_matches(reference, ligand, max_matches=50):
    """Element-strict MCS of two ligands: (heavy-atom pattern size, reference match, ligand matches).

    Hydrogens are last in both molecules (read_ligands), so heavy-atom indices of the H-free copies
    are the indices of the full molecules. Ligand matches are not uniquified: symmetric cores
    (ring flips) appear as separate matches.
    """
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    ref_heavy, lig_heavy = Chem.RemoveHs(reference), Chem.RemoveHs(ligand)
    mcs = rdFMCS.FindMCS([ref_heavy, lig_heavy], atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareAny, ringMatchesRingOnly=True,
                         completeRingsOnly=True, timeout=30)
    if mcs.numAtoms == 0:
        return 0, (), []
    pattern = Chem.MolFromSmarts(mcs.smartsString)
    ref_match = ref_heavy.GetSubstructMatch(pattern)
    lig_matches = lig_heavy.GetSubstructMatches(pattern, uniquify=False, maxMatches=max_matches)
    return mcs.numAtoms, ref_match, list(lig_matches)


def environment_heavy_atoms(system_pdb, ligand_resnames, reference_pose):
    """Heavy atoms of the raw system without waters and without the bound ligand (clash scoring)."""
    import numpy as np
    waters = {k for k, v in ALIASES.items() if 'HOH' in v}
    groups = collections.OrderedDict()
    for atom in read_pdb(system_pdb):
        if atom['resname'].upper() in waters:
            continue
        groups.setdefault((atom['chain'], atom['resid'], atom['resname']), []).append(atom)
    coords = []
    for key, atoms in groups.items():
        heavy = np.array([a['xyz'] for a in atoms if a['el'] != 'H'])
        if not len(heavy):
            continue
        if key[2].upper() in ligand_resnames:
            continue
        near = np.linalg.norm(heavy[:, None, :] - reference_pose[None, :, :], axis=2).min(axis=1) < 0.5
        if near.mean() >= 0.8:
            continue  # the bound copy of the reference ligand
        coords.append(heavy)
    return np.vstack(coords)


def clash_score(positions, is_heavy, tree):
    """Soft overlap penalty and the closest heavy-atom contact against the environment."""
    import numpy as np
    penalty, closest = 0.0, np.inf
    for xyz, heavy in zip(positions, is_heavy):
        limit = 3.2 if heavy else 2.4
        for j in tree.query_ball_point(xyz, limit):
            d = float(np.linalg.norm(tree.data[j] - xyz))
            penalty += (limit - d) ** 2
            if heavy:
                closest = min(closest, d)
    return penalty, closest


def place_on_core(ligand, reference, ref_match, lig_match, tree, n_confs, seed):
    """Best conformer of `ligand` with `lig_match` atoms on the reference coordinates."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from rdkit.Geometry import Point3D
    ref_xyz = reference.GetConformer().GetPositions()
    coord_map = {int(l): Point3D(*ref_xyz[r]) for l, r in zip(lig_match, ref_match)}
    work = Chem.Mol(ligand)
    work.RemoveAllConformers()
    cids = AllChem.EmbedMultipleConfs(work, numConfs=n_confs, coordMap=coord_map, randomSeed=seed,
                                      useRandomCoords=True, enforceChirality=True)
    if not len(cids):
        return None
    props = AllChem.MMFFGetMoleculeProperties(work)
    is_heavy = [a.GetAtomicNum() > 1 for a in work.GetAtoms()]
    best = None
    for cid in cids:
        rdMolAlign.AlignMol(work, reference, prbCid=cid, atomMap=list(zip(lig_match, ref_match)))
        conformer = work.GetConformer(cid)
        for l, r in zip(lig_match, ref_match):  # core exactly on the reference
            conformer.SetAtomPosition(int(l), Point3D(*ref_xyz[r]))
        field = (AllChem.MMFFGetMoleculeForceField(work, props, confId=cid) if props is not None
                 else AllChem.UFFGetMoleculeForceField(work, confId=cid))
        for l in lig_match:
            field.AddFixedPoint(int(l))
        field.Minimize(maxIts=2000)
        positions = conformer.GetPositions()
        penalty, closest = clash_score(positions, is_heavy, tree)
        energy = field.CalcEnergy()
        core_rmsd = float(np.sqrt(((positions[list(lig_match)] - ref_xyz[list(ref_match)]) ** 2).sum(1).mean()))
        key = (round(penalty, 3), energy)
        if best is None or key < best[0]:
            best = (key, cid, penalty, closest, energy, core_rmsd)
    _, cid, penalty, closest, energy, core_rmsd = best
    placed = Chem.Mol(work)
    placed.RemoveAllConformers()
    placed.AddConformer(Chem.Conformer(work.GetConformer(cid)), assignId=True)
    return placed, {'clash_penalty': round(penalty, 3), 'min_heavy_contact': round(float(closest), 2),
                    'energy': round(energy, 2), 'core_rmsd': round(core_rmsd, 3)}


def stage_align(args, out, ligands):
    """Re-place all ligands except the reference on the reference pose (--align-to)."""
    import numpy as np
    from rdkit import Chem
    from scipy.spatial import cKDTree
    stage = out / '0_align'
    stage.mkdir()
    by_name = {l['name']: l for l in ligands}
    reference = by_name[args.align_to]['mol']
    ref_heavy = reference.GetConformer().GetPositions()[[a.GetIdx() for a in reference.GetAtoms() if a.GetAtomicNum() > 1]]
    environment = environment_heavy_atoms(args.system, {n.upper() for n in args.ligand_resname}, ref_heavy)
    tree = cKDTree(environment[np.linalg.norm(environment - ref_heavy.mean(0), axis=1) < 20.0])
    shutil.copy(args.ligands, stage / 'ligands_input.sdf')
    report = []
    for ligand in ligands:
        name = ligand['name']
        if name == args.align_to:
            report.append({'ligand': name, 'role': 'reference (pose kept)'})
            continue
        n_heavy = ligand['mol'].GetNumHeavyAtoms()
        size, ref_match, lig_matches = core_matches(reference, ligand['mol'])
        if size < 3 or size < 0.5 * min(n_heavy, reference.GetNumHeavyAtoms()):
            raise RuntimeError('{} shares only {} heavy atoms with {} (element-strict MCS, complete rings): too '
                               'different to align on it; supply a docked pose and drop --align-to, or choose '
                               'another reference'.format(name, size, args.align_to))
        candidates = []
        for lig_match in lig_matches:
            placed = place_on_core(ligand['mol'], reference, ref_match, lig_match, tree, args.align_confs, args.seed)
            if placed:
                candidates.append(placed)
        if not candidates:
            raise RuntimeError('{}: no conformer could be embedded with its {}-atom core fixed'.format(name, size))
        mol, scores = min(candidates, key=lambda c: (c[1]['clash_penalty'], c[1]['energy']))
        for key, value in ligand['mol'].GetPropsAsDict(includePrivate=False, includeComputed=False).items():
            mol.SetProp(key, str(value))
        mol.SetProp('_Name', name)
        ligand['mol'] = mol
        row = {'ligand': name, 'role': 'aligned', 'core_atoms': size, 'heavy_atoms': n_heavy,
               'core_matches_tried': len(lig_matches), 'conformers_per_match': args.align_confs}
        row.update(scores)
        report.append(row)
        log('aligned {} on {}: {}/{} heavy atoms pinned, core RMSD {:.3f} Å, closest receptor contact {:.2f} Å, '
            'clash penalty {:.2f}'.format(name, args.align_to, size, n_heavy, scores['core_rmsd'],
                                          scores['min_heavy_contact'], scores['clash_penalty']))
        if scores['min_heavy_contact'] < 2.5:
            log('WARNING: aligned {} still has a contact of {:.2f} Å; inspect 0_align/ligands_aligned.sdf'
                .format(name, scores['min_heavy_contact']))
    writer = Chem.SDWriter(str(stage / 'ligands_aligned.sdf'))
    for ligand in ligands:
        writer.write(ligand['mol'])
    writer.close()
    columns = ['ligand', 'role', 'core_atoms', 'heavy_atoms', 'core_rmsd', 'min_heavy_contact', 'clash_penalty',
               'energy', 'core_matches_tried', 'conformers_per_match']
    with open(stage / 'alignment_report.tsv', 'w') as handle:
        handle.write('\t'.join(columns) + '\n')
        for row in report:
            handle.write('\t'.join(str(row.get(c, '')) for c in columns) + '\n')
    return report


def pose_overlap(ligands, edges, allow_misaligned=False, cutoff=0.95):
    """Per edge: element-strict core size, how many core atoms coincide within `cutoff` Å, core RMSD.

    setupFEP maps (and restrains) only atoms that are this close in the two poses, so a poor
    overlap means few restraints and a perturbation between different binding modes.
    """
    import numpy as np
    by_name = {l['name']: l['mol'] for l in ligands}
    results, misaligned = [], []
    for a, b in edges:
        size, match_a, matches_b = core_matches(by_name[a], by_name[b])
        xyz_a, xyz_b = by_name[a].GetConformer().GetPositions(), by_name[b].GetConformer().GetPositions()
        best = (0, np.inf)
        for match_b in matches_b:
            d = np.linalg.norm(xyz_a[list(match_a)] - xyz_b[list(match_b)], axis=1)
            candidate = (int((d < cutoff).sum()), float(np.sqrt((d ** 2).mean())))
            if candidate[0] > best[0] or (candidate[0] == best[0] and candidate[1] < best[1]):
                best = candidate
        within, rmsd = best
        row = {'from': a, 'to': b, 'core_atoms': size, 'within_{:g}A'.format(cutoff): within,
               'core_rmsd': round(rmsd, 3) if np.isfinite(rmsd) else None}
        results.append(row)
        if size == 0 or within < 3 or within < 0.5 * size:
            misaligned.append('{}->{}: {}/{} core atoms within {} Å, core RMSD {}'.format(
                a, b, within, size, cutoff, row['core_rmsd']))
        elif within < 0.8 * size:
            log('WARNING: {}->{}: only {}/{} core atoms of the two poses lie within {} Å (core RMSD {}); the poses are '
                'not aligned, so setupFEP will find few restraints. Consider --align-to.'.format(
                    a, b, within, size, cutoff, row['core_rmsd']))
        else:
            log('pose overlap {}->{}: {}/{} core atoms within {} Å, core RMSD {:.3f} Å'.format(a, b, within, size, cutoff, rmsd))
    if misaligned:
        message = ('ligand poses are not aligned (setupFEP restrains only atoms closer than {} Å, and these edges '
                   'would compare different binding modes):\n  {}\nRe-run with --align-to <reference ligand>, fix the '
                   'poses, or pass --allow-misaligned.'.format(cutoff, '\n  '.join(misaligned)))
        if not allow_misaligned:
            raise RuntimeError(message)
        log('WARNING: ' + message)
    return results


# ----------------------------------------------------------------------------- stage 2: sphere
def stage_sphere(args, out, converted, center, poses):
    stage = out / '2_sphere'
    stage.mkdir()
    shutil.copy(converted, stage / 'system_q.pdb')
    cog = ['{:.3f}'.format(c) for c in center]
    text = run(['qprep_prot', '-i', 'system_q.pdb', '-FF', args.ff, '-r', radius_text(args.radius), '-cog'] + cog,
               stage, stage / 'qprep_prot.log')
    for required in ('protein_processed.pdb', 'water.pdb', 'prep.json', 'qprep.out'):
        if not (stage / required).exists():
            raise RuntimeError('qprep_prot did not write ' + required)
    qprep_out = (stage / 'qprep.out').read_text(errors='replace')
    if 'qprep ended normally' not in text and 'ended normally' not in qprep_out:
        raise RuntimeError('qprep did not end normally; see ' + str(stage / 'qprep.out'))
    bad_qprep = check_qprep_output(stage / 'qprep.out')
    if bad_qprep:
        raise RuntimeError('qprep reported missing parameters/errors in {}:\n  {}'.format(
            stage / 'qprep.out', '\n  '.join(bad_qprep[:20])))
    # setupFEP writes protein.pdb verbatim and takes all solvent from water.pdb: drop HOH here so the
    # preserved waters are not duplicated, and check they were last (atom/residue offsets).
    processed = (stage / 'protein_processed.pdb').read_text().splitlines()
    protein, seen_water = [], False
    for line in processed:
        is_atom = line.startswith(('ATOM', 'HETATM'))
        if is_atom and line[17:21].strip() == 'HOH':
            seen_water = True
            continue
        if is_atom and seen_water:
            raise RuntimeError('waters are not at the end of protein_processed.pdb; cannot strip them safely')
        if is_atom or line.startswith(('TER', 'GAP')):
            protein.append(line)
    prep = json.loads((stage / 'prep.json').read_text())
    (stage / 'protein.pdb').write_text('\n'.join(protein) + '\nEND\n')
    water_counts = prune_cavity_waters(stage, converted, poses)
    waters = water_counts['final']
    summary = {'center': [float(c) for c in cog], 'radius': args.radius, 'sphere_charge': prep.get('total_charge'),
               'waters': water_counts, 'protein_pdb_atoms': sum(1 for l in protein if l.startswith('ATOM')),
               'neutralization': [l.strip() for l in text.splitlines()
                                  if re.search(r'charged residues processed|neutralized|Charge change|Fragment filtering|Preserving', l)]}
    for line in summary['neutralization']:
        log('  qprep_prot: ' + re.sub(r'^.*? - ', '', line))
    log('sphere: charge {:+}; water.pdb has {} waters ({} supplied kept, {} supplied removed for clashing with a '
        'ligand, {} added by qprep of which {} removed from the ligand cavity, {} of them buried beside it)'.format(
            summary['sphere_charge'], waters, water_counts['supplied_kept'], water_counts['supplied_removed_clashing'],
            water_counts['added'], water_counts['added_removed_in_ligand_cavity'],
            water_counts['added_removed_buried']))
    return summary


def prune_cavity_waters(stage, converted, poses, cutoff=3.0, supplied_cutoff=2.4,
                        buried_cutoff=4.0, buried_count=85):
    """Remove waters that overlap the ligand poses.

    qprep keeps added solvent >= solvent_pack (3.0 Å) from solute heavy atoms, but the ligands are not
    part of the solute yet, so it may fill their cavity: apply the same 3.0 Å rule to added waters.
    An added water that is buried next to the ligand (O within 4.0 Å of a ligand heavy atom and >= 85
    protein heavy atoms within 8 Å) is removed as well: qprep filled the space the larger ligands of
    the series need, and a buried water cannot leave during the FEP (T4L L99A benzene -> toluene: one
    such water beside the methyl site cost about 1.3 kcal/mol). Supplied (equilibrated) waters are kept
    there; they are removed only when their O is closer than 2.4 Å to a ligand heavy atom, i.e. a
    clash rather than a hydrogen bond; this happens for ligands placed by --align-to or docking whose
    substituents occupy a site that was water in the simulation.
    """
    import numpy as np
    supplied = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                         for l in Path(converted).read_text().splitlines()
                         if l.startswith('ATOM') and l[17:21].strip() in WATER_LIB and l[12:16].strip() == 'O'])
    heavy = np.vstack([pose for pose in poses])
    receptor = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                         for l in (stage / 'protein.pdb').read_text().splitlines()
                         if l.startswith(('ATOM', 'HETATM')) and not l[12:16].strip().startswith('H')])
    lines = (stage / 'water.pdb').read_text().splitlines()
    molecules, header = collections.OrderedDict(), []
    for line in lines:
        if line.startswith(('ATOM', 'HETATM')):
            molecules.setdefault(line[22:27], []).append(line)
        elif not molecules:
            header.append(line)
    kept, counts = [], collections.Counter()
    for key, members in molecules.items():
        oxygen = [l for l in members if l[12:16].strip() == 'O'][0]
        xyz = np.array([float(oxygen[30:38]), float(oxygen[38:46]), float(oxygen[46:54])])
        is_supplied = len(supplied) and np.linalg.norm(supplied - xyz, axis=1).min() < 0.01
        counts['supplied_kept' if is_supplied else 'added'] += 1
        nearest = np.linalg.norm(heavy - xyz, axis=1).min()
        if not is_supplied and nearest < cutoff:
            counts['added_removed_in_ligand_cavity'] += 1
            continue
        if not is_supplied and nearest < buried_cutoff and \
                (np.linalg.norm(receptor - xyz, axis=1) < 8.0).sum() >= buried_count:
            counts['added_removed_in_ligand_cavity'] += 1
            counts['added_removed_buried'] += 1
            continue
        if is_supplied and nearest < supplied_cutoff:
            counts['supplied_removed_clashing'] += 1
            continue
        kept.extend(members)
    shutil.copy(stage / 'water.pdb', stage / 'water_qprep.pdb')
    (stage / 'water.pdb').write_text('\n'.join(header + kept) + '\n')
    counts['supplied_kept'] -= counts['supplied_removed_clashing']
    counts['final'] = counts['supplied_kept'] + counts['added'] - counts['added_removed_in_ligand_cavity']
    return {k: counts[k] for k in ('supplied_kept', 'supplied_removed_clashing', 'added',
                                   'added_removed_in_ligand_cavity', 'added_removed_buried', 'final')}


# ----------------------------------------------------------------------------- stage 4: network
def stage_network(args, out, ligands):
    stage = out / '4_fep'
    stage.mkdir()
    by_name = {l['name']: l for l in ligands}
    non_intermediates = [l for l in ligands if not l.get('is_intermediate')]
    if args.network:
        mapping = json.loads(args.network.read_text())
        source = 'file ' + str(args.network)
    elif args.edges or len(non_intermediates) == 2:
        pairs = (
            [tuple(e.split(':', 1)) for e in args.edges]
            if args.edges
            else [(non_intermediates[0]['name'], non_intermediates[1]['name'])]
        )
        mapping = {'nodes': {}, 'edges': []}
        for name, ligand in by_name.items():
            node = {'smiles': ligand['smiles'], 'formal_charge': ligand['charge']}
            if ligand['dg_exp'] is not None:
                node['dg_value'] = ligand['dg_exp']
            if ligand.get('is_intermediate'):
                node['is_intermediate'] = True
                if ligand.get('parents'):
                    node['parents'] = ligand['parents']
            mapping['nodes'][name] = node
        for a, b in pairs:
            if a not in by_name or b not in by_name:
                raise ValueError('edge {}:{} names a ligand not in the SDF ({})'.format(a, b, ', '.join(by_name)))
            edge = {'from': a, 'to': b, 'same_charge': by_name[a]['charge'] == by_name[b]['charge']}
            if by_name[a]['dg_exp'] is not None and by_name[b]['dg_exp'] is not None:
                edge['ddg_value'] = by_name[b]['dg_exp'] - by_name[a]['dg_exp']
            mapping['edges'].append(edge)
        source = 'explicit edges' if args.edges else 'single edge between the two ligands (SDF order)'
    else:
        lomap_dir = stage / 'lomap'
        lomap_dir.mkdir()
        shutil.copy(out / '3_ligands' / 'ligands_q.sdf', lomap_dir / 'ligands_q.sdf')
        command = ['qlomap', '-i', 'ligands_q.sdf'] + (['--exp-key', args.exp_key] if args.exp_key else [])
        run(command, lomap_dir, lomap_dir / 'qlomap.log')
        mapping = json.loads((lomap_dir / 'ligands_q' / 'lomap.json').read_text())
        source = 'LOMAP'

    # Splice intermediates from --intermediates-smi into mapping if their parent edge is still direct
    intermediates = [l for l in ligands if l.get('is_intermediate')]
    if intermediates:
        nodes_map = mapping.setdefault('nodes', {})
        if isinstance(nodes_map, dict):
            for l in intermediates:
                if l['name'] not in nodes_map:
                    nodes_map[l['name']] = {
                        'smiles': l['smiles'],
                        'formal_charge': l['charge'],
                        'is_intermediate': True,
                        'parents': l.get('parents', []),
                    }
        for l in intermediates:
            parents = l.get('parents', [])
            if len(parents) != 2:
                continue
            pa, pb = parents[0], parents[1]
            int_name = l['name']
            updated_edges = []
            replaced = False
            for edge in mapping.get('edges', []):
                if (edge['from'], edge['to']) in ((pa, pb), (pb, pa)) and not replaced:
                    u, v = edge['from'], edge['to']
                    updated_edges.append({
                        'from': u,
                        'to': int_name,
                        'same_charge': by_name[u]['charge'] == l['charge'],
                        'is_intermediate_edge': True,
                        'bridged_edge': f'{u}->{v}',
                    })
                    updated_edges.append({
                        'from': int_name,
                        'to': v,
                        'same_charge': l['charge'] == by_name[v]['charge'],
                        'is_intermediate_edge': True,
                        'bridged_edge': f'{u}->{v}',
                    })
                    replaced = True
                else:
                    updated_edges.append(edge)
            if replaced:
                mapping['edges'] = updated_edges
                if isinstance(nodes_map, dict):
                    idx_map = {n: i for i, n in enumerate(sorted(nodes_map))}
                    for edge in mapping['edges']:
                        if edge['from'] in idx_map and edge['to'] in idx_map:
                            edge['source'] = idx_map[edge['from']]
                            edge['target'] = idx_map[edge['to']]

    names = {n for e in mapping['edges'] for n in (e['from'], e['to'])}
    missing = names - set(by_name)
    if missing:
        raise ValueError('network names ligands not in the SDF: ' + ', '.join(sorted(missing)))
    for edge in mapping['edges']:
        if edge.get('same_charge') is False:
            log('WARNING: {}->{} changes the net charge; check setupFEP --charge_method (see QligFEP docs)'
                .format(edge['from'], edge['to']))
    (stage / 'mapping.json').write_text(json.dumps(mapping, indent=2) + '\n')
    log('network ({}): {}'.format(source, ', '.join('{}->{}'.format(e['from'], e['to']) for e in mapping['edges'])))
    edges = [[e['from'], e['to']] for e in mapping['edges']]
    overlap = pose_overlap(ligands, edges, args.allow_misaligned)
    with open(stage / 'pose_overlap.tsv', 'w') as handle:
        columns = list(overlap[0]) if overlap else []
        handle.write('\t'.join(columns) + '\n')
        for row in overlap:
            handle.write('\t'.join(str(row[c]) for c in columns) + '\n')
    return {'source': source, 'edges': edges, 'pose_overlap': overlap}


def _sphere_center_for_fep(args, out, stage, ligands):
    """Determine the sphere COG for shell-clearance validation in stage_fep."""
    import numpy as np
    if getattr(args, 'center', None) is not None:
        return list(args.center)
    manifest_path = out / 'manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('center') is not None:
            return list(manifest['center'])
    water_pdb = stage / 'water.pdb'
    if water_pdb.is_file():
        cog_regex = re.compile(r'([-]?\d+\.\d+)\s+([-]?\d+\.\d+)\s+([-]?\d+\.\d+)')
        for line in water_pdb.read_text().splitlines()[:5]:
            if line.startswith('TITLE'):
                m = cog_regex.search(line)
                if m:
                    return [float(x) for x in m.groups()]
    coords = []
    for ligand in ligands:
        mol = ligand.get('mol')
        if mol is not None and mol.GetNumConformers():
            coords.append(np.asarray(mol.GetConformer().GetPositions(), dtype=float))
    if coords:
        return np.vstack(coords).mean(axis=0).tolist()
    raise ValueError('Could not determine sphere center for ligand shell clearance check')


def _ligand_heavy_coords_map(stage, ligands):
    """Collect (N, 3) heavy-atom coordinates per ligand from PDBs or RDKit conformers."""
    import numpy as np
    from ..qligfep import extract_ligand_heavy_coords
    coords_map = {}
    for ligand in ligands:
        name = ligand['name']
        pdb_path = stage / (name + '.pdb')
        if pdb_path.is_file():
            coords_map[name] = extract_ligand_heavy_coords(pdb_path, residue_names=None)
        elif ligand.get('mol') is not None and ligand['mol'].GetNumConformers():
            mol = ligand['mol']
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
            coords_map[name] = np.asarray(mol.GetConformer().GetPositions(), dtype=float)[heavy]
    return coords_map


# ----------------------------------------------------------------------------- stage 5: setupFEP
def stage_fep(args, out, ligands):
    from ..qligfep import normalize_sphere_radius, validate_ligand_shell_clearance, validate_per_leg_radii
    stage = out / '4_fep'
    for name in ('protein.pdb', 'water.pdb'):
        shutil.copy(out / '2_sphere' / name, stage / name)
    for ligand in ligands:
        for suffix in ('.pdb', '.lib', '.prm', '.sdf'):
            shutil.copy(out / '3_ligands' / (ligand['name'] + suffix), stage / (ligand['name'] + suffix))
    mapping = json.loads((stage / 'mapping.json').read_text())
    by_name = {l['name']: l for l in ligands}
    extra = shlex.split(args.setupfep_args)
    if args.neq and '--neq' not in extra:
        extra = NEQ_ARGS + extra
    water_only = '-wo' in extra or '--water_only' in extra
    protein_only = '-po' in extra or '--protein_only' in extra
    water_radius = getattr(args, 'water_radius', None)
    water_radius_str = normalize_sphere_radius(water_radius) if water_radius is not None else None
    if water_radius_str is not None:
        for edge in mapping['edges']:
            same_charge = edge.get('same_charge')
            if same_charge is None and edge['from'] in by_name and edge['to'] in by_name:
                same_charge = by_name[edge['from']]['charge'] == by_name[edge['to']]['charge']
            validate_per_leg_radii(
                args.radius,
                water_radius_str,
                same_charge,
                edge_label=f"{edge['from']}->{edge['to']}",
            )
    coords_map = _ligand_heavy_coords_map(stage, ligands)
    center = _sphere_center_for_fep(args, out, stage, ligands)
    for edge in mapping['edges']:
        pair_coords = [coords_map[n] for n in (edge['from'], edge['to']) if n in coords_map]
        if not pair_coords:
            continue
        if not water_only:
            validate_ligand_shell_clearance(
                pair_coords,
                center,
                float(args.radius),
                cutoff=10.0,
                margin=2.0,
                label=f"{edge['from']}->{edge['to']} (protein)",
            )
        if not protein_only:
            effective_water_r = float(water_radius_str) if water_radius_str is not None else float(args.radius)
            validate_ligand_shell_clearance(
                pair_coords,
                center,
                effective_water_r,
                cutoff=10.0,
                margin=2.0,
                label=f"{edge['from']}->{edge['to']} (water)",
            )
    command = ['setupFEP', '-FF', args.ff, '-c', args.cluster, '-r', radius_text(args.radius), '-R', args.replicates,
               '-w', args.windows, '-S', args.sampling, '-ts', args.timestep, '-T', args.temperature,
               '-rs', args.seed, '-rest', args.restraint, '-j', 'mapping.json']
    if water_radius_str is not None:
        command += ['--water-radius', radius_text(float(water_radius_str))]
    if getattr(args, 'lambda_file', None) is not None:
        command += ['--lambda-file', str(args.lambda_file)]
    if getattr(args, 'parallel_chains', False):
        command += ['--parallel-chains']
    if getattr(args, 'hmr_mass', 0.0) > 0.0:
        command += ['--hmr-mass', args.hmr_mass]
    if getattr(args, 'fast_nonbond', None) is not None:
        command += ['--fast-nonbond', args.fast_nonbond]
    if getattr(args, 'nb_precision', None) is not None:
        command += ['--nb-precision', args.nb_precision]
    if getattr(args, 'thermostat', None) is not None:
        command += ['--thermostat', args.thermostat]
    if getattr(args, 'tau_t', None) is not None:
        command += ['--tau-t', args.tau_t]
    if getattr(args, 'compact_outputs', None) is True:
        command += ['--compact-outputs']
    elif getattr(args, 'compact_outputs', None) is False:
        command += ['--no-compact-outputs']
    if getattr(args, 'scratch_dir', None) is not None:
        command += ['--scratch-dir', str(args.scratch_dir)]
    if args.clean:
        command += ['-clean'] + args.clean
    command += extra
    text = run(command, stage, stage / 'setupFEP.log')
    # setupFEP runs one qligfep process per leg and exits 0 even when they fail: check every leg.
    legs_dirs = ['1.water', '2.protein']
    if protein_only:
        legs_dirs = ['2.protein']
    elif water_only:
        legs_dirs = ['1.water']
    problems = ['setupFEP log contains a Python traceback'] if 'Traceback' in text else []
    for edge in mapping['edges']:
        for leg in legs_dirs:
            directory = stage / leg / 'FEP_{}_{}'.format(edge['from'], edge['to'])
            inputs = directory / 'inputfiles'
            local = args.cluster in ('LOCAL', 'LOCALP')  # local profiles write no SLURM submit/array script
            if not local and (not (directory / 'FEP_submit.sh').is_file() or not list(inputs.glob('run*.sh'))):
                problems.append('{}: no FEP_submit.sh/run script'.format(directory.relative_to(stage)))
            elif not (inputs / 'eq1.inp').is_file():
                problems.append('{}: no Q inputs'.format(directory.relative_to(stage)))
            elif not (inputs / 'dualtop.top').is_file() or not (inputs / 'complexnotexcluded.pdb').is_file():
                problems.append('{}: qprep topology missing'.format(directory.relative_to(stage)))
            else:
                qprep_out_path = inputs / 'qprep.out'
                bad_qprep = check_qprep_output(qprep_out_path) if qprep_out_path.is_file() else ['qprep.out missing']
                if bad_qprep or (qprep_out_path.is_file() and re.search(r'ERROR', qprep_out_path.read_text(errors='replace'))):
                    detail = '; '.join(bad_qprep[:5]) if bad_qprep else 'qprep.out reports an ERROR'
                    problems.append('{}: {}'.format(directory.relative_to(stage), detail))
    if problems:
        raise RuntimeError('setupFEP did not complete:\n  ' + '\n  '.join(problems) + '\nsee ' + str(stage / 'setupFEP.log'))
    legs = {leg: sorted(p.name for p in (stage / leg).glob('FEP_*')) for leg in legs_dirs}
    restraints = [re.sub(r'^.*? - ', '', l) for l in text.splitlines() if 'restraints set with' in l]
    for line in restraints:
        log('  setupFEP: ' + line)
    log('setupFEP: ' + ', '.join('{} {} directories'.format(len(v), k) for k, v in legs.items()) + ', all checked')
    result = {'legs': legs, 'restraint_messages': restraints, 'command': ' '.join(shlex.quote(str(c)) for c in command)}
    if getattr(args, 'chain_intermediate_poses', False):
        result['pose_chaining_hooks'] = emit_intermediate_pose_hooks(stage, mapping, by_name, legs_dirs)
    return result


def emit_intermediate_pose_hooks(stage, mapping, by_name, legs_dirs):
    """Emit post-(A->I) pose-extraction hook scripts to seed downstream (I->B) FEP runs."""
    nodes = mapping.get('nodes', {})
    int_names = set()
    if isinstance(nodes, dict):
        for n, data in nodes.items():
            if data.get('is_intermediate'):
                int_names.add(n)
    for n, data in by_name.items():
        if data.get('is_intermediate'):
            int_names.add(n)

    # Pair incoming edge A->I with outgoing edge I->B
    incoming = {}
    outgoing = {}
    for edge in mapping.get('edges', []):
        u, v = edge['from'], edge['to']
        if v in int_names:
            incoming.setdefault(v, []).append(u)
        if u in int_names:
            outgoing.setdefault(u, []).append(v)

    chains = []
    for int_name in sorted(int_names):
        for a in incoming.get(int_name, []):
            for b in outgoing.get(int_name, []):
                chains.append((a, int_name, b))

    hooks = []
    stage_script = stage / 'chain_intermediate_poses.sh'
    script_lines = [
        '#!/usr/bin/env bash',
        '# Post-A->I pose extraction hooks generated by qligfep_setup --chain-intermediate-poses',
        'set -euo pipefail',
        'STAGE_DIR="$(cd "$(dirname "$0")" && pwd)"',
        '',
    ]

    for a, int_name, b in chains:
        for leg in legs_dirs:
            fep_ai = stage / leg / f'FEP_{a}_{int_name}'
            fep_ib = stage / leg / f'FEP_{int_name}_{b}'
            hook_path = fep_ai / 'extract_intermediate_pose.sh'
            if fep_ai.is_dir():
                hook_content = '\n'.join([
                    '#!/usr/bin/env bash',
                    f'# Extract equilibrated end-state pose for {int_name} after {a}->{int_name} ({leg})',
                    f'# to seed {int_name}->{b} before running {fep_ib.name}.',
                    'set -euo pipefail',
                    'REP_DIR="${1:-$(pwd)/1}"',
                    'RESTART=$(ls -1 "${REP_DIR}"/*.re 2>/dev/null | sort | tail -n 1 || true)',
                    'if [ -z "${RESTART}" ]; then',
                    f'  echo "No restart (.re) found in ${{REP_DIR}} for {a}->{int_name}" >&2',
                    '  exit 1',
                    'fi',
                    f'OUT_PDB="{fep_ib}/inputfiles/{int_name}_from_{a}.pdb"',
                    'echo "[chain-intermediate-poses] extracting ${RESTART} -> ${OUT_PDB}"',
                    'if command -v re2pdb >/dev/null 2>&1; then',
                    '  re2pdb "${RESTART}" "${OUT_PDB}"',
                    'fi',
                    '',
                ])
                hook_path.write_text(hook_content)
                hook_path.chmod(0o755)
            hooks.append({
                'leg': leg,
                'from': a,
                'intermediate': int_name,
                'to': b,
                'source_dir': str(fep_ai),
                'target_dir': str(fep_ib),
                'hook_script': str(hook_path),
            })
            script_lines.append(
                f'# Chain {leg}: {a} -> {int_name} -> {b}\n'
                f'if [ -x "{hook_path}" ] && [ -d "{fep_ai}/1" ]; then\n'
                f'  "{hook_path}" "{fep_ai}/1"\n'
                f'fi'
            )

    stage_script.write_text('\n'.join(script_lines) + '\n')
    stage_script.chmod(0o755)
    log('chain-intermediate-poses: wrote {} ({} chain hooks)'.format(stage_script.name, len(hooks)))
    return {'script': str(stage_script), 'chains': hooks}


def radius_text(radius):
    """setupFEP/qligfep parse the radius with int(); pass integral radii without a decimal point."""
    return '{:g}'.format(radius)


# ----------------------------------------------------------------------------- orchestration
def prepare_output(out, overwrite):
    if out.exists():
        present = [p for p in out.iterdir() if p.name not in JOB_FILES and not p.name.startswith('qligfep_setup.')]
        if present and not overwrite:
            raise RuntimeError('{} already contains {}; use --overwrite to replace the stage directories'
                               .format(out, ', '.join(sorted(p.name for p in present))))
        for path in present:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    out.mkdir(parents=True, exist_ok=True)


def versions():
    info = {'python': sys.version.split()[0]}
    try:
        import QligFEP
        from QligFEP.settings.settings import BIN, ROOT_DIR
        info['QligFEP'] = getattr(QligFEP, '__version__', None)
        info['Q_binaries'] = str(BIN)
        result = subprocess.run(['git', '-C', str(ROOT_DIR), 'rev-parse', '--short', 'HEAD'],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
        info['Q_repository_commit'] = result.stdout.strip() or None
    except ImportError:
        pass
    return info


def pose_from_system(args, ligands):
    """Replace one ligand's coordinates by those of a residue in the system frame (bond-graph match)."""
    import networkx as nx
    import numpy as np
    from networkx.algorithms import isomorphism
    from rdkit import Chem
    resname, name = args.pose_from_system
    ligand = next(l for l in ligands if l['name'] == name)
    atoms = [a for a in read_pdb(args.system) if a['resname'].upper() == resname]
    copies = sorted({(a['chain'], a['resid']) for a in atoms})
    if len(copies) != 1:
        raise ValueError('--pose-from-system: {} copies of residue {} in {}; need exactly one'.format(
            len(copies), resname, args.system.name))
    xyz = np.array([a['xyz'] for a in atoms])
    frame = nx.Graph()
    frame.add_nodes_from((i, {'el': a['el']}) for i, a in enumerate(atoms))
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            ei, ej = atoms[i]['el'], atoms[j]['el']
            if ei in COVALENT and ej in COVALENT and not (ei == ej == 'H') and \
                    np.linalg.norm(xyz[i] - xyz[j]) < COVALENT[ei] + COVALENT[ej] + 0.45:
                frame.add_edge(i, j)
    mol = ligand['mol']
    sdf = nx.Graph()
    sdf.add_nodes_from((a.GetIdx(), {'el': a.GetSymbol()}) for a in mol.GetAtoms())
    sdf.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    matcher = isomorphism.GraphMatcher(sdf, frame, node_match=lambda a, b: a['el'] == b['el'])
    if not matcher.is_isomorphic():
        found = Chem.RWMol()
        for a in atoms:
            found.AddAtom(Chem.Atom(a['el']))
        for i, j in frame.edges():
            found.AddBond(i, j, Chem.BondType.SINGLE)
        raise ValueError('--pose-from-system: residue {} ({} atoms, connectivity {}) is not ligand {} ({} atoms, {}). '
                         'Check that the SDF entry is the simulated molecule (isomer, protonation, explicit H)'.format(
                             resname, len(atoms), Chem.MolToSmiles(found.GetMol(), canonical=True),
                             name, mol.GetNumAtoms(), ligand['smiles']))
    pose = Chem.Mol(mol)
    conformer = pose.GetConformer() if pose.GetNumConformers() else None
    if conformer is None:
        conformer = Chem.Conformer(pose.GetNumAtoms())
        pose.AddConformer(conformer, assignId=True)
        conformer = pose.GetConformer()
    for i, j in matcher.mapping.items():
        conformer.SetAtomPosition(i, xyz[j].tolist())
    conformer.Set3D(True)
    Chem.AssignStereochemistryFrom3D(pose)
    if Chem.MolToSmiles(pose) != Chem.MolToSmiles(mol) and mol.GetNumConformers() and mol.GetConformer().Is3D():
        log('NOTE --pose-from-system: stereochemistry of {} in the frame differs from the SDF; the frame wins'.format(name))
    for key, value in mol.GetPropsAsDict(includePrivate=False, includeComputed=False).items():
        pose.SetProp(key, str(value))
    pose.SetProp('_Name', name)
    ligand['mol'] = pose
    if resname not in {n.upper() for n in args.ligand_resname}:
        args.ligand_resname.append(resname)
    log('{}: pose taken from {} {}{} of {} ({} atoms matched by bond graph)'.format(
        name, resname, copies[0][0].strip(), copies[0][1].strip(), args.system.name, len(atoms)))


def run_local(args):
    import numpy as np
    for path in (args.system, args.ligands):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    args.system, args.out = args.system.resolve(), args.out.resolve()
    if args.ligands is not None:
        args.ligands = args.ligands.resolve()
    if args.network:
        args.network = args.network.resolve()
    if getattr(args, 'intermediates_smi', None):
        args.intermediates_smi = args.intermediates_smi.resolve()
    prepare_output(args.out, args.overwrite)
    out = args.out
    manifest = {'created': datetime.datetime.now().isoformat(timespec='seconds'), 'command': sys.argv,
                'inputs': {'system': str(args.system), 'system_sha256': sha256(args.system),
                           'ligands': str(args.ligands) if args.ligands else None,
                           'ligands_sha256': sha256(args.ligands) if args.ligands else None},
                'settings': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
                             if k not in ('system', 'ligands', 'out', 'slurm', 'dry_run')},
                'versions': versions(), 'stages': {}}

    def save():
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')

    if args.pose_from_system:
        resname, _, posed_name = args.pose_from_system.partition('=')
        if not resname or not posed_name:
            raise ValueError('--pose-from-system expects RESNAME=LIGAND, e.g. UNK=2cb')
        args.pose_from_system = (resname.upper(), posed_name)
    ligands = [] if args.ligands is None else read_ligands(
        args.ligands, args.exp_key, posed={args.align_to} if args.align_to else None,
        unposed={args.pose_from_system[1]} if args.pose_from_system else ())
    for option, wanted in (('--align-to', args.align_to), ('--pose-from-system', args.pose_from_system and
                                                           args.pose_from_system[1])):
        if wanted and wanted not in {l['name'] for l in ligands}:
            raise ValueError('{} {}: no ligand of that title in {} ({})'.format(
                option, wanted, args.ligands, ', '.join(l['name'] for l in ligands)))
    if args.pose_from_system:
        pose_from_system(args, ligands)
    log('{} ligands: {}; force field {}'.format(
        len(ligands), ', '.join('{} ({:+d})'.format(l['name'], l['charge']) for l in ligands), args.ff))
    try:
        if args.align_to:
            manifest['stages']['align'] = stage_align(args, out, ligands)
            save()
            if args.stop_after == 'align':
                return 0
        if getattr(args, 'intermediates_smi', None):
            added_ints = load_and_align_intermediates(args.intermediates_smi, ligands, seed=args.seed)
            manifest['intermediates'] = [
                {'name': l['name'], 'smiles': l['smiles'], 'parents': l.get('parents', [])}
                for l in added_ints
            ]
            save()
        poses = [np.array(l['mol'].GetConformer().GetPositions()) for l in ligands]
        heavy_poses = [pose[[a.GetIdx() for a in l['mol'].GetAtoms() if a.GetAtomicNum() > 1]]
                       for pose, l in zip(poses, ligands)]
        center = list(args.center) if args.center else [round(float(c), 3) for c in np.vstack(poses).mean(axis=0)]
        manifest['center'] = center
        log('sphere centre {} Å, radius {} Å'.format(center, args.radius))
        manifest['stages']['convert'] = stage_convert(args, out, center, poses)
        manifest['ligand_min_contact'] = ligand_contacts(ligands, out / '1_convert' / 'system_q.pdb')
        save()
        if args.stop_after == 'convert':
            return 0
        manifest['stages']['sphere'] = stage_sphere(args, out, out / '1_convert' / 'system_q.pdb', center, heavy_poses)
        save()
        if args.stop_after == 'sphere':
            return 0
        manifest['stages']['ligands'] = stage_ligands(args, out, ligands, center)
        save()
        if args.stop_after == 'ligands':
            return 0
        manifest['stages']['network'] = stage_network(args, out, ligands)
        save()
        if args.stop_after == 'network':
            return 0
        manifest['stages']['fep'] = stage_fep(args, out, ligands)
        manifest['completed'] = datetime.datetime.now().isoformat(timespec='seconds')
        save()
    except Exception as error:
        manifest['error'] = str(error)
        save()
        raise
    log('done. Next:\n  qfep_workflow {0} -r 1 --dry-run   # smoke test preview\n'
        '  qfep_workflow {0} -r 1             # submit replicate 1, read its eq*.log, then\n'
        '  qfep_workflow {0}                  # the remaining replicates'.format(out / '4_fep'))
    return 0


def forwarded_arguments(argv):
    """argv without the launcher-only flags, for the job command line."""
    return [item for item in argv if item not in ('--slurm', '--dry-run')]


def write_job(out, name, python_args, args):
    if str(out).startswith('/tmp') or str(Path.cwd()).startswith('/tmp'):
        raise RuntimeError('compute nodes usually cannot see this node\'s /tmp; use an output on a shared file system')
    out.mkdir(parents=True, exist_ok=True)
    job = out / 'qligfep_setup.slurm'
    command = ' '.join(shlex.quote(a) for a in [sys.executable, '-m', 'QligFEP.pipeline.qligfep_setup'] + python_args)
    optional = ['#SBATCH --{}={}'.format(key, value) for key, value in
                (('partition', args.partition), ('qos', args.qos), ('account', args.account)) if value]
    job.write_text('\n'.join([
        '#!/bin/bash',
        '#SBATCH -J qsetup_{}'.format(name[:40]),
    ] + optional + [
        '#SBATCH --nodes=1',
        '#SBATCH --ntasks=1',
        '#SBATCH --cpus-per-task={}'.format(args.cpus),
        '#SBATCH --mem={}'.format(args.mem),
        '#SBATCH --time={}'.format(args.walltime),
        '#SBATCH -o {}/qligfep_setup.%j.out'.format(out),
        '# runs with the Python (and environment) that wrote this script',
        'set -euo pipefail',
        'cd {}'.format(shlex.quote(str(Path.cwd()))),
        command,
        '']))
    return job


def submit_job(job, dry_run):
    command = ['sbatch', '--parsable', str(job)]
    print('  ' + ' '.join(shlex.quote(c) for c in command))
    if dry_run:
        return None
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if result.returncode != 0:
        raise RuntimeError('sbatch failed: ' + result.stderr.strip())
    jobid = result.stdout.strip().split(';')[0]
    print('  submitted job ' + jobid)
    return jobid


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    args = p.parse_args(argv)
    if args.ligands is None and (args.stop_after != 'convert' or not args.center):
        p.error('--ligands is required, unless --stop-after convert and --center are given (name conversion only)')
    if args.slurm:
        out = args.out.resolve()
        python_args = [str(Path(a).resolve()) if a in (str(args.system), str(args.ligands), str(args.out)) else a
                       for a in forwarded_arguments(argv)]
        try:
            job = write_job(out, out.name, python_args, args)
            print('wrote ' + str(job))
            submit_job(job, args.dry_run)
        except (OSError, RuntimeError) as error:
            print('ERROR: {}'.format(error), file=sys.stderr)
            return 1
        return 0
    if args.dry_run:
        p.error('--dry-run applies to --slurm; use --stop-after to run stages partially')
    try:
        return run_local(args)
    except (OSError, RuntimeError, ValueError) as error:
        print('ERROR: {}'.format(error), file=sys.stderr)
        return 1


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
