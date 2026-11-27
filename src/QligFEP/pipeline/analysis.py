"""Analyse finished FEP runs in one command: check, stage, ddG, convergence, summary (qfep_analysis).

  qfep_analysis windowed ROOT [--mapping M] [--out DIR] [--exp-key KEY]   windowed QligFEP
  qfep_analysis neq      ROOT [--mapping M] [--out DIR] [--exp-key KEY]   NEQ2 QligFEP
  qfep_analysis resfep   LEGS [--out DIR] [--exp-fold CSV] [--exp-bind CSV]   QresFEP

ROOT holds the legs 1.water/ and 2.protein/ (a setupFEP / qligfep_setup 4_fep folder); LEGS holds the
QresFEP legs (holo/, apo/, tripeptide/ from qresfep_setup, or protein/ and tripeptide/). Steps, all
printed:
  1 check    qfep_workflow --check: diagnosis of every replicate, readiness per perturbation
  2 stage    qfep_workflow --stage: a symlink copy of the ready perturbations and their usable
             replicates renumbered 1..n, which is what the analysers need (default: <ROOT>/../5_analysis/
             <method> for a 4_fep folder, analysis/ next to a folder named legs, else <ROOT>/analysis;
             --overwrite replaces an earlier staged folder)
  3 ddG      the method's analyser in the staged folder:
               windowed  qligfep_analyze (BAR by default, --qc replicate/cycle tables, plots)
               neq       qligfep_neq_analyze (BAR on the forward/reverse switching work per replicate)
               resfep    qresfep_analyze for every leg pair present:
                           holo - apo               -> ddG_bind.csv (binding change caused by the mutation)
                           apo|protein - tripeptide -> ddG_fold.csv (stability change)
  4 converge qfep_convergence windowed|neq on the staged folder (--no-convergence skips it; the
             windowed analysis needs the raw *.en energy files)
  5 summary  analysis_summary.csv, including the ddG without the replicates the convergence analysis
             flags (for comparison only: a flag is a reason to inspect a replicate, not to drop it)
Signs: ddG(A->B) = dG_protein - dG_water, positive = B binds more weakly than A. Positive ddG_bind:
the ligand binds the mutant more weakly. Positive ddG_fold: the mutation destabilises the protein.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys

from . import neq_convergence, windowed_convergence, workflow

ANALYSERS = {'qligfep_analyze': 'QligFEP.analyze_FEP', 'qligfep_neq_analyze': 'QligFEP.analyze_neq',
             'qresfep_analyze': 'QligFEP.analyze_resfep'}
RESFEP_PAIRS = (('holo', 'apo', 'ddG_bind'), ('apo', 'tripeptide', 'ddG_fold'), ('protein', 'tripeptide', 'ddG_fold'))


def run(cmd, cwd=None, ok=(0,)):
    """Run a Q analyser (installed console script, or the module with this Python)."""
    if shutil.which(cmd[0]) is None and cmd[0] in ANALYSERS:
        cmd = [sys.executable, '-m', ANALYSERS[cmd[0]]] + cmd[1:]
    print('\n$ ' + ' '.join(cmd) + ('   (in {})'.format(cwd) if cwd else ''), flush=True)
    code = subprocess.call(cmd, cwd=cwd)
    if code not in ok:
        raise RuntimeError('command failed with exit code {}'.format(code))
    return code


def call(label, function, argv, ok=(0,)):
    """Run one of this package's tools in-process, printed like a command."""
    print('\n$ {} {}'.format(label, ' '.join(argv)), flush=True)
    code = function(argv)
    if code not in ok:
        raise RuntimeError('{} failed with exit code {}'.format(label, code))
    return code


def read_csv(path):
    return list(csv.DictReader(open(path))) if os.path.isfile(path) else []


def default_out(root, method):
    if os.path.basename(root) == '4_fep':
        return os.path.join(os.path.dirname(root), '5_analysis', method)
    if os.path.basename(root) == 'legs':
        return os.path.join(os.path.dirname(root), 'analysis')
    return os.path.join(root, 'analysis')


def prepare_out(out, overwrite):
    if os.path.isdir(out) and os.listdir(out):
        if not overwrite:
            raise ValueError('{} exists and is not empty (use --overwrite to replace it)'.format(out))
        if not os.path.isfile(os.path.join(out, 'replicate_map.tsv')):
            raise ValueError('{} is not a staged analysis folder (no replicate_map.tsv); not removing it'
                             .format(out))
        shutil.rmtree(out)  # symlinks and analysis outputs only; rmtree does not follow the links


def check_and_stage(root, out, mapping, min_replicates, what):
    common = ['--min-replicates', str(min_replicates)] + (['--mapping', mapping] if mapping else [])
    if call('qfep_workflow', workflow.main, [root, '--check'] + common, ok=(0, 3)) == 3:
        print('\nnot every {} is ready; continuing with the ready ones'.format(what))
    call('qfep_workflow', workflow.main, [root, '--stage', out] + common, ok=(0, 3))
    if not os.path.isfile(os.path.join(out, 'replicate_map.tsv')):
        raise ValueError('nothing was staged: no {} has enough usable replicates in every leg'.format(what))


def mapping_path(root, given):
    mapping = os.path.abspath(given or os.path.join(root, 'mapping.json'))
    if not os.path.isfile(mapping):
        raise ValueError('no mapping JSON {} (the analyser needs it; pass --mapping)'.format(mapping))
    return mapping


def num(value, sign=True):
    try:
        return ('{:+.2f}' if sign else '{:.2f}').format(float(value))
    except (TypeError, ValueError):
        return 'n/a'


# ------------------------------------------------------------------------------------ windowed
def analyse_windowed(args, root, out):
    mapping = mapping_path(root, args.mapping)
    target = args.target or os.path.basename(os.path.dirname(root) if os.path.basename(root) == '4_fep' else root)
    check_and_stage(root, out, mapping, args.min_replicates, 'edge')
    cmd = ['qligfep_analyze', '-t', target, '-j', os.path.basename(mapping), '-m', args.method, '--qc']
    if args.exp_key:
        cmd += ['-exp', args.exp_key]
    run(cmd, cwd=out)
    if not args.no_convergence:
        call('qfep_convergence windowed', windowed_convergence.main, [out, '-T', args.temperature])
    conv = {r['name']: r for r in read_csv(os.path.join(out, 'windowed_convergence', 'ddG.csv'))}
    rows = []
    ddg_json = os.path.join(out, 'mapping_ddG.json')
    for e in (json.load(open(ddg_json)).get('edges', []) if os.path.isfile(ddg_json) else []):
        if e.get('Q_ddG_avg') is None:
            continue
        name = 'FEP_{}_{}'.format(e['from'], e['to'])
        c = conv.get(name, {})
        rows.append({'edge': name, 'ddG': e['Q_ddG_avg'], 'ddG_sem': e.get('Q_ddG_sem'),
                     'ddG_unflagged': c.get('ddG_unflagged', ''), 'ddG_unflagged_sem': c.get('ddG_unflagged_sem', ''),
                     'flagged': c.get('excluded', ''), 'ddG_exp': e.get(args.exp_key, '') if args.exp_key else ''})
    fields = ['edge', 'ddG', 'ddG_sem', 'ddG_unflagged', 'ddG_unflagged_sem', 'flagged'] + \
        (['ddG_exp'] if args.exp_key else [])
    with open(os.path.join(out, 'analysis_summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('\n== summary ({}; ddG({}) kcal/mol, mean ± SEM over replicates)'.format(out, args.method))
    for r in rows:
        line = '  {:<28} {} ± {}'.format(r['edge'], num(r['ddG']), num(r['ddG_sem'], False))
        if r['flagged']:
            line += '   without flagged [{}]: {} ± {}'.format(
                r['flagged'], num(r['ddG_unflagged']), num(r['ddG_unflagged_sem'], False))
        print(line)
    print('\nfiles: {}  (analysis_summary.csv, {}_*, windowed_convergence/)'.format(out, target))


# ------------------------------------------------------------------------------------- NEQ2
def analyse_neq(args, root, out):
    mapping = mapping_path(root, args.mapping)
    check_and_stage(root, out, mapping, args.min_replicates, 'edge')
    cmd = ['qligfep_neq_analyze', '-p', '2.protein', '-w', '1.water', '-T', args.temperature, '-u', 'kcal',
           '-j', os.path.basename(mapping), '-o', 'neq_results.csv']  # --stage copies it under its own name
    if args.exp_key:
        cmd += ['-exp', args.exp_key]
    run(cmd, cwd=out)
    if not args.no_convergence:
        call('qfep_convergence neq', neq_convergence.main, [out, '-T', args.temperature])
    conv = {r['edge']: r for r in read_csv(os.path.join(out, 'neq_convergence', 'ddG.csv'))}
    rows = []
    for r in read_csv(os.path.join(out, 'neq_results.csv')):
        c = conv.get(r['edge'], {})
        rows.append({'edge': r['edge'], 'ddG': r['ddG_kcal'], 'ddG_sem': r['ddG_sem_kcal'],
                     'n_replicates': r['n_replicates'], 'overlap_protein': r['overlap_protein'],
                     'overlap_water': r['overlap_water'], 'lost_switches_protein': r['n_failed_protein'],
                     'lost_switches_water': r['n_failed_water'], 'ddG_unflagged': c.get('ddG_unflagged', ''),
                     'ddG_unflagged_sem': c.get('ddG_unflagged_sem', ''),
                     'flagged_replicates': c.get('excluded_replicates', '')})
    fields = ['edge', 'ddG', 'ddG_sem', 'n_replicates', 'overlap_protein', 'overlap_water',
              'lost_switches_protein', 'lost_switches_water', 'ddG_unflagged', 'ddG_unflagged_sem',
              'flagged_replicates']
    with open(os.path.join(out, 'analysis_summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print('\n== summary ({}; ddG kcal/mol, mean ± SEM over replicates)'.format(out))
    for r in rows:
        line = '  {:<28} {} ± {}  ({} reps; overlap {}/{}; lost switches {}/{})'.format(
            r['edge'], num(r['ddG']), num(r['ddG_sem'], False), r['n_replicates'],
            num(r['overlap_protein'], False), num(r['overlap_water'], False),
            r['lost_switches_protein'], r['lost_switches_water'])
        if r['flagged_replicates']:
            line += '\n  {:<28} without flagged reps [{}]: {} ± {}'.format(
                '', r['flagged_replicates'], num(r['ddG_unflagged']), num(r['ddG_unflagged_sem'], False))
        print(line)
    print('\nfiles: {}  (analysis_summary.csv, neq_results.csv, neq_convergence/)'.format(out))


# ----------------------------------------------------------------------------------- QresFEP
def analyse_resfep(args, legs, out):
    check_and_stage(legs, out, None, args.min_replicates, 'mutation')
    present = {d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))}
    results = {}
    for a, b, quantity in RESFEP_PAIRS:
        if a in present and b in present and quantity not in results:
            cmd = ['qresfep_analyze', '-p', a, '-t', b, '-T', args.temperature, '-e', args.estimator,
                   '-o', quantity + '.csv']
            exp = args.exp_bind if quantity == 'ddG_bind' else args.exp_fold
            if exp:
                cmd += ['-exp', os.path.abspath(exp)]
            run(cmd, cwd=out)
            results[quantity] = ('{} - {}'.format(a, b), read_csv(os.path.join(out, quantity + '.csv')))
    if not results:
        raise ValueError('{}: no leg pair to analyse (found {})'.format(out, sorted(present)))
    conv = os.path.join(out, 'windowed_convergence')
    if not args.no_convergence:
        call('qfep_convergence windowed', windowed_convergence.main, [out, '-T', args.temperature])
    flags = {(r['name'], r['leg']): r.get('flagged', '') for r in read_csv(os.path.join(conv, 'summary.csv'))}
    rows = {}
    for quantity, (legs_used, table) in results.items():
        a, b = legs_used.split(' - ')
        for r in table:
            row = rows.setdefault(r['mutation'], {'mutation': r['mutation']})
            row[quantity] = r['ddG_fold']        # qresfep_analyze names the difference ddG_fold
            row[quantity + '_sem'] = r['ddG_fold_sem']
            row['n_' + a], row['n_' + b] = r['n_protein'], r['n_tripeptide']
            for leg in (a, b):
                f = flags.get(('FEP_' + r['mutation'], leg), '')
                if f:
                    row['flagged_' + leg] = f
    fields = ['mutation']
    for q in ('ddG_bind', 'ddG_fold'):
        if q in results:
            fields += [q, q + '_sem']
    leg_names = [l for l in ('holo', 'apo', 'protein', 'tripeptide') if l in present]
    fields += ['n_' + l for l in leg_names] + ['flagged_' + l for l in leg_names]
    with open(os.path.join(out, 'analysis_summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for m in sorted(rows):
            w.writerow(rows[m])
    print('\n== summary ({}; kcal/mol, mean ± SEM over replicates)'.format(out))
    for m in sorted(rows):
        r = rows[m]
        parts = ['{} {} ± {}'.format(q, num(r.get(q)), num(r.get(q + '_sem'), False))
                 for q in ('ddG_bind', 'ddG_fold') if q in results]
        counts = ' '.join('{} {}'.format(l, r.get('n_' + l, '-')) for l in leg_names)
        flagged = '; '.join('{}: {}'.format(l, r['flagged_' + l]) for l in leg_names if r.get('flagged_' + l))
        print('  {:<12} {}   (replicates: {}){}'.format(m, '   '.join(parts), counts,
                                                       '   flagged ' + flagged if flagged else ''))
    print('\nfiles: {}  (analysis_summary.csv, ddG_*.csv, windowed_convergence/)'.format(out))


# ------------------------------------------------------------------------------------- CLI
def parser():
    p = argparse.ArgumentParser(description='Analyse finished FEP runs: check, stage, the Q analyser, '
                                            'convergence plots and a summary table.')
    sub = p.add_subparsers(dest='method', required=True, metavar='{windowed,neq,resfep}')

    def common(q, root_help, default_out_help):
        q.add_argument('root', help=root_help)
        q.add_argument('--out', help='staged analysis folder (default {})'.format(default_out_help))
        q.add_argument('--overwrite', action='store_true', help='replace an earlier staged analysis folder')
        q.add_argument('-T', '--temperature', default='298', help='temperature folder (default 298)')
        q.add_argument('--min-replicates', type=int, default=3, help='usable replicates every leg needs (default 3)')
        q.add_argument('--no-convergence', action='store_true', help='skip the convergence analysis and plots')

    w = sub.add_parser('windowed', help='windowed QligFEP (qligfep_analyze)')
    common(w, '4_fep folder (1.water/, 2.protein/, mapping.json)', '../5_analysis/windowed for a 4_fep folder')
    w.add_argument('--mapping', help='mapping JSON (default ROOT/mapping.json)')
    w.add_argument('--target', help='name used in the plots and result files (default: the project folder)')
    w.add_argument('-m', '--method', dest='estimator_method', default='ddGbar',
                   choices=('ddG', 'ddGf', 'ddGr', 'ddGos', 'ddGbar'),
                   help='estimator reported by qligfep_analyze (default ddGbar)')
    w.add_argument('--exp-key', help='key of the experimental ddG in the mapping JSON edges')

    n = sub.add_parser('neq', help='NEQ2 QligFEP (qligfep_neq_analyze)')
    common(n, 'NEQ2 4_fep folder (1.water/, 2.protein/, mapping.json)', '../5_analysis/neq for a 4_fep folder')
    n.add_argument('--mapping', help='mapping JSON (default ROOT/mapping.json)')
    n.add_argument('--exp-key', help='key of the experimental ddG in the mapping JSON edges')

    r = sub.add_parser('resfep', help='QresFEP mutations (qresfep_analyze)')
    common(r, 'folder holding the legs (holo/apo/tripeptide or protein/tripeptide)', '<legs>/../analysis')
    r.add_argument('-e', '--estimator', default='dG_bar', choices=('dG', 'dG_forward', 'dG_reverse', 'dG_bar'),
                   help='estimator reported by qresfep_analyze (default dG_bar)')
    r.add_argument('--exp-fold', help='CSV with mutation,ddG_exp for the folding ddG')
    r.add_argument('--exp-bind', help='CSV with mutation,ddG_exp for the binding ddG')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    root = os.path.abspath(args.root)
    out = os.path.abspath(args.out or default_out(root, args.method))
    try:
        prepare_out(out, args.overwrite)
        if args.method == 'windowed':
            args.method = args.estimator_method
            analyse_windowed(args, root, out)
        elif args.method == 'neq':
            analyse_neq(args, root, out)
        else:
            analyse_resfep(args, root, out)
    except (OSError, RuntimeError, ValueError) as error:
        print('ERROR: {}: {}'.format(root, error), file=sys.stderr)
        return 1
    return 0


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
