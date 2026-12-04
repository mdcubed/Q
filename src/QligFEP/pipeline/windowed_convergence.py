"""Convergence analysis of windowed QligFEP / QresFEP runs, per leg, replicate and lambda window.

Input: a folder holding the legs of a windowed calculation (for example a staged `5_analysis/...`
folder or `4_fep/` with `1.water/` and `2.protein/`, or a QresFEP `legs/` folder with `holo/`,
`apo/`, `tripeptide/`), laid out as
    <root>/<leg>/FEP_<name>/FEP<stage>/<temperature>/<replicate>/{qfep.inp, md_*.en}
Every replicate is recomputed from its raw Q energy files (`*.en`, the EQtot of each state), with
the kT, skipped points and window order of its own qfep.inp, so the per-replicate BAR and Zwanzig
values reproduce qfep / qligfep_analyze / qresfep_analyze. Each stage is oriented from state-1
lambda 1 to 0 (a stage run from 0 to 1 changes sign, as in qresfep_analyze); stages are summed.

For every perturbation it writes (into <root>/windowed_convergence/ unless -o is given):
  <name>_replicates.png        per replicate: BAR dG with block SEM, Zwanzig forward and minus
                               reverse, the leg mean +/- SEM and median; flagged replicates red
  <name>_<leg>_lambda.png      cumulative dG along the windows for every replicate (where does an
                               outlier depart?), per-window deviation from the median of the
                               replicates, and per-window forward/reverse hysteresis
  <name>_<leg>_time.png        per replicate: dG from the first x% (forward in time) and the last x%
                               (reverse in time) of every window's samples
  <name>_replicates.csv, <name>_windows.csv, summary.csv, ddG.csv

A replicate is flagged (= treat as not converged, inspect it) when
  outlier      its BAR dG is far from the other replicates of the leg: robust z (median/MAD) above
               --z-max AND more than --dev-min kcal/mol from the median (needs >= 4 replicates)
  hysteresis   Zwanzig forward and reverse disagree: |dGf + dGr| > --max-hysteresis kcal/mol
  drift        dG from the first and the second half of every window differ by > --max-drift
  no_data      a window has no energies (crashed or incomplete run)
and gets a note for
  bad_windows  windows whose own forward/reverse hysteresis exceeds --window-hysteresis,
               listed as lambda ranges (poor overlap between neighbouring windows)
ddG.csv: protein - water (ligand FEP), holo - apo (dG_bind) and apo|protein - tripeptide
(dG_fold), difference of the leg means with combined SEM as the analysers do, also without the
flagged replicates (for comparison only: a flag is a reason to inspect, not to drop).
"""
import argparse
import csv
import glob
import math
import os
import re
import sys

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from QligFEP.estimators import (  # noqa: E402
    IncompleteReplicateError,
    UnsupportedHamiltonianError,
    bar_many,
    detect_equilibration,
    load_energies_npz,
    load_replicate_data,
    mbar_dg,
    parse_qfep_inp,
    read_en,
    replicate_adjacent_works,
    replicate_equilibration_series,
    replicate_estimate,
    replicate_hamiltonian,
    replicate_trim_offsets,
    thin_indices,
    thin_replicates_dg,
    window_autocorrelation_summary,
    zwanzig,
)

MIN_REPS_OUTLIER = 4             # a median/MAD outlier test needs at least this many replicates
FLAG_COLOR, FWD_COLOR, REV_COLOR = '#d62728', '#2a9d3c', '#2f4fd8'
SKIP_DIRS = ('.retry_archive', '.archive', 'windowed_convergence', 'neq_convergence')
LEG_PAIRS = (('protein', 'water', 'ddG'), ('holo', 'apo', 'ddG_bind'),
             ('apo', 'tripeptide', 'ddG_fold'), ('protein', 'tripeptide', 'ddG_fold'))
TIME_FRACTIONS = np.round(np.arange(0.1, 1.01, 0.1), 2)


# ----------------------------------------------------------------------------------- reading


def rep_key(name):
    return (0, int(name), '') if name.isdigit() else (1, 0, name)


def find_legs(root):
    legs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and name not in SKIP_DIRS and (
                glob.glob(os.path.join(d, 'FEP_*', 'FEP*', '*', '*', 'qfep.inp'))
                or glob.glob(os.path.join(d, 'FEP_*', 'FEP*', '*', '*', 'energies.npz'))
                or glob.glob(os.path.join(d, 'FEP_*', 'FEP*', '*', '*', '*.fhe'))):
            legs.append((name, d))
    return legs


def find_roots(parent):
    roots = set()
    for dirpath, dirnames, _ in os.walk(parent, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.') and d not in SKIP_DIRS)
        fep = [d for d in dirnames if d.startswith('FEP_')]
        if fep:
            if any(glob.glob(os.path.join(dirpath, d, 'FEP*', '*', '*', 'qfep.inp'))
                   or glob.glob(os.path.join(dirpath, d, 'FEP*', '*', '*', 'energies.npz'))
                   or glob.glob(os.path.join(dirpath, d, 'FEP*', '*', '*', '*.fhe')) for d in fep):
                roots.add(os.path.dirname(dirpath))
            dirnames[:] = [d for d in dirnames if not d.startswith('FEP_')]
    return sorted(roots)


def stage_dirs(fep_dir):
    return sorted((d for d in glob.glob(os.path.join(fep_dir, 'FEP*'))
                   if os.path.isdir(d) and re.match(r'FEP\d+$', os.path.basename(d))),
                  key=lambda d: int(os.path.basename(d)[3:]))


def pick_temperature(stage, temperature):
    temps = sorted(d for d in os.listdir(stage)
                   if os.path.isdir(os.path.join(stage, d)) and re.match(r'^\d+(\.\d+)?$', d))
    if temperature is not None:
        name = [t for t in temps if float(t) == float(temperature)]
        return name[0] if name else None
    if not temps:
        return None
    if len(temps) != 1:
        raise SystemExit('%s: %d temperature folders %s; choose one with -T'
                         % (stage, len(temps), temps))
    return temps[0]


def _nonlinear_stage(sdir, rdir, equil):
    """Stage dict for a nonlinear (soft-core) replicate, analysed from measured foreign work.

    Uses the shared loader / trim / estimator of ``QligFEP.estimators`` (the same routing
    as ``compute_replicate_dg``): neighbour works are the measured ``W_k`` of the same
    frames, never ``SUM_k @ dlambda``.
    """
    stage = {'stage': os.path.basename(sdir), 'dir': rdir, 'hamiltonian': 'nonlinear',
             'windows': [], 'raw_windows': [], 'missing': [], 'files': []}
    try:
        data = load_replicate_data(rdir)
    except (IncompleteReplicateError, UnsupportedHamiltonianError, OSError, ValueError) as exc:
        stage.update(kT=float('nan'), skip=0, missing=[str(exc)])
        return stage
    t0s = replicate_trim_offsets(data, auto_equil=(equil == 'auto'))
    stage.update(kT=data.kT, skip=data.skip, files=list(data.labels), data=data, t0s=t0s)
    for w, win in enumerate(data.blocks):
        lam = data.lambdas[w]
        short = [blk.label for b, blk in enumerate(win) if blk.n_frames <= t0s[w][b] + 2]
        if short:
            stage['missing'].extend(short)
            stage['raw_windows'].append(None)
            stage['windows'].append(None)
            continue
        # The arrays only carry frame counts / lambdas; works are taken from stage['data'].
        stage['raw_windows'].append((lam, win[0].works))
        stage['windows'].append((lam, win[0].works[t0s[w][0]:]))
    return stage


def load_replicates(fep_dir, temperature, equil='fixed'):
    """{replicate: [stage dict]}; a stage dict holds the windows of one qfep run."""
    stages = stage_dirs(fep_dir)
    reps = {}
    for sdir in stages:
        tname = pick_temperature(sdir, temperature)
        if tname is None:
            continue
        for rdir in sorted(glob.glob(os.path.join(sdir, tname, '*')),
                           key=lambda p: rep_key(os.path.basename(p))):
            if not os.path.isdir(rdir):
                continue
            if replicate_hamiltonian(rdir) == 'nonlinear':
                reps.setdefault(os.path.basename(rdir), []).append(
                    _nonlinear_stage(sdir, rdir, equil))
                continue
            inp = os.path.join(rdir, 'qfep.inp')
            npz_path = os.path.join(rdir, 'energies.npz')
            if not os.path.isfile(inp) and not os.path.isfile(npz_path):
                continue
            if os.path.isfile(inp):
                nstates, kt, skip, files = parse_qfep_inp(inp)
            else:
                loaded = load_energies_npz(npz_path)
                kt = loaded['kT'] or (0.001987204259 * float(tname))
                skip = 100 if loaded['skip'] is None else loaded['skip']
                files = loaded['files'] or [f'win_{i}' for i in range(len(loaded['windows']))]
                nstates = loaded['lambdas'].shape[1]

            raw_windows, windows, missing = [], [], []
            npz_loaded = None
            for idx, f in enumerate(files):
                en_path = os.path.join(rdir, f)
                lam, e = (read_en(en_path, nstates) if os.path.isfile(en_path) else (None, None))
                if (lam is None or e is None) and os.path.isfile(npz_path):
                    if npz_loaded is None:
                        npz_loaded = load_energies_npz(npz_path)
                    if idx < len(npz_loaded['windows']):
                        lam, e = npz_loaded['windows'][idx]
                if lam is None or e is None:
                    missing.append(f)
                    raw_windows.append(None)
                    windows.append(None)
                    continue
                if equil == 'auto':
                    de = e[:, 0] - e[:, 1] if e.shape[1] >= 2 else e[:, 0]
                    t0, _, _ = detect_equilibration(de)
                else:
                    t0 = skip
                if e.shape[0] <= t0 + 2:
                    missing.append(f)
                    raw_windows.append(None)
                    windows.append(None)
                else:
                    raw_windows.append((lam, e))
                    windows.append((lam, e[t0:]))
            reps.setdefault(os.path.basename(rdir), []).append(
                {'stage': os.path.basename(sdir), 'kT': kt, 'skip': skip, 'files': files,
                 'windows': windows, 'raw_windows': raw_windows, 'missing': missing, 'dir': rdir})
    n_stages = len([s for s in stages if pick_temperature(s, temperature)])
    return reps, n_stages


# ------------------------------------------------------------------------------- estimators

def _is_nonlinear(stage):
    return stage.get('hamiltonian') == 'nonlinear'


def pair_works(stage, a=0.0, b=1.0):
    """Forward/reverse works between neighbouring windows, from fraction a..b of each window.

    Nonlinear stages use the measured foreign work of the same frames (shared routing in
    ``QligFEP.estimators``); linear stages reconstruct ``E @ dlambda`` as before.
    """
    if _is_nonlinear(stage):
        return replicate_adjacent_works(stage['data'], stage['t0s'], (a, b))
    out = []
    w = stage['windows']
    for i in range(len(w) - 1):
        (l0, e0), (l1, e1) = w[i], w[i + 1]
        dl = l1 - l0
        s0 = e0[int(a * len(e0)):max(int(b * len(e0)), int(a * len(e0)) + 2)]
        s1 = e1[int(a * len(e1)):max(int(b * len(e1)), int(a * len(e1)) + 2)]
        out.append((s0 @ dl, -(s1 @ dl)))
    return out


def orientation(stage):
    """+1 if the stage runs state-1 lambda 1 -> 0 (the reported direction), else -1."""
    first, last = stage['windows'][0][0][0], stage['windows'][-1][0][0]
    return 1.0 if first >= last else -1.0


def _nonlinear_stage_estimate(stage, a=0.0, b=1.0, estimator='bar'):
    """Shared-estimator result (reported direction) for a nonlinear stage; dg NaN unless ok."""
    res = replicate_estimate(stage['data'], stage['t0s'], estimator=estimator, frac=(a, b))
    dg = res['dg'] if res['status'] == 'ok' and res['dg'] is not None else float('nan')
    return dg, res


def stage_dg(stage, a=0.0, b=1.0, estimator='bar'):
    if _is_nonlinear(stage):
        return _nonlinear_stage_estimate(stage, a, b, estimator)[0]
    if estimator == 'mbar':
        w = stage['windows']
        lams = np.vstack([lam for lam, _ in w])
        e_sub = [
            e[int(a * len(e)):max(int(b * len(e)), int(a * len(e)) + 2)]
            for _, e in w
        ]
        dg, _ = mbar_dg(lams, e_sub, stage['kT'])
        return orientation(stage) * dg
    beta = 1.0 / stage['kT']
    return orientation(stage) * float(bar_many(pair_works(stage, a, b), beta).sum())


def replicate_dg(stages, a=0.0, b=1.0, estimator='bar'):
    return sum(stage_dg(s, a, b, estimator=estimator) for s in stages)


def analyse_replicate(stages, args):
    """Totals, per-window values, block SEM and time series of one replicate."""
    est = getattr(args, 'estimator', 'bar')
    win = []   # per window pair, in reported direction, stages concatenated
    tot = {'dG_bar': 0.0, 'dG_mbar': 0.0, 'dGf': 0.0, 'dGr': 0.0}
    for s in stages:
        beta, sign = 1.0 / s['kT'], orientation(s)
        works = pair_works(s)
        lam1 = [w[0][0] for w in s['windows']]
        if _is_nonlinear(s):
            data = s['data']
            dg_b, res_b = _nonlinear_stage_estimate(s, estimator='bar')
            dfs = [p['dg'] for p in res_b['pairs']]
            series = [replicate_equilibration_series(data, i, 0) for i in range(data.n_windows)]
            ac_rows = window_autocorrelation_summary(data.lambdas, [None] * data.n_windows,
                                                     fixed_skip=s['skip'], series=series)
            dg_m, _ = _nonlinear_stage_estimate(s, estimator='mbar')
            tot['dG_mbar'] += dg_m  # NaN when no complete foreign target grid exists
        else:
            dfs = bar_many(works, beta)
            raw_w = s.get('raw_windows') or s['windows']
            raw_lams = np.vstack([w[0] for w in raw_w])
            raw_e = [w[1] for w in raw_w]
            ac_rows = window_autocorrelation_summary(raw_lams, raw_e, fixed_skip=s['skip'])
            lams_2d = np.vstack([w[0] for w in s['windows']])
            e_wins = [w[1] for w in s['windows']]
            dg_m, _ = mbar_dg(lams_2d, e_wins, s['kT'])
            tot['dG_mbar'] += sign * dg_m
        for i, ((wf, wr), df) in enumerate(zip(works, dfs)):
            zf, zr = zwanzig(wf, beta), zwanzig(wr, beta)
            ac = ac_rows[i]
            win.append({'stage': s['stage'], 'window': i + 1, 'lambda_from': lam1[i],
                        'lambda_to': lam1[i + 1], 'dG_bar': sign * df, 'dGf': sign * zf,
                        'dGr': sign * zr, 'hysteresis': zf + zr,
                        'g_fixed': ac['g_fixed'], 'n_eff_fixed': ac['n_eff_fixed'],
                        't0_auto': ac['t0_auto'], 'g_auto': ac['g_auto'],
                        'n_eff_auto': ac['n_eff_auto']})
            tot['dG_bar'] += sign * df
            tot['dGf'] += sign * zf
            tot['dGr'] += sign * zr
    k = args.blocks
    blocks = [replicate_dg(stages, j / float(k), (j + 1) / float(k), estimator=est) for j in range(k)]
    fwd = [replicate_dg(stages, 0.0, f, estimator=est) for f in TIME_FRACTIONS]
    rev = [replicate_dg(stages, 1.0 - f, 1.0, estimator=est) for f in TIME_FRACTIONS]
    first = replicate_dg(stages, 0.0, 0.5, estimator=est)
    second = replicate_dg(stages, 0.5, 1.0, estimator=est)
    return {
        'dG_bar': tot['dG_bar'] if est == 'bar' else tot['dG_mbar'],
        'dG_bar_only': tot['dG_bar'],
        'dG_mbar': tot['dG_mbar'],
        'dGf': tot['dGf'], 'dGr': tot['dGr'],
        'hysteresis': tot['dGf'] + tot['dGr'],
        'block_sem': float(np.std(blocks, ddof=1) / math.sqrt(k)) if k > 1 else float('nan'),
        'dG_first_half': first, 'dG_second_half': second, 'drift': second - first,
        'n_samples': int(min(len(w[1]) for s in stages for w in s['windows'])),
        'windows': win, 'time_fwd': fwd, 'time_rev': rev,
    }


def robust_z(values):
    v = np.asarray(values, float)
    med = np.nanmedian(v)
    scale = 1.4826 * np.nanmedian(np.abs(v - med))
    if not scale > 0:
        scale = np.nanstd(v, ddof=1) if np.sum(np.isfinite(v)) > 2 else float('nan')
    return med, (v - med) / scale if scale > 0 else np.full_like(v, np.nan)


def lambda_ranges(wins):
    """Compact 'stage:l0-l1' ranges of consecutive window pairs."""
    out, cur = [], None
    for w in wins:
        if cur and cur[0] == w['stage'] and cur[2] == w['window'] - 1:
            cur = (cur[0], cur[1], w['window'], cur[3], w['lambda_to'])
        else:
            if cur:
                out.append(cur)
            cur = (w['stage'], w['window'], w['window'], w['lambda_from'], w['lambda_to'])
    if cur:
        out.append(cur)
    return ','.join('%s:%.3f-%.3f' % (s, a, b) for s, _, _, a, b in out)


def analyse_leg(reps, n_stages, args):
    rows, results = [], {}
    for rep, stages in reps.items():
        row = {'replicate': rep, 'flags': '', 'notes': ''}
        missing = [m for s in stages for m in s['missing']]
        if len(stages) < n_stages or missing:
            row['flags'] = 'no_data'
            row['notes'] = ('missing %s' % ' '.join(missing[:3])) if missing else \
                'only %d of %d stages' % (len(stages), n_stages)
            rows.append(row)
            continue
        res = analyse_replicate(stages, args)
        results[rep] = res
        row.update({k: v for k, v in res.items() if not isinstance(v, list)})
        rows.append(row)
    ok = [r for r in rows if r['replicate'] in results]
    dg = np.array([r['dG_bar'] for r in ok], float)
    med, z = robust_z(dg) if dg.size else (float('nan'), np.array([]))
    if dg.size < MIN_REPS_OUTLIER:
        z = np.full(dg.size, np.nan)  # median/MAD is meaningless for so few replicates
    mean_all = float(dg.mean()) if dg.size else float('nan')
    for i, r in enumerate(ok):
        r['dev_from_median'] = dg[i] - med
        r['robust_z'] = z[i]
        r['loo_shift'] = mean_all - float(np.delete(dg, i).mean()) if dg.size > 1 else float('nan')
        flags, notes = [], []
        if dg.size >= MIN_REPS_OUTLIER and np.isfinite(z[i]) and abs(z[i]) > args.z_max \
                and abs(dg[i] - med) > args.dev_min:
            flags.append('outlier')
        if abs(r['hysteresis']) > args.max_hysteresis:
            flags.append('hysteresis')
        if abs(r['drift']) > args.max_drift:
            flags.append('drift')
        bad = [w for w in results[r['replicate']]['windows']
               if abs(w['hysteresis']) > args.window_hysteresis]
        if bad:
            notes.append('bad_windows:%d[%s]' % (len(bad), lambda_ranges(bad)))
        r['flags'] = ';'.join(flags)
        r['notes'] = ';'.join(notes)
    n = dg.size
    summary = {
        'n_reps': n, 'n_no_data': len(rows) - n,
        'dG_mean_reps': mean_all,
        'dG_sem_reps': float(np.std(dg, ddof=1) / math.sqrt(n)) if n > 1 else float('nan'),
        'dG_sd_reps': float(np.std(dg, ddof=1)) if n > 1 else float('nan'),
        'dG_median_reps': float(med),
        'dGf_mean': float(np.mean([r['dGf'] for r in ok])) if ok else float('nan'),
        'dGr_mean': float(np.mean([r['dGr'] for r in ok])) if ok else float('nan'),
        'flagged': ' '.join('%s(%s)' % (r['replicate'], r['flags']) for r in rows if r['flags']),
        'notes': ' '.join('%s(%s)' % (r['replicate'], r['notes']) for r in rows if r['notes']),
    }
    return rows, results, summary


# ---------------------------------------------------------------------------------- figures

def flagged_set(rows):
    return {r['replicate'] for r in rows if r['flags']}


def color_ticks(ax, labels, flagged):
    for lab, rep in zip(ax.get_xticklabels(), labels):
        if rep in flagged:
            lab.set_color(FLAG_COLOR)
            lab.set_fontweight('bold')


def plot_replicates(name, legs, out):
    nmax = max(len(l[1]) for l in legs)
    fig, axes = plt.subplots(len(legs), 1, figsize=(max(6, 0.7 * nmax + 3), 3.6 * len(legs)),
                             squeeze=False)
    for ax, (leg, rows, results, summ) in zip(axes[:, 0], legs):
        flagged = flagged_set(rows)
        reps = [r['replicate'] for r in rows]
        mean, sem, med = summ['dG_mean_reps'], summ['dG_sem_reps'], summ['dG_median_reps']
        ax.axhspan(mean - sem, mean + sem, color='0.6', alpha=0.25, lw=0)
        ax.axhline(mean, color='k', lw=1.2, label='mean of replicates %.2f ± %.2f' % (mean, sem))
        ax.axhline(med, color='k', lw=1, ls=':', label='median %.2f' % med)
        labelled = False
        for i, r in enumerate(rows):
            if r['replicate'] in flagged:
                ax.axvspan(i - 0.5, i + 0.5, color=FLAG_COLOR, alpha=0.10, lw=0)
            if r['replicate'] not in results:
                ax.text(i, med, 'no data', ha='center', va='center', fontsize=7, rotation=90,
                        color=FLAG_COLOR)
                continue
            first = i == next(j for j, x in enumerate(rows) if x['replicate'] in results)
            ax.plot(i - 0.22, r['dGf'], '^', color=FWD_COLOR, ms=6,
                    label='Zwanzig forward' if first else None)
            ax.plot(i + 0.22, -r['dGr'], 'v', color=REV_COLOR, ms=6,
                    label='Zwanzig reverse (−dGr)' if first else None)
            hot = r['replicate'] in flagged
            label = None
            if not hot and not labelled:
                label, labelled = u'BAR ΔG ± block SEM', True
            ax.errorbar(i, r['dG_bar'], yerr=r['block_sem'], fmt='D', ms=6, capsize=3,
                        color=FLAG_COLOR if hot else 'k', label=label)
        ax.set_xticks(range(len(reps)))
        ax.set_xticklabels(reps)
        color_ticks(ax, reps, flagged)
        ax.set_xlim(-0.6, len(reps) - 0.4)
        ax.set_xlabel('Replicate')
        ax.set_ylabel(u'ΔG [kcal/mol]')
        ax.grid(axis='y', alpha=0.3)
        title = '%s  |  %s' % (name, leg)
        if flagged:
            title += '   flagged: ' + ', '.join('%s (%s)' % (r['replicate'], r['flags'])
                                                for r in rows if r['flags'])
        ax.set_title(title, loc='left', fontsize=9)
        ax.legend(fontsize=7, loc='best', framealpha=0.85, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def window_axis(wins):
    """x positions, tick positions/labels (lambda of state 1) and stage boundaries."""
    x = np.arange(1, len(wins) + 1)
    bounds = [i + 0.5 for i in range(1, len(wins)) if wins[i]['stage'] != wins[i - 1]['stage']]
    step = max(1, len(wins) // 10)
    ticks = list(range(0, len(wins), step))
    return x, [x[i] for i in ticks], ['%.2f' % wins[i]['lambda_to'] for i in ticks], bounds


def plot_lambda(name, leg, rows, results, out):
    reps = [r['replicate'] for r in rows if r['replicate'] in results]
    if not reps:
        return
    flagged = flagged_set(rows)
    wins0 = results[reps[0]]['windows']
    x, tpos, tlab, bounds = window_axis(wins0)
    dg = np.array([[w['dG_bar'] for w in results[r]['windows']] for r in reps])
    hy = np.array([[w['hysteresis'] for w in results[r]['windows']] for r in reps])
    cum = np.cumsum(dg, axis=1)
    med_w = np.median(dg, axis=0)
    fig = plt.figure(figsize=(11, 10))
    gs = fig.add_gridspec(3, 2, width_ratios=[40, 1], height_ratios=[2.2, 1.3, 1.3],
                          hspace=0.28, wspace=0.03)
    ax = fig.add_subplot(gs[0, 0])
    axes = [ax, fig.add_subplot(gs[1, 0], sharex=ax), fig.add_subplot(gs[2, 0], sharex=ax)]
    cmap = plt.get_cmap('tab10')
    for i, rep in enumerate(reps):
        hot = rep in flagged
        ax.plot(x, cum[i], lw=2.2 if hot else 0.9, alpha=1 if hot else 0.6,
                color=FLAG_COLOR if hot and len(flagged) == 1 else cmap(i % 10),
                label='rep %s%s (%.2f)' % (rep, ' *' if hot else '', cum[i, -1]))
    ax.plot(x, np.cumsum(med_w), 'k--', lw=1.5, label='median of windows (%.2f)'
            % np.cumsum(med_w)[-1])
    ax.set_ylabel(u'cumulative ΔG [kcal/mol]')
    ax.set_title(u'%s  |  %s   cumulative BAR ΔG along λ (* = flagged)' % (name, leg),
                 loc='left', fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc='best', framealpha=0.85)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.5, len(x) + 0.5)
    dev = dg - med_w
    lim = max(0.05, np.nanpercentile(np.abs(dev), 99))
    im = axes[1].imshow(dev, aspect='auto', cmap='RdBu_r', vmin=-lim, vmax=lim,
                        extent=(0.5, len(x) + 0.5, len(reps) - 0.5, -0.5), interpolation='nearest')
    axes[1].set_title(u'per-window ΔG minus the median of the replicates (red = higher)',
                      loc='left', fontsize=9)
    fig.colorbar(im, cax=fig.add_subplot(gs[1, 1]), label='kcal/mol')
    hlim = max(0.05, np.nanpercentile(np.abs(hy), 99))
    im2 = axes[2].imshow(hy, aspect='auto', cmap='magma_r', vmin=0, vmax=hlim,
                         extent=(0.5, len(x) + 0.5, len(reps) - 0.5, -0.5), interpolation='nearest')
    axes[2].set_title(u'per-window hysteresis dGf + dGr (0 = forward and reverse agree)',
                      loc='left', fontsize=9)
    fig.colorbar(im2, cax=fig.add_subplot(gs[2, 1]), label='kcal/mol')
    for a in axes[1:]:
        a.set_yticks(range(len(reps)))
        a.set_yticklabels(reps, fontsize=7)
        for lab, rep in zip(a.get_yticklabels(), reps):
            if rep in flagged:
                lab.set_color(FLAG_COLOR)
                lab.set_fontweight('bold')
        a.set_ylabel('replicate')
    for a in axes:
        for bnd in bounds:
            a.axvline(bnd, color='k', lw=1, ls='-.')
    for a in axes[:-1]:
        a.tick_params(labelbottom=False)
    axes[-1].set_xticks(tpos)
    axes[-1].set_xticklabels(tlab)
    axes[-1].set_xlabel(u'window (state-1 λ at its end; dash-dot = stage boundary)')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_time(name, leg, rows, results, out):
    reps = [r['replicate'] for r in rows if r['replicate'] in results]
    if not reps:
        return
    flagged = flagged_set(rows)
    byrep = {r['replicate']: r for r in rows}
    ncol = min(5, len(reps))
    nrow = int(math.ceil(len(reps) / float(ncol)))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol + 1, 2.4 * nrow + 0.8),
                             sharex=True, squeeze=False)
    allv = [v for r in reps for v in results[r]['time_fwd'] + results[r]['time_rev']]
    span = max(1.0, np.ptp([np.mean(results[r]['time_fwd'][-1:]) for r in reps]))
    pad = max(0.6, 0.5 * (np.nanmax(allv) - np.nanmin(allv) - span))
    for ax, rep in zip(axes.flat, reps):
        res, row = results[rep], byrep[rep]
        final = res['dG_bar']
        ax.axhspan(final - row['block_sem'], final + row['block_sem'], color='0.6', alpha=0.25, lw=0)
        ax.axhline(final, color='k', lw=0.8)
        ax.plot(TIME_FRACTIONS * 100, res['time_fwd'], 'o-', color=FWD_COLOR, ms=3, lw=1.3,
                label='first x %')
        ax.plot(TIME_FRACTIONS * 100, res['time_rev'], 's--', color=REV_COLOR, ms=3, lw=1.3,
                label='last x %')
        lo = min(min(res['time_fwd']), min(res['time_rev']), final) - 0.3
        hi = max(max(res['time_fwd']), max(res['time_rev']), final) + 0.3
        ax.set_ylim(min(lo, final - pad), max(hi, final + pad))
        hot = rep in flagged
        ax.set_title('rep %s  %.2f%s' % (rep, final, ('  ' + row['flags']) if hot else ''),
                     fontsize=8, color=FLAG_COLOR if hot else 'k', loc='left')
        if hot:
            for side in ax.spines.values():
                side.set_edgecolor(FLAG_COLOR)
                side.set_linewidth(1.5)
        ax.grid(alpha=0.3)
    for ax in axes.flat[len(reps):]:
        ax.axis('off')
    axes.flat[0].legend(fontsize=7, loc='best')
    for ax in axes[-1]:
        ax.set_xlabel('% of each window used')
    for ax in axes[:, 0]:
        ax.set_ylabel(u'ΔG [kcal/mol]')
    fig.suptitle(u'%s  |  %s   time convergence: ΔG from the first / last x %% of every window '
                 u'(band = block SEM)' % (name, leg), fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------ output

def fmt(v):
    if isinstance(v, (float, np.floating)):
        return '' if not np.isfinite(v) else '%.4f' % v
    return v


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, '')) for k in fields})


REP_FIELDS = ['name', 'leg', 'replicate', 'flags', 'notes', 'dG_bar', 'dG_mbar', 'block_sem',
              'dev_from_median', 'robust_z', 'loo_shift', 'dGf', 'dGr', 'hysteresis',
              'dG_first_half', 'dG_second_half', 'drift', 'n_samples']
WIN_FIELDS = ['name', 'leg', 'replicate', 'stage', 'window', 'lambda_from', 'lambda_to', 'dG_bar',
              'dGf', 'dGr', 'hysteresis', 'g_fixed', 'n_eff_fixed', 't0_auto', 'g_auto', 'n_eff_auto']
SUM_FIELDS = ['name', 'leg', 'n_reps', 'n_no_data', 'dG_mean_reps', 'dG_sem_reps', 'dG_sd_reps',
              'dG_median_reps', 'dGf_mean', 'dGr_mean', 'flagged', 'notes']
DDG_FIELDS = ['name', 'quantity', 'legs', 'ddG', 'ddG_sem', 'ddG_unflagged', 'ddG_unflagged_sem',
              'excluded']
THIN_FIELDS = ['name', 'leg', 'stride', 'n_windows', 'n_replicates',
               'dG_bar_mean', 'dG_bar_sd', 'dG_bar_sem',
               'dG_mbar_mean', 'dG_mbar_sd', 'dG_mbar_sem']


def compute_leg_thinning(reps, n_stages, strides=(1, 2, 3, 4)):
    """Compute thinned BAR and MBAR dG and SD vs ``n_windows`` across complete replicates."""
    complete = [
        stages for stages in reps.values()
        if len(stages) >= n_stages and not any(s['missing'] for s in stages)
    ]
    if not complete:
        return []
    if any(_is_nonlinear(s) for stages in complete for s in stages):
        # Thinning drops windows, which needs foreign work between non-adjacent windows;
        # the linear E @ dlambda reconstruction is invalid for nonlinear Hamiltonians.
        return []
    # Single-stage thinning is the standard QligFEP case; multi-stage sums per-stage thinned values.
    n_stage_count = len(complete[0])
    if n_stage_count == 1:
        rep_tuples = [
            (np.vstack([w[0] for w in stages[0]['windows']]),
             [w[1] for w in stages[0]['windows']],
             stages[0]['kT'])
            for stages in complete
        ]
        return thin_replicates_dg(rep_tuples, strides=strides)

    rows = []
    for stride in strides:
        per_stage = []
        for s_idx in range(n_stage_count):
            st_tuples = [
                (np.vstack([w[0] for w in stages[s_idx]['windows']]),
                 [w[1] for w in stages[s_idx]['windows']],
                 stages[s_idx]['kT'])
                for stages in complete
            ]
            res = thin_replicates_dg(st_tuples, strides=(stride,))
            if res:
                per_stage.append(res[0])
        if len(per_stage) != n_stage_count:
            continue
        bar_sum = np.sum([r['bar_per_rep'] for r in per_stage], axis=0)
        mbar_sum = np.sum([r['mbar_per_rep'] for r in per_stage], axis=0)
        n_rep = bar_sum.size
        rows.append({
            'stride': int(stride),
            'n_windows': int(sum(r['n_windows'] for r in per_stage)),
            'n_replicates': int(n_rep),
            'dG_bar_mean': float(np.mean(bar_sum)),
            'dG_bar_sd': float(np.std(bar_sum, ddof=1)) if n_rep > 1 else float('nan'),
            'dG_bar_sem': float(np.std(bar_sum, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else float('nan'),
            'dG_mbar_mean': float(np.mean(mbar_sum)),
            'dG_mbar_sd': float(np.std(mbar_sum, ddof=1)) if n_rep > 1 else float('nan'),
            'dG_mbar_sem': float(np.std(mbar_sum, ddof=1) / math.sqrt(n_rep)) if n_rep > 1 else float('nan'),
        })
    return rows


def leg_mean(rows, exclude=()):
    v = np.array([r['dG_bar'] for r in rows if 'dG_bar' in r and r['replicate'] not in exclude])
    if v.size == 0:
        return float('nan'), float('nan')
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else float('nan')


def ddg_rows(name, done):
    out = []
    by = {leg: rows for leg, rows, _, _ in done}

    def find(word):
        hits = [l for l in by if word in l.lower()]
        return hits[0] if len(hits) == 1 else None
    for a, b, quantity in LEG_PAIRS:
        la, lb = find(a), find(b)
        if not la or not lb or la == lb:
            continue
        ma, sa = leg_mean(by[la])
        mb, sb = leg_mean(by[lb])
        fa, fb = flagged_set(by[la]), flagged_set(by[lb])
        ua, usa = leg_mean(by[la], fa)
        ub, usb = leg_mean(by[lb], fb)
        out.append({'name': name, 'quantity': quantity, 'legs': '%s - %s' % (la, lb),
                    'ddG': ma - mb, 'ddG_sem': math.hypot(sa, sb), 'ddG_unflagged': ua - ub,
                    'ddG_unflagged_sem': math.hypot(usa, usb),
                    'excluded': ' '.join(['%s:%s' % (la, r) for r in sorted(fa, key=rep_key)] +
                                         ['%s:%s' % (lb, r) for r in sorted(fb, key=rep_key)])})
    return out


def run_root(root, args):
    legs = find_legs(root)
    if not legs:
        print('%s: no windowed legs found (expected <leg>/FEP_*/FEP<n>/<T>/<rep>/qfep.inp)' % root)
        return 1
    outdir = args.output or os.path.join(root, 'windowed_convergence')
    os.makedirs(outdir, exist_ok=True)
    names = sorted({os.path.basename(p) for _, d in legs for p in glob.glob(os.path.join(d, 'FEP_*'))})
    if args.edge:
        names = [n for n in names if n in args.edge or n.replace('FEP_', '', 1) in args.edge]
    print('%s: %d leg(s) %s, %d perturbation(s) -> %s'
          % (root, len(legs), ', '.join(n for n, _ in legs), len(names), outdir))
    all_rep, all_win, all_sum, all_ddg = [], [], [], []
    equil = getattr(args, 'equil', 'fixed')
    for name in names:
        done = []
        thin_rows = []
        for leg, leg_dir in legs:
            fep_dir = os.path.join(leg_dir, name)
            if not os.path.isdir(fep_dir):
                continue
            reps, n_stages = load_replicates(fep_dir, args.temperature, equil=equil)
            if not reps:
                continue
            rows, results, summ = analyse_leg(reps, n_stages, args)
            for t_row in compute_leg_thinning(reps, n_stages):
                thin_rows.append(dict(t_row, name=name, leg=leg))
            for r in rows:
                r.update(name=name, leg=leg)
            for rep, res in results.items():
                for w in res['windows']:
                    all_win.append(dict(w, name=name, leg=leg, replicate=rep))
            summ.update(name=name, leg=leg)
            done.append((leg, rows, results, summ))
            all_rep += rows
            all_sum.append(summ)
            plot_lambda(name, leg, rows, results, os.path.join(outdir, '%s_%s_lambda.png' % (name, leg)))
            plot_time(name, leg, rows, results, os.path.join(outdir, '%s_%s_time.png' % (name, leg)))
        if not done:
            continue
        plot_replicates(name, done, os.path.join(outdir, '%s_replicates.png' % name))
        write_csv(os.path.join(outdir, '%s_replicates.csv' % name),
                  [r for _, rows, _, _ in done for r in rows], REP_FIELDS)
        write_csv(os.path.join(outdir, '%s_windows.csv' % name),
                  [w for w in all_win if w['name'] == name], WIN_FIELDS)
        if thin_rows:
            write_csv(os.path.join(outdir, '%s_thinning.csv' % name), thin_rows, THIN_FIELDS)
        print('\n== %s' % name)
        for leg, rows, _, s in done:
            print('  %-12s mean of %d reps %7.2f ± %.2f (median %.2f) | Zwanzig fwd %7.2f, '
                  '-rev %7.2f' % (leg, s['n_reps'], s['dG_mean_reps'], s['dG_sem_reps'],
                                  s['dG_median_reps'], s['dGf_mean'], -s['dGr_mean']))
            for r in rows:
                if 'dG_bar' not in r:
                    print('     rep %-4s no data: %s' % (r['replicate'], r['notes']))
                    continue
                print('     rep %-4s %7.2f ± %.2f  dev %+6.2f  z %+6.1f  hyst %+5.2f  drift %+5.2f'
                      '  %s' % (r['replicate'], r['dG_bar'], r['block_sem'], r['dev_from_median'],
                                r['robust_z'], r['hysteresis'], r['drift'],
                                ' '.join(x for x in (r['flags'] or 'ok', r['notes']) if x)))
        for d in ddg_rows(name, done):
            all_ddg.append(d)
            print('  %s (%s) %.2f ± %.2f; without flagged [%s]: %.2f ± %.2f'
                  % (d['quantity'], d['legs'], d['ddG'], d['ddG_sem'], d['excluded'] or '-',
                     d['ddG_unflagged'], d['ddG_unflagged_sem']))
    write_csv(os.path.join(outdir, 'summary.csv'), all_sum, SUM_FIELDS)
    if all_ddg:
        write_csv(os.path.join(outdir, 'ddG.csv'), all_ddg, DDG_FIELDS)
    print('\nwrote %s' % outdir)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Convergence analysis of windowed QligFEP/QresFEP runs per leg, replicate and '
                    'lambda window, recomputed from the raw Q energy files.')
    p.add_argument('root', help='folder holding the legs (e.g. a staged analysis folder, 4_fep, or '
                                'QresFEP legs/); with --batch, a parent folder')
    p.add_argument('--batch', action='store_true',
                   help='analyse every windowed folder found below root (archives are skipped)')
    p.add_argument('--edge', nargs='+', help='only these perturbations (FEP_x or x)')
    p.add_argument('-T', '--temperature', type=float,
                   help='temperature folder (default: the only one present)')
    p.add_argument('-o', '--output', help='output folder (default <root>/windowed_convergence)')
    p.add_argument('--blocks', type=int, default=4,
                   help='contiguous blocks per window for the block SEM (default 4)')
    p.add_argument('--z-max', type=float, default=3.0,
                   help='robust z above which a replicate dG is an outlier (default 3)')
    p.add_argument('--dev-min', type=float, default=1.0,
                   help='... and only if this far from the median, kcal/mol (default 1.0)')
    p.add_argument('--max-hysteresis', type=float, default=1.5,
                   help='flag |Zwanzig forward + reverse| above this, kcal/mol (default 1.5)')
    p.add_argument('--max-drift', type=float, default=1.0,
                   help='flag |dG(second half) - dG(first half)| above this, kcal/mol (default 1.0)')
    p.add_argument('--window-hysteresis', type=float, default=0.3,
                   help='note windows whose own |dGf + dGr| exceeds this, kcal/mol (default 0.3)')
    p.add_argument('--estimator', choices=['bar', 'mbar'], default='bar',
                   help='free-energy estimator (default: bar)')
    p.add_argument('--equil', choices=['fixed', 'auto'], default='fixed',
                   help='equilibration skip mode: fixed (qfep.inp skip) or auto (Chodera N_eff max) (default: fixed)')
    args = p.parse_args(argv)
    if args.batch and args.output:
        p.error('-o cannot be combined with --batch (each folder gets its own windowed_convergence/)')
    if args.blocks < 2:
        p.error('--blocks must be at least 2')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        raise SystemExit('%s is not a folder' % root)
    roots = find_roots(root) if args.batch else [root]
    if not roots:
        raise SystemExit('no windowed FEP runs found below %s' % root)
    status = 0
    for r in roots:
        status |= run_root(r, args)
    return status


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
