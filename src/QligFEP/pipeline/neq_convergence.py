"""Convergence analysis of NEQ² (non-equilibrium switching) QligFEP runs, per leg and per replicate.

Input: a folder holding the legs of a NEQ² calculation (for example a staged `5_analysis/` or a
`4_fep/` folder with `1.water/` and `2.protein/`), laid out as
    <root>/<leg>/FEP_<edge>/<temperature>/<replicate>/neq_{1,0}_<k>.log
`neq_1_k.log` is forward switch k (state 1, lambda 1->0) and `neq_0_k.log` reverse switch k, as in
QligFEP's analyze_neq. Switch k of a replicate starts from the k-th consecutive equilibrium segment
(eq6_<s>_<k>), so k is a time-ordered snapshot index.

For every edge and leg it writes (into <root>/neq_convergence/ unless -o is given):
  <edge>_works.png       forward work and negated reverse work per snapshot (raw and smoothed,
                         grouped by replicate) with their histograms, Gaussian fits and the pooled
                         BAR estimate: the classic NEQ convergence figure
  <edge>_replicates.png  per replicate: switch works, the replicate's own BAR dG with a bootstrap
                         error bar, the leg mean +/- SEM; flagged replicates in red
  <edge>_paths.png       (--paths) accumulated work along every switch, coloured by replicate
  <edge>_replicates.csv  one row per leg and replicate, with the diagnostics and flags
  summary.csv, ddG.csv   one row per edge and leg / per edge

A replicate is flagged (= treat as not converged, inspect it) when
  outlier        its BAR dG is far from the other replicates of the leg: robust z (median/MAD)
                 above --z-max AND more than --dev-min kcal/mol from the median (needs >= 4
                 replicates with a BAR value)
  low_overlap    its forward and negated reverse work distributions barely overlap
                 (KDE overlap below --min-overlap), so its BAR estimate is unreliable
  no_bar         it has no forward or no reverse work at all
and gets a note (informational; BAR is usually robust to single bad switches) for
  lost_switches  some of its switches did not finish (fewer works than attempted)
  start_jump     a switch gained more than --jump-kcal of work in its first --jump-steps steps,
                 i.e. it started from a clash; listed as <fwd|rev><k>(<work>)
The leg estimate is the mean of the per-replicate BAR values (the NEQ² estimator used by
qligfep_neq_analyze); ddG = protein - water is paired by replicate, as there. ddG.csv also gives
ddG without the flagged replicates, for comparison only: a flag is a reason to inspect, not to drop.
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
from matplotlib import gridspec  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

KB_KCAL = 0.0019872041          # kcal/(mol K); qdyn writes the switching work in kcal/mol
TAIL_BYTES = 256 * 1024         # the final work line and the footer sit in the last few kB of a log
HEAD_BYTES = 512 * 1024         # the first few hundred steps of a switch (about 30 kB per 100 steps)
MIN_REPS_OUTLIER = 4             # a median/MAD outlier test needs at least this many replicates
SWITCH_RE = re.compile(r'neq_([01])_(\d+)\.log$')
FWD_COLOR, REV_COLOR, FLAG_COLOR = '#2a9d3c', '#2f4fd8', '#d62728'
SKIP_DIRS = ('.retry_archive', '.archive', 'neq_convergence')


# ----------------------------------------------------------------------------------- reading

def read_final_work(path):
    """Final accumulated work of one switch, or None if the switch did not terminate normally."""
    try:
        size = os.path.getsize(path)
        with open(path, 'rb') as fh:
            if size > TAIL_BYTES:
                fh.seek(-TAIL_BYTES, os.SEEK_END)
            lines = fh.read().decode('utf-8', errors='ignore').splitlines()
    except OSError:
        return None
    if size > TAIL_BYTES and lines:
        lines = lines[1:]
    if not lines or 'terminated normally' not in '\n'.join(lines[-15:]):
        return None
    for line in reversed(lines):
        if 'work accumulated' in line:
            try:
                return float(line.split()[6])
            except (IndexError, ValueError):
                return None
    return None


def read_early_work(path, max_step):
    """Work accumulated by step max_step (read from the head of the log), or None."""
    try:
        with open(path, 'rb') as fh:
            head = fh.read(HEAD_BYTES)
    except OSError:
        return None
    work = None
    for raw in head.splitlines():
        if raw.startswith(b'At step'):
            f = raw.split()
            try:
                step = int(f[2].rstrip(b','))
                if step > max_step:
                    break
                work = float(f[6])
            except (IndexError, ValueError):
                continue
    return work


def read_work_path(path, stride=10):
    """(step, work) along one switch, every `stride`-th output line."""
    steps, works = [], []
    n = 0
    with open(path, 'rb') as fh:
        for raw in fh:
            if not raw.startswith(b'At step'):
                continue
            if n % stride == 0:
                f = raw.split()
                try:
                    steps.append(int(f[2].rstrip(b',')))
                    works.append(float(f[6]))
                except (IndexError, ValueError):
                    pass
            n += 1
    return np.array(steps, dtype=float), np.array(works, dtype=float)


def rep_key(name):
    return (0, int(name), '') if name.isdigit() else (1, 0, name)


def find_legs(root):
    """[(leg_name, leg_dir)] for the sub-folders of root that hold FEP_* folders with NEQ logs."""
    legs = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if os.path.isdir(d) and name not in SKIP_DIRS and \
                glob.glob(os.path.join(d, 'FEP_*', '*', '*', 'neq_1_*.log')):
            legs.append((name, d))
    return legs


def find_roots(parent):
    """Every folder below parent whose legs hold NEQ runs (archive folders are skipped)."""
    roots = set()
    for dirpath, dirnames, _ in os.walk(parent, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.') and d not in SKIP_DIRS)
        fep = [d for d in dirnames if d.startswith('FEP_')]
        if fep:
            if any(glob.glob(os.path.join(dirpath, d, '*', '*', 'neq_1_*.log')) for d in fep):
                roots.add(os.path.dirname(dirpath))
            dirnames[:] = [d for d in dirnames if not d.startswith('FEP_')]
    return sorted(roots)


def pick_temperature(edge_dir, temperature):
    temps = sorted(d for d in os.listdir(edge_dir)
                   if os.path.isdir(os.path.join(edge_dir, d)) and re.match(r'^\d+(\.\d+)?$', d))
    if temperature is not None:
        name = [t for t in temps if float(t) == float(temperature)]
        return name[0] if name else None
    if not temps:
        return None
    if len(temps) != 1:
        raise SystemExit('%s: %d temperature folders %s; choose one with -T'
                         % (edge_dir, len(temps), temps))
    return temps[0]


def scan_edge(leg_dir, edge, temperature, jump_steps):
    """{replicate: {'fwd': {k: W or None}, 'rev': {k: W or None}, 'early': {(dir, k): W},
    'dir': path}} for one leg; 'early' is the work after jump_steps steps."""
    edge_dir = os.path.join(leg_dir, edge)
    tname = pick_temperature(edge_dir, temperature)
    if tname is None:
        return {}  # not run (yet) at this temperature
    tdir = os.path.join(edge_dir, tname)
    reps = {}
    for rep in sorted(os.listdir(tdir), key=rep_key):
        rdir = os.path.join(tdir, rep)
        if not os.path.isdir(rdir):
            continue
        data = {'fwd': {}, 'rev': {}, 'early': {}, 'dir': rdir}
        for log in glob.glob(os.path.join(rdir, 'neq_*.log')):
            m = SWITCH_RE.search(os.path.basename(log))
            if m:
                direction, k = ('fwd' if m.group(1) == '1' else 'rev'), int(m.group(2))
                data[direction][k] = read_final_work(log)
                data['early'][(direction, k)] = read_early_work(log, jump_steps)
        if data['fwd'] or data['rev']:
            reps[rep] = data
    return reps


# ------------------------------------------------------------------------------- estimators

def bar(wf, wr, beta):
    """BAR dF (equal-weight form, as QligFEP analyze_neq); wr are the reverse works as logged."""
    wf, wr = np.asarray(wf, float), np.asarray(wr, float)
    if wf.size == 0 or wr.size == 0:
        return float('nan')

    def objective(df):  # increasing in df
        return expit(-beta * (wf - df)).sum() - expit(-beta * (wr + df)).sum()

    lo = min(wf.min(), -wr.max()) - 50.0
    hi = max(wf.max(), -wr.min()) + 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if objective(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def bootstrap_sd(wf, wr, beta, n, rng):
    if n <= 0 or len(wf) < 2 or len(wr) < 2:
        return float('nan')
    wf, wr = np.asarray(wf, float), np.asarray(wr, float)
    est = [bar(rng.choice(wf, wf.size), rng.choice(wr, wr.size), beta) for _ in range(n)]
    return float(np.std(est, ddof=1))


def overlap(wf, wr):
    """KDE overlap of forward and negated reverse works, 0..1 (as QligFEP analyze_neq)."""
    a, b = np.asarray(wf, float), -np.asarray(wr, float)
    if a.size < 2 or b.size < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    ka, kb = gaussian_kde(a), gaussian_kde(b)
    grid = np.linspace(min(a.min(), b.min()) - 1, max(a.max(), b.max()) + 1, 2000)
    y = np.minimum(ka(grid), kb(grid))
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(grid)))


def gaussian_intersection(wf, wr):
    """Crooks Gaussian intersection: where the Gaussian fits of W_f and -W_r cross."""
    a, b = np.asarray(wf, float), -np.asarray(wr, float)
    if a.size < 2 or b.size < 2:
        return float('nan')
    m1, s1, m2, s2 = a.mean(), a.std(ddof=1), b.mean(), b.std(ddof=1)
    if s1 == 0 or s2 == 0:
        return float('nan')
    if abs(s1 - s2) < 1e-9:
        return 0.5 * (m1 + m2)
    qa = 1 / (2 * s2 ** 2) - 1 / (2 * s1 ** 2)
    qb = m1 / s1 ** 2 - m2 / s2 ** 2
    qc = m2 ** 2 / (2 * s2 ** 2) - m1 ** 2 / (2 * s1 ** 2) - math.log(s1 / s2)
    disc = qb * qb - 4 * qa * qc
    if disc < 0:
        return float('nan')
    roots = [(-qb + sgn * math.sqrt(disc)) / (2 * qa) for sgn in (1, -1)]
    mid = 0.5 * (m1 + m2)
    return min(roots, key=lambda x: abs(x - mid))


def robust_z(values):
    v = np.asarray(values, float)
    med = np.nanmedian(v)
    scale = 1.4826 * np.nanmedian(np.abs(v - med))
    if not scale > 0:
        scale = np.nanstd(v, ddof=1) if np.sum(np.isfinite(v)) > 2 else float('nan')
    return med, (v - med) / scale if scale > 0 else np.full_like(v, np.nan)


# --------------------------------------------------------------------------------- analysis

def works_of(data, direction):
    return [w for _, w in sorted(data[direction].items()) if w is not None]


def analyse_leg(reps, args, beta, rng):
    """Per-replicate rows and the pooled summary of one leg."""
    rows = []
    for rep, data in reps.items():
        wf, wr = works_of(data, 'fwd'), works_of(data, 'rev')
        attempted = len(data['fwd']) + len(data['rev'])
        rows.append({
            'replicate': rep, 'n_fwd': len(wf), 'n_rev': len(wr),
            'n_lost': attempted - len(wf) - len(wr),
            'dG_bar': bar(wf, wr, beta),
            'dG_boot_sd': bootstrap_sd(wf, wr, beta, args.bootstrap, rng),
            'mean_Wf': np.mean(wf) if wf else float('nan'),
            'mean_minus_Wr': -np.mean(wr) if wr else float('nan'),
            'sd_Wf': np.std(wf, ddof=1) if len(wf) > 1 else float('nan'),
            'sd_Wr': np.std(wr, ddof=1) if len(wr) > 1 else float('nan'),
            'overlap': overlap(wf, wr),
        })
    for r in rows:  # mean dissipation: half the forward/reverse hysteresis
        r['dissipation'] = 0.5 * (r['mean_Wf'] - r['mean_minus_Wr'])
    dg = np.array([r['dG_bar'] for r in rows], float)
    ok = np.isfinite(dg)
    med, z = robust_z(dg)
    if ok.sum() < MIN_REPS_OUTLIER:
        z = np.full(dg.size, np.nan)  # median/MAD is meaningless for so few replicates
    mean_all = float(np.mean(dg[ok])) if ok.any() else float('nan')
    for i, r in enumerate(rows):
        r['dev_from_median'] = dg[i] - med
        r['robust_z'] = z[i]
        others = dg[ok & (np.arange(len(dg)) != i)]
        r['loo_shift'] = mean_all - float(np.mean(others)) if others.size and ok[i] else float('nan')
        flags = []
        if not ok[i]:
            flags.append('no_bar')
        elif ok.sum() >= MIN_REPS_OUTLIER and np.isfinite(z[i]) and abs(z[i]) > args.z_max \
                and abs(dg[i] - med) > args.dev_min:
            flags.append('outlier')
        if np.isfinite(r['overlap']) and r['overlap'] < args.min_overlap:
            flags.append('low_overlap')
        notes = []
        if r['n_lost']:
            notes.append('lost_switches:%d' % r['n_lost'])
        early = reps[r['replicate']]['early']
        jumps = ['%s%d(%.1f)' % (d, k, w) for (d, k), w in sorted(early.items())
                 if w is not None and abs(w) > args.jump_kcal]
        if jumps:
            notes.append('start_jump:' + ','.join(jumps))
        r['flags'] = ';'.join(flags)
        r['notes'] = ';'.join(notes)
    all_f = [w for d in reps.values() for w in works_of(d, 'fwd')]
    all_r = [w for d in reps.values() for w in works_of(d, 'rev')]
    n = int(ok.sum())
    summary = {
        'n_reps': n, 'n_fwd': len(all_f), 'n_rev': len(all_r),
        'n_lost': sum(r['n_lost'] for r in rows),
        'dG_mean_reps': mean_all,
        'dG_sem_reps': float(np.std(dg[ok], ddof=1) / math.sqrt(n)) if n > 1 else float('nan'),
        'dG_sd_reps': float(np.std(dg[ok], ddof=1)) if n > 1 else float('nan'),
        'dG_median_reps': float(med),
        'dG_bar_pooled': bar(all_f, all_r, beta),
        'dG_bar_pooled_boot_sd': bootstrap_sd(all_f, all_r, beta, args.bootstrap, rng),
        'dG_gaussian_intersection': gaussian_intersection(all_f, all_r),
        'overlap_pooled': overlap(all_f, all_r),
        'flagged': ' '.join('%s(%s)' % (r['replicate'], r['flags']) for r in rows if r['flags']),
        'notes': ' '.join('%s(%s)' % (r['replicate'], r['notes']) for r in rows if r['notes']),
    }
    return rows, summary


# ---------------------------------------------------------------------------------- figures

def smooth(y, window):
    """Centred moving average that skips missing values."""
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    h = max(1, window) // 2
    for i in range(y.size):
        seg = y[max(0, i - h):i + h + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = seg.mean()
    return out


def snapshot_series(reps):
    """Forward works and negated reverse works in snapshot order, grouped by replicate."""
    xs, wf, wr_neg, spans = [], [], [], []
    x = 0
    for rep, data in reps.items():
        ks = sorted(set(data['fwd']) | set(data['rev']))
        start = x
        for k in ks:
            f, r = data['fwd'].get(k), data['rev'].get(k)
            xs.append(x)
            wf.append(f if f is not None else np.nan)
            wr_neg.append(-r if r is not None else np.nan)
            x += 1
        spans.append((rep, start, x))
    return np.array(xs), np.array(wf), np.array(wr_neg), spans


def flagged_set(rows):
    return {r['replicate'] for r in rows if r['flags']}


def shade_replicates(ax, spans, flagged, with_labels=True):
    for i, (rep, a, b) in enumerate(spans):
        if rep in flagged:
            ax.axvspan(a - 0.5, b - 0.5, color=FLAG_COLOR, alpha=0.10, lw=0)
        elif i % 2:
            ax.axvspan(a - 0.5, b - 0.5, color='0.5', alpha=0.08, lw=0)
    if with_labels:
        ax.set_xticks([0.5 * (a + b - 1) for _, a, b in spans])
        ax.set_xticklabels([rep for rep, _, _ in spans])
        for lab, (rep, _, _) in zip(ax.get_xticklabels(), spans):
            if rep in flagged:
                lab.set_color(FLAG_COLOR)
                lab.set_fontweight('bold')


def gauss_curve(values, edges, n):
    v = np.asarray(values, float)
    if v.size < 2 or np.std(v) == 0:
        return None, None
    y = np.linspace(edges[0], edges[-1], 300)
    mu, sd = v.mean(), v.std(ddof=1)
    pdf = np.exp(-0.5 * ((y - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    return y, pdf * n * (edges[1] - edges[0])


def plot_works(edge, legs, out, args):
    fig = plt.figure(figsize=(9, 4.2 * len(legs)))
    gs = gridspec.GridSpec(len(legs), 2, width_ratios=[2.6, 1], wspace=0.0, hspace=0.35)
    for i, (leg, reps, rows, summ) in enumerate(legs):
        ax = fig.add_subplot(gs[i, 0])
        axh = fig.add_subplot(gs[i, 1], sharey=ax)
        x, wf, wrn, spans = snapshot_series(reps)
        flagged = flagged_set(rows)
        shade_replicates(ax, spans, flagged)
        window = args.smooth or max(1, int(round(len(x) / max(1, len(spans)))))
        ax.plot(x, wf, color=FWD_COLOR, alpha=0.35, lw=1, marker='o', ms=2.5,
                label='Forward (state 1, %s)' % u'λ 1→0')
        ax.plot(x, wrn, color=REV_COLOR, alpha=0.35, lw=1, marker='o', ms=2.5,
                label='Reverse, negated (state 0, %s)' % u'λ 0→1')
        ax.plot(x, smooth(wf, window), color=FWD_COLOR, lw=2.2)
        ax.plot(x, smooth(wrn, window), color=REV_COLOR, lw=2.2)
        dg, sd = summ['dG_bar_pooled'], summ['dG_bar_pooled_boot_sd']
        for a in (ax, axh):
            a.axhline(dg, color='k', ls='--', lw=1.2)
        ax.set_xlim(-0.5, len(x) - 0.5)
        ax.set_ylabel('W [kcal/mol]')
        ax.set_xlabel('Snapshot, grouped by replicate (smoothing window %d)' % window)
        ax.set_title('%s  |  %s' % (edge, leg), loc='left', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='best', fontsize=8, framealpha=0.85)
        vals = np.concatenate([wf[np.isfinite(wf)], wrn[np.isfinite(wrn)]])
        if vals.size:
            edges = np.histogram_bin_edges(vals, bins=args.bins)
            for v, c in ((wf, FWD_COLOR), (wrn, REV_COLOR)):
                v = v[np.isfinite(v)]
                axh.hist(v, bins=edges, orientation='horizontal', color=c, alpha=0.6)
                yy, pdf = gauss_curve(v, edges, v.size)
                if yy is not None:
                    axh.plot(pdf, yy, color=c, ls='--', lw=1.3)
        axh.tick_params(labelleft=False)
        axh.set_xticks([])
        axh.set_title(u'BAR pooled ΔG = %.2f ± %.2f\nmean of %d reps %.2f ± %.2f\n'
                      u'Gaussian crossing %.2f, overlap %.2f'
                      % (dg, sd, summ['n_reps'], summ['dG_mean_reps'], summ['dG_sem_reps'],
                         summ['dG_gaussian_intersection'], summ['overlap_pooled']),
                      fontsize=8, loc='right')
    fig.text(0.01, 0.005, 'kcal/mol; red = flagged replicate; shaded bands alternate replicates',
             fontsize=7, color='0.4')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_replicates(edge, legs, out):
    fig, axes = plt.subplots(len(legs), 1, figsize=(max(6, 0.7 * max(len(l[1]) for l in legs) + 3),
                                                     3.6 * len(legs)), squeeze=False)
    for ax, (leg, reps, rows, summ) in zip(axes[:, 0], legs):
        flagged = flagged_set(rows)
        reps_list = list(reps)
        xpos = np.arange(len(reps_list))
        mean, sem, med = summ['dG_mean_reps'], summ['dG_sem_reps'], summ['dG_median_reps']
        ax.axhspan(mean - sem, mean + sem, color='0.6', alpha=0.25, lw=0)
        ax.axhline(mean, color='k', lw=1.2, label='mean of replicates %.2f ± %.2f' % (mean, sem))
        ax.axhline(med, color='k', lw=1, ls=':', label='median %.2f' % med)
        labelled = False
        for i, (rep, row) in enumerate(zip(reps_list, rows)):
            data = reps[rep]
            if rep in flagged:
                ax.axvspan(i - 0.5, i + 0.5, color=FLAG_COLOR, alpha=0.10, lw=0)
            wf, wr = works_of(data, 'fwd'), works_of(data, 'rev')
            ax.plot(np.full(len(wf), i - 0.18), wf, 'o', color=FWD_COLOR, ms=4, alpha=0.7,
                    label='W forward' if i == 0 else None)
            ax.plot(np.full(len(wr), i + 0.18), -np.asarray(wr), 'o', color=REV_COLOR, ms=4,
                    alpha=0.7, label='-W reverse' if i == 0 else None)
            if np.isfinite(row['dG_bar']):
                hot = rep in flagged
                label = None
                if not hot and not labelled:
                    label, labelled = u'replicate BAR ΔG ± bootstrap SD', True
                ax.errorbar(i, row['dG_bar'], yerr=row['dG_boot_sd'] if np.isfinite(
                    row['dG_boot_sd']) else None, fmt='D', color=FLAG_COLOR if hot else 'k',
                    ms=6, capsize=3, label=label)
        ax.set_xticks(xpos)
        ax.set_xticklabels(reps_list)
        for lab, rep in zip(ax.get_xticklabels(), reps_list):
            if rep in flagged:
                lab.set_color(FLAG_COLOR)
                lab.set_fontweight('bold')
        ax.set_xlim(-0.6, len(reps_list) - 0.4)
        ax.set_xlabel('Replicate')
        ax.set_ylabel(u'W or ΔG [kcal/mol]')
        ax.grid(axis='y', alpha=0.3)
        title = '%s  |  %s' % (edge, leg)
        flags = [r for r in rows if r['flags']]
        if flags:
            title += '   flagged: ' + ', '.join('%s (%s)' % (r['replicate'], r['flags'])
                                                for r in flags)
        notes = [r for r in rows if r['notes']]
        if notes:
            title += '\nnotes: ' + ', '.join('%s (%s)' % (r['replicate'], r['notes']) for r in notes)
        ax.set_title(title, loc='left', fontsize=9)
        ax.legend(fontsize=7, loc='best', framealpha=0.85, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_paths(edge, legs, out):
    fig, axes = plt.subplots(len(legs), 2, figsize=(11, 3.6 * len(legs)), squeeze=False,
                             sharex=True)
    cmap = plt.get_cmap('tab10')
    for row_axes, (leg, reps, rows, _) in zip(axes, legs):
        flagged = flagged_set(rows)
        for j, (direction, prefix, label) in enumerate((('fwd', 'neq_1', u'forward, λ 1→0'),
                                                         ('rev', 'neq_0', u'reverse, λ 0→1'))):
            ax = row_axes[j]
            for i, (rep, data) in enumerate(reps.items()):
                for k in sorted(data[direction]):
                    path = os.path.join(data['dir'], '%s_%d.log' % (prefix, k))
                    steps, w = read_work_path(path)
                    if steps.size < 2:
                        continue
                    hot = rep in flagged
                    ax.plot(steps / steps.max(), w, lw=1.6 if hot else 0.8, alpha=0.9 if hot else 0.5,
                            color=cmap(i % 10), ls='-' if data[direction][k] is not None else ':',
                            label=('rep %s%s' % (rep, ' *' if hot else '')) if k == min(
                                data[direction]) else None)
            ax.set_title('%s  |  %s  |  %s' % (edge, leg, label), loc='left', fontsize=10)
            ax.set_ylabel('accumulated W [kcal/mol]')
            ax.grid(alpha=0.3)
        row_axes[1].legend(fontsize=7, ncol=2, loc='best')
    for ax in axes[-1]:
        ax.set_xlabel('switch progress (step / steps); dotted = switch did not finish')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------ output

def fmt(v):
    if isinstance(v, float):
        return '' if not np.isfinite(v) else '%.4f' % v
    if isinstance(v, (np.floating,)):
        return fmt(float(v))
    return v


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, '')) for k in fields})


REP_FIELDS = ['edge', 'leg', 'replicate', 'flags', 'notes', 'dG_bar', 'dG_boot_sd', 'dev_from_median',
              'robust_z', 'loo_shift', 'overlap', 'dissipation', 'mean_Wf', 'mean_minus_Wr',
              'sd_Wf', 'sd_Wr', 'n_fwd', 'n_rev', 'n_lost']
SUM_FIELDS = ['edge', 'leg', 'n_reps', 'n_fwd', 'n_rev', 'n_lost', 'dG_mean_reps', 'dG_sem_reps',
              'dG_sd_reps', 'dG_median_reps', 'dG_bar_pooled', 'dG_bar_pooled_boot_sd',
              'dG_gaussian_intersection', 'overlap_pooled', 'flagged', 'notes']
DDG_FIELDS = ['edge', 'ddG', 'ddG_sem', 'n_pairs', 'ddG_unflagged', 'ddG_unflagged_sem',
              'n_pairs_unflagged', 'excluded_replicates']


def paired_ddg(prot_rows, wat_rows, exclude=()):
    p = {r['replicate']: r['dG_bar'] for r in prot_rows}
    w = {r['replicate']: r['dG_bar'] for r in wat_rows}
    d = np.array([p[k] - w[k] for k in p if k in w and k not in exclude
                  and np.isfinite(p[k]) and np.isfinite(w[k])])
    if d.size == 0:
        return float('nan'), float('nan'), 0
    sem = float(np.std(d, ddof=1) / math.sqrt(d.size)) if d.size > 1 else float('nan')
    return float(d.mean()), sem, int(d.size)


def run_root(root, args):
    legs = find_legs(root)
    if not legs:
        print('%s: no NEQ legs found (expected <leg>/FEP_*/<T>/<rep>/neq_1_*.log)' % root)
        return 1
    outdir = args.output or os.path.join(root, 'neq_convergence')
    os.makedirs(outdir, exist_ok=True)
    edges = sorted({os.path.basename(p) for _, d in legs
                    for p in glob.glob(os.path.join(d, 'FEP_*'))})
    if args.edge:
        edges = [e for e in edges if e in args.edge or e.replace('FEP_', '', 1) in args.edge]
    rng = np.random.RandomState(args.seed)
    all_rep, all_sum, all_ddg = [], [], []
    print('%s: %d leg(s) %s, %d edge(s) -> %s'
          % (root, len(legs), ', '.join(n for n, _ in legs), len(edges), outdir))
    for edge in edges:
        done = []
        for leg, leg_dir in legs:
            if not os.path.isdir(os.path.join(leg_dir, edge)):
                continue
            reps = scan_edge(leg_dir, edge, args.temperature, args.jump_steps)
            if not reps:
                continue
            tname = pick_temperature(os.path.join(leg_dir, edge), args.temperature)
            beta = 1.0 / (KB_KCAL * float(tname))
            rows, summ = analyse_leg(reps, args, beta, rng)
            for r in rows:
                r.update(edge=edge, leg=leg)
            summ.update(edge=edge, leg=leg)
            done.append((leg, reps, rows, summ))
            all_rep += rows
            all_sum.append(summ)
        if not done:
            continue
        plot_works(edge, done, os.path.join(outdir, '%s_works.png' % edge), args)
        plot_replicates(edge, done, os.path.join(outdir, '%s_replicates.png' % edge))
        if args.paths:
            plot_paths(edge, done, os.path.join(outdir, '%s_paths.png' % edge))
        write_csv(os.path.join(outdir, '%s_replicates.csv' % edge),
                  [r for _, _, rows, _ in done for r in rows], REP_FIELDS)
        # ddG = protein - water, paired by replicate (qligfep_neq_analyze convention)
        prot = [d for d in done if 'protein' in d[0].lower()]
        wat = [d for d in done if 'water' in d[0].lower()]
        print('\n== %s' % edge)
        for leg, _, rows, s in done:
            print('  %-12s mean of %d reps %7.2f ± %.2f | pooled BAR %7.2f ± %.2f | '
                  'Gaussian %7.2f | overlap %.2f | lost %d'
                  % (leg, s['n_reps'], s['dG_mean_reps'], s['dG_sem_reps'], s['dG_bar_pooled'],
                     s['dG_bar_pooled_boot_sd'], s['dG_gaussian_intersection'],
                     s['overlap_pooled'], s['n_lost']))
            for r in rows:
                print('     rep %-4s %7.2f ± %.2f  dev %+6.2f  z %+6.1f  overlap %5.2f  '
                      'dissipation %5.2f  %s'
                      % (r['replicate'], r['dG_bar'], r['dG_boot_sd'], r['dev_from_median'],
                         r['robust_z'], r['overlap'], r['dissipation'],
                         ' '.join(x for x in (r['flags'] or 'ok', r['notes']) if x)))
        if len(prot) == 1 and len(wat) == 1:
            pr, wr = prot[0][2], wat[0][2]
            excl = sorted(flagged_set(pr) | flagged_set(wr), key=rep_key)
            ddg, sem, n = paired_ddg(pr, wr)
            ddg_u, sem_u, n_u = paired_ddg(pr, wr, excl)
            all_ddg.append({'edge': edge, 'ddG': ddg, 'ddG_sem': sem, 'n_pairs': n,
                            'ddG_unflagged': ddg_u, 'ddG_unflagged_sem': sem_u,
                            'n_pairs_unflagged': n_u, 'excluded_replicates': ' '.join(excl)})
            print('  ddG (protein - water) %.2f ± %.2f (%d pairs); without flagged reps [%s]: '
                  '%.2f ± %.2f (%d pairs)' % (ddg, sem, n, ' '.join(excl) or '-', ddg_u, sem_u, n_u))
    write_csv(os.path.join(outdir, 'summary.csv'), all_sum, SUM_FIELDS)
    if all_ddg:
        write_csv(os.path.join(outdir, 'ddG.csv'), all_ddg, DDG_FIELDS)
    print('\nwrote %s' % outdir)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Convergence analysis of NEQ² switching work per leg and replicate '
                    '(work-per-snapshot figure, histograms, per-replicate BAR and flags).')
    p.add_argument('root', help='folder holding the legs (e.g. 5_analysis or 4_fep with '
                                '1.water/ and 2.protein/); with --batch, a parent folder')
    p.add_argument('--batch', action='store_true',
                   help='analyse every NEQ folder found below root (archives are skipped)')
    p.add_argument('--edge', nargs='+', help='only these edges (FEP_a_b or a_b)')
    p.add_argument('-T', '--temperature', type=float,
                   help='temperature folder / K (default: the only one present)')
    p.add_argument('-o', '--output', help='output folder (default <root>/neq_convergence)')
    p.add_argument('--bootstrap', type=int, default=500,
                   help='bootstrap resamples for BAR errors (default 500; 0 = off)')
    p.add_argument('--z-max', type=float, default=3.0,
                   help='robust z above which a replicate dG is an outlier (default 3)')
    p.add_argument('--dev-min', type=float, default=1.0,
                   help='... and only if it is this far from the median, kcal/mol (default 1.0)')
    p.add_argument('--min-overlap', type=float, default=0.05,
                   help='per-replicate forward/reverse work overlap below which BAR is flagged '
                        'as unreliable (default 0.05)')
    p.add_argument('--jump-steps', type=int, default=100,
                   help='steps at the start of a switch checked for a work jump (default 100)')
    p.add_argument('--jump-kcal', type=float, default=3.0,
                   help='work after --jump-steps above which a switch started from a clash '
                        '(note start_jump), kcal/mol (default 3.0)')
    p.add_argument('--smooth', type=int, default=0,
                   help='moving-average window in snapshots (default: switches per replicate)')
    p.add_argument('--bins', type=int, default=25, help='histogram bins (default 25)')
    p.add_argument('--paths', action='store_true',
                   help='also plot the accumulated work along every switch (reads whole logs)')
    p.add_argument('--seed', type=int, default=1, help='bootstrap random seed (default 1)')
    args = p.parse_args(argv)
    if args.batch and args.output:
        p.error('-o cannot be combined with --batch (each folder gets its own neq_convergence/)')
    return args


def main(argv=None):
    args = parse_args(argv)
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        raise SystemExit('%s is not a folder' % root)
    roots = find_roots(root) if args.batch else [root]
    if not roots:
        raise SystemExit('no NEQ runs found below %s' % root)
    status = 0
    for r in roots:
        status |= run_root(r, args)
    return status


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
