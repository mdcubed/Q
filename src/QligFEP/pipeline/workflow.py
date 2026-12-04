"""Submit, monitor, check and stage prepared QligFEP / NEQ2 / QresFEP perturbation directories (qfep_workflow).

The Q setup tools (setupFEP, setupFEP --neq, qresfep, setup_resFEP) write one FEP_<name>/
directory per perturbation leg, with FEP_submit.sh and an inputfiles/run<CLUSTER>.sh SLURM
array script (one array task = one replicate). This workflow checks those directories, works
out which replicates still need to run, and calls sbatch on the generated array script itself.
It never edits the generated inputs (except the seeds, with --retry --reseed).

  qfep_workflow ROOT [ROOT ...]            submit what has not run yet
  qfep_workflow ROOT --status | --check    report; submit nothing
  qfep_workflow ROOT --stage OUTDIR        build a folder of the usable replicates for the analysers
  qfep_workflow ROOT --retry [--reseed]    resubmit failed replicates
ROOT is a FEP_* directory, a leg directory (1.water, 2.protein, protein, tripeptide, holo, apo)
or their parent (a setupFEP / qligfep_setup 4_fep folder, or a qresfep_setup legs folder).
"""
import argparse
import datetime
import fnmatch
import functools
import getpass
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import tarfile

PROTEIN_LEGS = ('2.protein', 'protein', 'holo')
SLURM_OUT = re.compile(r'^slurm\.run(\d+)\..*\.(\d+)\.out$')
FOOTER_STATUS = re.compile(r'^#\s+Exit status:\s*(-?\d+)', re.M)
FOOTER_RUNTIME = re.compile(r'^#\s+Runtime:\s*(\S+)', re.M)
FOOTER_SEED = re.compile(r'^#\s+Random seed:\s*(\S+)', re.M)
ACTIVE_STATES = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'REQUEUED', 'RESIZING', 'SUSPENDED'}
# The Q run templates write their footer from an EXIT trap, so a job killed by SLURM still reports
# "Exit status: 0"; these SLURM/engine markers override it (same markers as QligFEP.IO).
KILL_MARKERS = (('DUE TO TIME LIMIT', 'timeout'), ('CANCELLED AT', 'cancelled'), ('Out Of Memory', 'out of memory'),
                ('oom-kill', 'out of memory'), ('NODE FAILURE', 'node failure'), ('DUE TO PREEMPTION', 'preempted'),
                ('abnormally', 'crashed'), ('A request was made to bind to', 'MPI launch failed'))


def q(value):
    return shlex.quote(str(value))


def shell_join(values):
    return ' '.join(q(value) for value in values)


def positive_integer(value):
    if not re.fullmatch(r'[1-9][0-9]*', value):
        raise argparse.ArgumentTypeError('must be a positive integer')
    return int(value)


def replicate_list(values):
    """Parse '1 2 3', '1-3', '1,4-6' (any mix) into a sorted list of unique positive integers."""
    result = set()
    for value in values:
        for part in str(value).split(','):
            part = part.strip()
            match = re.fullmatch(r'([1-9][0-9]*)(?:-([1-9][0-9]*))?', part)
            if not match:
                raise ValueError('invalid replicate selection: ' + repr(part))
            start = int(match.group(1))
            end = int(match.group(2) or start)
            if end < start:
                raise ValueError('descending replicate range: ' + part)
            result.update(range(start, end + 1))
    return sorted(result)


def compress(numbers):
    """[1, 2, 3, 5] -> '1-3,5' for sbatch --array."""
    ranges = []
    for number in sorted(numbers):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ','.join(str(a) if a == b else '{}-{}'.format(a, b) for a, b in ranges)


def parser():
    p = argparse.ArgumentParser(description=(
        'Submit (or report on) the prepared FEP_* directories below one or more roots. Run it on the '
        'login node: it calls sbatch on the generated array scripts itself.'))
    p.add_argument('roots', nargs='+', type=Path,
                   help='FEP_* directories, leg directories (2.protein, 1.water, protein, tripeptide) '
                        'or their parent (e.g. setupFEP/); searched at most two levels deep')
    p.add_argument('--pattern', default='FEP_*', help='perturbation directory-name glob; quote wildcards (default: FEP_*)')
    p.add_argument('--mapping', type=Path,
                   help='QligFEP mapping JSON (lomap.json/mapping.json); only its edges FEP_<from>_<to> are used')
    p.add_argument('--exclude', action='append', default=[], help='directory-name glob to skip; repeatable')
    p.add_argument('-r', '--replicates', nargs='+', metavar='SEL',
                   help='replicate numbers, e.g. "1 2 3", "1-3" or "1,4-6" (default: every replicate in the array script)')
    p.add_argument('--retry', action='store_true',
                   help='also resubmit failed/incomplete replicates; their old run directories and slurm logs are moved to .retry_archive/')
    p.add_argument('--force', action='store_true',
                   help='resubmit selected replicates even when they finished; old results are archived as with --retry')
    p.add_argument('--max-parallel', type=positive_integer, help='concurrent array tasks per directory (sbatch --array=...%%N)')
    p.add_argument('--partition', help='override the script\'s #SBATCH --partition')
    p.add_argument('--qos', help='override the script\'s #SBATCH --qos')
    p.add_argument('--time', help='override the script\'s #SBATCH --time, e.g. 00:30:00 for test_jobs')
    p.add_argument('--cpus-per-task', default='keep',
                   help='"keep" (default) leaves the script as it is; "auto" adds 2 when the script lacks '
                        '--cpus-per-task, so MPI ranks get whole cores on clusters where SLURM counts hardware '
                        'threads as CPUs (core binding fails otherwise); or an explicit integer')
    p.add_argument('--reseed', action='store_true',
                   help='with --retry/--force: give the resubmitted replicates new random seeds in the run script '
                        '(original kept as <script>.orig, changes logged in seed_changes.tsv); a crash that is '
                        'deterministic for a seed otherwise repeats exactly')
    p.add_argument('--no-check', action='store_true', help='skip the Q binary/module preflight checks')
    p.add_argument('--status', action='store_true', help='report replicate states only; submit nothing')
    p.add_argument('--check', action='store_true',
                   help='pre-analysis health check: diagnose every replicate from its Q logs (failing step, SHAKE/'
                        'hot-atom atoms, excluded-region heating, NEQ switches) and say which perturbations have '
                        'enough usable replicates; submits nothing')
    p.add_argument('--min-replicates', type=positive_integer, default=3,
                   help='with --check/--stage: usable replicates every leg needs before a perturbation is analysed (default 3)')
    p.add_argument('--stage', type=Path, metavar='OUTDIR',
                   help='with the check: build OUTDIR as a symlink mirror holding only the ready perturbations '
                        'and their usable replicates renumbered 1..n (what qligfep_analyze needs), plus '
                        'replicate_map.tsv and a mapping JSON restricted to those edges (with --mapping)')
    p.add_argument('--json', action='store_true', help='with --status/--check: print structured per-directory records')
    p.add_argument('--dry-run', action='store_true', help='print the sbatch commands and archive moves without running them')
    return p


def is_fep_directory(path):
    return (path / 'FEP_submit.sh').is_file() and (path / 'inputfiles').is_dir()


def discover(roots, pattern, excludes):
    """Deterministic search: the root itself, its children, then grandchildren (root/leg/FEP_*)."""
    found = []
    for root in roots:
        if not root.is_dir():
            raise ValueError('not a directory: ' + str(root))
        if is_fep_directory(root):
            found.append(root)
            continue
        hits = [c for c in sorted(root.iterdir()) if c.is_dir() and fnmatch.fnmatch(c.name, pattern) and is_fep_directory(c)]
        if not hits:
            for leg in sorted(root.iterdir()):
                if leg.is_dir() and not leg.name.startswith('.'):
                    hits.extend(c for c in sorted(leg.iterdir())
                                if c.is_dir() and fnmatch.fnmatch(c.name, pattern) and is_fep_directory(c))
        if not hits:
            raise ValueError('no {} directories with FEP_submit.sh below {}'.format(pattern, root))
        found.extend(hits)
    unique = []
    for path in found:
        if path.resolve() not in [u.resolve() for u in unique]:
            unique.append(path)
    unique = [u for u in unique if not any(fnmatch.fnmatch(u.name, e) for e in excludes)]
    # Protein legs first: they are the ones that crash on clashes, so problems show up early.
    return sorted(unique, key=lambda d: (d.parent.name not in PROTEIN_LEGS, str(d.parent), d.name))


def mapping_filter(directories, mapping):
    data = json.loads(mapping.read_text())
    wanted = {'FEP_{}_{}'.format(e['from'], e['to']) for e in data.get('edges', [])}
    if not wanted:
        raise ValueError('no edges with from/to keys in ' + str(mapping))
    kept = [d for d in directories if d.name in wanted]
    missing = sorted(wanted - {d.name for d in kept})
    for name in missing:
        print('WARNING: mapping edge {} has no prepared directory'.format(name), file=sys.stderr)
    return kept


def run_script(directory):
    """The array script that FEP_submit.sh would sbatch (submitfile=$inputfiles/<name>)."""
    text = (directory / 'FEP_submit.sh').read_text()
    match = re.search(r'^submitfile=\$inputfiles/(\S+)\s*$', text, re.M)
    if match:
        script = directory / 'inputfiles' / match.group(1)
    else:
        candidates = sorted((directory / 'inputfiles').glob('run*.sh'))
        if len(candidates) != 1:
            raise ValueError('cannot identify the run script in {}/inputfiles'.format(directory))
        script = candidates[0]
    if not script.is_file():
        raise ValueError('run script not found: ' + str(script))
    return script


def sbatch_header(script):
    header = {}
    for line in script.read_text().splitlines():
        match = re.match(r'#SBATCH\s+(-{1,2}[\w-]+)(?:[= ]\s*(\S+))?', line)
        if match:
            header[match.group(1)] = match.group(2)
    return header


def array_size(header, script):
    value = header.get('--array', '')
    match = re.fullmatch(r'1-([0-9]+)', value or '')
    if not match:
        raise ValueError('expected "#SBATCH --array=1-N" in ' + str(script))
    return int(match.group(1))


@functools.lru_cache(maxsize=None)
def module_available(module):
    """None when environment modules cannot be queried from here."""
    check = subprocess.run(['bash', '-lc', 'type module >/dev/null 2>&1 || exit 2; module is-avail ' + q(module)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return None if check.returncode == 2 else check.returncode == 0


def preflight(script):
    """Problems that make every replicate fail within seconds."""
    problems = []
    text = script.read_text()
    binaries = re.findall(r'^qdynp?=(\S+)\s*$', text, re.M)
    binaries += re.findall(r'^\s*(?:timeout \S+ )?(/\S+/qfep)\b', text, re.M)
    for path in sorted(set(binaries)):
        if not os.access(path, os.X_OK):
            problems.append('Q binary not executable: ' + path)
    for module in re.findall(r'^module load (\S+)', text, re.M):
        if module_available(module) is False:
            problems.append('module not available: ' + module)
    return problems


def active_tasks(user):
    """{(workdir, replicate): (jobid, state)} for the user's queued/running array tasks."""
    if shutil.which('squeue') is None:
        return {}
    result = subprocess.run(['squeue', '-h', '-r', '-u', user, '-o', '%i|%T|%Z'],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    if result.returncode != 0:
        raise RuntimeError('squeue failed: ' + result.stderr.strip())
    tasks = {}
    for line in result.stdout.splitlines():
        try:
            jobid, state, workdir = line.split('|', 2)
        except ValueError:
            continue
        match = re.fullmatch(r'(\d+)_(\d+)', jobid)
        if match and state in ACTIVE_STATES:
            tasks[(os.path.realpath(workdir), int(match.group(2)))] = (match.group(1), state)
    return tasks


def replicate_states(directory, total, active):
    """State of every replicate 1..total from the queue and the newest slurm.run<r>.*.out footer."""
    logs = {}
    for path in directory.glob('slurm.run*.out'):
        match = SLURM_OUT.match(path.name)
        if match:
            rep, jobid = int(match.group(1)), int(match.group(2))
            if rep not in logs or jobid > logs[rep][0]:
                logs[rep] = (jobid, path)
    workdir = os.path.realpath(str(directory))
    states = {}
    for rep in range(1, total + 1):
        record = {'replicate': rep, 'state': 'not-submitted', 'jobid': None, 'runtime': None, 'seed': None,
                  'reason': None}
        if (workdir, rep) in active:
            jobid, state = active[(workdir, rep)]
            record.update(state=state.lower(), jobid=jobid)
        elif rep in logs:
            jobid, path = logs[rep]
            text = path.read_text(errors='replace')
            status = FOOTER_STATUS.findall(text)
            killed = [label for marker, label in KILL_MARKERS if marker in text]
            if 'switches lost (tolerated)' in text:
                # NEQ2: the run script chose to keep the replicate despite a crashed switch.
                killed = [label for label in killed if label != 'crashed']
            record['jobid'] = str(jobid)
            if status:
                if killed:
                    record.update(state='failed', reason=killed[0])
                elif status[-1] != '0':
                    record.update(state='failed', reason='exit status ' + status[-1])
                else:
                    record['state'] = 'done'
                runtime = FOOTER_RUNTIME.findall(text)
                seed = FOOTER_SEED.findall(text)
                record['runtime'] = runtime[-1] if runtime else None
                record['seed'] = seed[-1] if seed else None
            else:
                record['state'] = 'incomplete'  # no footer and no longer queued: killed or node lost
        states[rep] = record
    return states


def replicate_paths(directory, rep):
    """Run directories and slurm logs belonging to one replicate.

    Windowed QligFEP and QresFEP run in FEP<stage>/<T>/<rep>; NEQ2 runs in <T>/<rep>.
    """
    paths = sorted(p for p in directory.glob('FEP[0-9]*/*/{}'.format(rep)) if p.is_dir())
    paths += sorted(p for p in directory.glob('*/{}'.format(rep))
                    if p.is_dir() and re.fullmatch(r'[0-9.]+', p.parent.name))
    paths += sorted(p for p in directory.glob('slurm.run{}.*.out'.format(rep)) if SLURM_OUT.match(p.name))
    # QresFEP keeps a stage-1 -> stage-2 bridge restart beside the run directories.
    paths += sorted(directory.glob('.fep1_*_{}.re'.format(rep)))
    return paths


def archive(directory, reps, states, dry_run):
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    moves = []
    for rep in reps:
        tag = '{}_rep{}_job{}'.format(stamp, rep, states[rep]['jobid'] or 'none')
        for path in replicate_paths(directory, rep):
            target = directory / '.retry_archive' / tag / path.relative_to(directory)
            moves.append((path, target))
    for source, target in moves:
        print('  archive {} -> {}'.format(source.relative_to(directory), target.relative_to(directory)))
        if not dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))


def plan(directory, args, active):
    script = run_script(directory)
    header = sbatch_header(script)
    total = array_size(header, script)
    states = replicate_states(directory, total, active)
    selected = replicate_list(args.replicates) if args.replicates else list(range(1, total + 1))
    out_of_range = [r for r in selected if r > total]
    if out_of_range:
        raise ValueError('replicate(s) {} exceed the array size {} of {}'.format(out_of_range, total, script.name))
    submit, rerun, skipped = [], [], []
    for rep in selected:
        state = states[rep]['state']
        if state in {s.lower() for s in ACTIVE_STATES}:
            skipped.append((rep, state))
        elif state == 'not-submitted':
            submit.append(rep)
        elif state == 'done' and not args.force:
            skipped.append((rep, state))
        elif state in ('failed', 'incomplete') and not (args.retry or args.force):
            skipped.append((rep, state + ' (use --retry)'))
        else:
            submit.append(rep)
            rerun.append(rep)
    return script, header, total, states, submit, rerun, skipped


def sbatch_command(script, header, reps, args):
    array = compress(reps) + ('%{}'.format(args.max_parallel) if args.max_parallel else '')
    command = ['sbatch', '--parsable', '--array=' + array]
    if args.partition:
        command.append('--partition=' + args.partition)
    if args.qos:
        command.append('--qos=' + args.qos)
    if args.time:
        command.append('--time=' + args.time)
    if args.cpus_per_task == 'auto':
        if '--cpus-per-task' not in header and '-c' not in header:
            command.append('--cpus-per-task=2')
    elif args.cpus_per_task != 'keep':
        if not re.fullmatch(r'[1-9][0-9]*', args.cpus_per_task):
            raise ValueError('--cpus-per-task must be auto, keep or a positive integer')
        command.append('--cpus-per-task=' + args.cpus_per_task)
    command.append(str(script.relative_to(script.parent.parent)))
    return command


def reseed(directory, script, reps, dry_run):
    """Replace the seeds=(...) entries of the given replicates with fresh random seeds."""
    text = script.read_text()
    match = re.search(r'^seeds=\(([^)]*)\)[ \t]*$', text, re.M)
    if not match:
        raise ValueError('no seeds=(...) array in ' + str(script) + '; cannot --reseed')
    seeds = match.group(1).split()
    rng = random.SystemRandom()
    changes = []
    for rep in reps:
        index = (rep - 1) % len(seeds)  # multi-temperature arrays reuse the seed list per temperature
        new = str(rng.randint(1, 32767))
        while new in seeds:
            new = str(rng.randint(1, 32767))
        changes.append((rep, seeds[index], new))
        seeds[index] = new
    for rep, old, new in changes:
        print('  reseed replicate {}: {} -> {}'.format(rep, old, new))
    if dry_run:
        return
    backup = script.with_name(script.name + '.orig')
    if not backup.exists():
        shutil.copy2(str(script), str(backup))
    script.write_text(text[:match.start(1)] + ' '.join(seeds) + text[match.end(1):])
    log = directory / 'seed_changes.tsv'
    new_log = not log.exists()
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with log.open('a') as handle:
        if new_log:
            handle.write('changed\treplicate\told_seed\tnew_seed\n')
        for rep, old, new in changes:
            handle.write('{}\t{}\t{}\t{}\n'.format(now, rep, old, new))


def submit_directory(directory, args, active):
    script, header, total, states, reps, rerun, skipped = plan(directory, args, active)
    print('{}  [{}, {} replicates]'.format(directory, script.name, total))
    for rep, why in skipped:
        print('  skip replicate {}: {}'.format(rep, why))
    if not reps:
        print('  nothing to submit')
        return None
    if not args.no_check:
        problems = preflight(script)
        if problems:
            raise RuntimeError('; '.join(problems))
    command = sbatch_command(script, header, reps, args)
    if '--cpus-per-task=2' in command and args.cpus_per_task == 'auto':
        print('  note: script has no --cpus-per-task; adding 2 so each MPI rank gets a physical core')
    if rerun:
        archive(directory, rerun, states, args.dry_run)
        if args.reseed:
            reseed(directory, script, rerun, args.dry_run)
    # The run scripts take their working directory from the submission directory, as FEP_submit.sh does.
    print('  (cd {} && {})'.format(q(directory), shell_join(command)))
    if args.dry_run:
        return 'dry-run'
    result = subprocess.run(command, cwd=str(directory), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
    if result.returncode != 0:
        raise RuntimeError('sbatch failed: ' + result.stderr.strip())
    jobid = result.stdout.strip().split(';')[0]
    if not re.fullmatch(r'\d+', jobid):
        raise RuntimeError('unexpected sbatch response: ' + result.stdout)
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    log = directory / 'jobs.tsv'
    new = not log.exists()
    with log.open('a') as handle:
        if new:
            handle.write('submitted\tjobid\treplicates\tcommand\n')
        handle.write('{}\t{}\t{}\t{}\n'.format(now, jobid, compress(reps), shell_join(command)))
    # Same marker as the upstream submitFEPjobs helper, so mixing both does not double-submit.
    (directory / 'submitted.txt').write_text(now + '\n')
    print('  submitted job {} (replicates {})'.format(jobid, compress(reps)))
    return jobid


def status_record(directory, active, replicates=None):
    script = run_script(directory)
    total = array_size(sbatch_header(script), script)
    states = restrict(replicate_states(directory, total, active), total, script, replicates)
    counts = {}
    for record in states.values():
        counts[record['state']] = counts.get(record['state'], 0) + 1
    return {'directory': str(directory), 'script': script.name, 'replicates': total,
            'counts': counts, 'per_replicate': [states[r] for r in sorted(states)]}


LOG_COUNTS = (('solute', re.compile(r'No\. of solute atoms\s*=\s*(\d+)')),
              ('solvent', re.compile(r'No\. of solvent atoms\s*=\s*(\d+)')),
              ('excluded', re.compile(r'No\. of excluded atoms\s*=\s*(\d+)')),
              ('shake', re.compile(r'Number of shake constraints\s*=\s*(\d+)')))
TEMPERATURES = re.compile(r'T_tot=\s*([-\d.]+)\s+T_free=\s*([-\d.]+)')
T_EXCL = re.compile(r'^\s*T_excl=\s*([-\d.]+)', re.M)
SHAKE_FAILED = re.compile(r'Shake failed, i,j,d,d0 =\s*(\d+)\s+(\d+)')
HOT_ATOM = re.compile(r'hot atom, i =\s*(\d+)')
SWITCH_LOG = re.compile(r'^neq_[01]_\d+\.log$')
# Excluded atoms start cold and sit near T_free in a healthy run; far above it they were heating up.
EXCLUDED_WARN_K = 400.0


class _ArchivedLog:
    """Lightweight read-only view over one `.log` member inside `logs_rep*.tar.gz`."""

    def __init__(self, archive_path, member_name, mtime=0.0):
        self.archive_path = archive_path
        self.member_name = member_name
        self.name = Path(member_name).name
        self.mtime = float(mtime)

    def _read_bytes(self):
        with tarfile.open(self.archive_path, 'r:gz') as tf:
            member = tf.getmember(self.member_name)
            fh = tf.extractfile(member)
            return fh.read() if fh is not None else b''


def read_head(path, size=131072):
    if isinstance(path, _ArchivedLog):
        return path._read_bytes()[:size].decode('utf-8', 'replace')
    with path.open('rb') as handle:
        return handle.read(size).decode('utf-8', 'replace')


def read_tail(path, size=65536):
    if isinstance(path, _ArchivedLog):
        data = path._read_bytes()
        return data[max(0, len(data) - size):].decode('utf-8', 'replace')
    with path.open('rb') as handle:
        handle.seek(0, os.SEEK_END)
        handle.seek(max(0, handle.tell() - size))
        return handle.read().decode('utf-8', 'replace')


def _iter_run_logs(runs):
    """Collect plain ``*.log`` files and archived logs from ``*logs_rep*.tar.gz``."""
    items = []
    seen = set()
    for run in runs:
        for log in run.glob('*.log'):
            items.append((log.stat().st_mtime, log.name, log))
            seen.add((str(run), log.name))
        for arc in sorted(list(run.glob('logs_rep*.tar.gz')) + list(run.glob('eq_logs_rep*.tar.gz'))):
            try:
                with tarfile.open(arc, 'r:gz') as tf:
                    for member in tf.getmembers():
                        if not member.isfile() or not member.name.endswith('.log'):
                            continue
                        bname = Path(member.name).name
                        if (str(run), bname) in seen:
                            continue
                        seen.add((str(run), bname))
                        items.append((float(member.mtime or arc.stat().st_mtime), bname, _ArchivedLog(arc, member.name, member.mtime)))
            except (tarfile.TarError, OSError):
                continue
    items.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in items]


_NAN_TOKEN_RE = re.compile(r'\b(?:nan|NaN|NAN)\b')


def log_finished(path):
    tail = read_tail(path, 32768)
    if not tail or not tail.strip():
        return False
    if 'terminated abnormally' in tail or 'ABNORMAL' in tail:
        return False
    if _NAN_TOKEN_RE.search(tail):
        return False
    return 'terminated normally' in tail


def failure_detail(log):
    """Short description of why a qdyn log stopped."""
    tail = read_tail(log)
    parts = []
    hot = HOT_ATOM.findall(tail)
    if hot:
        parts.append('hot atoms ' + ', '.join(sorted(set(hot), key=int)[:3]))
    shake = SHAKE_FAILED.findall(tail)
    if shake:
        parts.append('SHAKE failed on atoms {}-{}'.format(*shake[0]))
    if not parts:
        if 'ABNORMAL' in tail or 'terminated abnormally' in tail:
            parts.append('abnormal termination')
        elif _NAN_TOKEN_RE.search(tail):
            parts.append('non-finite energy (NaN)')
        else:
            parts.append('no "terminated normally" (killed?)')
    return '{}: {}'.format(log.name, '; '.join(parts))


def excluded_temperature(log):
    """Estimated temperature of the excluded (outside-sphere) atoms at the end of a qdyn log.

    qdyn prints T_tot over all atoms and T_free over the atoms inside the sphere, so the excluded
    atoms make up the difference. Their share of the SHAKE constraints is taken pro rata, which is
    accurate enough for a warning. Engines with the excluded-atom thermostat report T_excl directly,
    which is used when present. Returns 'frozen' when the excluded atoms are frozen, None when unknown
    (PBC).
    """
    head = read_head(log)
    if 'Excluded atoms are frozen' in head or 'Excluded atoms frozen' in head:
        return 'frozen'
    reported = T_EXCL.findall(read_tail(log))
    if reported:
        return float(reported[-1])
    counts = {}
    for key, pattern in LOG_COUNTS:
        match = pattern.search(head)
        if not match:
            return None
        counts[key] = int(match.group(1))
    temperatures = TEMPERATURES.findall(read_tail(log))
    natom = counts['solute'] + counts['solvent']
    if not temperatures or not counts['excluded'] or not natom:
        return None
    t_tot, t_free = float(temperatures[-1][0]), float(temperatures[-1][1])
    ndegf = 3 * natom - counts['shake']
    nexcl = 3 * counts['excluded'] - counts['shake'] * counts['excluded'] / float(natom)
    return (t_tot * ndegf - t_free * (ndegf - nexcl)) / nexcl


def run_directories(directory, rep):
    return [p for p in replicate_paths(directory, rep) if p.is_dir()]


def diagnose(directory, rep, record, stages, switches_expected):
    """Usability and problems of one replicate, read from its run directories and Q logs."""
    diag = {'usable': False, 'issues': [], 'warnings': [], 'switches': None, 'excluded_K': None}
    runs = run_directories(directory, rep)
    if record['state'] not in ('done', 'failed', 'incomplete') or not runs:
        return diag
    logs = _iter_run_logs(runs)
    if switches_expected:
        switches = [log for log in logs if SWITCH_LOG.match(log.name)]
        finished = [log for log in switches if log_finished(log)]
        equilibration = [log for log in logs if log not in switches and not log_finished(log)]
        diag['switches'] = '{}/{}'.format(len(finished), switches_expected)
        if equilibration:
            diag['issues'].append('equilibration stopped, ' + failure_detail(equilibration[0]))
        lost = [log for log in switches if log not in finished]
        crashed = [log for log in lost if 'ABNORMAL' in read_tail(log)]
        if crashed:
            diag['issues'].append('{} switch(es) crashed, first {}'.format(len(crashed), failure_detail(crashed[0])))
        if len(lost) > len(crashed):
            diag['issues'].append('{} switch(es) cut short, killed with a crashed sibling or the job'.format(
                len(lost) - len(crashed)))
        if len(switches) < switches_expected and not equilibration:
            diag['issues'].append('{} switch(es) never started'.format(switches_expected - len(switches)))
        diag['usable'] = not equilibration and bool(finished)
    else:
        missing = [run for run in runs if not (run / 'qfep.out').is_file() or (run / 'qfep.out').stat().st_size == 0]
        if len(runs) < stages:
            diag['issues'].append('only {} of {} FEP stages started'.format(len(runs), stages))
        if record['state'] != 'done' or missing:
            unfinished = [log for log in reversed(logs) if not log_finished(log)]
            if unfinished:
                diag['issues'].append(failure_detail(unfinished[0]))
            elif missing:
                diag['issues'].append('no qfep.out in ' + ', '.join(str(run.relative_to(directory)) for run in missing))
        diag['usable'] = record['state'] == 'done' and not missing and len(runs) >= stages
    if logs:
        excluded = excluded_temperature(logs[-1])
        diag['excluded_K'] = excluded if excluded == 'frozen' or excluded is None else round(excluded)
        if isinstance(excluded, float) and excluded > EXCLUDED_WARN_K:
            target = diag['issues'] if not diag['usable'] else diag['warnings']
            target.append('excluded atoms at ~{:.0f} K in {} (unthermostatted heating of the atoms outside '
                          'the sphere)'.format(excluded, logs[-1].name))
    return diag


def restrict(states, total, script, replicates):
    """Keep only the -r selection of {replicate: state}; an empty selection keeps every replicate."""
    if not replicates:
        return states
    selected = replicate_list(replicates)
    out_of_range = [r for r in selected if r > total]
    if out_of_range:
        raise ValueError('replicate(s) {} exceed the array size {} of {}'.format(out_of_range, total, script.name))
    return {rep: states[rep] for rep in selected}


def check_record(directory, active, replicates=None):
    script = run_script(directory)
    total = array_size(sbatch_header(script), script)
    states = restrict(replicate_states(directory, total, active), total, script, replicates)
    text = script.read_text()
    neq = re.search(r'^neq_reps=(\d+)', text, re.M)
    switches_expected = 2 * int(neq.group(1)) if neq else 0
    stages = max(1, len(list((directory / 'inputfiles').glob('FEP[0-9]*.fep'))))
    per_replicate = []
    for rep in sorted(states):
        record = dict(states[rep])
        record.update(diagnose(directory, rep, record, stages, switches_expected))
        per_replicate.append(record)
    return {'directory': str(directory), 'leg': directory.parent.name, 'name': directory.name,
            'kind': 'neq' if switches_expected else ('resfep' if stages > 1 else 'windowed'), 'replicates': total,
            'usable': [r['replicate'] for r in per_replicate if r['usable']], 'per_replicate': per_replicate}


def readiness(records, min_replicates):
    """{perturbation name: (verdict, detail)}; a perturbation is ready when every leg has enough usable replicates."""
    groups = {}
    for record in records:
        groups.setdefault(record['name'], []).append(record)
    verdicts = {}
    for name, legs in groups.items():
        active = sum(1 for leg in legs for r in leg['per_replicate'] if r['state'] in {s.lower() for s in ACTIVE_STATES})
        short = [leg['leg'] for leg in legs if len(leg['usable']) < min_replicates]
        if len(legs) < 2:
            verdicts[name] = ('single leg', 'only {} found; pass every leg directory'.format(legs[0]['leg']))
        elif short:
            verdicts[name] = ('not ready', 'fewer than {} usable replicates in {}'.format(min_replicates, ', '.join(short)))
        else:
            verdicts[name] = ('ready', '{} replicate(s) still queued/running'.format(active) if active else '')
    return verdicts


def print_check(records, verdicts, min_replicates):
    columns = ['usable', 'failed', 'active', 'not-run']
    width = max([len('directory')] + [len(display_path(r['directory'])) for r in records])
    print('{:<{w}}  {}'.format('directory', '  '.join('{:>8}'.format(c) for c in columns), w=width))
    for record in records:
        reps = record['per_replicate']
        active = [r for r in reps if r['state'] in {s.lower() for s in ACTIVE_STATES}]
        failed = [r for r in reps if r['state'] in ('failed', 'incomplete') or (r['state'] == 'done' and not r['usable'])]
        not_run = [r for r in reps if r['state'] == 'not-submitted']
        row = [len(record['usable']), len(failed), len(active), len(not_run)]
        print('{:<{w}}  {}'.format(display_path(record['directory']), '  '.join('{:>8}'.format(v or '.') for v in row),
                                   w=width))
        for r in reps:
            switches = ' [switches {}]'.format(r['switches']) if r['switches'] and r['issues'] else ''
            label = 'usable' if r['usable'] else r['state']
            for issue in r['issues']:
                print('    replicate {} {} (job {}){}: {}'.format(r['replicate'], label, r['jobid'], switches, issue))
                switches = ''
        warned = [r for r in reps if r['warnings']]
        if warned:
            hottest = max(r['excluded_K'] for r in warned)
            print('    warning, replicates {}: excluded atoms above {:.0f} K (max ~{} K); results usable, but new '
                  'runs should thermostat or freeze the excluded atoms (excluded_thermostat)'.format(compress([r['replicate'] for r in warned]),
                                                            EXCLUDED_WARN_K, hottest))
    print('\n{:<28} {:<26} {:<14} {}'.format('perturbation', 'usable per leg', 'verdict', 'detail'))
    for name in sorted(verdicts):
        legs = [r for r in records if r['name'] == name]
        usable = ', '.join('{} {}'.format(r['leg'], len(r['usable'])) for r in legs)
        verdict, detail = verdicts[name]
        print('{:<28} {:<26} {:<14} {}'.format(name, usable, verdict, detail))
    ready = sum(1 for v in verdicts.values() if v[0] == 'ready')
    print('\n{}/{} perturbation(s) ready for analysis (at least {} usable replicates per leg)'.format(
        ready, len(verdicts), min_replicates))


def stage_analysis(records, verdicts, out, mapping, dry_run=False):
    """Symlink mirror of the ready perturbations with usable replicates renumbered 1..n.

    With dry_run, print what would be staged and create nothing."""
    if out.exists() and any(out.iterdir()):
        raise ValueError('{} exists and is not empty; stage into a new directory'.format(out))
    ready = {name for name, (verdict, _) in verdicts.items() if verdict == 'ready'}
    if not ready:
        raise ValueError('no perturbation is ready; nothing staged')
    rows, links = [], []  # links: (link path, its target), in creation order
    for record in records:
        if record['name'] not in ready:
            continue
        source = Path(record['directory']).resolve()
        target = out / record['leg'] / record['name']
        links.append((target / 'inputfiles', source / 'inputfiles'))
        by_rep = {r['replicate']: r for r in record['per_replicate']}
        for index, rep in enumerate(record['usable'], 1):
            for run in run_directories(source, rep):
                links.append((target / run.relative_to(source).parent / str(index), run))
            for log in source.glob('slurm.run{}.*.{}.out'.format(rep, by_rep[rep]['jobid'])):
                links.append((target / log.name, log))
            rows.append((record['leg'], record['name'], index, rep, by_rep[rep]['jobid'], by_rep[rep]['seed'] or ''))
    if dry_run:
        print('\ndry run: would stage {} perturbation(s), {} replicate(s), {} link(s) in {}; nothing created'.format(
            len(ready), len(rows), len(links), out))
        print('  {:<14} {:<28} {:>8} {:>8}  {}'.format('leg', 'perturbation', 'analysis', 'original', 'job'))
        for leg, name, index, rep, jobid, _ in rows:
            print('  {:<14} {:<28} {:>8} {:>8}  {}'.format(leg, name, index, rep, jobid))
        return
    for link, target in links:
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)
    with (out / 'replicate_map.tsv').open('w') as handle:
        handle.write('leg\tperturbation\tanalysis_replicate\toriginal_replicate\tjobid\tseed\n')
        for row in rows:
            handle.write('\t'.join(str(v) for v in row) + '\n')
    staged_mapping = None
    if mapping:
        data = json.loads(mapping.read_text())
        data['edges'] = [e for e in data.get('edges', []) if 'FEP_{}_{}'.format(e['from'], e['to']) in ready]
        staged_mapping = out / mapping.name
        staged_mapping.write_text(json.dumps(data, indent=2) + '\n')
    print('\nstaged {} perturbation(s), {} replicate link(s) in {}'.format(len(ready), len(rows), out))
    print('  replicate numbering: {}'.format(out / 'replicate_map.tsv'))
    kinds = {r['kind'] for r in records if r['name'] in ready}
    legs = sorted({r['leg'] for r in records if r['name'] in ready})
    target = mapping.stem if mapping else 'TARGET'
    json_arg = staged_mapping.name if staged_mapping else '<mapping.json>'
    print('  analyse with (or use qfep_analysis, which runs check, stage and the analyser in one go):')
    if 'windowed' in kinds:
        print('    cd {} && qligfep_analyze -t {} -j {} -m ddGbar --qc -log info'.format(q(out), target, json_arg))
    if 'neq' in kinds:
        protein = [leg for leg in legs if leg in PROTEIN_LEGS] or ['2.protein']
        water = [leg for leg in legs if leg not in PROTEIN_LEGS] or ['1.water']
        print('    cd {} && qligfep_neq_analyze -p {} -w {} -T 298 -u kcal -j {} -o neq_results.csv'.format(
            q(out), protein[0], water[0], json_arg))
    if 'resfep' in kinds:
        print('    cd {} && qresfep_analyze -p protein -t tripeptide -T 298 -o resfep_results.csv'.format(q(out)))


def run_check(directories, args, active):
    records, failures = [], []
    for directory in directories:
        try:
            records.append(check_record(directory, active, args.replicates))
        except (OSError, ValueError) as error:
            failures.append((directory, error))
    verdicts = readiness(records, args.min_replicates)
    if args.replicates and not args.json:
        print('only replicates {} (-r)\n'.format(' '.join(args.replicates)))
    if args.json:
        print(json.dumps({'directories': records, 'perturbations': {k: {'verdict': v[0], 'detail': v[1]}
                                                                     for k, v in verdicts.items()}}, indent=2))
    else:
        print_check(records, verdicts, args.min_replicates)
    for directory, error in failures:
        print('ERROR {}: {}'.format(directory, error), file=sys.stderr)
    if getattr(args, 'stage', None):
        try:
            stage_analysis(records, verdicts, args.stage, args.mapping, args.dry_run)
        except (OSError, ValueError) as error:
            print('ERROR staging: {}'.format(error), file=sys.stderr)
            return 1
    if failures:
        return 1
    return 0 if all(v[0] == 'ready' for v in verdicts.values()) else 3


def display_path(path):
    relative = os.path.relpath(path)
    return str(path) if relative.startswith('..') else relative


def print_status(records):
    columns = ['done', 'running', 'pending', 'failed', 'incomplete', 'not-submitted']
    width = max([len('directory')] + [len(display_path(r['directory'])) for r in records])
    print('{:<{w}}  {}'.format('directory', '  '.join('{:>13}'.format(c) for c in columns), w=width))
    totals = dict.fromkeys(columns, 0)
    for record in records:
        row = []
        for column in columns:
            value = record['counts'].get(column, 0)
            totals[column] += value
            row.append('{:>13}'.format(value or '.'))
        print('{:<{w}}  {}'.format(display_path(record['directory']), '  '.join(row), w=width))
        bad = [r for r in record['per_replicate'] if r['state'] in ('failed', 'incomplete')]
        for r in bad:
            print('    replicate {} {} (job {}{})'.format(r['replicate'], r['state'], r['jobid'],
                                                       ', ' + r['reason'] if r.get('reason') else ''))
    if len(records) > 1:
        print('{:<{w}}  {}'.format('TOTAL', '  '.join('{:>13}'.format(totals[c]) for c in columns), w=width))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    args = p.parse_args(argv)
    stage = getattr(args, 'stage', None)
    if args.json and not (args.status or args.check):
        p.error('--json requires --status or --check')
    if args.reseed and not (args.retry or args.force):
        p.error('--reseed requires --retry or --force')
    if stage and args.json:
        p.error('--stage prints a plain report; drop --json')
    if args.replicates:
        try:
            replicate_list(args.replicates)
        except ValueError as error:
            p.error(str(error))
    if not (args.status or args.check or stage) and not args.dry_run and shutil.which('sbatch') is None:
        p.error('sbatch is not on PATH; use --dry-run or --status')
    try:
        directories = discover(args.roots, args.pattern, args.exclude)
        if args.mapping:
            directories = mapping_filter(directories, args.mapping)
        active = active_tasks(getpass.getuser())
    except (OSError, ValueError, RuntimeError) as error:
        p.error(str(error))

    if args.check or stage:
        return run_check(directories, args, active)

    if args.status:
        records, failures = [], []
        for directory in directories:
            try:
                records.append(status_record(directory, active, args.replicates))
            except (OSError, ValueError) as error:
                failures.append((directory, error))
        if args.json:
            print(json.dumps(records, indent=2))
        else:
            print_status(records)
        for directory, error in failures:
            print('ERROR {}: {}'.format(directory, error), file=sys.stderr)
        return 1 if failures else 0

    failures, submitted = [], []
    for directory in directories:
        try:
            jobid = submit_directory(directory, args, active)
            if jobid:
                submitted.append(jobid)
        except (OSError, ValueError, RuntimeError) as error:
            failures.append((directory, error))
            sys.stdout.flush()
            print('  ERROR: {}'.format(error), file=sys.stderr)
    verb = 'would be submitted (dry run, nothing changed)' if args.dry_run else 'submitted'
    print('\n{} director{} checked, {} job array(s) {}, {} failure(s)'.format(
        len(directories), 'y' if len(directories) == 1 else 'ies', len(submitted), verb, len(failures)))
    for directory, error in failures:
        print('  FAILED {}: {}'.format(directory, error), file=sys.stderr)
    return 1 if failures else 0


def main_exe():
    """Console-script entry point."""
    sys.exit(main())


if __name__ == '__main__':
    main_exe()
