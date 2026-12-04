"""Targeted SLURM and local resubmission builders for QligFEP, QresFEP, and QABFE.

Supports three complementary strategies without invoking SSH or SLURM directly:

1. ``failed``: Inspect ``slurm*.out`` footers and per-replicate output files
   (``qfep.out``, ``foreign_bar.json``, ``*.fhe``, ``neq_*.log``, ``FAILED.log``)
   to emit exact ``--array=`` indices for failed or missing replicates only.
2. ``extend_reps``: Append ``N`` new replicates with fresh random seeds to
   ``seeds=(...)`` and ``#SBATCH --array=`` in the workflow run script, submitting
   only the newly added array indices.
3. ``extend_md``: Update ``steps`` (and optionally resample ``lambda`` windows / update
   ``qfep.inp``) in production ``md_*.inp`` files and emit targeted submission commands.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .IO import read_qfep_profiles, read_slurm_diagnostics

_SEEDS_RE = re.compile(r"^seeds=\(([^)]*)\)", re.MULTILINE)
_TEMPS_RE = re.compile(r"^temperatures=\(([^)]*)\)", re.MULTILINE)
_TEMPS_SINGLE_RE = re.compile(r"^temperature=(\S+)", re.MULTILINE)
_ARRAY_RE = re.compile(r"^(#SBATCH\s+--array=)(\S+)", re.MULTILINE)
_TIME_RE = re.compile(r"^(#SBATCH\s+--time=)(\S+)", re.MULTILINE)
_STEPS_RE = re.compile(r"^(\s*steps\s+)(\d+)(.*)$", re.MULTILINE)
_LAMBDA_HEADER_RE = re.compile(r"(\[lambdas\]\s*\n\s*)([0-9.]+)\s+([0-9.]+)")
_FEP_RES_RE = re.compile(r"^FEP_([A-Z]{3})(\d+)([A-Z]{3})$")


@dataclass
class ResubmitTarget:
    """Single unit to inspect or resubmit (one edge/leg, mutation leg, or ABFE stage)."""

    workflow: str  # "qligfep" | "qresfep" | "qabfe"
    directory: Path
    label: str = ""
    leg: str = ""
    temperatures: list[str] = field(default_factory=list)
    n_replicates: int | None = None
    extra_array_indices: list[int] = field(default_factory=list)


def format_slurm_array(indices: Sequence[int]) -> str:
    """Compact sorted positive integers into a SLURM ``--array`` string (e.g. ``1-3,5``)."""
    unique = sorted({int(i) for i in indices if int(i) >= 1})
    if not unique:
        return ""

    ranges: list[str] = []
    start = prev = unique[0]
    for val in unique[1:]:
        if val == prev + 1:
            prev = val
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = val
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def _find_run_script(workflow: str, directory: Path) -> Path | None:
    """Locate the primary SLURM/local runner script for ``directory``."""
    search_dirs = (
        [directory, directory / "inputfiles"]
        if workflow == "qabfe"
        else [directory / "inputfiles", directory]
    )
    skip = {"run_conv.sh", "run_dual.sh", "FEP_submit.sh", "resubmit_selected.sh", "submit_all.sh"}
    for parent in search_dirs:
        if not parent.is_dir():
            continue
        candidates = sorted(
            p
            for p in parent.glob("run*.sh")
            if p.is_file() and p.name not in skip and not p.name.startswith("run_0")
        )
        if candidates:
            # Prefer cluster-named scripts over generic run.sh/run_resfep.sh if both exist
            non_generic = [p for p in candidates if p.name not in {"run.sh", "run_resfep.sh", "run_neq.sh"}]
            return non_generic[0] if non_generic else candidates[0]
    return None


def _parse_run_script_metadata(script_path: Path | None) -> dict[str, Any]:
    """Extract existing seeds, temperatures, array count, and walltime from a ``run*.sh``."""
    meta: dict[str, Any] = {
        "seeds": [],
        "temperatures": [],
        "array": None,
        "time": None,
    }
    if script_path is None or not script_path.is_file():
        return meta

    text = script_path.read_text(errors="ignore")
    m_seeds = _SEEDS_RE.search(text)
    if m_seeds:
        tokens = [t.strip() for t in m_seeds.group(1).split() if t.strip()]
        meta["seeds"] = tokens

    m_temps = _TEMPS_RE.search(text)
    if m_temps:
        meta["temperatures"] = [t.strip() for t in m_temps.group(1).split() if t.strip()]
    else:
        m_temp = _TEMPS_SINGLE_RE.search(text)
        if m_temp:
            meta["temperatures"] = [m_temp.group(1).strip()]

    m_arr = _ARRAY_RE.search(text)
    if m_arr:
        meta["array"] = m_arr.group(2).strip()

    m_time = _TIME_RE.search(text)
    if m_time:
        meta["time"] = m_time.group(2).strip()

    return meta


def _read_slurm_status_map(directory: Path) -> dict[str, str]:
    """Return ``{replicate_str: status}`` across ``slurm*.out`` files in ``directory``."""
    statuses: dict[str, str] = {}
    for slurm_file in sorted(directory.glob("slurm*.out")):
        try:
            info = read_slurm_diagnostics(slurm_file)
        except OSError:
            continue
        if info.replicate:
            statuses[str(info.replicate)] = info.status
    return statuses


def _check_replicate_ok_eq(rep_dir: Path, expect_fhe: bool = False) -> bool:
    """Check whether one Equilibrium FEP replicate directory completed cleanly."""
    if not rep_dir.is_dir():
        return False
    if (rep_dir / "FAILED.log").exists():
        return False

    fhe_files = sorted(rep_dir.glob("*.fhe"))
    foreign_bar = rep_dir / "foreign_bar.json"
    if foreign_bar.exists():
        try:
            payload = json.loads(foreign_bar.read_text())
            val = float(payload["total_delta_g_kcal"])
            return bool(np.isfinite(val))
        except (OSError, ValueError, KeyError, TypeError):
            return False

    if expect_fhe or fhe_files:
        return bool(fhe_files) and all(p.stat().st_size > 0 for p in fhe_files)

    qfep_out = rep_dir / "qfep.out"
    if not qfep_out.exists() or qfep_out.stat().st_size == 0:
        return False

    profiles = read_qfep_profiles(qfep_out)
    if profiles["error"] is not None:
        return False
    part6 = profiles["part6"]
    part1 = profiles["part1"]
    if part6 is not None and not part6.empty:
        return bool(np.isfinite(part6["sum_dG"].iloc[-1]))
    if part1 is not None and not part1.empty:
        return bool(np.isfinite(part1["sum_dGf"].iloc[-1]))
    return False


def _check_replicate_ok_neq(rep_dir: Path) -> bool:
    """Check whether a NEQ replicate directory has at least one finished fwd and rev switch."""
    if not rep_dir.is_dir() or (rep_dir / "FAILED.log").exists():
        return False
    fwd_logs = sorted(rep_dir.glob("neq_1_*.log"))
    rev_logs = sorted(rep_dir.glob("neq_0_*.log"))
    if not fwd_logs or not rev_logs:
        return False

    def _has_normal(paths: list[Path]) -> bool:
        for p in paths:
            try:
                text = p.read_text(errors="ignore")
            except OSError:
                continue
            if "terminated normally" in text and "work accumulated" in text:
                return True
        return False

    return _has_normal(fwd_logs) and _has_normal(rev_logs)


def _discover_temperatures_and_reps(
    workflow: str,
    directory: Path,
    meta: Mapping[str, Any],
    temperatures_override: Sequence[str] | None = None,
    n_reps_override: int | None = None,
) -> tuple[list[str], int, list[str]]:
    """Determine ``(temperatures, n_replicates, stage_names)`` for a directory."""
    stages = sorted(p.name for p in directory.glob("FEP[0-9]*") if p.is_dir())
    if not stages:
        stages = ["FEP1", "FEP2"] if workflow == "qresfep" else ["FEP1"]

    temps = list(temperatures_override) if temperatures_override else list(meta.get("temperatures") or [])
    if not temps:
        found_temps = sorted(
            {
                t.name
                for s in stages
                if (directory / s).is_dir()
                for t in (directory / s).iterdir()
                if t.is_dir()
            }
        )
        temps = found_temps or ["298"]

    seeds = meta.get("seeds") or []
    n_reps = n_reps_override if n_reps_override is not None else (len(seeds) if seeds else 0)
    if n_reps == 0:
        max_rep = 0
        for s in stages:
            for t in temps:
                tdir = directory / s / t
                if tdir.is_dir():
                    for r in tdir.iterdir():
                        if r.is_dir() and r.name.isdigit():
                            max_rep = max(max_rep, int(r.name))
        n_reps = max_rep if max_rep > 0 else 1

    return temps, int(n_reps), stages


def detect_failed_replicates(
    workflow: str,
    directory: Path,
    *,
    temperatures: Sequence[str] | None = None,
    n_replicates: int | None = None,
) -> dict[str, Any]:
    """Inspect a QligFEP/QresFEP/QABFE directory and return failed/missing task indices.

    Maps replicate ``(temp_idx, rep)`` to 1-based SLURM array task ID
    ``temp_idx * n_replicates + rep`` (matching ``run.sh`` and ``run_resfep.sh``).
    """
    directory = Path(directory)
    wf = workflow.lower()
    run_script = _find_run_script(wf, directory)
    meta = _parse_run_script_metadata(run_script)

    is_neq = False
    if run_script is not None and "neq" in run_script.name.lower():
        is_neq = True
    elif any(directory.glob("FEP*/**/neq_*.log")) or (directory / "inputfiles" / "run_neq.sh").exists():
        is_neq = True

    expect_fhe = any(directory.glob("FEP*/**/*.fhe")) or (
        wf == "qabfe" and not is_neq and (directory / "FEP1").is_dir()
    )

    temps, n_reps, stages = _discover_temperatures_and_reps(
        wf, directory, meta, temperatures_override=temperatures, n_reps_override=n_replicates
    )
    slurm_status = _read_slurm_status_map(directory)

    failed_indices: list[int] = []
    failed_details: list[dict[str, Any]] = []
    ok_indices: list[int] = []

    for temp_idx, temp in enumerate(temps):
        for rep in range(1, n_reps + 1):
            array_idx = temp_idx * n_reps + rep
            rep_str = str(rep)
            status = slurm_status.get(rep_str)

            # Single-stage QABFE NEQ directories store logs directly or in subdirs
            if wf == "qabfe" and directory.name in {"forward", "reverse"}:
                rep_dirs = [directory / rep_str, directory / "FEP1" / temp / rep_str]
                has_ok = any(_check_replicate_ok_neq(d) for d in rep_dirs if d.is_dir())
                if not has_ok and (status in {None, "SUCCESS"}):
                    logs = list(directory.glob(f"neq_*_{rep_str}.log"))
                    has_ok = bool(logs) and all(
                        "terminated normally" in p.read_text(errors="ignore") for p in logs
                    )
            else:
                stage_checks = []
                for stage in stages:
                    rep_dir = directory / stage / temp / rep_str
                    if is_neq:
                        stage_checks.append(_check_replicate_ok_neq(rep_dir))
                    else:
                        stage_checks.append(_check_replicate_ok_eq(rep_dir, expect_fhe=expect_fhe))
                has_ok = bool(stage_checks) and all(stage_checks)

            if status not in (None, "SUCCESS") or not has_ok:
                reason = status if status not in (None, "SUCCESS") else "missing_or_incomplete_output"
                failed_indices.append(array_idx)
                failed_details.append(
                    {
                        "array_index": array_idx,
                        "temperature": temp,
                        "replicate": rep,
                        "reason": reason,
                    }
                )
            else:
                ok_indices.append(array_idx)

    return {
        "workflow": wf,
        "directory": str(directory),
        "run_script": str(run_script) if run_script else None,
        "temperatures": temps,
        "n_replicates": n_reps,
        "stages": stages,
        "is_neq": is_neq,
        "failed_indices": failed_indices,
        "ok_indices": ok_indices,
        "failed_array": format_slurm_array(failed_indices),
        "failed_details": failed_details,
    }


def _generate_fresh_seeds(
    existing: Sequence[str],
    count: int,
    rng_seed: int | None = None,
) -> list[int]:
    """Generate ``count`` fresh integer seeds in ``[1000, 32767]`` disjoint from ``existing``."""
    used = {int(s) for s in existing if str(s).lstrip("-").isdigit()}
    rng = np.random.default_rng(rng_seed)
    fresh: list[int] = []
    attempts = 0
    while len(fresh) < count:
        attempts += 1
        if attempts > count * 500:
            raise RuntimeError("Unable to sample enough distinct random seeds in [1000, 32767]")
        cand = int(rng.integers(1000, 32768))
        if cand not in used:
            used.add(cand)
            fresh.append(cand)
    return fresh


def extend_run_script_replicates(
    script_path: Path,
    extra_replicates: int,
    *,
    rng_seed: int | None = None,
    apply_changes: bool = True,
) -> dict[str, Any]:
    """Append ``extra_replicates`` fresh random seeds to ``script_path`` and update ``--array=``.

    Returns metadata including ``new_seeds`` and the targeted ``new_array_indices`` for
    only the newly added replicates across all configured temperatures.
    """
    if extra_replicates < 1:
        raise ValueError("extra_replicates must be >= 1")

    script_path = Path(script_path)
    text = script_path.read_text(errors="ignore")
    meta = _parse_run_script_metadata(script_path)
    existing_seeds = list(meta["seeds"])
    if not existing_seeds:
        raise ValueError(f"Could not find `seeds=(...)` declaration in {script_path}")

    old_n = len(existing_seeds)
    new_seeds = _generate_fresh_seeds(existing_seeds, extra_replicates, rng_seed=rng_seed)
    all_seeds = existing_seeds + [str(s) for s in new_seeds]
    new_n = len(all_seeds)

    temps = meta["temperatures"] or ["298"]
    n_temps = max(1, len(temps))
    total_jobs = n_temps * new_n

    new_indices = [
        temp_idx * new_n + rep
        for temp_idx in range(n_temps)
        for rep in range(old_n + 1, new_n + 1)
    ]

    updated = _SEEDS_RE.sub(f"seeds=({' '.join(all_seeds)})", text, count=1)
    if _ARRAY_RE.search(updated):
        updated = _ARRAY_RE.sub(rf"\g<1>1-{total_jobs}", updated, count=1)

    if apply_changes:
        script_path.write_text(updated)

    return {
        "script_path": str(script_path),
        "old_replicates": old_n,
        "new_replicates": new_n,
        "new_seeds": new_seeds,
        "new_array_indices": new_indices,
        "new_array": format_slurm_array(new_indices),
        "applied": apply_changes,
    }


def _update_qfep_window_count(qfep_inp: Path, new_windows: int) -> None:
    """Update the window count line (line 3 of ``qfep.inp``: ``<n_windows> <nskip>``)."""
    lines = qfep_inp.read_text().splitlines()
    for idx, line in enumerate(lines):
        tokens = line.split()
        # Look for `<windows> <nskip>` integer pair (line right after temperature & states)
        if idx >= 2 and len(tokens) == 2 and all(t.isdigit() for t in tokens):
            lines[idx] = f"{int(new_windows)} {tokens[1]}"
            break
    qfep_inp.write_text("\n".join(lines) + "\n")


def _resample_md_lambda_windows(inputfiles_dir: Path, new_windows: int) -> list[str]:
    """Resample concrete per-window ``md_<lambda1>_<lambda2>.inp`` or ``md_<idx>.inp`` files.

    If ``md_*.inp`` template placeholders (``FLOAT_LAMBDA1``) are used, leaves them intact
    and returns an empty list (window schedules live in ``FEP*.fep``/templates). Otherwise
    interpolates uniform ``lambda`` pairs across ``[1.0 -> 0.0]`` (or QresFEP stages)
    using the existing ``md_*.inp`` as template, and updates ``qfep.inp``.
    """
    if new_windows < 2:
        raise ValueError("new_windows must be >= 2")

    concrete = sorted(
        p
        for p in inputfiles_dir.glob("md_*.inp")
        if "XXXX" not in p.name and "LIE" not in p.name and "FLOAT_LAMBDA" not in p.read_text(errors="ignore")
    )
    if not concrete:
        return []

    # Group by optional stage prefix (QresFEP uses md_1_..., md_2_...; QligFEP/QABFE use md_... or md_01)
    sample_text = concrete[0].read_text()
    if not _LAMBDA_HEADER_RE.search(sample_text):
        return []

    # Check if numbered style (`md_01.inp`, `md_02.inp`) vs lambda-named (`md_1000_0000.inp`)
    numbered = all(re.match(r"^md_\d+\.inp$", p.name) for p in concrete)
    if numbered:
        # Preserve overall direction (e.g. start -> end)
        lam_first = float(_LAMBDA_HEADER_RE.search(concrete[0].read_text()).group(2))
        lam_last = float(_LAMBDA_HEADER_RE.search(concrete[-1].read_text()).group(2))
        schedule = np.linspace(lam_first, lam_last, int(new_windows))
        for p in concrete:
            p.unlink()
        written: list[str] = []
        width = max(2, len(str(int(new_windows))))
        prev_re = "eq5.re"
        for idx, lam1 in enumerate(schedule, start=1):
            lam2 = 1.0 - float(lam1)
            stem = f"md_{idx:0{width}d}"
            text = _LAMBDA_HEADER_RE.sub(rf"\g<1>{lam1:.6f}    {lam2:.6f}", sample_text, count=1)
            text = re.sub(r"^(\s*restart\s+)\S+", rf"\g<1>{prev_re}", text, flags=re.MULTILINE)
            text = re.sub(r"^(\s*trajectory\s+)\S+", rf"\g<1>{stem}.dcd", text, flags=re.MULTILINE)
            text = re.sub(r"^(\s*energy\s+)\S+", rf"\g<1>{stem}.en", text, flags=re.MULTILINE)
            text = re.sub(r"^(\s*final\s+)\S+", rf"\g<1>{stem}.re", text, flags=re.MULTILINE)
            out = inputfiles_dir / f"{stem}.inp"
            out.write_text(text)
            written.append(out.name)
            prev_re = f"{stem}.re"
        qfep_inp = inputfiles_dir / "qfep.inp"
        if qfep_inp.exists():
            _update_qfep_window_count(qfep_inp, int(new_windows))
        return written

    # Lambda-named QresFEP (`md_1_1000_0000.inp`) or QligFEP (`md_1000_0000.inp`)
    stage_groups: dict[str, list[Path]] = {}
    for p in concrete:
        m = re.match(r"^md_(\d+)_[0-9]+_[0-9]+\.inp$", p.name)
        key = m.group(1) if m else ""
        stage_groups.setdefault(key, []).append(p)

    all_written: list[str] = []
    for stage_prefix, paths in stage_groups.items():
        lam_first = float(_LAMBDA_HEADER_RE.search(paths[0].read_text()).group(2))
        lam_last = float(_LAMBDA_HEADER_RE.search(paths[-1].read_text()).group(2))
        template = paths[0].read_text()
        for p in paths:
            p.unlink()
        schedule = np.linspace(lam_first, lam_last, int(new_windows))
        prev_re = "eq5.re"
        for lam1 in schedule:
            lam2 = 1.0 - float(lam1)
            s1 = f"{lam1:.3f}".replace(".", "")
            s2 = f"{lam2:.3f}".replace(".", "")
            stem = f"md_{stage_prefix}_{s1}_{s2}" if stage_prefix else f"md_{s1}_{s2}"
            text = _LAMBDA_HEADER_RE.sub(rf"\g<1>{lam1:.3f}    {lam2:.3f}", template, count=1)
            text = re.sub(r"^(\s*restart\s+)\S+", rf"\g<1>{prev_re}", text, flags=re.MULTILINE)
            out = inputfiles_dir / f"{stem}.inp"
            out.write_text(text)
            all_written.append(out.name)
            prev_re = f"{stem}.re"

    qfep_inp = inputfiles_dir / "qfep.inp"
    if qfep_inp.exists():
        _update_qfep_window_count(qfep_inp, int(new_windows))
    return all_written


def _sync_run_script_md_windows(run_script: Path, new_md_files: Sequence[str]) -> bool:
    """Update contiguous ``<cmd> md_*.inp > md_*.log`` blocks in ``run*.sh`` when windows change."""
    if not new_md_files or not run_script.is_file():
        return False

    md_cmd_re = re.compile(
        r"^(?P<prefix>.*?)(?P<inp>md_[^\s>]+\.inp)(?P<mid>\s*>\s*)(?P<log>md_[^\s]+\.log)(?P<suffix>.*)$"
    )
    lines = run_script.read_text(errors="ignore").splitlines()
    new_lines: list[str] = []
    replaced = False
    i = 0
    while i < len(lines):
        m = md_cmd_re.match(lines[i])
        if m:
            prefix = m.group("prefix")
            mid = m.group("mid")
            suffix = m.group("suffix")
            while i < len(lines) and md_cmd_re.match(lines[i]):
                i += 1
            if not replaced:
                for inp_name in new_md_files:
                    stem = Path(inp_name).stem
                    new_lines.append(f"{prefix}{inp_name}{mid}{stem}.log{suffix}")
                replaced = True
            continue
        new_lines.append(lines[i])
        i += 1

    if replaced:
        run_script.write_text("\n".join(new_lines) + "\n")
    return replaced


def modify_md_protocol(
    directory: Path,
    *,
    steps: int | None = None,
    step_multiplier: float | None = None,
    n_windows: int | None = None,
    walltime: str | None = None,
    workflow: str = "qligfep",
    apply_changes: bool = True,
) -> dict[str, Any]:
    """Extend MD ``steps``, optionally adjust ``lambda``-windows, and update SLURM walltime."""
    directory = Path(directory)
    inputfiles = directory / "inputfiles"
    if not inputfiles.is_dir():
        inputfiles = directory

    updated_files: list[str] = []
    step_changes: list[tuple[str, int, int]] = []

    md_inputs = sorted(inputfiles.glob("md_*.inp"))
    for md_inp in md_inputs:
        if "LIE" in md_inp.name:
            continue
        text = md_inp.read_text(errors="ignore")
        m = _STEPS_RE.search(text)
        if m and (steps is not None or step_multiplier is not None):
            old_steps = int(m.group(2))
            new_steps = int(steps) if steps is not None else max(1, int(round(old_steps * float(step_multiplier))))
            if apply_changes:
                new_text = _STEPS_RE.sub(rf"\g<1>{new_steps}\g<3>", text, count=1)
                md_inp.write_text(new_text)
            step_changes.append((md_inp.name, old_steps, new_steps))
            updated_files.append(str(md_inp))

    run_script = _find_run_script(workflow.lower(), directory)
    resampled_windows: list[str] = []
    if n_windows is not None and apply_changes:
        resampled_windows = _resample_md_lambda_windows(inputfiles, int(n_windows))
        updated_files.extend(str(inputfiles / name) for name in resampled_windows)
        if resampled_windows and run_script is not None and _sync_run_script_md_windows(run_script, resampled_windows):
            updated_files.append(str(run_script))

    if walltime and run_script is not None and apply_changes:
        text = run_script.read_text(errors="ignore")
        if _TIME_RE.search(text):
            run_script.write_text(_TIME_RE.sub(rf"\g<1>{walltime}", text, count=1))
            if str(run_script) not in updated_files:
                updated_files.append(str(run_script))

    return {
        "inputfiles": str(inputfiles),
        "step_changes": step_changes,
        "resampled_windows": resampled_windows,
        "updated_files": updated_files,
        "applied": apply_changes,
    }


def _build_submit_line(
    run_script: Path,
    workdir: Path,
    array_spec: str | None,
    *,
    mode: str = "slurm",
    extra_sbatch_args: str = "",
) -> list[str]:
    """Build shell command lines (SLURM ``sbatch`` or local bash loop) for one target."""
    rel_or_abs_script = shlex.quote(str(run_script.resolve()))
    quoted_workdir = shlex.quote(str(workdir.resolve()))

    if mode == "local":
        if not array_spec:
            return [f'(cd {quoted_workdir} && SLURM_ARRAY_TASK_ID=1 bash {rel_or_abs_script})']
        # Expand compact SLURM range back to integer sequence for portable bash loop
        expanded: list[int] = []
        for token in array_spec.split(","):
            if "-" in token:
                lo, hi = token.split("-", 1)
                expanded.extend(range(int(lo), int(hi) + 1))
            elif token.isdigit():
                expanded.append(int(token))
        idx_list = " ".join(str(i) for i in expanded)
        return [
            f'(cd {quoted_workdir} && for tid in {idx_list}; do SLURM_ARRAY_TASK_ID="$tid" bash {rel_or_abs_script}; done)'
        ]

    arr_flag = f"--array={shlex.quote(array_spec)} " if array_spec else ""
    extra = f"{extra_sbatch_args.strip()} " if extra_sbatch_args.strip() else ""
    return [f"(cd {quoted_workdir} && sbatch {arr_flag}{extra}{rel_or_abs_script})"]


def build_resubmit_script(
    targets: Sequence[ResubmitTarget | Mapping[str, Any]],
    *,
    strategy: str = "failed",
    mode: str = "slurm",
    output_path: Path | str | None = None,
    extra_replicates: int = 2,
    steps: int | None = None,
    step_multiplier: float | None = None,
    n_windows: int | None = None,
    walltime: str | None = None,
    rng_seed: int | None = None,
    extra_sbatch_args: str = "",
    apply_changes: bool = True,
) -> dict[str, Any]:
    """Generate a targeted ``resubmit_selected.sh`` script across QligFEP, QresFEP, or QABFE.

    Args:
        targets: Sequence of :class:`ResubmitTarget` or mappings with at least
            ``{"workflow": ..., "directory": ...}``.
        strategy: ``"failed"`` (failed/missing replicates only), ``"extend_reps"`` (add
            ``extra_replicates`` fresh-seed runs), or ``"extend_md"`` (modify MD ``steps`` /
            windows and resubmit).
        mode: ``"slurm"`` (emit ``sbatch --array=...``) or ``"local"`` (emit portable bash loop).
        output_path: Optional file path where the executable script is written.
        extra_replicates: Number of new replicates to append when ``strategy == "extend_reps"``.
        steps: Explicit production MD steps when ``strategy == "extend_md"``.
        step_multiplier: Multiplier on existing ``steps`` when ``steps`` is not given.
        n_windows: Optional resampled window count when ``strategy == "extend_md"``.
        walltime: Optional SLURM ``--time`` override (e.g. ``"12:00:00"``).
        rng_seed: Optional deterministic RNG seed for new replicate random seeds.
        extra_sbatch_args: Additional flags passed to ``sbatch``.
        apply_changes: When ``True`` (default), mutates ``run*.sh`` / ``md_*.inp`` files as
            needed for ``extend_reps`` / ``extend_md`` and writes ``output_path``.

    Returns:
        Summary dictionary with ``script_text``, ``output_path``, ``commands``, and
        per-target ``plan`` diagnostics.
    """
    strategy_norm = strategy.lower()
    if strategy_norm not in {"failed", "extend_reps", "extend_md"}:
        raise ValueError(f"Unsupported resubmission strategy: {strategy!r}")
    mode_norm = mode.lower()
    if mode_norm not in {"slurm", "local"}:
        raise ValueError(f"Unsupported resubmission mode: {mode!r}")

    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        f"# Generated by QligFEP.resubmit (strategy={strategy_norm}, mode={mode_norm})",
        "",
    ]

    plans: list[dict[str, Any]] = []
    commands: list[str] = []

    for item_idx, raw in enumerate(targets):
        t = (
            raw
            if isinstance(raw, ResubmitTarget)
            else ResubmitTarget(
                workflow=str(raw["workflow"]),
                directory=Path(raw["directory"]),
                label=str(raw.get("label") or Path(raw["directory"]).name),
                leg=str(raw.get("leg") or ""),
                temperatures=[str(x) for x in raw.get("temperatures", [])],
                n_replicates=raw.get("n_replicates"),
                extra_array_indices=[int(i) for i in raw.get("extra_array_indices", [])],
            )
        )
        wf = t.workflow.lower()
        target_dir = Path(t.directory)
        run_script = _find_run_script(wf, target_dir)
        label = t.label or target_dir.name

        if run_script is None:
            lines.append(f"# SKIP {label} ({wf}): no run*.sh found in {target_dir}")
            plans.append(
                {
                    "label": label,
                    "workflow": wf,
                    "directory": str(target_dir),
                    "status": "skipped_no_run_script",
                    "array_spec": None,
                }
            )
            continue

        if strategy_norm == "failed":
            diag = detect_failed_replicates(
                wf,
                target_dir,
                temperatures=t.temperatures or None,
                n_replicates=t.n_replicates,
            )
            indices = sorted(set(diag["failed_indices"]) | set(t.extra_array_indices))
            array_spec = format_slurm_array(indices)
            if not array_spec:
                lines.append(f"# OK {label} ({wf}): all {diag['n_replicates']} replicate(s) succeeded")
                plans.append(
                    {
                        "label": label,
                        "workflow": wf,
                        "directory": str(target_dir),
                        "status": "nothing_to_resubmit",
                        "array_spec": "",
                        "diagnostics": diag,
                    }
                )
                continue

            if walltime and apply_changes:
                modify_md_protocol(target_dir, walltime=walltime, workflow=wf, apply_changes=True)
            cmd_lines = _build_submit_line(
                run_script,
                target_dir,
                array_spec,
                mode=mode_norm,
                extra_sbatch_args=extra_sbatch_args,
            )
            lines.append(f"# {label} ({wf}): resubmit failed/missing replicates --array={array_spec}")
            lines.extend(cmd_lines)
            lines.append("")
            commands.extend(cmd_lines)
            plans.append(
                {
                    "label": label,
                    "workflow": wf,
                    "directory": str(target_dir),
                    "status": "queued",
                    "array_spec": array_spec,
                    "indices": indices,
                    "diagnostics": diag,
                }
            )

        elif strategy_norm == "extend_reps":
            child_seed = None if rng_seed is None else int(rng_seed) + item_idx * 101
            ext = extend_run_script_replicates(
                run_script,
                extra_replicates=extra_replicates,
                rng_seed=child_seed,
                apply_changes=apply_changes,
            )
            array_spec = ext["new_array"]
            if walltime and apply_changes:
                modify_md_protocol(target_dir, walltime=walltime, workflow=wf, apply_changes=True)
            cmd_lines = _build_submit_line(
                run_script,
                target_dir,
                array_spec,
                mode=mode_norm,
                extra_sbatch_args=extra_sbatch_args,
            )
            lines.append(
                f"# {label} ({wf}): +{extra_replicates} replicates (seeds={ext['new_seeds']}) --array={array_spec}"
            )
            lines.extend(cmd_lines)
            lines.append("")
            commands.extend(cmd_lines)
            plans.append(
                {
                    "label": label,
                    "workflow": wf,
                    "directory": str(target_dir),
                    "status": "queued",
                    "array_spec": array_spec,
                    **ext,
                }
            )

        else:  # extend_md
            mod = modify_md_protocol(
                target_dir,
                steps=steps,
                step_multiplier=step_multiplier,
                n_windows=n_windows,
                walltime=walltime,
                workflow=wf,
                apply_changes=apply_changes,
            )
            meta = _parse_run_script_metadata(run_script)
            diag = detect_failed_replicates(
                wf,
                target_dir,
                temperatures=t.temperatures or None,
                n_replicates=t.n_replicates,
            )
            total_tasks = max(1, len(diag["temperatures"]) * diag["n_replicates"])
            array_spec = meta.get("array") or f"1-{total_tasks}"
            cmd_lines = _build_submit_line(
                run_script,
                target_dir,
                array_spec,
                mode=mode_norm,
                extra_sbatch_args=extra_sbatch_args,
            )
            lines.append(f"# {label} ({wf}): extend MD protocol ({len(mod['step_changes'])} inp(s))")
            lines.extend(cmd_lines)
            lines.append("")
            commands.extend(cmd_lines)
            plans.append(
                {
                    "label": label,
                    "workflow": wf,
                    "directory": str(target_dir),
                    "status": "queued",
                    "array_spec": array_spec,
                    "modifications": mod,
                }
            )

    script_text = "\n".join(lines).rstrip() + "\n"
    out_resolved: str | None = None
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(script_text)
        os.chmod(out_p, os.stat(out_p).st_mode | stat.S_IEXEC)
        out_resolved = str(out_p)

    return {
        "strategy": strategy_norm,
        "mode": mode_norm,
        "output_path": out_resolved,
        "script_text": script_text,
        "commands": commands,
        "plans": plans,
    }


def _split_cli_tokens(values: Sequence[str] | None) -> list[str]:
    """Flatten space- or comma-separated CLI selector tokens, ignoring ``none`` placeholders."""
    if not values:
        return []
    out: list[str] = []
    for raw in values:
        for piece in re.split(r"[,\s]+", str(raw).strip()):
            tok = piece.strip()
            if tok and tok.lower() != "none":
                out.append(tok)
    return out


def _infer_workflow_from_dir(project: Path) -> str:
    """Infer ``qligfep``, ``qresfep``, or ``qabfe`` from a project directory layout."""
    if (project / "run_manifest.json").is_file() or any(
        (project / sub).is_dir() for sub in ("water", "complex")
    ):
        return "qabfe"
    if any((project / sub).is_dir() for sub in ("protein", "tripeptide")) or (
        (project / "FEP2").is_dir()
    ):
        return "qresfep"
    if (project / "legs").is_dir() and any(
        ((project / "legs" / sub).is_dir()) for sub in ("protein", "tripeptide")
    ):
        return "qresfep"
    return "qligfep"


def _discover_cli_targets(
    workflow: str,
    project: Path,
    *,
    legs: Sequence[str] = (),
    edges: Sequence[str] = (),
    targets: Sequence[str] = (),
    stages: Sequence[str] = (),
) -> list[ResubmitTarget]:
    """Discover :class:`ResubmitTarget` entries below ``project`` for ``qfep_resubmit``."""
    wf = workflow.lower()
    if not project.is_dir():
        raise FileNotFoundError(f"Project directory not found: {project}")

    res: list[ResubmitTarget] = []
    seen: set[Path] = set()

    def _add(d: Path, label: str, leg: str = "") -> None:
        r = d.resolve()
        if r in seen or not d.is_dir():
            return
        seen.add(r)
        res.append(ResubmitTarget(workflow=wf, directory=d, label=label, leg=leg))

    if wf == "qligfep":
        leg_list = list(legs) or ["1.water", "2.protein"]
        edge_list = list(edges) or list(targets)
        if _find_run_script(wf, project) is not None and not edge_list:
            _add(project, project.name)
            return res
        if edge_list:
            for eid in edge_list:
                for leg in leg_list:
                    _add(project / leg / eid, f"{eid} ({leg})", leg=leg)
                if (project / eid).is_dir():
                    _add(project / eid, eid)
        else:
            for leg in leg_list:
                leg_dir = project / leg
                if leg_dir.is_dir():
                    for fep_dir in sorted(p for p in leg_dir.glob("FEP_*") if p.is_dir()):
                        _add(fep_dir, f"{fep_dir.name} ({leg})", leg=leg)
            if not res:
                for fep_dir in sorted(p for p in project.glob("FEP_*") if p.is_dir()):
                    _add(fep_dir, fep_dir.name)
        return res

    if wf == "qresfep":
        leg_list = list(legs) or ["protein", "tripeptide"]
        mut_list = list(targets) or list(edges)
        mut_norm = {m.removeprefix("FEP_") for m in mut_list}
        if _find_run_script(wf, project) is not None and not mut_list:
            _add(project, project.name)
            return res
        base = project / "legs" if (project / "legs").is_dir() else project
        for leg in leg_list:
            leg_dir = base / leg
            if not leg_dir.is_dir():
                continue
            for fep_dir in sorted(p for p in leg_dir.glob("FEP_*") if p.is_dir()):
                mut_name = fep_dir.name.removeprefix("FEP_")
                if mut_norm and mut_name not in mut_norm and fep_dir.name not in mut_list:
                    continue
                _add(fep_dir, f"{mut_name} ({leg})", leg=leg)
        if not res:
            for fep_dir in sorted(p for p in project.glob("FEP_*") if p.is_dir()):
                mut_name = fep_dir.name.removeprefix("FEP_")
                if mut_norm and mut_name not in mut_norm and fep_dir.name not in mut_list:
                    continue
                _add(fep_dir, mut_name)
        return res

    # qabfe
    stage_list = [s.strip("/") for s in (list(stages) or list(legs))]
    target_list = list(targets)
    if _find_run_script(wf, project) is not None and not stage_list and not target_list:
        _add(project, project.name)
        return res

    default_stages = (
        "water/1.elec",
        "water/2.vdw",
        "water/forward",
        "water/reverse",
        "complex/1.restr",
        "complex/2.elec",
        "complex/3.vdw",
        "complex/forward",
        "complex/reverse",
    )
    use_stages = stage_list or list(default_stages)
    if target_list:
        for tname in target_list:
            tdir = project / tname
            for st in use_stages:
                sdir = tdir / st
                if _find_run_script(wf, sdir) is not None:
                    _add(sdir, f"{tname}/{st}", leg=st.split("/", 1)[0])
    else:
        for st in use_stages:
            sdir = project / st
            if sdir.is_dir() and (_find_run_script(wf, sdir) is not None or stage_list):
                _add(sdir, st, leg=st.split("/", 1)[0])
    return res


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser for ``qfep_resubmit``."""
    p = argparse.ArgumentParser(
        prog="qfep_resubmit",
        description="Build targeted SLURM or local resubmission scripts for QligFEP, QresFEP, and QABFE.",
    )
    p.add_argument(
        "project_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Project root directory (alternative to --project; defaults to '.')",
    )
    p.add_argument(
        "--project",
        type=Path,
        default=None,
        help="Project root directory (defaults to current working directory)",
    )
    p.add_argument(
        "--workflow",
        choices=["qligfep", "qresfep", "qabfe"],
        default=None,
        help="Workflow type (auto-detected from project layout if omitted)",
    )
    p.add_argument(
        "--strategy",
        choices=["failed", "extend_reps", "extend_md"],
        default="failed",
        help="Resubmission strategy (default: failed)",
    )
    p.add_argument(
        "--mode",
        choices=["slurm", "local"],
        default="slurm",
        help="Submission mode (default: slurm)",
    )
    p.add_argument(
        "--legs",
        nargs="+",
        default=None,
        help="Leg names (e.g. 1.water 2.protein or protein tripeptide)",
    )
    p.add_argument(
        "--edges",
        nargs="+",
        default=None,
        help="Edge directory names for QligFEP (e.g. FEP_ligA_ligB)",
    )
    p.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Target names (QresFEP mutations, QligFEP edges, or QABFE batch target dirs)",
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="QABFE stage paths (e.g. water/1.elec,complex/3.vdw)",
    )
    p.add_argument(
        "-o",
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=None,
        help="Output resubmission script path (default: <project>/resubmit_selected.sh)",
    )
    p.add_argument(
        "--extra-reps",
        "--extra-replicates",
        dest="extra_reps",
        type=int,
        default=2,
        help="Additional replicates for --strategy extend_reps (default: 2)",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Explicit production MD steps for --strategy extend_md",
    )
    p.add_argument(
        "--step-multiplier",
        type=float,
        default=None,
        help="Step multiplier for --strategy extend_md (used when --steps is unset)",
    )
    p.add_argument(
        "--n-windows",
        type=int,
        default=None,
        help="Resample production lambda windows for --strategy extend_md",
    )
    p.add_argument(
        "--walltime",
        default=None,
        help="Override SLURM --time in run*.sh (e.g. 12:00:00)",
    )
    p.add_argument(
        "--rng-seed",
        type=int,
        default=None,
        help="Deterministic RNG seed for new replicate random seeds",
    )
    p.add_argument(
        "--extra-sbatch-args",
        default="",
        help="Extra flags forwarded to sbatch in slurm mode",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect and print the resubmission script without modifying files or writing output",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON plan instead of shell script text",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``qfep_resubmit``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    project = (args.project or args.project_dir or Path(".")).resolve()
    workflow = args.workflow or _infer_workflow_from_dir(project)

    targets = _discover_cli_targets(
        workflow,
        project,
        legs=_split_cli_tokens(args.legs),
        edges=_split_cli_tokens(args.edges),
        targets=_split_cli_tokens(args.targets),
        stages=_split_cli_tokens(args.stages),
    )

    out_path = None if args.dry_run else (args.output or (project / "resubmit_selected.sh"))
    res = build_resubmit_script(
        targets,
        strategy=args.strategy,
        mode=args.mode,
        output_path=out_path,
        extra_replicates=args.extra_reps,
        steps=args.steps,
        step_multiplier=args.step_multiplier,
        n_windows=args.n_windows,
        walltime=args.walltime,
        rng_seed=args.rng_seed,
        extra_sbatch_args=args.extra_sbatch_args,
        apply_changes=not args.dry_run,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        sys.stdout.write(res["script_text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
