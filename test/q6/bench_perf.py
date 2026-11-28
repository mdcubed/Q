#!/usr/bin/env python3
"""Benchmark harness for Q6 Fortran CPU optimizations.

Measures wall time, ms/step, ns/day, and speedup vs Stage-0 GCC 8.5 baseline across:
  1. Baseline GCC 8.5 (live binary if provided via --baseline / QDYN_BASELINE, else Stage-0 ref)
  2. COMP=ilfgrid_spr (fast_nonbond=off)
  3. COMP=ilfgrid_spr (fast_nonbond=on, nb_precision=double)
  4. COMP=ilfgrid_spr (fast_nonbond=on, nb_precision=mixed)
  5. COMP=ilfgrid_spr (fast_nonbond=on, nb_precision=mixed, hmr_mass=3.024, dt=4.0 fs)
  6. Optional OpenMP threads (1, 2, 4, 8) if an OMP=1 binary exists (--omp-bin / QDYN_OMP)

Outputs a clean GitHub-flavored Markdown table. Compatible with Python 3.6+.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALA_WAT_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
TEST1_DIR = PROJECT_ROOT / "test" / "q6" / "test1"

# Stage-0 GCC 8.5.0 baseline references on ILFGrid Xeon Gold 6442Y (10,000 steps)
DEFAULT_STAGE0_ALA_NSDAY = 47.326
DEFAULT_STAGE0_TEST1_NSDAY = 19.459


class BenchRow(NamedTuple):
    config: str
    system: str
    dt_fs: float
    steps: int
    wall_s: float
    ms_per_step: float
    ns_per_day: float
    speedup: float


def _run_qdyn_timed(
    qdyn_bin: Path,
    workdir: Path,
    inp_name: str,
    env_extra: Optional[Dict[str, str]] = None,
    timeout: int = 600,
) -> float:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    res = subprocess.run(
        [str(qdyn_bin), inp_name],
        cwd=str(workdir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=timeout,
    )
    t1 = time.perf_counter()
    log = res.stdout + res.stderr
    if "terminated normally" not in log:
        raise RuntimeError(
            f"qdyn failed ({qdyn_bin} {inp_name} in {workdir}):\n{log[-2000:]}"
        )
    return t1 - t0


def _ala_wat_inp(
    steps: int,
    dt_fs: float,
    shake_h: str = "off",
    restart: Optional[str] = None,
    extra_md: str = "",
) -> str:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {dt_fs}",
        "temperature               300.0",
        "bath_coupling             100",
        "random_seed               1",
        "initial_temperature       300.0",
        "shake_solvent             on",
        "shake_solute              off",
        f"shake_hydrogens           {shake_h}",
        "lrf                       on",
    ]
    if extra_md.strip():
        lines.append(extra_md.strip())
    lines += [
        "",
        "[cut_offs]",
        "solute_solute             10",
        "solute_solvent            10",
        "solvent_solvent           10",
        "q_atom                    99",
        "lrf                       99",
        "",
        "[intervals]",
        "non_bond                  25",
        "output                    5000",
        "energy                    0",
        "trajectory                0",
        "",
        "[files]",
        "topology                  ala_wat.top",
        "final                     final.re",
    ]
    if restart is not None:
        lines.append(f"restart                   {restart}")
    return "\n".join(lines) + "\n"


def _compute_metrics(wall_s: float, steps: int, dt_fs: float) -> Tuple[float, float]:
    ms_per_step = (wall_s * 1000.0) / steps
    ns = steps * dt_fs * 1e-6
    ns_per_day = ns / (wall_s / 86400.0)
    return ms_per_step, ns_per_day


def _equilibrate_ala_wat(qdyn_bin: Path, workdir: Path) -> Path:
    eq_dir = workdir / "ala_eq"
    eq_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(str(ALA_WAT_TOP), str(eq_dir / ALA_WAT_TOP.name))
    (eq_dir / "eq.inp").write_text(
        _ala_wat_inp(
            steps=1000,
            dt_fs=1.0,
            shake_h="on",
            extra_md="minimize                  on\nmax_minimize_steps        500",
        )
    )
    _run_qdyn_timed(qdyn_bin, eq_dir, "eq.inp")
    return eq_dir / "final.re"


def _equilibrate_test1(qdyn_bin: Path, workdir: Path) -> Path:
    t1_dir = workdir / "test1_eq"
    shutil.copytree(str(TEST1_DIR), str(t1_dir))
    eq1_txt = (t1_dir / "eq1.inp").read_text()
    eq1_min = eq1_txt.replace(
        "[MD]",
        "[MD]\nminimize                  on\nmax_minimize_steps        500",
        1,
    )
    (t1_dir / "eq1_min.inp").write_text(eq1_min)
    _run_qdyn_timed(qdyn_bin, t1_dir, "eq1_min.inp")
    for step in (2, 3, 4, 5):
        _run_qdyn_timed(qdyn_bin, t1_dir, f"eq{step}.inp")
    return t1_dir


def _make_dc1_inp(base_dc1: str, steps: int, dt_fs: float, extra_md: str = "") -> str:
    out_lines: List[str] = []
    inserted = False
    section = ""
    for line in base_dc1.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped.lower()
        if line.startswith("steps "):
            out_lines.append(f"steps                     {steps}")
        elif line.startswith("stepsize "):
            out_lines.append(f"stepsize                  {dt_fs}")
        elif line.startswith("trajectory "):
            if section == "[files]":
                continue
            out_lines.append("trajectory                0")
        elif line.startswith("output "):
            out_lines.append("output                    5000")
        else:
            out_lines.append(line)
        if stripped == "[MD]" and extra_md.strip() and not inserted:
            out_lines.append(extra_md.strip())
            inserted = True
    return "\n".join(out_lines) + "\n"


def run_benchmarks(args: argparse.Namespace) -> List[BenchRow]:
    opt_bin = Path(args.opt).resolve()
    if not opt_bin.is_file():
        raise FileNotFoundError(f"Optimized qdyn binary not found: {opt_bin}")

    base_bin = Path(args.baseline).resolve() if args.baseline else None
    if base_bin and not base_bin.is_file():
        base_bin = None

    omp_bin = Path(args.omp_bin).resolve() if args.omp_bin else None
    if omp_bin and not omp_bin.is_file():
        omp_bin = None

    rows: List[BenchRow] = []
    steps = args.steps

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="q6_bench_")
        if not args.work_dir
        else None
    )
    workdir = Path(args.work_dir).resolve() if args.work_dir else Path(tmp_ctx.name)
    workdir.mkdir(parents=True, exist_ok=True)

    try:
        # ---- System 1: ala_wat ----
        if "ala_wat" in args.systems:
            ala_dir = workdir / "ala_wat"
            ala_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(str(ALA_WAT_TOP), str(ala_dir / ALA_WAT_TOP.name))

            if base_bin is not None:
                (ala_dir / "base.inp").write_text(_ala_wat_inp(steps=steps, dt_fs=1.0))
                w = _run_qdyn_timed(base_bin, ala_dir, "base.inp")
                ms, nsd = _compute_metrics(w, steps, 1.0)
                base_ala_nsd = nsd
                rows.append(BenchRow("Baseline GCC 8.5", "ala_wat", 1.0, steps, w, ms, nsd, 1.0))
            else:
                base_ala_nsd = args.baseline_ala_nsday
                w_ref = (steps * 1.0 * 1e-6) / base_ala_nsd * 86400.0
                ms_ref = w_ref * 1000.0 / steps
                rows.append(
                    BenchRow("Baseline GCC 8.5 (Stage-0 ref)", "ala_wat", 1.0, steps, w_ref, ms_ref, base_ala_nsd, 1.0)
                )

            ala_configs = [
                ("ilfgrid_spr (fast_nonbond=off)", 1.0, "off", None, "fast_nonbond              off"),
                ("ilfgrid_spr (fast/double)", 1.0, "off", None, "fast_nonbond              on\nnb_precision              double"),
                ("ilfgrid_spr (fast/mixed)", 1.0, "off", None, "fast_nonbond              on\nnb_precision              mixed"),
            ]
            for label, dt_fs, shk, rst, extra in ala_configs:
                (ala_dir / "run.inp").write_text(
                    _ala_wat_inp(steps=steps, dt_fs=dt_fs, shake_h=shk, restart=rst, extra_md=extra)
                )
                w = _run_qdyn_timed(opt_bin, ala_dir, "run.inp")
                ms, nsd = _compute_metrics(w, steps, dt_fs)
                rows.append(BenchRow(label, "ala_wat", dt_fs, steps, w, ms, nsd, nsd / base_ala_nsd))

            eq_re = _equilibrate_ala_wat(opt_bin, workdir)
            shutil.copy(str(eq_re), str(ala_dir / "eq.re"))
            (ala_dir / "hmr4.inp").write_text(
                _ala_wat_inp(
                    steps=steps,
                    dt_fs=4.0,
                    shake_h="on",
                    restart="eq.re",
                    extra_md="fast_nonbond              on\nnb_precision              mixed\nhmr_mass                  3.024",
                )
            )
            w = _run_qdyn_timed(opt_bin, ala_dir, "hmr4.inp")
            ms, nsd = _compute_metrics(w, steps, 4.0)
            rows.append(
                BenchRow("ilfgrid_spr (fast/mixed + HMR 4 fs)", "ala_wat", 4.0, steps, w, ms, nsd, nsd / base_ala_nsd)
            )

            if omp_bin is not None:
                for nthr in (1, 2, 4, 8):
                    (ala_dir / "omp.inp").write_text(
                        _ala_wat_inp(
                            steps=steps,
                            dt_fs=4.0,
                            shake_h="on",
                            restart="eq.re",
                            extra_md="fast_nonbond              on\nnb_precision              mixed\nhmr_mass                  3.024",
                        )
                    )
                    w = _run_qdyn_timed(
                        omp_bin, ala_dir, "omp.inp", env_extra={"OMP_NUM_THREADS": str(nthr)}
                    )
                    ms, nsd = _compute_metrics(w, steps, 4.0)
                    rows.append(
                        BenchRow(
                            f"ilfgrid_spr OMP={nthr} (fast/mixed + HMR 4 fs)",
                            "ala_wat",
                            4.0,
                            steps,
                            w,
                            ms,
                            nsd,
                            nsd / base_ala_nsd,
                        )
                    )

        # ---- System 2: test1 (dc1) ----
        if "test1" in args.systems:
            t1_dir = _equilibrate_test1(opt_bin, workdir)
            base_dc1 = (t1_dir / "dc1.inp").read_text()

            if base_bin is not None:
                (t1_dir / "dc1_base.inp").write_text(_make_dc1_inp(base_dc1, steps, 2.0))
                w = _run_qdyn_timed(base_bin, t1_dir, "dc1_base.inp")
                ms, nsd = _compute_metrics(w, steps, 2.0)
                base_t1_nsd = nsd
                rows.append(BenchRow("Baseline GCC 8.5", "test1/dc1", 2.0, steps, w, ms, nsd, 1.0))
            elif args.baseline_test1_nsday > 0.0:
                base_t1_nsd = args.baseline_test1_nsday
                w_ref = (steps * 2.0 * 1e-6) / base_t1_nsd * 86400.0
                ms_ref = w_ref * 1000.0 / steps
                rows.append(
                    BenchRow("Baseline GCC 8.5 (Stage-0 ref)", "test1/dc1", 2.0, steps, w_ref, ms_ref, base_t1_nsd, 1.0)
                )
            else:
                base_t1_nsd = 0.0

            t1_configs = [
                ("ilfgrid_spr (fast_nonbond=off)", 2.0, "fast_nonbond              off"),
                ("ilfgrid_spr (fast/double)", 2.0, "fast_nonbond              on\nnb_precision              double"),
                ("ilfgrid_spr (fast/mixed)", 2.0, "fast_nonbond              on\nnb_precision              mixed"),
                ("ilfgrid_spr (fast/mixed + HMR 4 fs)", 4.0, "fast_nonbond              on\nnb_precision              mixed\nhmr_mass                  3.024"),
            ]
            for label, dt_fs, extra in t1_configs:
                (t1_dir / "dc1_run.inp").write_text(_make_dc1_inp(base_dc1, steps, dt_fs, extra))
                w = _run_qdyn_timed(opt_bin, t1_dir, "dc1_run.inp")
                ms, nsd = _compute_metrics(w, steps, dt_fs)
                if base_t1_nsd <= 0.0:
                    base_t1_nsd = nsd
                rows.append(BenchRow(label, "test1/dc1", dt_fs, steps, w, ms, nsd, nsd / base_t1_nsd))

            if omp_bin is not None:
                for nthr in (1, 2, 4, 8):
                    (t1_dir / "dc1_omp.inp").write_text(
                        _make_dc1_inp(
                            base_dc1,
                            steps,
                            4.0,
                            "fast_nonbond              on\nnb_precision              mixed\nhmr_mass                  3.024",
                        )
                    )
                    w = _run_qdyn_timed(
                        omp_bin, t1_dir, "dc1_omp.inp", env_extra={"OMP_NUM_THREADS": str(nthr)}
                    )
                    ms, nsd = _compute_metrics(w, steps, 4.0)
                    rows.append(
                        BenchRow(
                            f"ilfgrid_spr OMP={nthr} (fast/mixed + HMR 4 fs)",
                            "test1/dc1",
                            4.0,
                            steps,
                            w,
                            ms,
                            nsd,
                            nsd / base_t1_nsd,
                        )
                    )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return rows


def format_markdown(rows: List[BenchRow]) -> str:
    header = "| Configuration | System | dt (fs) | Steps | Wall (s) | ms/step | ns/day | Speedup |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r.config} | {r.system} | {r.dt_fs:.1f} | {r.steps} | "
            f"{r.wall_s:.3f} | {r.ms_per_step:.3f} | {r.ns_per_day:.2f} | {r.speedup:.2f}x |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Q6 CPU optimizations.")
    parser.add_argument(
        "--opt",
        default=os.environ.get("QDYN", str(PROJECT_ROOT / "src" / "q6" / "qdyn")),
        help="Path to optimized qdyn binary (default: $QDYN or src/q6/qdyn)",
    )
    parser.add_argument(
        "--baseline",
        default=os.environ.get("QDYN_BASELINE", ""),
        help="Optional path to baseline GCC 8.5 qdyn binary",
    )
    parser.add_argument(
        "--omp-bin",
        default=os.environ.get("QDYN_OMP", str(PROJECT_ROOT / "src" / "q6" / "qdyn_omp")),
        help="Optional path to OMP=1 qdyn binary (skipped if absent)",
    )
    parser.add_argument("--steps", type=int, default=10000, help="MD steps per benchmark (default: 10000)")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["ala_wat", "test1"],
        choices=["ala_wat", "test1"],
        help="Systems to benchmark",
    )
    parser.add_argument(
        "--baseline-ala-nsday",
        type=float,
        default=DEFAULT_STAGE0_ALA_NSDAY,
        help="Fallback Stage-0 baseline ns/day for ala_wat when --baseline is not given",
    )
    parser.add_argument(
        "--baseline-test1-nsday",
        type=float,
        default=DEFAULT_STAGE0_TEST1_NSDAY,
        help="Fallback Stage-0 baseline ns/day for test1/dc1 when --baseline is not given",
    )
    parser.add_argument("--work-dir", default="", help="Optional scratch directory (default: temp dir)")
    args = parser.parse_args()

    rows = run_benchmarks(args)
    print(format_markdown(rows))


if __name__ == "__main__":
    main()
