"""Verification tests for Q6 Fortran CPU performance optimizations.

Covers:
  (a) Step-0 & 100-step energy parity: fast_nonbond=off vs fast_nonbond=on
      (nb_precision=double and nb_precision=mixed).
  (b) NVE energy conservation (bath_coupling=1e20, excluded_thermostat=none):
      20 ps NVE at 2 fs (legacy, fast/double, fast/mixed) and 20 ps NVE at 4 fs
      with hmr_mass=3.024 from equilibrated coordinates.
  (c) LRF & pairlist parity (E%LRF, E%ww, E%pw, E%pp with cell_list / verlet_skin).
  (d) Compatibility with excluded_thermostat=separate (issue #131).
"""

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDYN = Path(os.environ.get("QDYN", str(PROJECT_ROOT / "src" / "q6" / "qdyn")))
TOPOLOGY = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
TARGET_K = 298.0

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN env var)",
    ),
]


def _run_qdyn(workdir: Path, inp_text: str, timeout: int = 300) -> str:
    workdir.mkdir(parents=True, exist_ok=True)
    if not (workdir / TOPOLOGY.name).exists():
        shutil.copy(str(TOPOLOGY), str(workdir / TOPOLOGY.name))
    inp_file = workdir / "md.inp"
    inp_file.write_text(inp_text)
    result = subprocess.run(
        [str(QDYN), "md.inp"],
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=timeout,
    )
    log = result.stdout + result.stderr
    assert "terminated normally" in log, f"qdyn failed in {workdir}:\n{log[-2500:]}"
    return log


def _parse_energy_blocks(log: str) -> List[Dict[str, float]]:
    """Parse all Q6 Energy summary blocks from stdout log.

    Returns a list of dicts (in order: step 0, ..., FINAL) with keys:
      pp_el, pp_vdw, ww_el, ww_vdw, pw_el, pw_vdw, lrf, total, potential, kinetic
    """
    blocks: List[Dict[str, float]] = []
    parts = re.split(
        r"=+\s+(?:FINAL\s+)?Energy summary(?:\s+at step\s+\d+)?\s+=+", log
    )
    for chunk in parts[1:]:
        section = chunk.split("===")[0]
        rec: Dict[str, float] = {}
        m = re.search(
            r"^\s*solute\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["pp_el"] = float(m.group(1))
            rec["pp_vdw"] = float(m.group(2))
        m = re.search(
            r"^\s*solvent\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["ww_el"] = float(m.group(1))
            rec["ww_vdw"] = float(m.group(2))
        m = re.search(
            r"^\s*solute-solvent\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["pw_el"] = float(m.group(1))
            rec["pw_vdw"] = float(m.group(2))
        m = re.search(r"^\s*LRF\s+([-\d.]+)", section, re.MULTILINE)
        if m:
            rec["lrf"] = float(m.group(1))
        m = re.search(
            r"^\s*SUM\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
            section,
            re.MULTILINE,
        )
        if m:
            rec["total"] = float(m.group(1))
            rec["potential"] = float(m.group(2))
            rec["kinetic"] = float(m.group(3))
        if rec:
            blocks.append(rec)
    return blocks


def _make_ala_wat_inp(
    steps: int,
    stepsize: float = 1.0,
    output: int = 100,
    lrf: str = "on",
    shake_hydrogens: str = "off",
    bath_coupling: str = "100",
    excluded_thermostat: Optional[str] = None,
    restart: Optional[str] = None,
    extra_md: str = "",
    temperature_interval: int = 0,
    separate_scaling: str = "off",
) -> str:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        f"temperature               {TARGET_K}",
        f"bath_coupling             {bath_coupling}",
        "random_seed               971",
        f"initial_temperature       {TARGET_K}",
        f"separate_scaling          {separate_scaling}",
        "shake_solvent             on",
        "shake_solute              off",
        f"shake_hydrogens           {shake_hydrogens}",
        f"lrf                       {lrf}",
    ]
    if excluded_thermostat is not None:
        lines.append(f"excluded_thermostat       {excluded_thermostat}")
    if extra_md.strip():
        lines.append(extra_md.strip())

    lines += [
        "",
        "[cut-offs]",
        "solute_solute             10",
        "solute_solvent            10",
        "solvent_solvent           10",
        "q_atom                    99",
        "lrf                       99",
        "",
        "[intervals]",
        "non_bond                  25",
        f"output                    {output}",
        f"temperature               {temperature_interval}",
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


@pytest.fixture(scope="module")
def equilibrated_ala_wat(tmp_path_factory) -> Path:
    """Minimize and equilibrate ala_wat.top so 2 fs and 4 fs SHAKE/HMR runs are stable."""
    eq_dir = tmp_path_factory.mktemp("ala_wat_eq")
    inp = _make_ala_wat_inp(
        steps=2000,
        stepsize=1.0,
        output=1000,
        lrf="on",
        shake_hydrogens="on",
        bath_coupling="20",
        extra_md="minimize                  on\nmax_minimize_steps        500\nfast_nonbond              off",
    )
    _run_qdyn(eq_dir, inp)
    restart_file = eq_dir / "final.re"
    assert restart_file.is_file(), "Equilibration did not write final.re"
    return restart_file


# ---------------------------------------------------------------------------
# (a) Step-0 & 100-step energy parity
# ---------------------------------------------------------------------------


def test_step0_and_100step_energy_parity(tmp_path: Path):
    """Compare legacy (fast_nonbond=off) vs fast/double and fast/mixed."""
    configs = {
        "legacy": "fast_nonbond              off",
        "double": "fast_nonbond              on\nnb_precision              double",
        "mixed": "fast_nonbond              on\nnb_precision              mixed",
    }
    results: Dict[str, List[Dict[str, float]]] = {}
    for name, extra in configs.items():
        inp = _make_ala_wat_inp(
            steps=100,
            stepsize=1.0,
            output=100,
            lrf="on",
            shake_hydrogens="off",
            extra_md=extra,
        )
        log = _run_qdyn(tmp_path / name, inp)
        blocks = _parse_energy_blocks(log)
        assert len(blocks) >= 2, f"Expected step-0 and step-100 blocks for {name}"
        results[name] = blocks

    ref0, ref100 = results["legacy"][0], results["legacy"][-1]
    dbl0, dbl100 = results["double"][0], results["double"][-1]
    mix0, mix100 = results["mixed"][0], results["mixed"][-1]

    keys = ("pp_el", "pp_vdw", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "lrf", "potential", "total")

    # Double precision: exact agreement with legacy on step 0 (< 1e-9 kcal/mol;
    # Q6 prints f10.2 so exact match gives 0.0) and step 100.
    for k in keys:
        diff0 = abs(dbl0[k] - ref0[k])
        assert diff0 < 1e-9, f"Step-0 double mismatch on {k}: {dbl0[k]} vs {ref0[k]} (|dE|={diff0})"
        diff100 = abs(dbl100[k] - ref100[k])
        assert diff100 <= 0.01, f"Step-100 double mismatch on {k}: {dbl100[k]} vs {ref100[k]} (|dE|={diff100})"

    # Mixed precision: step-0 energy within 0.01 kcal/mol (allowing f10.2 rounding)
    for k in keys:
        diff0 = abs(mix0[k] - ref0[k])
        assert diff0 <= 0.02, f"Step-0 mixed mismatch on {k}: {mix0[k]} vs {ref0[k]} (|dE|={diff0})"
    mix_tot = mix100["total"]
    ref_tot = ref100["total"]
    assert abs(mix_tot - ref_tot) < 5.0, (
        f"Step-100 mixed total energy diverged too far: {mix_tot} vs {ref_tot}"
    )


# ---------------------------------------------------------------------------
# (b) NVE energy conservation (20 ps at 2 fs, and 20 ps at 4 fs with HMR)
# ---------------------------------------------------------------------------


def _nve_drift_stats(blocks: List[Dict[str, float]], dt_ps: float) -> Tuple[float, float]:
    """Return (abs_total_drift, slope_kcal_per_ns) of SUM total energy."""
    totals = [b["total"] for b in blocks]
    assert all(math.isfinite(e) for e in totals), "Non-finite energy encountered in NVE"
    series = totals[1:] if len(totals) > 2 else totals
    n = len(series)
    times_ns = [i * dt_ps * 1e-3 for i in range(n)]
    t_mean = mean(times_ns)
    e_mean = mean(series)
    var_t = sum((t - t_mean) ** 2 for t in times_ns)
    slope = (
        sum((t - t_mean) * (e - e_mean) for t, e in zip(times_ns, series)) / var_t
        if var_t > 0.0
        else 0.0
    )
    abs_drift = abs(series[-1] - series[0])
    return abs_drift, abs(slope)


def test_nve_energy_conservation_2fs_and_hmr_4fs(
    tmp_path: Path, equilibrated_ala_wat: Path
):
    """20 ps NVE at 2 fs (legacy, fast/double, fast/mixed) and 4 fs HMR (hmr_mass=3.024)."""
    # Q6 uses Berendsen coupling sqrt(1 + dt/tau_T*(T0/T - 1));
    # bath_coupling=1e20 makes dt/tau_T ~ 4e-22 -> Tscale == 1.0_8 exactly (true NVE).
    runs = [
        ("nve_legacy_2fs", 10000, 2.0, 500, "fast_nonbond              off"),
        (
            "nve_double_2fs",
            10000,
            2.0,
            500,
            "fast_nonbond              on\nnb_precision              double",
        ),
        (
            "nve_mixed_2fs",
            10000,
            2.0,
            500,
            "fast_nonbond              on\nnb_precision              mixed",
        ),
        (
            "nve_hmr_4fs",
            5000,
            4.0,
            250,
            "fast_nonbond              on\nnb_precision              mixed\nhmr_mass                  3.024",
        ),
    ]
    drifts: Dict[str, Tuple[float, float]] = {}
    for name, steps, stepsize, out_int, extra in runs:
        wdir = tmp_path / name
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(str(equilibrated_ala_wat), str(wdir / "eq.re"))
        inp = _make_ala_wat_inp(
            steps=steps,
            stepsize=stepsize,
            output=out_int,
            lrf="on",
            shake_hydrogens="on",
            bath_coupling="1.0e20",
            excluded_thermostat="none",
            restart="eq.re",
            extra_md=extra,
        )
        log = _run_qdyn(wdir, inp)
        blocks = _parse_energy_blocks(log)
        assert len(blocks) >= 10, f"Too few NVE energy blocks for {name}: {len(blocks)}"
        dt_ps = (out_int * stepsize) * 1e-3
        drifts[name] = _nve_drift_stats(blocks, dt_ps)

    base_drift = drifts["nve_legacy_2fs"][0]
    bound_2fs = max(15.0, 3.0 * base_drift + 5.0)
    bound_4fs = max(30.0, 5.0 * base_drift + 10.0)

    d_leg = drifts["nve_legacy_2fs"]
    d_dbl = drifts["nve_double_2fs"]
    d_mix = drifts["nve_mixed_2fs"]
    d_hmr = drifts["nve_hmr_4fs"]

    assert d_dbl[0] <= bound_2fs, f"fast/double 2 fs NVE drift too large: {d_dbl} vs baseline {d_leg}"
    assert d_mix[0] <= bound_2fs, f"fast/mixed 2 fs NVE drift too large: {d_mix} vs baseline {d_leg}"
    assert d_hmr[0] <= bound_4fs, f"HMR 4 fs NVE drift too large: {d_hmr} vs baseline {d_leg}"


# ---------------------------------------------------------------------------
# (c) LRF & pairlist parity (cell_list + verlet_skin)
# ---------------------------------------------------------------------------


def test_lrf_and_pairlist_parity(tmp_path: Path):
    """Verify E%LRF, E%ww, E%pw, E%pp parity with cell_list (LRF off/on) and verlet_skin."""
    # 1. LRF on + verlet_skin=1.0: legacy vs fast/double must match identically,
    #    and total electrostatics (direct + LRF) stays consistent with verlet_skin=0.0.
    inp_lrf_base = _make_ala_wat_inp(
        steps=100,
        stepsize=1.0,
        output=100,
        lrf="on",
        shake_hydrogens="off",
        extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               0.0",
    )
    inp_lrf_skin_leg = _make_ala_wat_inp(
        steps=100,
        stepsize=1.0,
        output=100,
        lrf="on",
        shake_hydrogens="off",
        extra_md="fast_nonbond              off\nverlet_skin               1.0",
    )
    inp_lrf_skin_dbl = _make_ala_wat_inp(
        steps=100,
        stepsize=1.0,
        output=100,
        lrf="on",
        shake_hydrogens="off",
        extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.0",
    )
    b_lrf_base = _parse_energy_blocks(_run_qdyn(tmp_path / "lrf_base", inp_lrf_base))
    b_lrf_skin_leg = _parse_energy_blocks(_run_qdyn(tmp_path / "lrf_skin_leg", inp_lrf_skin_leg))
    b_lrf_skin_dbl = _parse_energy_blocks(_run_qdyn(tmp_path / "lrf_skin_dbl", inp_lrf_skin_dbl))

    for k in ("lrf", "ww_el", "ww_vdw", "pw_el", "pw_vdw", "pp_el", "pp_vdw"):
        assert abs(b_lrf_skin_dbl[0][k] - b_lrf_skin_leg[0][k]) < 1e-9, (
            f"LRF+verlet_skin step-0 mismatch on {k}: {b_lrf_skin_dbl[0][k]} vs {b_lrf_skin_leg[0][k]}"
        )
    # Total electrostatics (pp_el + ww_el + pw_el + lrf) shifts only by the Taylor error in [rcut, rcut+skin]
    el_base = b_lrf_base[0]["pp_el"] + b_lrf_base[0]["ww_el"] + b_lrf_base[0]["pw_el"] + b_lrf_base[0]["lrf"]
    el_skin = b_lrf_skin_dbl[0]["pp_el"] + b_lrf_skin_dbl[0]["ww_el"] + b_lrf_skin_dbl[0]["pw_el"] + b_lrf_skin_dbl[0]["lrf"]
    assert abs(el_skin - el_base) < 5.0, f"Total electrostatics shifted too much with verlet_skin=1.0: {el_skin} vs {el_base}"

    # 2. LRF off (exercises O(N) 3D linked-cell list builders):
    inp_nolrf_leg = _make_ala_wat_inp(
        steps=50,
        stepsize=1.0,
        output=50,
        lrf="off",
        shake_hydrogens="off",
        extra_md="fast_nonbond              off",
    )
    inp_nolrf_dbl = _make_ala_wat_inp(
        steps=50,
        stepsize=1.0,
        output=50,
        lrf="off",
        shake_hydrogens="off",
        extra_md="fast_nonbond              on\nnb_precision              double",
    )
    inp_nolrf_skin_leg = _make_ala_wat_inp(
        steps=50,
        stepsize=1.0,
        output=50,
        lrf="off",
        shake_hydrogens="off",
        extra_md="fast_nonbond              off\nverlet_skin               1.0",
    )
    inp_nolrf_skin_dbl = _make_ala_wat_inp(
        steps=50,
        stepsize=1.0,
        output=50,
        lrf="off",
        shake_hydrogens="off",
        extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.0",
    )
    b_nolrf_leg = _parse_energy_blocks(_run_qdyn(tmp_path / "nolrf_leg", inp_nolrf_leg))
    b_nolrf_dbl = _parse_energy_blocks(_run_qdyn(tmp_path / "nolrf_dbl", inp_nolrf_dbl))
    b_nolrf_skin_leg = _parse_energy_blocks(_run_qdyn(tmp_path / "nolrf_skin_leg", inp_nolrf_skin_leg))
    b_nolrf_skin_dbl = _parse_energy_blocks(_run_qdyn(tmp_path / "nolrf_skin_dbl", inp_nolrf_skin_dbl))

    for k in ("ww_el", "ww_vdw", "pw_el", "pw_vdw", "pp_el", "pp_vdw", "potential"):
        assert abs(b_nolrf_dbl[0][k] - b_nolrf_leg[0][k]) < 1e-9, (
            f"LRF-off double step-0 mismatch on {k}: {b_nolrf_dbl[0][k]} vs {b_nolrf_leg[0][k]}"
        )
        assert abs(b_nolrf_skin_dbl[0][k] - b_nolrf_skin_leg[0][k]) < 1e-9, (
            f"LRF-off verlet_skin double step-0 mismatch on {k}: {b_nolrf_skin_dbl[0][k]} vs {b_nolrf_skin_leg[0][k]}"
        )
        assert abs(b_nolrf_skin_dbl[0][k] - b_nolrf_dbl[0][k]) < 1e-9, (
            f"LRF-off verlet_skin vs 0.0 Hamiltonian shift on {k}: {b_nolrf_skin_dbl[0][k]} vs {b_nolrf_dbl[0][k]}"
        )


def test_wp10_verlet_cutoff_mask_eliminates_staleness(
    tmp_path: Path, equilibrated_ala_wat: Path
):
    """WP-10: verlet_skin>0 matches zero-staleness (non_bond=1, skin=0) across 26 steps."""
    for sub in ("nb1", "skin15"):
        wdir = tmp_path / sub
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(str(equilibrated_ala_wat), str(wdir / "eq.re"))

    inp_nb1 = _make_ala_wat_inp(
        steps=26,
        stepsize=2.0,
        output=1,
        lrf="off",
        shake_hydrogens="on",
        bath_coupling="1.0e20",
        excluded_thermostat="none",
        restart="eq.re",
        extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               0.0",
    ).replace("non_bond                  25", "non_bond                  1")
    inp_skin15 = _make_ala_wat_inp(
        steps=26,
        stepsize=2.0,
        output=1,
        lrf="off",
        shake_hydrogens="on",
        bath_coupling="1.0e20",
        excluded_thermostat="none",
        restart="eq.re",
        extra_md="fast_nonbond              on\nnb_precision              double\nverlet_skin               1.5",
    )
    b_nb1 = _parse_energy_blocks(_run_qdyn(tmp_path / "nb1", inp_nb1))
    b_skin15 = _parse_energy_blocks(_run_qdyn(tmp_path / "skin15", inp_skin15))
    assert len(b_nb1) == len(b_skin15) == 27
    for step in range(len(b_nb1)):
        for k in ("pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw", "potential", "total"):
            assert abs(b_skin15[step][k] - b_nb1[step][k]) <= 1e-2, (
                f"WP-10 step {step} {k} mismatch (skin=1.5 vs nb=1): {b_skin15[step][k]} vs {b_nb1[step][k]}"
            )


# ---------------------------------------------------------------------------
# (d) Compatibility with excluded_thermostat=separate (test_excluded_thermostat.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_excluded_thermostat_compatibility_with_fast_nonbond(
    tmp_path: Path, precision: str
):
    """Ensure fast_nonbond preserves separate excluded-atom thermostatting."""
    inp = _make_ala_wat_inp(
        steps=4000,
        stepsize=1.0,
        output=1000,
        lrf="on",
        shake_hydrogens="off",
        bath_coupling="10",
        excluded_thermostat="separate",
        separate_scaling="on",
        temperature_interval=10,
        extra_md=f"fast_nonbond              on\nnb_precision              {precision}",
    )
    log = _run_qdyn(tmp_path / f"excl_{precision}", inp)
    assert "Excluded atoms coupled to their own heat bath." in log
    values = [float(v) for v in re.findall(r"T_excl=\s*([-\d.]+)", log)]
    assert len(values) > 20, "excluded-atom temperature was not reported"
    late_mean = mean(values[len(values) // 2 :])
    assert abs(late_mean - TARGET_K) < 25.0, (
        f"Excluded-atom temperature drifted with fast_nonbond ({precision}): {late_mean:.2f} K"
    )
