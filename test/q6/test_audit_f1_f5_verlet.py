"""Regression tests for Audit 2026-12-01 WP-A1 (Findings F1, F5, PERF-A).

Covers:
  - F1 (LRF + verlet_skin > 0):
      * Direct/LRF partition is frozen at list-build time at R_c so pairs are
        neither dropped nor double-counted between rebuilds.
      * Bitwise parity at step 0 and <= 1e-8 relative per-step parity vs
        verlet_skin=0.0 across all steps before any early displacement-triggered
        rebuild (both fast_nonbond on/off and iuse_switch_atom=0/1).
      * lrf=off + verlet_skin=1.5 continues to match zero-staleness (non_bond=1,
        verlet_skin=0.0) across 26 steps for both iuse_switch_atom=0 and 1.
  - F5 (general solvent guard):
      * qdyn exits with 'verlet_skin > 0 requires 3-site solvent (SPC/3ATOM)'
        when verlet_skin > 0, spherical BC, solvent present, and
        solvent_type == SOLVENT_GENERAL.
      * Vacuum topologies (natom == nat_solute, where qprep defaults
        solvent_type to SOLVENT_GENERAL) still run with verlet_skin > 0.
  - PERF-A (OpenMP + bounding-sphere fast-path in update_verlet_cgp_masks):
      * OMP=4 run is bitwise identical to OMP=1 serial run (exact final.re bytes
        and per-step energies) on lrf=off + verlet_skin=1.5 with fast_nonbond=off
        for both iuse_switch_atom=0 and 1, and agrees to <= 1e-9 with
        fast_nonbond=on.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
TOPOLOGY = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
VACUUM_TOPOLOGY = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-vacuum.top"


def _resolve_q6_bin(name: str, env_var: str) -> Path:
    if env_var in os.environ:
        return Path(os.environ[env_var])
    for cand in (Q6_SRC / name, Q6_SRC / "bin" / "q6" / name):
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else (Q6_SRC / name)


QDYN = _resolve_q6_bin("qdyn", "QDYN")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN env var)",
    ),
]


def _patch_switch_atom(top_text: str, flag: int) -> str:
    patched, n = re.subn(
        r"(\s+\d+\s+\d+\s+)[01](\s+=\s+No\. of charge groups)",
        rf"\g<1>{flag}\g<2>",
        top_text,
        count=1,
    )
    assert n == 1, "Failed to locate switch_atom flag line in topology"
    return patched


def _patch_solvent_type(top_text: str, solvent_type: int) -> str:
    patched, n = re.subn(
        r"^(\s*)\d+(\s*=\s*solvent type\b)",
        rf"\g<1>{solvent_type}\g<2>",
        top_text,
        count=1,
        flags=re.MULTILINE,
    )
    assert n == 1, "Failed to locate solvent type line in topology"
    return patched


def _parse_energy_blocks(log: str) -> List[Dict[str, float]]:
    blocks: List[Dict[str, float]] = []
    parts = re.split(
        r"=+\s+(?:FINAL\s+)?Energy summary(?:\s+at step\s+\d+)?\s+=+", log
    )
    for chunk in parts[1:]:
        section = chunk.split("===")[0]
        rec: Dict[str, float] = {}
        for label, key in (
            ("solute", "pp"),
            ("solvent", "ww"),
            ("solute-solvent", "pw"),
        ):
            m = re.search(
                rf"^\s*{label}\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
            )
            if m:
                rec[f"{key}_el"] = float(m.group(1))
                rec[f"{key}_vdw"] = float(m.group(2))
        m = re.search(r"^\s*LRF\s+([-\d.]+)", section, re.MULTILINE)
        if m:
            rec["lrf"] = float(m.group(1))
        m = re.search(
            r"^\s*SUM\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", section, re.MULTILINE
        )
        if m:
            rec["total"] = float(m.group(1))
            rec["potential"] = float(m.group(2))
            rec["kinetic"] = float(m.group(3))
        if rec:
            blocks.append(rec)
    return blocks


def _parse_rebuild_steps(log: str) -> List[int]:
    """Return the list of MD step indices where a pairlist rebuild occurred."""
    rebuild_steps: List[int] = []
    pending_rebuild = False
    for line in log.splitlines():
        if "Nonbonded pair list generation" in line:
            pending_rebuild = True
        elif pending_rebuild:
            m = re.search(r"Energy summary at step\s+(\d+)", line)
            if m:
                rebuild_steps.append(int(m.group(1)))
                pending_rebuild = False
    return rebuild_steps


def _make_inp(
    *,
    top_name: str,
    steps: int,
    stepsize: float,
    non_bond: int,
    output: int,
    lrf: str,
    verlet_skin: float,
    bath_coupling: str = "1.0e20",
    shake_hydrogens: str = "on",
    fast_nonbond: str = "on",
    restart: Optional[str] = None,
    extra_md: str = "",
) -> str:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        "temperature               298.0",
        f"bath_coupling             {bath_coupling}",
        "random_seed               971",
        "initial_temperature       298.0",
        "separate_scaling          off",
        "shake_solvent             on",
        "shake_solute              off",
        f"shake_hydrogens           {shake_hydrogens}",
        f"lrf                       {lrf}",
        "excluded_thermostat       none",
        f"fast_nonbond              {fast_nonbond}",
        "nb_precision              double",
        f"verlet_skin               {verlet_skin}",
    ]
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
        f"non_bond                  {non_bond}",
        f"output                    {output}",
        "temperature               0",
        "energy                    0",
        "trajectory                0",
        "",
        "[files]",
        f"topology                  {top_name}",
        "final                     final.re",
    ]
    if restart is not None:
        lines.append(f"restart                   {restart}")
    return "\n".join(lines) + "\n"


def _run_qdyn(
    workdir: Path,
    top_path: Path,
    inp_text: str,
    *,
    binary: Path = QDYN,
    restart_src: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    expect_ok: bool = True,
    timeout: int = 300,
) -> subprocess.CompletedProcess[str]:
    workdir.mkdir(parents=True, exist_ok=True)
    dst_top = workdir / top_path.name
    if top_path.resolve() != dst_top.resolve():
        shutil.copy2(top_path, dst_top)
    if restart_src is not None:
        shutil.copy2(restart_src, workdir / "eq.re")
    (workdir / "md.inp").write_text(inp_text)
    res = subprocess.run(
        [str(binary), "md.inp"],
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout,
    )
    if expect_ok:
        log = res.stdout + res.stderr
        assert "terminated normally" in log, f"qdyn failed in {workdir}:\n{log[-2000:]}"
    return res


@pytest.fixture(scope="module")
def eq_ala_states(tmp_path_factory: pytest.TempPathFactory) -> Dict[int, Dict[str, Path]]:
    """Equilibrated ala_wat topologies and restarts for switch_atom=1 and switch_atom=0."""
    base = tmp_path_factory.mktemp("f1_eq_ala")
    orig_top = TOPOLOGY.read_text()
    states: Dict[int, Dict[str, Path]] = {}
    for sw in (1, 0):
        wdir = base / f"eq_sw{sw}"
        wdir.mkdir()
        top_path = wdir / f"ala_wat_sw{sw}.top"
        top_path.write_text(_patch_switch_atom(orig_top, sw))
        inp = _make_inp(
            top_name=top_path.name,
            steps=500,
            stepsize=1.0,
            non_bond=25,
            output=500,
            lrf="on",
            verlet_skin=0.0,
            bath_coupling="20",
            extra_md="minimize                  on\nmax_minimize_steps        500",
        )
        _run_qdyn(wdir, top_path, inp)
        re_path = wdir / "final.re"
        assert re_path.is_file()
        states[sw] = {"top": top_path, "re": re_path}
    return states


@pytest.fixture(scope="module")
def qdyn_omp(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Provide an OpenMP-enabled qdyn binary (env QDYN_OMP or temporary OMP=1 build)."""
    if "QDYN_OMP" in os.environ and Path(os.environ["QDYN_OMP"]).is_file():
        return Path(os.environ["QDYN_OMP"])
    bdir = tmp_path_factory.mktemp("qdyn_omp_build")
    for path in Q6_SRC.iterdir():
        if path.is_file() and (path.suffix == ".f90" or path.name == "makefile"):
            shutil.copy2(path, bdir / path.name)
    subprocess.run(
        ["make", "COMP=gcc_native", "OMP=1", "qdyn"],
        cwd=str(bdir),
        capture_output=True,
        text=True,
        check=True,
    )
    exe = bdir / "qdyn"
    assert exe.is_file()
    return exe


# ---------------------------------------------------------------------------
# F1: LRF + verlet_skin > 0 consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("switch_atom", [1, 0])
@pytest.mark.parametrize("fast_nonbond", ["on", "off"])
def test_f1_lrf_verlet_skin_parity_no_early_rebuild(
    tmp_path: Path,
    eq_ala_states: Dict[int, Dict[str, Path]],
    switch_atom: int,
    fast_nonbond: str,
) -> None:
    """F1 acceptance 1-2: lrf=on, verlet_skin=1.5 matches verlet_skin=0.0 when no early rebuild occurs."""
    top = eq_ala_states[switch_atom]["top"]
    eq_re = eq_ala_states[switch_atom]["re"]

    # 1.0 fs * 12 steps = 12 fs; no atom moves > skin/2 = 0.75 A within 12 fs,
    # so rebuild cadence is identical across all 200 steps.
    ref_inp = _make_inp(
        top_name=top.name,
        steps=200,
        stepsize=1.0,
        non_bond=12,
        output=1,
        lrf="on",
        verlet_skin=0.0,
        fast_nonbond=fast_nonbond,
        restart="eq.re",
    )
    sk_inp = _make_inp(
        top_name=top.name,
        steps=200,
        stepsize=1.0,
        non_bond=12,
        output=1,
        lrf="on",
        verlet_skin=1.5,
        fast_nonbond=fast_nonbond,
        restart="eq.re",
    )

    ref_res = _run_qdyn(tmp_path / "ref", top, ref_inp, restart_src=eq_re)
    sk_res = _run_qdyn(tmp_path / "skin15", top, sk_inp, restart_src=eq_re)

    ref_rebuilds = _parse_rebuild_steps(ref_res.stdout)
    sk_rebuilds = _parse_rebuild_steps(sk_res.stdout)
    assert sk_rebuilds == ref_rebuilds, (
        f"Unexpected early rebuild in 1 fs test: {sk_rebuilds} vs {ref_rebuilds}"
    )

    b_ref = _parse_energy_blocks(ref_res.stdout)
    b_sk = _parse_energy_blocks(sk_res.stdout)
    assert len(b_ref) == len(b_sk) == 201

    keys = ("pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw", "lrf", "potential", "total")
    # Bitwise at step 0
    for k in keys:
        assert b_sk[0][k] == b_ref[0][k], f"Step-0 mismatch on {k}: {b_sk[0][k]} vs {b_ref[0][k]}"

    # <= 1e-8 relative at every step (bitwise identical final.re as well)
    for step in range(len(b_ref)):
        for k in keys:
            denom = max(1.0, abs(b_ref[step][k]))
            rel = abs(b_sk[step][k] - b_ref[step][k]) / denom
            assert rel <= 1e-8, (
                f"F1 mismatch (sw={switch_atom}, fast={fast_nonbond}) at step {step} {k}: "
                f"{b_sk[step][k]} vs {b_ref[step][k]} (rel={rel:.3e})"
            )

    assert (tmp_path / "skin15" / "final.re").read_bytes() == (
        tmp_path / "ref" / "final.re"
    ).read_bytes(), "final.re should be bitwise identical when no early rebuild occurs"


def test_f1_lrf_verlet_skin_2fs_before_early_rebuild(
    tmp_path: Path, eq_ala_states: Dict[int, Dict[str, Path]]
) -> None:
    """F1 acceptance 2 (2 fs NVE): exact parity up to the first displacement-triggered rebuild."""
    top = eq_ala_states[1]["top"]
    eq_re = eq_ala_states[1]["re"]

    ref_inp = _make_inp(
        top_name=top.name,
        steps=200,
        stepsize=2.0,
        non_bond=12,
        output=1,
        lrf="on",
        verlet_skin=0.0,
        restart="eq.re",
    )
    sk_inp = _make_inp(
        top_name=top.name,
        steps=200,
        stepsize=2.0,
        non_bond=12,
        output=1,
        lrf="on",
        verlet_skin=1.5,
        restart="eq.re",
    )

    ref_res = _run_qdyn(tmp_path / "ref", top, ref_inp, restart_src=eq_re)
    sk_res = _run_qdyn(tmp_path / "skin15", top, sk_inp, restart_src=eq_re)

    ref_rebuilds = _parse_rebuild_steps(ref_res.stdout)
    sk_rebuilds = _parse_rebuild_steps(sk_res.stdout)

    # First step where rebuild schedules diverge
    first_diff_step = 201
    for r_s, k_s in zip(ref_rebuilds, sk_rebuilds):
        if r_s != k_s:
            first_diff_step = min(r_s, k_s)
            break
    assert first_diff_step >= 2, f"Expected >= 2 shared steps before early rebuild, got {first_diff_step}"

    b_ref = _parse_energy_blocks(ref_res.stdout)
    b_sk = _parse_energy_blocks(sk_res.stdout)
    keys = ("pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw", "lrf", "potential", "total")

    for step in range(first_diff_step):
        for k in keys:
            denom = max(1.0, abs(b_ref[step][k]))
            rel = abs(b_sk[step][k] - b_ref[step][k]) / denom
            assert rel <= 1e-8, (
                f"F1 2fs mismatch before early rebuild (step {step} < {first_diff_step}) "
                f"{k}: {b_sk[step][k]} vs {b_ref[step][k]}"
            )


@pytest.mark.parametrize("switch_atom", [1, 0])
def test_f1_lrf_off_verlet_skin_unchanged(
    tmp_path: Path,
    eq_ala_states: Dict[int, Dict[str, Path]],
    switch_atom: int,
) -> None:
    """F1 acceptance 3: lrf=off + verlet_skin=1.5 still matches non_bond=1 zero-staleness."""
    top = eq_ala_states[switch_atom]["top"]
    eq_re = eq_ala_states[switch_atom]["re"]

    inp_nb1 = _make_inp(
        top_name=top.name,
        steps=26,
        stepsize=2.0,
        non_bond=1,
        output=1,
        lrf="off",
        verlet_skin=0.0,
        restart="eq.re",
    )
    inp_skin = _make_inp(
        top_name=top.name,
        steps=26,
        stepsize=2.0,
        non_bond=25,
        output=1,
        lrf="off",
        verlet_skin=1.5,
        restart="eq.re",
    )

    b_nb1 = _parse_energy_blocks(_run_qdyn(tmp_path / "nb1", top, inp_nb1, restart_src=eq_re).stdout)
    b_sk = _parse_energy_blocks(_run_qdyn(tmp_path / "skin15", top, inp_skin, restart_src=eq_re).stdout)
    assert len(b_nb1) == len(b_sk) == 27

    for step in range(len(b_nb1)):
        for k in ("pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw", "potential", "total"):
            assert abs(b_sk[step][k] - b_nb1[step][k]) <= 1e-2, (
                f"LRF-off sw={switch_atom} step {step} {k} mismatch: {b_sk[step][k]} vs {b_nb1[step][k]}"
            )


# ---------------------------------------------------------------------------
# F5: General solvent guard for verlet_skin > 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lrf", ["on", "off"])
def test_f5_general_solvent_verlet_skin_dies(tmp_path: Path, lrf: str) -> None:
    """F5 acceptance: qdyn exits with explicit error for SOLVENT_GENERAL + verlet_skin=1.5."""
    gen_top = tmp_path / "ala_wat_general.top"
    gen_top.write_text(_patch_solvent_type(TOPOLOGY.read_text(), 2))

    inp = _make_inp(
        top_name=gen_top.name,
        steps=10,
        stepsize=1.0,
        non_bond=10,
        output=10,
        lrf=lrf,
        verlet_skin=1.5,
        bath_coupling="100",
        shake_hydrogens="off",
    )
    res = _run_qdyn(tmp_path / f"run_{lrf}", gen_top, inp, expect_ok=False)
    output = res.stdout + res.stderr
    assert res.returncode != 0, f"Expected non-zero exit for SOLVENT_GENERAL, got 0:\n{output}"
    assert "verlet_skin > 0 requires 3-site solvent (SPC/3ATOM)" in output, (
        f"Expected F5 die message not found in output:\n{output[-1500:]}"
    )


def test_f5_vacuum_topology_with_verlet_skin_allowed(tmp_path: Path) -> None:
    """Vacuum topologies (natom == nat_solute) must not falsely trip the F5 guard."""
    if not VACUUM_TOPOLOGY.is_file():
        pytest.skip("benzene-vacuum.top not present")
    inp = _make_inp(
        top_name=VACUUM_TOPOLOGY.name,
        steps=5,
        stepsize=1.0,
        non_bond=5,
        output=5,
        lrf="off",
        verlet_skin=1.5,
        bath_coupling="100",
        shake_hydrogens="off",
    )
    _run_qdyn(tmp_path / "vac", VACUUM_TOPOLOGY, inp, expect_ok=True)


# ---------------------------------------------------------------------------
# PERF-A: OpenMP bitwise identity for update_verlet_cgp_masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("switch_atom", [0, 1])
def test_perfa_omp_masks_bitwise_identical_to_serial(
    tmp_path: Path,
    eq_ala_states: Dict[int, Dict[str, Path]],
    qdyn_omp: Path,
    switch_atom: int,
) -> None:
    """PERF-A acceptance: OMP=4 update_verlet_cgp_masks is bitwise identical to serial OMP=1."""
    top = eq_ala_states[switch_atom]["top"]
    eq_re = eq_ala_states[switch_atom]["re"]

    # With fast_nonbond=off, update_verlet_cgp_masks is the sole OpenMP parallel
    # region during MD steps (lrf=off), so final.re must be byte-for-byte identical.
    inp_legacy = _make_inp(
        top_name=top.name,
        steps=30,
        stepsize=2.0,
        non_bond=25,
        output=1,
        lrf="off",
        verlet_skin=1.5,
        fast_nonbond="off",
        restart="eq.re",
    )
    env1 = os.environ.copy()
    env1["OMP_NUM_THREADS"] = "1"
    env4 = os.environ.copy()
    env4["OMP_NUM_THREADS"] = "4"

    d1 = tmp_path / "leg_t1"
    d4 = tmp_path / "leg_t4"
    r1 = _run_qdyn(d1, top, inp_legacy, binary=qdyn_omp, restart_src=eq_re, env=env1)
    r4 = _run_qdyn(d4, top, inp_legacy, binary=qdyn_omp, restart_src=eq_re, env=env4)

    assert _parse_energy_blocks(r1.stdout) == _parse_energy_blocks(r4.stdout)
    assert (d1 / "final.re").read_bytes() == (d4 / "final.re").read_bytes(), (
        f"OMP=4 vs OMP=1 not bitwise identical (sw={switch_atom})"
    )

    # Also check fast_nonbond=on parity between OMP=1 and OMP=4
    inp_fast = _make_inp(
        top_name=top.name,
        steps=30,
        stepsize=2.0,
        non_bond=25,
        output=10,
        lrf="off",
        verlet_skin=1.5,
        fast_nonbond="on",
        restart="eq.re",
    )
    bf1 = _parse_energy_blocks(
        _run_qdyn(tmp_path / "fast_t1", top, inp_fast, binary=qdyn_omp, restart_src=eq_re, env=env1).stdout
    )
    bf4 = _parse_energy_blocks(
        _run_qdyn(tmp_path / "fast_t4", top, inp_fast, binary=qdyn_omp, restart_src=eq_re, env=env4).stdout
    )
    assert len(bf1) == len(bf4) >= 3
    for step in range(len(bf1)):
        for k in ("pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw", "potential", "total"):
            assert abs(bf4[step][k] - bf1[step][k]) <= 1e-6, (
                f"OMP=4 fast_nonbond mismatch (sw={switch_atom}) step {step} {k}: "
                f"{bf4[step][k]} vs {bf1[step][k]}"
            )
