"""Regression tests for Fable review fixes in Fortran Q6 (WP-Q1: C4, C9, C14, C15, C17, C26)."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from _qio import read_en_records
from test_foreign_work import ROOT, arithmetic_topology

Q6_SRC = ROOT / "src" / "q6"
QDYN = Path(os.environ.get("QDYN", str(Q6_SRC / "bin" / "q6" / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"
QDYNP = Path(os.environ.get("QDYNP", str(Q6_SRC / "bin" / "q6" / "qdynp")))
if not QDYNP.is_file():
    QDYNP = Q6_SRC / "qdynp"

ALA_TOP = ROOT / "test" / "data" / "topology" / "ala_wat.top"
BENZ_WAT_TOP = ROOT / "test" / "data" / "topology" / "benzene-water.top"
BENZ_VAC_TOP = ROOT / "test" / "data" / "topology" / "benzene-vacuum.top"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDYN.is_file(), reason="qdyn binary not built in src/q6"),
]


def _run_qdyn(
    workdir: Path,
    inp_text: str,
    *,
    top_src: Path = ALA_TOP,
    top_name: str | None = None,
    fep_text: str | None = None,
    restart_src: Path | None = None,
    expect_ok: bool = True,
    mpi_ranks: int = 1,
) -> subprocess.CompletedProcess[str]:
    workdir.mkdir(parents=True, exist_ok=True)
    tname = top_name or top_src.name
    if not (workdir / tname).exists():
        shutil.copy(top_src, workdir / tname)
    if fep_text is not None:
        (workdir / "test.fep").write_text(fep_text)
    if restart_src is not None:
        shutil.copy(restart_src, workdir / "start.re")
    (workdir / "md.inp").write_text(inp_text)
    if mpi_ranks > 1:
        cmd = ["mpirun", "-np", str(mpi_ranks), str(QDYNP), "md.inp"]
    else:
        cmd = [str(QDYN), "md.inp"]
    res = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=120)
    out = res.stdout + res.stderr
    if expect_ok:
        assert res.returncode == 0, out[-2500:]
        assert "terminated normally" in res.stdout, out[-2500:]
    else:
        assert res.returncode != 0 or "terminated normally" not in res.stdout, out[-2500:]
    return res


def _ala_inp(
    *,
    steps: int = 20,
    stepsize: float = 1.0,
    thermostat: str = "csvr",
    bath_coupling: float = 50.0,
    random_seed: int | None = 42,
    initial_temp: float | None = 298.0,
    excluded_thermostat: str | None = None,
    hmr_mass: float = 0.0,
    constrain_hydrogens: str = "off",
    constraint_algorithm: str = "lincs settle",
    extra_md: str = "",
    solvent_section: str = "",
    output: int = 10,
    temp_stride: int = 10,
    restart_file: str | None = None,
    top_name: str = "ala_wat.top",
) -> str:
    lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        "temperature               298.0",
        f"bath_coupling             {bath_coupling}",
        f"thermostat                {thermostat}",
        "separate_scaling          on",
        "constrain_solvent         on",
        f"constrain_hydrogens       {constrain_hydrogens}",
        f"constraint_algorithm      {constraint_algorithm}",
    ]
    if random_seed is not None:
        lines.append(f"random_seed               {random_seed}")
    if initial_temp is not None and restart_file is None:
        lines.append(f"initial_temperature       {initial_temp}")
    if excluded_thermostat is not None:
        lines.append(f"excluded_thermostat       {excluded_thermostat}")
    if hmr_mass > 0.0:
        lines.append(f"hmr_mass                  {hmr_mass}")
    if extra_md:
        lines.append(extra_md.strip())

    lines += [
        "[cut-offs]",
        "solute_solute             10.0",
        "solute_solvent            10.0",
        "solvent_solvent           10.0",
        "q_atom                    99.0",
        "lrf                       99.0",
    ]
    if solvent_section:
        lines.append(solvent_section.strip())
    lines += [
        "[intervals]",
        "non_bond                  10",
        f"output                    {output}",
        f"temperature               {temp_stride}",
        "energy                    0",
        "trajectory                0",
        "[files]",
        f"topology                  {top_name}",
    ]
    if restart_file is not None:
        lines.append(f"restart                   {restart_file}")
    lines.append("final                     final.re")
    return "\n".join(lines) + "\n"


def _parse_work_rows(stdout: str) -> list[tuple[int, float, float, float]]:
    pat = re.compile(
        r"At step\s+(\d+),\s+work accumulated was\s+([+-]?\d+\.\d+E[+-]\d+)\s+"
        r"and dU and dlambda were\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)"
    )
    return [(int(m[1]), float(m[2]), float(m[3]), float(m[4])) for m in pat.finditer(stdout)]


def _parse_temp_rows(stdout: str, *, stride: int | None = None) -> list[tuple[int, float, float]]:
    pat = re.compile(
        r"Temperature at step\s+(\d+):\s+T_tot=\s*([-\d.]+)\s+T_free=\s*([-\d.]+)"
    )
    rows = [(int(m[1]), float(m[2]), float(m[3])) for m in pat.finditer(stdout)]
    if stride is not None:
        rows = [r for r in rows if r[0] % stride == 0]
    return rows


def _strip_last_fortran_record(re_path: Path) -> bytes:
    """Strip the final Fortran unformatted sequential record from a .re file."""
    data = re_path.read_bytes()
    offsets: list[tuple[int, int]] = []
    pos = 0
    while pos < len(data):
        (rec_len,) = struct.unpack("<i", data[pos : pos + 4])
        end = pos + 4 + rec_len + 4
        assert end <= len(data)
        offsets.append((pos, end))
        pos = end
    assert len(offsets) >= 3
    last_start, _ = offsets[-1]
    return data[:last_start]


# ---------------------------------------------------------------------------
# C4: Linear ExactDiscrete NEQ work & trailing dlambda=0 suppression
# ---------------------------------------------------------------------------


def test_c4_linear_exact_discrete_work_and_trailing_line_suppression(tmp_path: Path):
    """Linear ExactDiscrete matches endpoint dU, skips redundant Pass 2, and suppresses trailing dlambda=0 when nsteps-1 already printed."""
    fep_std = (
        "[FEP]\n"
        "states 2\n"
        "softcore_method standard\n"
        "softcore_use_max_potential on\n"
        "[atoms]\n"
        "1 1\n2 4\n3 7\n4 10\n"
        "[atom_types]\n"
        "C 1.9 0.1 0 0 1.9 0.05 12.011\n"
        "H 0 0 0 0 0 0 1.008\n"
        "DUM 0 0 0 0 0 0 1.008\n"
        "[change_atoms]\n"
        "1 C DUM\n2 C DUM\n3 H DUM\n4 H DUM\n"
        "[change_charges]\n"
        "1 -0.115 0\n2 -0.115 0\n3 0.115 0\n4 0.115 0\n"
        "[softcore]\n"
        "1 0 20\n2 0 20\n3 0 20\n4 0 20\n"
    )
    top_text = arithmetic_topology(BENZ_WAT_TOP)

    def neq_inp(*, steps: int, output: int, stepsize: float, lam1: float = 1.0, energy: int = 0, scaling: str = "linear") -> str:
        ene_line = f"energy {energy}\n" if energy > 0 else ""
        ene_file = "energy test.en\n" if energy > 0 else ""
        scale_sec = f"[lambda_scaling]\nscaling_parameter {scaling}\nneq_work_convention exact_discrete\n" if scaling else ""
        return (
            "[MD]\n"
            f"steps {steps}\n"
            f"stepsize {stepsize}\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "thermostat csvr\n"
            "random_seed 23\n"
            "bath_coupling 100.0\n"
            "constrain_solvent on\n"
            "constrain_hydrogens on\n"
            "constraint_algorithm lincs settle\n"
            "lrf on\n"
            "[cut-offs]\n"
            "solute_solute 10.0\n"
            "solute_solvent 10.0\n"
            "solvent_solvent 10.0\n"
            "q_atom 99.0\n"
            "lrf 99.0\n"
            "[sphere]\n"
            "shell_radius 18\n"
            "shell_force 10\n"
            "[intervals]\n"
            "non_bond 10\n"
            f"output {output}\n"
            f"{ene_line}"
            "[files]\n"
            "topology test.top\n"
            "fep test.fep\n"
            "final test.re\n"
            f"{ene_file}"
            "[lambdas]\n"
            f"{lam1:.12f} {1.0 - lam1:.12f}\n"
            f"{scale_sec}"
        )

    # 1. With steps=10, output=1 (nsteps-1 == 9 already printed), trailing step 10 line is suppressed.
    d_out1 = tmp_path / "out1"
    d_out1.mkdir()
    (d_out1 / "test.top").write_text(top_text)
    res_out1 = _run_qdyn(
        d_out1,
        neq_inp(steps=10, output=1, stepsize=1.0),
        top_src=d_out1 / "test.top",
        top_name="test.top",
        fep_text=fep_std,
    )
    rows_out1 = _parse_work_rows(res_out1.stdout)
    assert [r[0] for r in rows_out1] == list(range(10)), f"Expected steps 0..9 without trailing step 10, got {[r[0] for r in rows_out1]}"
    assert "At step 10, work accumulated was" not in res_out1.stdout

    # 2. With steps=10, output=4 (nsteps-1 == 9 was NOT printed), step 10 line IS printed with dlambda=0.
    d_out4 = tmp_path / "out4"
    d_out4.mkdir()
    (d_out4 / "test.top").write_text(top_text)
    res_out4 = _run_qdyn(
        d_out4,
        neq_inp(steps=10, output=4, stepsize=1.0),
        top_src=d_out4 / "test.top",
        top_name="test.top",
        fep_text=fep_std,
    )
    rows_out4 = _parse_work_rows(res_out4.stdout)
    assert [r[0] for r in rows_out4] == [0, 4, 8, 10]
    assert rows_out4[-1][3] == pytest.approx(0.0, abs=1e-15)
    assert rows_out4[-1][1] == pytest.approx(rows_out1[-1][1], abs=1e-12)

    # 3. Frozen geometry telescopes exactly to U(lam=0) - U(lam=1)
    d_frz = tmp_path / "frozen"
    d_eq0 = tmp_path / "eq0"
    d_eq1 = tmp_path / "eq1"
    for d, l1, sc in ((d_frz, 1.0, "sigmoidal"), (d_eq0, 1.0, ""), (d_eq1, 0.0, "")):
        d.mkdir()
        (d / "test.top").write_text(top_text)
        _run_qdyn(
            d,
            neq_inp(steps=10 if sc else 2, output=1, stepsize=0.0, lam1=l1, energy=0 if sc else 1, scaling=sc),
            top_src=d / "test.top",
            top_name="test.top",
            fep_text=fep_std,
        )
    rec0 = read_en_records(d_eq0 / "test.en", nstates=2)
    rec1 = read_en_records(d_eq1 / "test.en", nstates=2)
    expected_du = float(rec1["total"][0, 1] - rec0["total"][0, 0])
    res_frz = subprocess.run([str(QDYN), "md.inp"], cwd=d_frz, capture_output=True, text=True, timeout=60)
    assert res_frz.returncode == 0 and "terminated normally" in res_frz.stdout
    rows_frz = _parse_work_rows(res_frz.stdout)
    assert rows_frz[-1][0] == 9
    assert rows_frz[-1][1] == pytest.approx(expected_du, abs=1e-10)


# ---------------------------------------------------------------------------
# C9: CSVR RNG state persistence across .re restarts
# ---------------------------------------------------------------------------


def test_c9_csvr_rng_state_persists_across_restarts_and_legacy_re(tmp_path: Path):
    """CSVR RNG state persists in .re across restarts (omitted or matching seed) and loads legacy .re files cleanly."""
    # 20-step prefix producing mid.re with advanced Q_CSVR_1 trailer
    d_mid = tmp_path / "mid_20"
    _run_qdyn(
        d_mid,
        _ala_inp(steps=20, thermostat="csvr", random_seed=42, output=10, temp_stride=5, solvent_section="[solvent]\npolarization on\n"),
    )
    mid_re = d_mid / "final.re"

    # (a) Restart with random_seed OMITTED -> restores saved CSVR RNG state
    d_omit = tmp_path / "rst_omit_seed"
    res_omit = _run_qdyn(
        d_omit,
        _ala_inp(steps=20, thermostat="csvr", random_seed=None, restart_file="start.re", output=10, temp_stride=5, solvent_section="[solvent]\npolarization on\n"),
        restart_src=mid_re,
    )
    assert "Loaded CSVR RNG restart state" in res_omit.stdout

    # (b) Restart with matching explicit random_seed 42 -> restores the exact same saved CSVR RNG state
    d_same = tmp_path / "rst_same_seed"
    res_same = _run_qdyn(
        d_same,
        _ala_inp(steps=20, thermostat="csvr", random_seed=42, restart_file="start.re", output=10, temp_stride=5, solvent_section="[solvent]\npolarization on\n"),
        restart_src=mid_re,
    )
    assert "Loaded CSVR RNG restart state" in res_same.stdout
    assert _parse_temp_rows(res_omit.stdout, stride=5) == _parse_temp_rows(res_same.stdout, stride=5)
    assert (d_omit / "final.re").read_bytes() == (d_same / "final.re").read_bytes()

    # (c) Restart with DIFFERENT explicit random_seed 99 -> overrides and diverges
    d_diff = tmp_path / "rst_diff_seed"
    res_diff = _run_qdyn(
        d_diff,
        _ala_inp(steps=20, thermostat="csvr", random_seed=99, restart_file="start.re", output=10, temp_stride=5, solvent_section="[solvent]\npolarization on\n"),
        restart_src=mid_re,
    )
    assert "CSVR restart seed overridden" in res_diff.stdout
    assert _parse_temp_rows(res_diff.stdout, stride=5) != _parse_temp_rows(res_same.stdout, stride=5)
    assert (d_diff / "final.re").read_bytes() != (d_same / "final.re").read_bytes()

    # (d) Legacy .re without Q_CSVR_1 trailer loads cleanly and re-seeds to 42 (diverging from continued stream)
    legacy_re = tmp_path / "legacy.re"
    legacy_re.write_bytes(_strip_last_fortran_record(mid_re))
    d_leg = tmp_path / "rst_legacy"
    res_leg = _run_qdyn(
        d_leg,
        _ala_inp(steps=20, thermostat="csvr", random_seed=42, restart_file="start.re", output=10, temp_stride=5, solvent_section="[solvent]\npolarization on\n"),
        restart_src=legacy_re,
    )
    assert "Loaded CSVR RNG restart state" not in res_leg.stdout
    assert "Loaded polarization restraint data from restart file." in res_leg.stdout
    assert (d_leg / "final.re").read_bytes() != (d_same / "final.re").read_bytes()


# ---------------------------------------------------------------------------
# C14: excluded_thermostat always defaults to 'separate'
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("thermostat", ["berendsen", "csvr"])
def test_c14_excluded_thermostat_always_defaults_to_separate(tmp_path: Path, thermostat: str):
    """Omitted excluded_thermostat defaults to 'separate' even for Berendsen + SBC + stepsize > 2.0 fs."""
    d_eq = tmp_path / f"eq_{thermostat}"
    _run_qdyn(
        d_eq,
        _ala_inp(
            steps=20,
            stepsize=1.0,
            thermostat=thermostat,
            bath_coupling=50.0,
            hmr_mass=2.5,
            constrain_hydrogens="on",
        ),
    )
    res = _run_qdyn(
        tmp_path / f"excl_{thermostat}",
        _ala_inp(
            steps=10,
            stepsize=3.0,
            thermostat=thermostat,
            bath_coupling=50.0,
            hmr_mass=2.5,
            constrain_hydrogens="on",
            excluded_thermostat=None,
            restart_file="start.re",
        ),
        restart_src=d_eq / "final.re",
    )
    assert "Excluded atoms coupled to their own heat bath." in res.stdout
    assert "Excluded atoms are not coupled to a heat bath" not in res.stdout
    if thermostat == "berendsen":
        assert ">>> WARNING: excluded_thermostat separate with stepsize > 2.0 fs" in res.stdout


# ---------------------------------------------------------------------------
# C15: LINCS fixed 1.0d-4 fatal threshold
# ---------------------------------------------------------------------------


def test_c15_lincs_enforces_fixed_1e4_fatal_threshold(tmp_path: Path):
    """LINCS aborts at > 1.0d-4 residual even when user supplies a looser lincs_tol."""
    d_eq = tmp_path / "eq"
    _run_qdyn(
        d_eq,
        _ala_inp(steps=20, stepsize=1.0, constrain_hydrogens="on", constraint_algorithm="lincs settle"),
    )
    res_bad = _run_qdyn(
        tmp_path / "loose_tol",
        _ala_inp(
            steps=5,
            stepsize=1.0,
            constrain_hydrogens="on",
            constraint_algorithm="lincs settle",
            restart_file="start.re",
            extra_md="lincs_order 1\nlincs_iter 0\nlincs_max_iter 0\nlincs_tol 1.0e-1",
        ),
        restart_src=d_eq / "final.re",
        expect_ok=False,
    )
    out = res_bad.stdout + res_bad.stderr
    assert "LINCS maximum relative constraint error" in out


# ---------------------------------------------------------------------------
# C17: Configurable [solvent] polarization_window_steps
# ---------------------------------------------------------------------------


def test_c17_polarization_window_steps_configurable(tmp_path: Path):
    """[solvent] polarization_window_steps controls water polarization update interval and rejects invalid values."""
    # Default 100: 15 steps emits 0 polarization update headings
    res_def = _run_qdyn(
        tmp_path / "wpol_def",
        _ala_inp(steps=15, output=5, solvent_section="[solvent]\npolarization on\n"),
    )
    assert res_def.stdout.count("Water polarization restraint data") == 0

    # Custom 5: 12 steps emits at steps 5 and 10 (2 headings)
    res_5 = _run_qdyn(
        tmp_path / "wpol_5",
        _ala_inp(steps=12, output=5, solvent_section="[solvent]\npolarization on\npolarization_window_steps 5\n"),
    )
    assert res_5.stdout.count("Water polarization restraint data") == 2

    # Invalid values rejected
    for label, bad_val in [("zero", "0"), ("neg", "-5"), ("nonint", "abc")]:
        res_bad = _run_qdyn(
            tmp_path / f"wpol_bad_{label}",
            _ala_inp(steps=2, solvent_section=f"[solvent]\npolarization on\npolarization_window_steps {bad_val}\n"),
            expect_ok=False,
        )
        assert "polarization_window_steps" in (res_bad.stdout + res_bad.stderr)


# ---------------------------------------------------------------------------
# C26: Non-finite Upot/Ukin/Temp fail-fast & stepsize >= 4.0 HMR Q-atom warning
# ---------------------------------------------------------------------------


def test_c26_4fs_hmr_qatom_warning_and_nonfinite_abort(tmp_path: Path):
    """C26: 4.0 fs + hmr_qatoms off emits startup WARNING; non-finite energy aborts qdyn."""
    fep_q = (
        "[FEP]\n"
        "states 2\n"
        "[atoms]\n"
        "1 1\n2 2\n3 3\n"
        "[change_charges]\n"
        "1 -0.115 0.0\n2 -0.115 0.0\n3 0.115 0.0\n"
    )
    top_text = arithmetic_topology(BENZ_WAT_TOP)

    def benz_inp(*, stepsize: float, hmr_qatoms: str) -> str:
        return (
            "[MD]\n"
            "steps 2\n"
            f"stepsize {stepsize}\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "thermostat csvr\n"
            "random_seed 11\n"
            "bath_coupling 100.0\n"
            "hmr_mass 3.024\n"
            f"hmr_qatoms {hmr_qatoms}\n"
            "constrain_solvent on\n"
            "constrain_hydrogens on\n"
            "constraint_algorithm lincs settle\n"
            "lrf on\n"
            "[cut-offs]\n"
            "solute_solute 10.0\n"
            "solute_solvent 10.0\n"
            "solvent_solvent 10.0\n"
            "q_atom 99.0\n"
            "lrf 99.0\n"
            "[sphere]\n"
            "shell_radius 18\n"
            "shell_force 10\n"
            "[intervals]\n"
            "non_bond 10\n"
            "output 10\n"
            "[files]\n"
            "topology test.top\n"
            "fep test.fep\n"
            "final test.re\n"
            "[lambdas]\n"
            "0.5 0.5\n"
        )

    # 1a. 4.0 fs + hmr_qatoms off -> WARNING emitted
    d_warn = tmp_path / "hmr_4fs_off"
    d_warn.mkdir()
    (d_warn / "test.top").write_text(top_text)
    res_warn = _run_qdyn(
        d_warn,
        benz_inp(stepsize=4.0, hmr_qatoms="off"),
        top_src=d_warn / "test.top",
        top_name="test.top",
        fep_text=fep_q,
    )
    assert "WARNING: stepsize >= 4.0 fs" in res_warn.stdout
    assert "hmr_qatoms off" in res_warn.stdout

    # 1b. 3.0 fs + hmr_qatoms off -> no 4.0 fs warning
    d_3fs = tmp_path / "hmr_3fs_off"
    d_3fs.mkdir()
    (d_3fs / "test.top").write_text(top_text)
    res_3fs = _run_qdyn(
        d_3fs,
        benz_inp(stepsize=3.0, hmr_qatoms="off"),
        top_src=d_3fs / "test.top",
        top_name="test.top",
        fep_text=fep_q,
    )
    assert "WARNING: stepsize >= 4.0 fs" not in res_3fs.stdout

    # 1c. 4.0 fs + hmr_qatoms on -> no hmr_qatoms off warning
    d_on = tmp_path / "hmr_4fs_on"
    d_on.mkdir()
    (d_on / "test.top").write_text(top_text)
    res_on = _run_qdyn(
        d_on,
        benz_inp(stepsize=4.0, hmr_qatoms="on"),
        top_src=d_on / "test.top",
        top_name="test.top",
        fep_text=fep_q,
    )
    assert "WARNING: stepsize >= 4.0 fs" not in res_on.stdout

    # 2. Overlapping non-bonded atoms causing Inf/NaN energy must abort fast
    vac_lines = BENZ_VAC_TOP.read_text().splitlines()
    # Replace coordinates of atom 4 (index 3) with atom 1's coordinates so 1-4/NB distance = 0 -> NaN/Inf
    coord_start = next(i for i, ln in enumerate(vac_lines) if "Total no. of atoms" in ln) + 1
    # Coordinates are formatted as multiple floats per line (6 floats = 2 atoms per line)
    coord_tokens = []
    coord_end = coord_start
    while len(coord_tokens) < 12 * 3:
        coord_tokens.extend(vac_lines[coord_end].split())
        coord_end += 1
    # Atom 1 (idx 0) and Atom 4 (idx 3, para-carbon, non-bonded pair!) get identical coords
    coord_tokens[9:12] = coord_tokens[0:3]
    rebuilt_coords = []
    for k in range(0, len(coord_tokens), 6):
        rebuilt_coords.append(" ".join(f"{float(t):10.4f}" for t in coord_tokens[k : k + 6]))
    bad_top = "\n".join(vac_lines[:coord_start] + rebuilt_coords + vac_lines[coord_end:]) + "\n"
    d_nan = tmp_path / "nan_abort"
    d_nan.mkdir()
    (d_nan / "bad.top").write_text(bad_top)
    res_nan = _run_qdyn(
        d_nan,
        (
            "[MD]\n"
            "steps 2\n"
            "stepsize 1.0\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "bath_coupling 10.0\n"
            "random_seed 1\n"
            "[cut-offs]\n"
            "solute_solute 10.0\n"
            "[intervals]\n"
            "non_bond 10\n"
            "output 1\n"
            "[files]\n"
            "topology bad.top\n"
            "final final.re\n"
        ),
        top_src=d_nan / "bad.top",
        top_name="bad.top",
        expect_ok=False,
    )
    out_nan = res_nan.stdout + res_nan.stderr
    assert "Non-finite" in out_nan, out_nan[-1500:]


def test_mpi_c9_c17_parity(tmp_path: Path):
    """MPI qdynp preserves C9 CSVR restart continuation and C17 polarization_window_steps."""
    if not (QDYNP.is_file() and shutil.which("mpirun")):
        pytest.skip("qdynp or mpirun not available")

    # 20-step serial CSVR prefix
    d_mid = tmp_path / "mid"
    _run_qdyn(
        d_mid,
        _ala_inp(steps=20, thermostat="csvr", random_seed=42, output=10, temp_stride=10, solvent_section="[solvent]\npolarization on\npolarization_window_steps 5\n"),
    )
    # 20-step serial vs 2-rank MPI restart with omitted random_seed
    d_ser = tmp_path / "ser_rst"
    d_mpi = tmp_path / "mpi_rst"
    inp_rst = _ala_inp(steps=12, thermostat="csvr", random_seed=None, restart_file="start.re", output=5, temp_stride=5, solvent_section="[solvent]\npolarization on\npolarization_window_steps 5\n")
    res_ser = _run_qdyn(d_ser, inp_rst, restart_src=d_mid / "final.re", mpi_ranks=1)
    res_mpi = _run_qdyn(d_mpi, inp_rst, restart_src=d_mid / "final.re", mpi_ranks=2)
    assert "Loaded CSVR RNG restart state" in res_mpi.stdout
    assert res_mpi.stdout.count("Water polarization restraint data") == 2
    assert _parse_temp_rows(res_mpi.stdout, stride=5) == _parse_temp_rows(res_ser.stdout, stride=5)
    # Trailing Q_CSVR_1 record must be byte-identical between serial and MPI, and coords within FP summation tolerance
    def _split_records(path: Path) -> list[bytes]:
        raw = path.read_bytes()
        recs, pos = [], 0
        while pos < len(raw):
            (n,) = struct.unpack("<i", raw[pos : pos + 4])
            recs.append(raw[pos + 4 : pos + 4 + n])
            pos += 4 + n + 4
        return recs

    recs_ser = _split_records(d_ser / "final.re")
    recs_mpi = _split_records(d_mpi / "final.re")
    assert len(recs_ser) == len(recs_mpi) == 4
    assert recs_mpi[-1].startswith(b"Q_CSVR_1")
    assert recs_mpi[-1] == recs_ser[-1]
    nat3_s, *x_ser = struct.unpack("<i" + "d" * ((len(recs_ser[0]) - 4) // 8), recs_ser[0])
    nat3_m, *x_mpi = struct.unpack("<i" + "d" * ((len(recs_mpi[0]) - 4) // 8), recs_mpi[0])
    assert nat3_s == nat3_m
    assert max(abs(a - b) for a, b in zip(x_ser, x_mpi)) < 1e-10
