"""Acceptance and regression tests for the CSVR thermostat (WP6/F2) and WP7 physics fixes.

Covers:
  - WP6 / F2: Bussi-Donadio-Parrinello CSVR thermostat (`[MD] thermostat csvr`):
      * Case-insensitive parsing & rejection of unknown values.
      * Default `berendsen` bit-identicality vs explicit `thermostat berendsen`.
      * Determinism per `random_seed` (both Maxwell start and restart runs) and
        divergence across different seeds.
      * Exact canonical chi^2(N_dof) kinetic energy distribution (KS p > 0.05)
        for solute, solvent, excluded, and combined free groups.
      * Stability at 3.0 fs HMR with `excluded_thermostat separate` (default under CSVR).
  - WP7 / F5: Per-state Born self-energy threads topology `coulomb_constant`.
  - WP7 / F6: Legacy `[lambda_scaling]` v2 FP64 schedule & full `0..nsteps-1` work integral.
  - WP7 / F7: Excluded solvent atoms & constraints subtracted from `Ndegfree_solvent`
              across SETTLE, SHAKE, and LINCS.
  - WP7 / F10: `nqshake > 0` rejected cleanly with `[foreign_lambdas]`, `[lambda_scaling]`,
               and `[neq_abfe]`.
"""

import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional, Tuple

import pytest

try:
    from scipy import stats as scipy_stats
except ImportError:  # pragma: no cover - fallback when scipy is absent
    scipy_stats = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDYN = Path(os.environ.get("QDYN", PROJECT_ROOT / "src" / "q6" / "qdyn"))
ALA_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
BENZ_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-water.top"
TARGET_K = 298.0

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN)",
    ),
]


def _gammp(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x) for chi^2 CDF fallback."""
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - gln)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return 1.0 - math.exp(-x + a * math.log(x) - gln) * h


def _ks_chi2_test(temps: List[float], target_k: float, ndof: int) -> Tuple[float, float]:
    """One-sample KS test of (ndof * T / target_k) against chi^2(ndof)."""
    scaled = [ndof * t / target_k for t in temps]
    if scipy_stats is not None:
        res = scipy_stats.kstest(scaled, "chi2", args=(ndof,))
        return float(res.statistic), float(res.pvalue)

    vals = sorted(scaled)
    n = len(vals)
    d_max = 0.0
    half_ndof = 0.5 * ndof
    for idx, x in enumerate(vals):
        cdf = _gammp(half_ndof, 0.5 * x)
        d_max = max(d_max, (idx + 1) / n - cdf, cdf - idx / n)
    en = math.sqrt(n)
    lam = (en + 0.12 + 0.11 / en) * d_max
    p_val = 0.0
    for k in range(1, 100):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * lam) ** 2)
        p_val += term
        if abs(term) < 1e-12:
            break
    return d_max, max(0.0, min(1.0, p_val))


def _parse_uniform_temps(
    log: str, stride: int, burn_in_step: int = 0
) -> List[Dict[str, Optional[float]]]:
    """Parse uniform-stride temperature lines (step % stride == 0).

    Excludes threshold-triggered (>2% jump) prints which otherwise bias tail
    statistics when testing canonical distributions.
    """
    pat = re.compile(
        r"Temperature at step\s+(\d+):\s+T_tot=\s*([-\d.]+)\s+T_free=\s*([-\d.]+)\n"
        r"(?:\s+T_free_solute=\s*([-\d.]+)\s+T_free_solvent=\s*([-\d.]+)\n)?"
        r"(?:\s+T_excl=\s*([-\d.]+)\n)?"
    )
    records: List[Dict[str, Optional[float]]] = []
    for m in pat.finditer(log):
        step = int(m.group(1))
        if step > burn_in_step and step % stride == 0:
            records.append(
                {
                    "step": float(step),
                    "T_tot": float(m.group(2)),
                    "T_free": float(m.group(3)),
                    "T_sol": float(m.group(4)) if m.group(4) is not None else None,
                    "T_wat": float(m.group(5)) if m.group(5) is not None else None,
                    "T_excl": float(m.group(6)) if m.group(6) is not None else None,
                }
            )
    return records


def _run_qdyn(
    workdir: Path,
    top: Path,
    inp_text: str,
    expect_ok: bool = True,
    timeout: int = 180,
) -> str:
    workdir.mkdir(parents=True, exist_ok=True)
    if not (workdir / top.name).exists():
        shutil.copy(top, workdir / top.name)
    (workdir / "md.inp").write_text(inp_text)
    res = subprocess.run(
        [str(QDYN), "md.inp"],
        cwd=workdir,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    log = res.stdout + res.stderr
    if expect_ok:
        assert "terminated normally" in log, log[-2500:]
    else:
        assert "terminated normally" not in log
    return log


def _ala_inp(
    steps: int,
    stepsize: float = 1.0,
    bath_coupling: float = 10.0,
    random_seed: int = 971,
    separate_scaling: str = "on",
    thermostat: Optional[str] = None,
    excluded_thermostat: Optional[str] = None,
    hmr_mass: float = 0.0,
    non_bond: int = 10,
    cutoff: int = 10,
    temp_stride: int = 50,
    output_stride: int = 5000,
    use_constrain_keys: bool = True,
    constrain_hydrogens: str = "off",
    constraint_algorithm: Optional[str] = None,
    restart_file: Optional[str] = None,
    top_name: str = "ala_wat.top",
) -> str:
    md_lines = [
        "[MD]",
        f"steps                     {steps}",
        f"stepsize                  {stepsize}",
        f"temperature               {TARGET_K}",
        f"bath_coupling             {bath_coupling}",
        f"random_seed               {random_seed}",
    ]
    if restart_file is None:
        md_lines.append(f"initial_temperature       {TARGET_K}")
    md_lines.append(f"separate_scaling          {separate_scaling}")
    if thermostat is not None:
        md_lines.append(f"thermostat                {thermostat}")
    if excluded_thermostat is not None:
        md_lines.append(f"excluded_thermostat       {excluded_thermostat}")
    if hmr_mass > 0.0:
        md_lines.append(f"hmr_mass                  {hmr_mass}")
    if use_constrain_keys:
        md_lines.append("constrain_solvent         on")
        md_lines.append(f"constrain_hydrogens       {constrain_hydrogens}")
        if constraint_algorithm is not None:
            md_lines.append(f"constraint_algorithm      {constraint_algorithm}")
    else:
        md_lines.append("shake_solvent             on")
        md_lines.append(f"shake_hydrogens           {constrain_hydrogens}")

    files_lines = [
        "[files]",
        f"topology                  {top_name}",
    ]
    if restart_file is not None:
        files_lines.append(f"restart                   {restart_file}")
    files_lines.append("final                     final.re")

    return (
        "\n".join(md_lines)
        + f"""

[cut_offs]
solute_solute             {cutoff}
solute_solvent            {cutoff}
solvent_solvent           {cutoff}
q_atom                    99
lrf                       99

[intervals]
non_bond                  {non_bond}
output                    {output_stride}
temperature               {temp_stride}
energy                    0
trajectory                0

"""
        + "\n".join(files_lines)
        + "\n"
    )


# ---------------------------------------------------------------------------
# WP6 / F2: CSVR thermostat tests
# ---------------------------------------------------------------------------


def test_csvr_invalid_thermostat_rejected(tmp_path):
    log = _run_qdyn(
        tmp_path / "invalid",
        ALA_TOP,
        _ala_inp(steps=10, thermostat="bogus"),
        expect_ok=False,
    )
    assert "thermostat must be berendsen or csvr" in log


def test_berendsen_default_matches_explicit_bit_identical(tmp_path):
    d_default = tmp_path / "berendsen_default"
    d_explicit = tmp_path / "berendsen_explicit"
    d_mixedcase = tmp_path / "berendsen_mixed"

    log_def = _run_qdyn(d_default, ALA_TOP, _ala_inp(steps=200, thermostat=None, temp_stride=20, output_stride=100))
    log_exp = _run_qdyn(d_explicit, ALA_TOP, _ala_inp(steps=200, thermostat="berendsen", temp_stride=20, output_stride=100))
    log_mix = _run_qdyn(d_mixedcase, ALA_TOP, _ala_inp(steps=200, thermostat="Berendsen", temp_stride=20, output_stride=100))

    assert "Thermostat          = Berendsen" in log_def
    assert _parse_uniform_temps(log_def, 20) == _parse_uniform_temps(log_exp, 20)
    assert _parse_uniform_temps(log_def, 20) == _parse_uniform_temps(log_mix, 20)
    assert (d_default / "final.re").read_bytes() == (d_explicit / "final.re").read_bytes()
    assert (d_default / "final.re").read_bytes() == (d_mixedcase / "final.re").read_bytes()


def test_csvr_deterministic_per_random_seed(tmp_path):
    # (a) Fresh Maxwell starts: same seed => bit-identical, different seed => distinct.
    d1 = tmp_path / "csvr_seed1_a"
    d2 = tmp_path / "csvr_seed1_b"
    d3 = tmp_path / "csvr_seed2"

    log1 = _run_qdyn(d1, ALA_TOP, _ala_inp(steps=300, thermostat="csvr", random_seed=12345, temp_stride=20, output_stride=100))
    log2 = _run_qdyn(d2, ALA_TOP, _ala_inp(steps=300, thermostat="CSVR", random_seed=12345, temp_stride=20, output_stride=100))
    log3 = _run_qdyn(d3, ALA_TOP, _ala_inp(steps=300, thermostat="csvr", random_seed=54321, temp_stride=20, output_stride=100))

    assert "Thermostat          = CSVR (Bussi-Donadio-Parrinello)" in log1
    assert "CSVR RNG seed       =     12345" in log1
    t1 = _parse_uniform_temps(log1, 20)
    t2 = _parse_uniform_temps(log2, 20)
    t3 = _parse_uniform_temps(log3, 20)
    assert t1 == t2
    assert t1 != t3
    assert (d1 / "final.re").read_bytes() == (d2 / "final.re").read_bytes()
    assert (d1 / "final.re").read_bytes() != (d3 / "final.re").read_bytes()

    # (b) Restart runs (no initial_temperature): csvr_seed must still follow random_seed!
    r1 = tmp_path / "csvr_restart_seed1_a"
    r2 = tmp_path / "csvr_restart_seed1_b"
    r3 = tmp_path / "csvr_restart_seed2"
    for rdir in (r1, r2, r3):
        rdir.mkdir()
        shutil.copy(d1 / "final.re", rdir / "init.re")

    rl1 = _run_qdyn(r1, ALA_TOP, _ala_inp(steps=200, thermostat="csvr", random_seed=777, temp_stride=20, output_stride=100, restart_file="init.re"))
    rl2 = _run_qdyn(r2, ALA_TOP, _ala_inp(steps=200, thermostat="csvr", random_seed=777, temp_stride=20, output_stride=100, restart_file="init.re"))
    rl3 = _run_qdyn(r3, ALA_TOP, _ala_inp(steps=200, thermostat="csvr", random_seed=888, temp_stride=20, output_stride=100, restart_file="init.re"))

    assert _parse_uniform_temps(rl1, 20) == _parse_uniform_temps(rl2, 20)
    assert _parse_uniform_temps(rl1, 20) != _parse_uniform_temps(rl3, 20)
    assert (r1 / "final.re").read_bytes() == (r2 / "final.re").read_bytes()
    assert (r1 / "final.re").read_bytes() != (r3 / "final.re").read_bytes()


def test_csvr_chi2_kinetic_energy_distribution_separate_scaling(tmp_path):
    log = _run_qdyn(
        tmp_path / "csvr_chi2_sep",
        ALA_TOP,
        _ala_inp(
            steps=25000,
            stepsize=1.0,
            bath_coupling=10.0,
            random_seed=12345,
            separate_scaling="on",
            thermostat="csvr",
            non_bond=10,
            temp_stride=50,
            output_stride=10000,
            use_constrain_keys=True,
            constrain_hydrogens="off",
        ),
    )
    m_c = re.search(
        r"Constraints by solver: LINCS =\s*(\d+), SETTLE =\s*(\d+), SHAKE =\s*(\d+)",
        log,
    )
    assert m_c is not None
    nwat = int(m_c.group(2)) // 3
    recs = _parse_uniform_temps(log, stride=50, burn_in_step=5000)
    assert len(recs) >= 350

    t_sol = [r["T_sol"] for r in recs if r["T_sol"] is not None]
    t_wat = [r["T_wat"] for r in recs if r["T_wat"] is not None]
    t_exc = [r["T_excl"] for r in recs if r["T_excl"] is not None]

    # ala_wat.top: 80 solute atoms (48 free, 32 excluded), 0 solute constraints
    # when constrain_hydrogens is off; nwat SETTLE waters => 6*nwat DOF.
    groups = [
        ("solute", t_sol, 3 * 48),
        ("solvent", t_wat, 6 * nwat),
        ("excluded", t_exc, 3 * 32),
    ]
    for name, vals, ndof in groups:
        d_stat, p_val = _ks_chi2_test(vals, TARGET_K, ndof)
        expected_sd = TARGET_K * math.sqrt(2.0 / ndof)
        assert p_val > 0.05, (
            f"CSVR {name} failed chi2({ndof}) KS test: "
            f"mean={mean(vals):.2f}, sd={stdev(vals):.2f} (expected {expected_sd:.2f}), "
            f"D={d_stat:.4f}, p={p_val:.4f}"
        )


def test_csvr_chi2_kinetic_energy_distribution_combined_free(tmp_path):
    # Use cutoff=99 and dt=0.5 fs so neither unshifted cutoff heating nor the
    # O(dt^2) leap-frog shadow-temperature shift biases mean T_free on 2796 DOF.
    log = _run_qdyn(
        tmp_path / "csvr_chi2_combined",
        ALA_TOP,
        _ala_inp(
            steps=20000,
            stepsize=0.5,
            bath_coupling=10.0,
            random_seed=2026,
            separate_scaling="off",
            thermostat="csvr",
            non_bond=25,
            cutoff=99,
            temp_stride=50,
            output_stride=10000,
            use_constrain_keys=True,
            constrain_hydrogens="off",
        ),
    )
    m_c = re.search(
        r"Constraints by solver: LINCS =\s*(\d+), SETTLE =\s*(\d+), SHAKE =\s*(\d+)",
        log,
    )
    assert m_c is not None
    nwat = int(m_c.group(2)) // 3
    recs = _parse_uniform_temps(log, stride=50, burn_in_step=4000)
    assert len(recs) >= 300

    t_free = [r["T_free"] for r in recs if r["T_free"] is not None]
    ndof_free = 3 * 48 + 6 * nwat
    d_stat, p_val = _ks_chi2_test(t_free, TARGET_K, ndof_free)
    assert p_val > 0.05, (
        f"CSVR combined free group failed chi2({ndof_free}) KS test: "
        f"mean={mean(t_free):.2f}, sd={stdev(t_free):.2f}, D={d_stat:.4f}, p={p_val:.4f}"
    )


def test_csvr_3fs_hmr_excluded_separate_default_and_stable(tmp_path):
    log = _run_qdyn(
        tmp_path / "csvr_3fs_hmr",
        ALA_TOP,
        _ala_inp(
            steps=5000,
            stepsize=3.0,
            bath_coupling=50.0,
            random_seed=971,
            separate_scaling="on",
            thermostat="csvr",
            excluded_thermostat=None,  # must default to 'separate' cleanly under CSVR
            hmr_mass=2.5,
            non_bond=16,
            temp_stride=25,
            output_stride=1000,
            use_constrain_keys=False,
            constrain_hydrogens="on",
        ),
    )
    assert "Excluded atoms coupled to their own heat bath." in log
    assert ">>> WARNING: excluded_thermostat" not in log
    assert "parametric resonance" not in log

    recs = _parse_uniform_temps(log, stride=25, burn_in_step=500)
    t_excl = [r["T_excl"] for r in recs if r["T_excl"] is not None]
    t_sol = [r["T_sol"] for r in recs if r["T_sol"] is not None]
    t_wat = [r["T_wat"] for r in recs if r["T_wat"] is not None]
    assert len(t_excl) >= 150
    assert abs(mean(t_excl) - TARGET_K) < 25.0
    assert max(t_excl) < 2.0 * TARGET_K
    assert abs(mean(t_sol) - TARGET_K) < 25.0
    assert abs(mean(t_wat) - TARGET_K) < 15.0


# ---------------------------------------------------------------------------
# WP7: F5, F6, F7, F10 acceptance tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,use_constrain_keys,constraint_algorithm",
    [
        ("settle", True, None),
        ("shake", False, None),
        ("lincs", True, "lincs lincs"),
    ],
)
def test_f7_excluded_solvent_dof_accounting(
    tmp_path, label, use_constrain_keys, constraint_algorithm
):
    """Waters marked excluded must not inflate Ndegfree_solvent."""
    top_text = ALA_TOP.read_text()
    m_hdr = re.search(r"([ \t]*32[ \t]+0[ \t]*=[^\n]*\n)(.*)$", top_text, re.S)
    assert m_hdr is not None
    bits = re.sub(r"\s+", "", m_hdr.group(2))
    n_flip = 180  # 60 excluded water molecules
    assert bits[-n_flip:] == "F" * n_flip
    new_bits = bits[:-n_flip] + "T" * n_flip
    wrapped = "\n".join(new_bits[i : i + 80] for i in range(0, len(new_bits), 80)) + "\n"
    new_hdr = (
        f"{32 + n_flip:8d}{n_flip // 3:8d}"
        " = No. of excluded atoms (incl. water), no. of excluded waters\n"
    )
    syn_top = tmp_path / f"ala_wat_exclwat_{label}.top"
    syn_top.write_text(top_text[: m_hdr.start()] + new_hdr + wrapped)

    log = _run_qdyn(
        tmp_path / f"f7_{label}",
        syn_top,
        _ala_inp(
            steps=3000,
            stepsize=1.0,
            bath_coupling=20.0,
            random_seed=971,
            separate_scaling="on",
            thermostat="csvr",
            non_bond=25,
            temp_stride=20,
            output_stride=1000,
            use_constrain_keys=use_constrain_keys,
            constrain_hydrogens="off",
            constraint_algorithm=constraint_algorithm,
            top_name=syn_top.name,
        ),
    )
    recs = _parse_uniform_temps(log, stride=20, burn_in_step=500)
    t_sol = [r["T_sol"] for r in recs if r["T_sol"] is not None]
    t_wat = [r["T_wat"] for r in recs if r["T_wat"] is not None]
    t_exc = [r["T_excl"] for r in recs if r["T_excl"] is not None]
    assert len(t_wat) >= 100
    assert abs(mean(t_wat) - TARGET_K) < 12.0, f"{label}: T_free_solvent={mean(t_wat):.2f}"
    assert abs(mean(t_sol) - TARGET_K) < 20.0, f"{label}: T_free_solute={mean(t_sol):.2f}"
    assert abs(mean(t_exc) - TARGET_K) < 20.0, f"{label}: T_excl={mean(t_exc):.2f}"


def test_f5_born_uses_topology_coulomb_constant(tmp_path):
    """init_perstate_born must thread the topology coulomb_constant into born_C."""
    base_text = BENZ_TOP.read_text()
    # Replace the topology coulomb_constant (el14_scale, coulomb_constant line)
    m = re.search(r"(^\s*[\d.]+\s+)([\d.]+)(\s*=\s*1-4.*coulomb.*$)", base_text, re.M | re.I)
    if m is None:
        # benzene-water.top may store only el14_scale; check exact header line
        m = re.search(r"(^\s*0\.50000\s+)([\d.]+)(.*)$", base_text, re.M)
    assert m is not None, "Could not locate coulomb_constant line in benzene-water.top"

    fep_text = """\
[FEP]
states 2
[atoms]
1 1
2 2
[change_charges]
1 -0.115 -0.615
2 -0.115 -0.615
"""
    coeffs = {}
    for label, ke_val in [("ke332", 332.0000), ("ke340", 340.0000)]:
        wdir = tmp_path / label
        wdir.mkdir()
        mod_top = wdir / "mod.top"
        mod_top.write_text(
            base_text[: m.start()]
            + f"{m.group(1)}{ke_val:9.4f}{m.group(3)}"
            + base_text[m.end() :]
        )
        (wdir / "test.fep").write_text(fep_text)
        inp = """\
[MD]
steps                     2
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               1
initial_temperature       298.0
constrain_solvent         on
constrain_hydrogens       off

[cut_offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[solvent]
polarization              on
charge_correction         off
polarization_adaptation   off
polarization_zero_offsets on
perstate_born_correction  on
born_dielectric           80.0

[intervals]
non_bond                  25
output                    2
temperature               0
energy                    0
trajectory                0

[files]
topology                  mod.top
fep                       test.fep
final                     final.re

[lambdas]
1.0 0.0
"""
        log = _run_qdyn(wdir, mod_top, inp)
        radius = float(re.search(r"Born solvent radius\s*=\s*([\d.]+)", log)[1])
        ke_logged = float(re.search(r"Born Coulomb constant\s*=\s*([\d.]+)", log)[1])
        coeff = float(re.search(r"Born coefficient\s*=\s*([\d.]+)", log)[1])
        assert abs(ke_logged - ke_val) < 1e-3
        expected = ke_val * (1.0 - 1.0 / 80.0) / (2.0 * radius)
        assert abs(coeff - expected) < 1e-3
        coeffs[label] = coeff

    assert abs(coeffs["ke340"] / coeffs["ke332"] - (340.0 / 332.0)) < 1e-4


def test_f6_lambda_scaling_fp64_and_full_work_integral(tmp_path):
    """Legacy [lambda_scaling] logs v2 FP64 note and integrates all steps 0..nsteps-1."""
    wdir = tmp_path / "f6_neq"
    wdir.mkdir()
    (wdir / "test.fep").write_text(
        """\
[FEP]
states 2
[atoms]
1 1
2 2
[change_charges]
1 -0.115 0.0
2 -0.115 0.0
"""
    )
    inp = """\
[MD]
steps                     20
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               1
initial_temperature       298.0
constrain_solvent         on
constrain_hydrogens       off

[lambda_scaling]
scaling_parameter         linear

[cut_offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[intervals]
non_bond                  25
output                    20
temperature               0
energy                    0
trajectory                0

[files]
topology                  benzene-water.top
fep                       test.fep
final                     final.re

[lambdas]
1.0 0.0
"""
    log = _run_qdyn(wdir, BENZ_TOP, inp)
    assert "NEQ lambda_scaling v2: FP64 schedule, full work integral over steps 0..nsteps-1" in log


@pytest.mark.parametrize(
    "label,mode_section,fep_extra,ene_interval,ene_file",
    [
        (
            "foreign_lambdas",
            "[foreign_lambdas]\n0.0\n0.5\n1.0\n",
            "softcore_method beutler\nsoftcore_use_max_potential off\n",
            10,
            "energy                    test.en\n",
        ),
        ("lambda_scaling", "[lambda_scaling]\nscaling_parameter sigmoidal\n", "", 0, ""),
        (
            "neq_abfe",
            (
                "[neq_abfe]\n"
                "direction                 forward\n"
                "work_file                 neq.work\n"
                "work_interval             1\n"
                "restr_schedule            0.0 0.0 0.0 1.0\n"
                "elec_schedule             1.0 0.0 0.0 1.0\n"
                "vdw_schedule              1.0 1.0 0.0 1.0\n"
            ),
            "",
            0,
            "",
        ),
    ],
)
def test_f10_nqshake_rejected_with_foreign_lambda_or_neq(
    tmp_path, label, mode_section, fep_extra, ene_interval, ene_file
):
    """[shake_constraints] (nqshake > 0) must fail cleanly with foreign_lambdas or NEQ."""
    wdir = tmp_path / f"f10_{label}"
    wdir.mkdir()
    (wdir / "test.fep").write_text(
        f"""\
[FEP]
states 2
{fep_extra}[atoms]
1 1
2 2
[shake_constraints]
1 2 1.39 1.45
"""
    )
    inp = f"""\
[MD]
steps                     10
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               1
initial_temperature       298.0
constrain_solvent         on
constrain_hydrogens       off

{mode_section}
[cut_offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[intervals]
non_bond                  25
output                    10
temperature               0
energy                    {ene_interval}
trajectory                0

[files]
topology                  benzene-water.top
fep                       test.fep
{ene_file}final                     final.re

[lambdas]
1.0 0.0
"""
    log = _run_qdyn(wdir, BENZ_TOP, inp, expect_ok=False)
    assert "nqshake > 0" in log
    assert "not supported with [foreign_lambdas] or NEQ switching" in log
