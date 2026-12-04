"""Unit and integration tests for WP-11 file-based HREX prototype."""

from __future__ import annotations

import json
import logging
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from QligFEP.estimators import bar_many, load_replicate_windows, read_en  # noqa: E402
from QligFEP.pipeline.hrex_driver import (  # noqa: E402
    HREXConfig,
    compute_metropolis_delta,
    count_round_trips,
    derive_segment_seed,
    detect_nonlinear_fep,
    discover_window_inputs,
    expected_en_records,
    extract_final_en_energy,
    measure_startup_overhead,
    metropolis_accept,
    neighbour_pairs,
    prepare_segment_input,
    probe_final_restart_energy,
    recommend_segment_steps,
    run_hrex,
    swap_restart_files,
)
from QligFEP.qabfe.restraint_math import KB_KCAL  # noqa: E402
from QligFEP.templates.md_template import (  # noqa: E402
    MDParameters,
    derive_window_seed,
    render_md_input,
)

QDYN = PROJECT_ROOT / "src" / "q6" / "qdyn"
RUN_HREX_SH = PROJECT_ROOT / "src" / "QligFEP" / "INPUTS" / "run_hrex.sh"
BENZ_WATER_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-water.top"
BENZ_VAC_TOP = PROJECT_ROOT / "test" / "data" / "topology" / "benzene-vacuum.top"
BENZ_FEP = PROJECT_ROOT / "test" / "data" / "inputs" / "FEP_benzene.fep"

MILD_BENZ_FEP = """[FEP]
states 2

[atoms]
1    1
2    2
3    3
4    4
5    5
6    6
7    7
8    8
9    9
10   10
11   11
12   12

[atom_types]
C     1059.13     23.67      0.0        0.0       748.92    16.74     12.0110
H       69.58        4.91    0.0        0.0        49.20     3.47      1.0080

[change_charges]
1       -0.1150     0.2850
2       -0.1150    -0.2150
3       -0.1150    -0.2150
4       -0.1150    -0.1150
5       -0.1150    -0.1150
6       -0.1150    -0.1150
7        0.1150     0.2150
8        0.1150     0.1150
9        0.1150     0.1150
10       0.1150     0.1150
11       0.1150     0.1150
12       0.1150     0.1150

[change_atoms]
1        C          C
2        C          C
3        C          C
4        C          C
5        C          C
6        C          C
7        H          H
8        H          H
9        H          H
10       H          H
11       H          H
12       H          H
"""


def _write_mock_en(path: Path, lambdas: list[float], eqtot_rows: list[list[float]]) -> None:
    """Write a Q6 Fortran-unformatted binary .en file matching estimators.read_en."""
    buf = bytearray()
    for row in eqtot_rows:
        for state_idx, (lm, val) in enumerate(zip(lambdas, row), start=1):
            payload = struct.pack("<i15d", state_idx, float(lm), float(val), *([0.0] * 13))
            marker = struct.pack("<i", len(payload))
            buf.extend(marker)
            buf.extend(payload)
            buf.extend(marker)
    path.write_bytes(bytes(buf))


def _bar_with_block_sem(
    lams: np.ndarray, e_list: list[np.ndarray], temperature: float, n_blocks: int = 4
) -> tuple[float, float]:
    beta = 1.0 / (KB_KCAL * temperature)
    pairs = []
    for idx in range(len(lams) - 1):
        dl = lams[idx + 1] - lams[idx]
        pairs.append((e_list[idx] @ (-dl), e_list[idx + 1] @ (-dl)))
    total_df = float(bar_many(pairs, beta).sum())
    min_len = min(arr.shape[0] for arr in e_list)
    blk = max(10, min_len // n_blocks)
    blk_dfs = []
    for b in range(n_blocks):
        s0, s1 = b * blk, (b + 1) * blk
        if s1 > min_len:
            break
        bpairs = []
        for idx in range(len(lams) - 1):
            dl = lams[idx + 1] - lams[idx]
            bpairs.append((e_list[idx][s0:s1] @ (-dl), e_list[idx + 1][s0:s1] @ (-dl)))
        blk_dfs.append(float(bar_many(bpairs, beta).sum()))
    sem = float(np.std(blk_dfs, ddof=1) / math.sqrt(len(blk_dfs))) if len(blk_dfs) > 1 else 0.0
    return total_df, sem


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_metropolis_delta_and_symmetry():
    temp = 300.0
    beta = 1.0 / (KB_KCAL * temp)
    lam_i = np.array([0.8, 0.2])
    lam_j = np.array([0.6, 0.4])
    eq_i = np.array([-10.25, -14.75])  # dE_i = E2 - E1 = -4.50
    eq_j = np.array([-11.00, -17.20])  # dE_j = E2 - E1 = -6.20

    delta_ij = compute_metropolis_delta(lam_i, eq_i, lam_j, eq_j, temp)
    delta_ji = compute_metropolis_delta(lam_j, eq_j, lam_i, eq_i, temp)
    expected = beta * (0.2 - 0.4) * ((-6.20) - (-4.50))
    assert math.isclose(delta_ij, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(delta_ij, delta_ji, rel_tol=1e-12, abs_tol=1e-12)

    rng = np.random.default_rng(123)
    acc_down, p_down = metropolis_accept(-1.25, rng)
    assert acc_down is True and p_down == 1.0
    acc_huge, p_huge = metropolis_accept(1e5, rng)
    assert acc_huge is False and p_huge == 0.0


def test_neighbour_pairs_even_odd_alternation():
    assert neighbour_pairs(6, parity=0) == [(0, 1), (2, 3), (4, 5)]
    assert neighbour_pairs(6, parity=1) == [(1, 2), (3, 4)]
    assert neighbour_pairs(5, parity=0) == [(0, 1), (2, 3)]
    assert neighbour_pairs(5, parity=1) == [(1, 2), (3, 4)]
    assert neighbour_pairs(1, parity=0) == []


def test_derive_segment_seed_deterministic_and_distinct():
    seeds = {
        derive_segment_seed(rep, seg, win, base_seed=42)
        for rep in range(1, 4)
        for seg in range(10)
        for win in range(8)
    }
    assert len(seeds) == 3 * 10 * 8
    assert all(1 <= s <= 2147483646 for s in seeds)
    assert derive_segment_seed(2, 5, 3, base_seed=42) == derive_segment_seed(2, 5, 3, base_seed=42)


def test_round_trip_counting():
    assert count_round_trips([0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0], n_windows=4) == (4, 2)
    assert count_round_trips([3, 2, 1, 0, 1, 2, 3], n_windows=4) == (2, 1)
    assert count_round_trips([1, 2, 3, 2, 1, 0], n_windows=4) == (1, 0)
    assert count_round_trips([1, 2, 1, 2], n_windows=4) == (0, 0)


def test_swap_restart_files_atomic(tmp_path: Path):
    a = tmp_path / "a.re"
    b = tmp_path / "b.re"
    payload_a = b"RESTART_WINDOW_A_BINARY_DATA"
    payload_b = b"RESTART_WINDOW_B_BINARY_DATA"
    a.write_bytes(payload_a)
    b.write_bytes(payload_b)
    swap_restart_files(a, b)
    assert a.read_bytes() == payload_b
    assert b.read_bytes() == payload_a


def test_prepare_segment_input_and_md_template_energy_final():
    p_default = MDParameters(
        steps=500,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        interval_energy=10,
    )
    assert "energy_final" not in render_md_input(
        p_default, "0.500", "0.500", None, "md.re", energy_file="md.en"
    )

    p_ef = MDParameters(
        steps=500,
        stepsize=3.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        interval_energy=10,
        energy_final=True,
    )
    base_txt = render_md_input(p_ef, "0.750", "0.250", None, "md.re", energy_file="md.en", is_eq1=True)
    assert "energy_final              on" in base_txt

    seg_txt = prepare_segment_input(
        base_txt,
        steps=500,
        seed=98765,
        temperature=300.0,
        thermostat="csvr",
        tau_t=100.0,
        energy_interval=10,
        energy_final=True,
        restart_file="current.re",
        final_file="seg_0001.re",
        energy_file="seg_0001.en",
    )
    assert "thermostat                csvr" in seg_txt
    assert "bath_coupling             100" in seg_txt
    assert "random_seed               98765" in seg_txt
    assert "excluded_thermostat       separate" in seg_txt
    assert "initial_temperature" not in seg_txt
    assert "energy_final              on" in seg_txt
    assert "restart                   current.re" in seg_txt


def test_extract_final_en_energy_binary_mock_and_fallback(tmp_path: Path):
    rows_with = [[float(-10.0 - k * 1e-9), float(-20.0 + k * 2e-9)] for k in range(5)]
    en_with = tmp_path / "with_final.en"
    _write_mock_en(en_with, [0.5, 0.5], rows_with)

    # steps=40, energy_interval=10 -> without=3, with=4; steps=50 -> without=4, with=5
    assert expected_en_records(50, 10, energy_final=False) == 4
    assert expected_en_records(50, 10, energy_final=True) == 5

    lam, seg_eq, final_eq, used_ef = extract_final_en_energy(
        en_path=en_with,
        nstates=2,
        steps=50,
        energy_interval=10,
        require_energy_final=True,
    )
    assert used_ef is True
    assert np.allclose(lam, [0.5, 0.5])
    assert seg_eq.shape == (5, 2)
    assert math.isclose(final_eq[0], rows_with[-1][0], rel_tol=0.0, abs_tol=1e-14)

    # Without final record: raises if require_energy_final=True, probes cleanly otherwise
    en_without = tmp_path / "without_final.en"
    _write_mock_en(en_without, [0.5, 0.5], rows_with[:4])
    with pytest.raises(RuntimeError, match="energy_final"):
        extract_final_en_energy(
            en_path=en_without,
            nstates=2,
            steps=50,
            energy_interval=10,
            require_energy_final=True,
        )

    called = {"n": 0}

    def _probe():
        called["n"] += 1
        return np.array([0.5, 0.5]), np.array([-10.123456789012, -20.987654321098])

    _, seg_fb, final_fb, used_ef_fb = extract_final_en_energy(
        en_path=en_without,
        nstates=2,
        steps=50,
        energy_interval=10,
        require_energy_final=False,
        probe_callback=_probe,
    )
    assert called["n"] == 1
    assert used_ef_fb is False
    assert seg_fb.shape == (5, 2)
    assert math.isclose(final_fb[0], -10.123456789012, abs_tol=1e-14)


def test_recommend_segment_steps_auto_lengthening():
    # Vacuum-like overhead (6.9 ms startup vs 0.015 ms/step -> ~48% at 500 steps)
    rec, changed = recommend_segment_steps(
        startup_ms=6.9, step_ms=0.015, current_steps=500, energy_interval=10, max_overhead_fraction=0.10
    )
    assert changed is True
    assert rec >= 4140
    assert rec % 10 == 0
    assert 6.9 / (6.9 + rec * 0.015) <= 0.10

    # Solvated-like overhead (45 ms startup vs 1.47 ms/step -> ~5.8% at 500 steps)
    rec_sol, changed_sol = recommend_segment_steps(
        startup_ms=45.0, step_ms=1.47, current_steps=500, energy_interval=10, max_overhead_fraction=0.10
    )
    assert changed_sol is False
    assert rec_sol == 500


def test_discover_window_inputs_sorts_by_lambda(tmp_path: Path):
    p = MDParameters(steps=500, stepsize=2.0, temperature=300.0, bath_coupling=100.0, interval_energy=10)
    (tmp_path / "md_0000_1000.inp").write_text(render_md_input(p, "0.000", "1.000", None, "a.re"))
    (tmp_path / "md_1000_0000.inp").write_text(render_md_input(p, "1.000", "0.000", None, "b.re"))
    (tmp_path / "md_0500_0500.inp").write_text(render_md_input(p, "0.500", "0.500", None, "c.re"))
    (tmp_path / "md_XXXX_XXXX.inp").write_text(render_md_input(p, "0.500", "0.500", None, "d.re"))

    ordered = discover_window_inputs(tmp_path)
    assert [f.name for f in ordered] == ["md_1000_0000.inp", "md_0500_0500.inp", "md_0000_1000.inp"]


def test_detect_nonlinear_fep_standard_vs_nonlinear(tmp_path: Path):
    # Standard QligFEP .fep with [softcore] (lambda-independent) -> linear
    std_fep = tmp_path / "std.fep"
    std_fep.write_text(
        MILD_BENZ_FEP
        + "\n[softcore]\n1 0.0 20.0\n2 0.0 20.0\n",
        encoding="utf-8",
    )
    assert detect_nonlinear_fep(std_fep) is False

    # Explicit softcore_method standard with [softcore] -> linear
    std_explicit = tmp_path / "std_explicit.fep"
    std_explicit.write_text(
        "[FEP]\nstates 2\nsoftcore_use_max_potential on\nsoftcore_method standard\n\n"
        "[softcore]\n1 0.0 20.0\n",
        encoding="utf-8",
    )
    assert detect_nonlinear_fep(std_explicit) is False

    # Commented-out nonlinear softcore_method -> linear
    commented = tmp_path / "commented.fep"
    commented.write_text(
        "[FEP]\nstates 2\n! softcore_method beutler\n# softcore_method gapsys\n\n"
        "[softcore]\n1 0.0 20.0\n",
        encoding="utf-8",
    )
    assert detect_nonlinear_fep(commented) is False

    # Beutler / Gapsys (case-insensitive, with inline comments) -> nonlinear
    for idx, line in enumerate(
        (
            "softcore_method beutler",
            "SOFTCORE_METHOD BEUTLER ! inline comment",
            "softcore_method gapsys",
            "softcore_method Gapsys # inline comment",
        )
    ):
        nl_fep = tmp_path / f"nl_{idx}.fep"
        nl_fep.write_text(f"[fep]\nstates 2\n{line}\n\n[softcore]\n1 1 0\n", encoding="utf-8")
        assert detect_nonlinear_fep(nl_fep) is True

    # [lambda_scaling] section in .fep -> nonlinear
    ls_fep = tmp_path / "ls.fep"
    ls_fep.write_text("[FEP]\nstates 2\n\n[lambda_scaling]\nscaling_parameter 0.0\n", encoding="utf-8")
    assert detect_nonlinear_fep(ls_fep) is True


def test_run_hrex_standard_softcore_runs_without_warning(tmp_path: Path, caplog, monkeypatch):
    import QligFEP.pipeline.hrex_driver as hd

    fep_file = tmp_path / "FEP1.fep"
    fep_file.write_text(
        "[FEP]\nstates 2\nsoftcore_use_max_potential on\n\n"
        "[atoms]\n1 1\n\n[softcore]\n1 0.0 20.0\n",
        encoding="utf-8",
    )
    (tmp_path / "dualtop.top").write_text("mock-top\n", encoding="utf-8")
    p = MDParameters(
        steps=20,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        topology="dualtop.top",
        fep_file="FEP1.fep",
        interval_energy=10,
        energy_final=True,
    )
    (tmp_path / "md_1000_0000.inp").write_text(render_md_input(p, "1.000", "0.000", None, "a.re"))
    (tmp_path / "md_0000_1000.inp").write_text(render_md_input(p, "0.000", "1.000", None, "b.re"))

    def _fake_run_qdyn(qdyn_parts, inp_name, cwd, log_path):
        lams = hd.extract_lambdas_from_inp(cwd / inp_name)
        stem = Path(inp_name).stem
        # steps=20, energy_interval=10, energy_final=True -> 2 records
        _write_mock_en(cwd / f"{stem}.en", list(lams), [[-10.0, -11.0], [-10.1, -11.1]])
        (cwd / f"{stem}.re").write_bytes(b"MOCK_RESTART")
        log_path.write_text("terminated normally\n", encoding="utf-8")

    monkeypatch.setattr(hd, "_run_qdyn", _fake_run_qdyn)

    with caplog.at_level(logging.WARNING, logger="QligFEP.pipeline.hrex_driver"):
        res = run_hrex(
            HREXConfig(
                workdir=tmp_path,
                qdyn_cmd="mock_qdyn",
                n_segments=2,
                segment_steps=20,
                energy_interval=10,
                temperature=300.0,
                measure_overhead=False,
                max_workers=1,
            )
        )

    assert res.energies_npz.is_file()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    ("label", "fep_body", "extra_inp_section"),
    [
        ("fep_lambda_scaling", "[FEP]\nstates 2\n\n[lambda_scaling]\nscaling_parameter 0.0\n", ""),
        (
            "inp_lambda_scaling",
            "[FEP]\nstates 2\n\n[softcore]\n1 0.0 20.0\n",
            "\n[lambda_scaling]\nscaling_parameter 0.0\n",
        ),
    ],
)
def test_run_hrex_rejects_nonlinear_softcore_and_lambda_scaling(
    tmp_path: Path, label: str, fep_body: str, extra_inp_section: str
):
    wdir = tmp_path / label
    wdir.mkdir()
    (wdir / "FEP1.fep").write_text(fep_body, encoding="utf-8")
    p = MDParameters(
        steps=20,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        topology="dualtop.top",
        fep_file="FEP1.fep",
        interval_energy=10,
        energy_final=True,
    )
    (wdir / "md_1000_0000.inp").write_text(
        render_md_input(p, "1.000", "0.000", None, "a.re") + extra_inp_section,
        encoding="utf-8",
    )
    (wdir / "md_0000_1000.inp").write_text(
        render_md_input(p, "0.000", "1.000", None, "b.re") + extra_inp_section,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lambda_scaling"):
        run_hrex(
            HREXConfig(
                workdir=wdir,
                qdyn_cmd="mock_qdyn",
                n_segments=2,
                segment_steps=20,
                energy_interval=10,
                temperature=300.0,
                measure_overhead=False,
            )
        )


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_run_hrex_accepts_nonlinear_softcore_with_fhe(tmp_path: Path, monkeypatch, method: str):
    import QligFEP.pipeline.hrex_driver as hd

    wdir = tmp_path / f"nl_{method}"
    wdir.mkdir()
    (wdir / "FEP1.fep").write_text(
        f"[FEP]\nstates 2\nsoftcore_method {method}\n\n[atoms]\n1 1\n\n[softcore]\n1 1 0\n",
        encoding="utf-8",
    )
    (wdir / "dualtop.top").write_text("mock-top\n", encoding="utf-8")
    p = MDParameters(
        steps=20,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        topology="dualtop.top",
        fep_file="FEP1.fep",
        interval_energy=10,
        energy_final=True,
    )
    (wdir / "md_1000_0000.inp").write_text(render_md_input(p, "1.000", "0.000", None, "a.re"), encoding="utf-8")
    (wdir / "md_0000_1000.inp").write_text(render_md_input(p, "0.000", "1.000", None, "b.re"), encoding="utf-8")

    def _fake_qdyn(qdyn_parts, inp_name, cwd, log_path):
        txt = (cwd / inp_name).read_text(encoding="utf-8")
        lams = hd.extract_lambdas_from_inp(cwd / inp_name)
        flams = hd.extract_foreign_lambdas_from_inp(txt)
        stem = Path(inp_name).stem
        _write_mock_en(cwd / f"{stem}.en", list(lams), [[-10.0, -11.0], [-10.1, -11.1]])
        rows = [
            [0.0 if abs(t - float(lams[1])) < 1e-6 else -0.15 for t in flams],
            [0.0 if abs(t - float(lams[1])) < 1e-6 else -0.15 for t in flams],
        ]
        fhe_lines = [
            "# Q_FOREIGN_WORKS_V2",
            "# units kcal/mol",
            f"# method {method}",
            f"# target_state2_weights {' '.join(f'{t:.16e}' for t in flams)}",
            "# columns frame source_lambda1 source_lambda2 W...",
        ]
        for fidx, row in enumerate(rows, start=1):
            fhe_lines.append(
                f"{fidx:10d} {float(lams[0]):.16e} {float(lams[1]):.16e} "
                + " ".join(f"{v:.16e}" for v in row)
            )
        (cwd / f"{stem}.en.fhe").write_text("\n".join(fhe_lines) + "\n", encoding="utf-8")
        (cwd / f"{stem}.re").write_bytes(b"MOCK_RESTART")
        log_path.write_text("terminated normally\n", encoding="utf-8")

    monkeypatch.setattr(hd, "_run_qdyn", _fake_qdyn)
    res = run_hrex(
        HREXConfig(
            workdir=wdir,
            qdyn_cmd="mock_qdyn",
            n_segments=2,
            segment_steps=20,
            energy_interval=10,
            temperature=300.0,
            measure_overhead=False,
            max_workers=1,
        )
    )
    assert res.nonlinear_fhe is True
    assert len(res.fhe_files) == 2


def test_run_hrex_sh_syntax_and_placeholders():
    assert RUN_HREX_SH.is_file()
    res = subprocess.run(["bash", "-n", str(RUN_HREX_SH)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    text = RUN_HREX_SH.read_text(encoding="utf-8")
    for tok in (
        "TOTAL_JOBS",
        "TEMP_VAR",
        "RANDOM_SEEDS",
        "FEPS",
        "QDYN_NEQ",
        "SCRATCH_DIR_VAR",
        "#EQ_FILES",
        "QligFEP.pipeline.hrex_driver",
    ):
        assert tok in text


# ---------------------------------------------------------------------------
# Integration tests against real compiled qdyn
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(not QDYN.is_file(), reason="qdyn must be compiled in src/q6")
def test_qdyn_startup_overhead_measurement_and_auto_lengthen(tmp_path: Path):
    base_p = MDParameters(
        steps=500,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        random_seed=42,
        shell_radius=15,
        topology="top.top",
        fep_file="fep.fep",
        interval_output=0,
        interval_energy=10,
        interval_trajectory=0,
        energy_final=True,
    )
    inp_txt = render_md_input(base_p, "0.500", "0.500", None, "md.re", energy_file="md.en", is_eq1=True)

    sol_dir = tmp_path / "water"
    sol_dir.mkdir()
    shutil.copyfile(BENZ_WATER_TOP, sol_dir / "top.top")
    shutil.copyfile(BENZ_FEP, sol_dir / "fep.fep")
    sol_rep = measure_startup_overhead(
        qdyn_cmd=str(QDYN),
        workdir=sol_dir,
        base_inp_text=inp_txt,
        segment_steps=500,
        energy_interval=10,
        temperature=300.0,
        repeats=2,
    )
    assert sol_rep.overhead_fraction < 0.15
    assert sol_rep.startup_ms > 0.0
    print(
        f"\n[overhead water] startup={sol_rep.startup_ms:.2f}ms "
        f"({100*sol_rep.overhead_fraction:.1f}% of 500-step={sol_rep.segment_ms:.2f}ms)"
    )

    vac_dir = tmp_path / "vacuum"
    vac_dir.mkdir()
    shutil.copyfile(BENZ_VAC_TOP, vac_dir / "top.top")
    shutil.copyfile(BENZ_FEP, vac_dir / "fep.fep")
    vac_rep = measure_startup_overhead(
        qdyn_cmd=str(QDYN),
        workdir=vac_dir,
        base_inp_text=inp_txt,
        segment_steps=500,
        energy_interval=10,
        temperature=300.0,
        repeats=2,
    )
    assert vac_rep.overhead_fraction > 0.10
    assert vac_rep.lengthened is True
    assert vac_rep.recommended_steps > 500
    print(
        f"[overhead vacuum] startup={vac_rep.startup_ms:.2f}ms "
        f"({100*vac_rep.overhead_fraction:.1f}% of 500-step={vac_rep.segment_ms:.2f}ms) -> "
        f"recommended_steps={vac_rep.recommended_steps}"
    )


@pytest.mark.integration
@pytest.mark.skipif(not QDYN.is_file(), reason="qdyn must be compiled in src/q6")
def test_qdyn_zero_step_probe_binary_precision(tmp_path: Path):
    shutil.copyfile(BENZ_WATER_TOP, tmp_path / "top.top")
    (tmp_path / "fep.fep").write_text(MILD_BENZ_FEP, encoding="utf-8")
    p = MDParameters(
        steps=20,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        random_seed=111,
        shell_radius=15,
        topology="top.top",
        fep_file="fep.fep",
        interval_output=0,
        interval_energy=10,
        interval_trajectory=0,
    )
    (tmp_path / "init.inp").write_text(
        render_md_input(p, "0.500", "0.500", None, "start.re", energy_file="init.en", is_eq1=True),
        encoding="utf-8",
    )
    res = subprocess.run([str(QDYN), "init.inp"], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 0 and "terminated normally" in res.stdout

    lam, eq = probe_final_restart_energy(
        qdyn_parts=[str(QDYN)],
        base_inp_text=(tmp_path / "init.inp").read_text(encoding="utf-8"),
        restart_path=tmp_path / "start.re",
        nstates=2,
        temperature=300.0,
        topology_ref="../top.top",
        fep_ref="../fep.fep",
        lambdas=[0.5, 0.5],
        probe_dir=tmp_path / "probe",
    )
    assert np.allclose(lam, [0.5, 0.5])
    assert eq.shape == (2,)
    assert np.all(np.isfinite(eq))


@pytest.mark.integration
@pytest.mark.skipif(not QDYN.is_file(), reason="qdyn must be compiled in src/q6")
def test_qdyn_hrex_smoke_acceptance_roundtrips_and_bar_agreement(tmp_path: Path):
    hdir = tmp_path / "hrex"
    sdir = tmp_path / "seq"
    hdir.mkdir()
    sdir.mkdir()
    for d in (hdir, sdir):
        shutil.copyfile(BENZ_WATER_TOP, d / "dualtop.top")
        (d / "dualtop.fep").write_text(MILD_BENZ_FEP, encoding="utf-8")

    # Shared initial equilibration restart
    eq_p = MDParameters(
        steps=300,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        random_seed=777,
        shell_radius=15,
        topology="dualtop.top",
        fep_file="dualtop.fep",
        interval_output=0,
        interval_trajectory=0,
    )
    (hdir / "eq5.inp").write_text(
        render_md_input(eq_p, "0.500", "0.500", None, "eq5.re", is_eq1=True),
        encoding="utf-8",
    )
    req = subprocess.run([str(QDYN), "eq5.inp"], cwd=hdir, capture_output=True, text=True)
    assert req.returncode == 0 and "terminated normally" in req.stdout
    shutil.copyfile(hdir / "eq5.re", sdir / "eq5.re")

    lambdas = np.linspace(0.0, 1.0, 4)
    n_segments = 80
    seg_steps = 500
    total_steps = n_segments * seg_steps

    for l2 in lambdas:
        l1 = 1.0 - l2
        tag = f"{round(l1 * 1000):04d}_{round(l2 * 1000):04d}"
        mp = MDParameters(
            steps=seg_steps,
            stepsize=2.0,
            temperature=300.0,
            bath_coupling=100.0,
            thermostat="csvr",
            shell_radius=15,
            topology="dualtop.top",
            fep_file="dualtop.fep",
            interval_output=0,
            interval_energy=10,
            interval_trajectory=0,
            energy_final=True,
        )
        (hdir / f"md_{tag}.inp").write_text(
            render_md_input(
                mp,
                f"{l1:.3f}",
                f"{l2:.3f}",
                None,
                f"md_{tag}.re",
                restart_file="eq5.re",
                energy_file=f"md_{tag}.en",
            ),
            encoding="utf-8",
        )

    hres = run_hrex(
        HREXConfig(
            workdir=hdir,
            qdyn_cmd=str(QDYN),
            n_segments=n_segments,
            segment_steps=seg_steps,
            energy_interval=10,
            temperature=300.0,
            thermostat="csvr",
            tau_t=100.0,
            replicate=1,
            base_seed=42,
            eq_restart=Path("eq5.re"),
            measure_overhead=True,
        )
    )

    assert hres.overhead_report is not None
    assert 0.20 <= hres.overall_acceptance <= 0.40
    assert hres.total_round_trips >= 1
    assert hres.energies_npz.is_file()
    summary = json.loads(hres.summary_json.read_text(encoding="utf-8"))
    assert summary["total_round_trips"] == hres.total_round_trips

    # Check energies.npz loads through QligFEP.estimators & compare BAR dG vs equal-sampling sequential
    lams_h, e_h, _, _ = load_replicate_windows(hdir)
    df_hrex, sem_hrex = _bar_with_block_sem(lams_h, e_h, 300.0)

    e_seq = []
    for w, l2 in enumerate(lambdas):
        l1 = 1.0 - l2
        tag = f"{round(l1 * 1000):04d}_{round(l2 * 1000):04d}"
        p_seq = MDParameters(
            steps=total_steps,
            stepsize=2.0,
            temperature=300.0,
            bath_coupling=100.0,
            thermostat="csvr",
            random_seed=derive_window_seed(1, w, 42),
            shell_radius=15,
            topology="dualtop.top",
            fep_file="dualtop.fep",
            interval_output=0,
            interval_energy=10,
            interval_trajectory=0,
        )
        (sdir / f"seq_{tag}.inp").write_text(
            render_md_input(
                p_seq,
                f"{l1:.3f}",
                f"{l2:.3f}",
                None,
                f"seq_{tag}.re",
                restart_file="eq5.re",
                energy_file=f"seq_{tag}.en",
            ),
            encoding="utf-8",
        )
        rs = subprocess.run([str(QDYN), f"seq_{tag}.inp"], cwd=sdir, capture_output=True, text=True)
        assert rs.returncode == 0 and "terminated normally" in rs.stdout
        _, ew = read_en(sdir / f"seq_{tag}.en", 2)
        assert ew is not None
        e_seq.append(ew)

    df_seq, sem_seq = _bar_with_block_sem(lams_h, e_seq, 300.0)
    combined_sem = math.hypot(sem_hrex, sem_seq)
    print(
        f"\n[HREX smoke] acc={100*hres.overall_acceptance:.1f}% | "
        f"round_trips={hres.total_round_trips} (transits={hres.end_to_end_transits}) | "
        f"BAR_HREX={df_hrex:.3f}+/-{sem_hrex:.3f} vs BAR_SEQ={df_seq:.3f}+/-{sem_seq:.3f} "
        f"(|diff|={abs(df_hrex - df_seq):.3f}, comb_sem={combined_sem:.3f})"
    )
    assert abs(df_hrex - df_seq) <= max(2.0 * combined_sem, 0.25)
