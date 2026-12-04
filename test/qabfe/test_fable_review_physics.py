"""Regression tests for Fable review physics/setup/estimator fixes in Q (WP-Q3: C5, C8, C10, C14, C16, C17, C18, C25)."""

from __future__ import annotations

import math
import re
import struct
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from QligFEP import analyze_fhe, estimators
from QligFEP.CLI import qabfe_cli
from QligFEP.qabfe import charge_correction as cc
from QligFEP.qabfe import neq as qabfe_neq
from QligFEP.qabfe import setup as qabfe_setup

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


def _require_tyk2() -> Path:
    lig = TYK2_DIR / "ejm_31.sdf"
    if not lig.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")
    return lig


def _kv_map(inp_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in inp_text.splitlines():
        s = line.strip()
        if not s or s.startswith("["):
            continue
        parts = re.split(r"\s+", s, maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


# ---------------------------------------------------------------------------
# C10: APBS binary resolution & precision_weighted_combine documentation
# ---------------------------------------------------------------------------


def test_c10_resolve_apbs_bin_precedence_and_cli_default(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("QFEP_APBS_BIN", str(tmp_path / "custom_apbs"))
    assert cc.resolve_apbs_bin() == str(tmp_path / "custom_apbs")
    assert qabfe_cli.build_setup_parser().get_default("apbs_bin") == tmp_path / "custom_apbs"

    monkeypatch.delenv("QFEP_APBS_BIN", raising=False)
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/opt/local/bin/apbs" if name == "apbs" else None)
    assert cc.resolve_apbs_bin() == "/opt/local/bin/apbs"
    assert qabfe_cli.build_setup_parser().get_default("apbs_bin") == Path("/opt/local/bin/apbs")

    monkeypatch.setattr(cc.shutil, "which", lambda _name: None)
    assert cc.resolve_apbs_bin() == "/projects/ilfgrid/apps/pymol/bin/apbs"


# ---------------------------------------------------------------------------
# C18: extract_eq_snapshots fails fast when avail < n_switches
# ---------------------------------------------------------------------------


def _write_minimal_dcd(path: Path, n_frames: int, n_atoms: int) -> None:
    """Write a minimal CHARMM/NAMD DCD binary trajectory readable by mdtraj."""
    with path.open("wb") as fh:
        # Header block (84 bytes payload)
        hdr = bytearray(84)
        hdr[0:4] = b"CORD"
        struct.pack_into("<i", hdr, 4, n_frames)
        struct.pack_into("<i", hdr, 8, 1)  # istart
        struct.pack_into("<i", hdr, 12, 1)  # nsavc
        struct.pack_into("<i", hdr, 16, n_frames)  # nstep
        struct.pack_into("<f", hdr, 40, 1.0)  # delta
        fh.write(struct.pack("<i", 84) + bytes(hdr) + struct.pack("<i", 84))

        # Title block
        title = b"Q C18 TEST".ljust(80)
        t_payload = struct.pack("<i", 1) + title
        fh.write(struct.pack("<i", len(t_payload)) + t_payload + struct.pack("<i", len(t_payload)))

        # Natoms block
        fh.write(struct.pack("<iii", 4, n_atoms, 4))

        # Frame coordinates (x, y, z float32 arrays per frame)
        for f_idx in range(n_frames):
            base = float(f_idx + 1)
            for axis in range(3):
                arr = np.full(n_atoms, base + 0.1 * axis, dtype=np.float32)
                nbytes = arr.nbytes
                fh.write(struct.pack("<i", nbytes) + arr.tobytes() + struct.pack("<i", nbytes))


def test_c18_extract_eq_snapshots_rejects_fewer_frames_than_switches(tmp_path: Path, monkeypatch):
    try:
        import mdtraj  # noqa: F401
    except ImportError:
        fake_md = types.ModuleType("mdtraj")

        def _fake_load_dcd(dcd_path: str, top: str | None = None):
            # Minimal stub matching 5 frames x 2 atoms (nm)
            xyz = np.stack([np.full((2, 3), float(i + 1)) for i in range(5)], axis=0)
            return types.SimpleNamespace(n_frames=5, xyz=xyz)

        fake_md.load_dcd = _fake_load_dcd
        monkeypatch.setitem(sys.modules, "mdtraj", fake_md)
    eq_dir = tmp_path / "eq"
    inp_dir = eq_dir / "inputfiles"
    rep_dir = eq_dir / "298.15" / "1"
    inp_dir.mkdir(parents=True)
    rep_dir.mkdir(parents=True)

    (inp_dir / "top_p.pdb").write_text(
        "ATOM      1  C1  LIG     1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  LIG     1       1.500   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    _write_minimal_dcd(rep_dir / "eq_prod.dcd", n_frames=5, n_atoms=2)

    # burnin_frac=0.2 -> start_idx=1 -> avail=4 < n_switches=5 -> must raise ValueError
    with pytest.raises(ValueError, match="n_switches") as exc_info:
        qabfe_neq.extract_eq_snapshots(eq_dir, "298.15", n_replicates=1, n_switches=5, burnin_frac=0.2)
    msg = str(exc_info.value)
    assert "eq_prod_steps" in msg and "interval_trajectory" in msg

    # With n_switches=4 <= avail=4, extraction succeeds and yields 4 distinct restart files
    written = qabfe_neq.extract_eq_snapshots(eq_dir, "298.15", n_replicates=1, n_switches=4, burnin_frac=0.2)
    assert written == 4
    coords = []
    for sw_idx in range(1, 5):
        re_bytes = (rep_dir / "snapshots" / f"snap_{sw_idx}.re").read_bytes()
        _reclen, nat3 = struct.unpack_from("<ii", re_bytes, 0)
        assert nat3 == 6
        coords.append(np.frombuffer(re_bytes, dtype=np.float64, count=nat3, offset=8).copy())
    # Distinct starting frames (no duplicate coordinates)
    for i in range(len(coords) - 1):
        assert not np.allclose(coords[i], coords[i + 1])


# ---------------------------------------------------------------------------
# C14 + C16 + C17 (Option 3A) in qabfe/setup.py & qabfe/neq.py
# ---------------------------------------------------------------------------


def test_c14_c16_c17_qabfe_eq_and_neq_input_generation(tmp_path: Path):
    lig = _require_tyk2()

    # C14: 3fs Berendsen emits excluded_thermostat none explicitly; C16 omits fast_nonbond/nb_precision/verlet_skin;
    # C17: polarization_adaptation off by default in QABFE -> omits polarization_window_steps
    out_ber = tmp_path / "eq_3fs_berendsen"
    qabfe_cli.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(lig),
            "--timestep", "3fs",
            "--hmr-mass", "2.5",
            "--thermostat", "berendsen",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_ber),
        ]
    )
    kv_ber = _kv_map(sorted((out_ber / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    assert kv_ber["thermostat"] == "berendsen"
    assert kv_ber["excluded_thermostat"] == "none"
    assert kv_ber["polarization_adaptation"] == "off"
    assert "polarization_window_steps" not in kv_ber
    assert "fast_nonbond" not in kv_ber
    assert "nb_precision" not in kv_ber
    assert "verlet_skin" not in kv_ber

    # C17 Option 3A: enabling polarization_adaptation on QABFEConfig emits 67 at 3fs and 50 at 4fs
    for ts, hmr, expected_pol_win in (("3fs", 2.5, "67"), ("4fs", 3.024, "50")):
        out_pol = tmp_path / f"eq_pol_{ts}"
        cfg = qabfe_setup.QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_pol,
            mode="hydration",
            timestep=ts,
            hmr_mass=hmr,
            polarization_adaptation=True,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
        qabfe_setup.QABFESetup(cfg).run()
        kv_pol = _kv_map(sorted((out_pol / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
        assert kv_pol["polarization_adaptation"] == "on"
        assert kv_pol["polarization_window_steps"] == expected_pol_win
        assert kv_pol["excluded_thermostat"] == "separate"
        assert "verlet_skin" not in kv_pol
        assert "nb_precision" not in kv_pol
        # eq1..eq4 have stepsize <= 2.0 -> no polarization_window_steps
        kv_eq2 = _kv_map((out_pol / "water" / "1.elec" / "inputfiles" / "eq2.inp").read_text())
        assert "polarization_window_steps" not in kv_eq2

    # Same for QNEQABFESetup at 3fs + Berendsen vs 4fs + polarization_adaptation=True
    out_neq_ber = tmp_path / "neq_3fs_ber"
    qabfe_neq.QNEQABFESetup(
        qabfe_neq.QNEQABFEConfig(
            ligand_sdf=lig,
            out_dir=out_neq_ber,
            mode="hydration",
            timestep="3fs",
            hmr_mass=2.5,
            thermostat="berendsen",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    sw_ber = _kv_map((out_neq_ber / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert sw_ber["excluded_thermostat"] == "none"
    assert sw_ber["polarization_adaptation"] == "off"
    assert "polarization_window_steps" not in sw_ber
    assert "fast_nonbond" not in sw_ber
    assert "nb_precision" not in sw_ber

    out_neq_pol = tmp_path / "neq_4fs_pol"
    qabfe_neq.QNEQABFESetup(
        qabfe_neq.QNEQABFEConfig(
            ligand_sdf=lig,
            out_dir=out_neq_pol,
            mode="hydration",
            timestep="4fs",
            hmr_mass=3.024,
            polarization_adaptation=True,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    sw_pol = _kv_map((out_neq_pol / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert sw_pol["excluded_thermostat"] == "separate"
    assert sw_pol["polarization_adaptation"] == "on"
    assert sw_pol["polarization_window_steps"] == "50"

    # Explicit overrides for verlet_skin / nb_precision are still honored
    out_ov = tmp_path / "eq_ov"
    qabfe_setup.QABFESetup(
        qabfe_setup.QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_ov,
            mode="hydration",
            timestep="4fs",
            hmr_mass=3.024,
            verlet_skin=1.25,
            nb_precision="mixed",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    kv_ov = _kv_map(sorted((out_ov / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    assert kv_ov["verlet_skin"] == "1.25"
    assert kv_ov["nb_precision"] == "mixed"


# ---------------------------------------------------------------------------
# C25 + C8: estimators.py & analyze_fhe.py parity and safety fixes (Fortran Q6 .fhe)
# ---------------------------------------------------------------------------


def _write_fhe_sidecar(
    path: Path,
    src_lam2: float,
    targets: list[float],
    works_per_frame: list[list[float]],
    *,
    frame_offset: int = 0,
) -> Path:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        "# method gapsys",
        "# softcore_parameters 0.85 6 0.5",
        "# target_state2_weights " + " ".join(f"{t:.16f}" for t in targets),
        "# units kcal/mol",
    ]
    for idx, works in enumerate(works_per_frame, start=1):
        w_str = " ".join(f"{w:.10f}" for w in works)
        lines.append(f"{(frame_offset + idx) * 100:8d} {1.0 - src_lam2:.16f} {src_lam2:.16f} {w_str}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_c25_tolerant_lambda_grouping_and_correlated_bar_sem_and_temp_warning(tmp_path: Path):
    # 1. Tolerant lambda grouping in _load_nonlinear_data (lambdas differing within LAMBDA_ATOL=1e-12)
    rep_dir = tmp_path / "proj" / "FEP1" / "300" / "1"
    rep_dir.mkdir(parents=True)
    rng = np.random.default_rng(11)
    # Autocorrelated AR(1) work series so statistical inefficiency g > 1
    n_pts = 40
    eps_f = rng.normal(0.0, 0.3, size=n_pts)
    eps_r = rng.normal(0.0, 0.3, size=n_pts)
    w_f = np.empty(n_pts)
    w_r = np.empty(n_pts)
    w_f[0] = 1.0 + eps_f[0]
    w_r[0] = -0.8 + eps_r[0]
    for i in range(1, n_pts):
        w_f[i] = 1.0 + 0.7 * (w_f[i - 1] - 1.0) + eps_f[i]
        w_r[i] = -0.8 + 0.7 * (w_r[i - 1] + 0.8) + eps_r[i]

    f0_p1 = _write_fhe_sidecar(
        rep_dir / "md_1000_0000_p1.fhe",
        0.0,
        [0.0, 1.0],
        [[0.0, float(w_f[i])] for i in range(20)],
    )
    f0_p2 = _write_fhe_sidecar(
        rep_dir / "md_1000_0000_p2.fhe",
        5.0e-13,
        [5.0e-13, 1.0],
        [[0.0, float(w_f[i])] for i in range(20, 40)],
        frame_offset=20,
    )
    f1 = _write_fhe_sidecar(
        rep_dir / "md_0000_1000.fhe",
        1.0,
        [0.0, 1.0],
        [[float(w_r[i]), 0.0] for i in range(40)],
    )

    ref = analyze_fhe.analyze_fhe([f0_p1, f0_p2, f1], temperature=300.0, skip=0)
    res = estimators.compute_replicate_dg(rep_dir, estimator="bar", skip=0)
    assert res["status"] == "ok", res["reason"]
    assert res["n_windows"] == 2  # grouped within LAMBDA_ATOL instead of 3 windows
    assert res["temperature"] == pytest.approx(300.0)
    assert res["temperature_assumed"] is False
    assert res["dg"] == pytest.approx(ref["total_delta_g_kcal"], abs=1e-10)
    # SEM includes Geyer's statistical inefficiency g > 1 and matches analyze_fhe
    assert res["sem"] == pytest.approx(ref["total_delta_g_sem_kcal"], abs=1e-10)

    # 2. Silent 298.0 K fallback replaced with warning + temperature_assumed=True
    no_temp_dir = tmp_path / "no_temp" / "run_1"
    no_temp_dir.mkdir(parents=True)
    for src in (f0_p1, f0_p2, f1):
        (no_temp_dir / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.warns(UserWarning, match="298.0 K"):
        res_assumed = estimators.compute_replicate_dg(no_temp_dir, estimator="bar", skip=0)
    assert res_assumed["status"] == "ok"
    assert res_assumed["temperature"] == pytest.approx(298.0)
    assert res_assumed["temperature_assumed"] is True


def test_c8_bar_sem_single_sample_returns_inf():
    beta = 1.0 / (analyze_fhe.KB_KCAL * 298.0)
    wf = np.array([0.5], dtype=float)
    wr = np.array([-0.5], dtype=float)
    w_f = analyze_fhe._fermi_weights(beta * wf)
    w_r = analyze_fhe._fermi_weights(beta * wr)
    sem_only = analyze_fhe._bar_sem_kcal(w_f, w_r, beta, work_forward=wf, work_reverse=wr)
    sem_and_g, _, _ = analyze_fhe._bar_sem_and_g(wf, wr, w_f, w_r, beta)
    assert math.isinf(sem_only) and sem_only > 0
    assert math.isinf(sem_and_g) and sem_and_g > 0
