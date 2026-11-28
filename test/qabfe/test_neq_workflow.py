"""Unit and workflow tests for QligFEP.qabfe.neq and QligFEP.qabfe.superposition."""

from __future__ import annotations

import dataclasses
import inspect
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

KB_KCAL = 0.00198720425864083
ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


@pytest.fixture
def neq_mod():
    """Require QligFEP.qabfe.neq once merged; skip cleanly before merge."""
    return pytest.importorskip("QligFEP.qabfe.neq")


@pytest.fixture
def sup_mod():
    """Require QligFEP.qabfe.superposition once merged; skip cleanly before merge."""
    return pytest.importorskip("QligFEP.qabfe.superposition")


def _extract_attr_or_key(obj: Any, keys: tuple[str, ...]) -> Any:
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
    for k in keys:
        if hasattr(obj, k):
            val = getattr(obj, k)
            if val is not None:
                return val
    return None


def _extract_float(result: Any, keys: tuple[str, ...]) -> float:
    if isinstance(result, (int, float, np.floating)):
        return float(result)
    val = _extract_attr_or_key(result, keys)
    if val is not None:
        return float(val)
    if isinstance(result, tuple) and result:
        return float(result[0])
    raise AssertionError(f"Could not extract float from {result!r} using keys {keys}")


def _call_with_matched_kwargs(fn: Any, candidates: list[tuple[tuple[str, ...], Any]], positional: tuple[Any, ...] = ()) -> Any:
    """Invoke ``fn`` by mapping alias candidate names to ``inspect.signature(fn).parameters``."""
    sig = inspect.signature(fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    used: set[str] = set()
    for aliases, value in candidates:
        for alias in aliases:
            if alias in params and alias not in used:
                kwargs[alias] = value
                used.add(alias)
                break
        else:
            lower_map = {p.lower(): p for p in params if p not in used}
            for alias in aliases:
                if alias.lower() in lower_map:
                    matched = lower_map[alias.lower()]
                    kwargs[matched] = value
                    used.add(matched)
                    break
    return fn(*positional, **kwargs)


def _rotation_matrix_so3(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Construct an exact proper rotation matrix R in SO(3) via Rodrigues' formula."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    kx = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3) + math.sin(angle_rad) * kx + (1.0 - math.cos(angle_rad)) * (kx @ kx)


def _make_boresch_params(
    BoreschParams: Any,
    *,
    anchors: tuple[int, int, int, int, int, int] = (1, 2, 3, 4, 5, 6),
    r0: float = 4.5,
    thA: float = 80.0,
    thB: float = 95.0,
    phA: float = 40.0,
    phB: float = -60.0,
    phC: float = 110.0,
    kr: float = 20.0,
    kthA: float = 80.0,
    kthB: float = 80.0,
    kphA: float = 80.0,
    kphB: float = 80.0,
    kphC: float = 80.0,
) -> Any:
    sig = inspect.signature(BoreschParams)
    params = sig.parameters
    alias_groups = [
        (("iA", "rec_a", "a_rec", "atom_A"), anchors[0]),
        (("iB", "rec_b", "b_rec", "atom_B"), anchors[1]),
        (("iC", "rec_c", "c_rec", "atom_C"), anchors[2]),
        (("ia", "lig_a", "a_lig", "atom_a"), anchors[3]),
        (("ib", "lig_b", "b_lig", "atom_b"), anchors[4]),
        (("ic", "lig_c", "c_lig", "atom_c"), anchors[5]),
        (("r0", "r0_A", "r0_angstrom", "r_0"), r0),
        (("theta_a0", "theta_A0", "thA0_deg", "thetaA0", "theta_a", "thA0"), thA),
        (("theta_b0", "theta_B0", "thB0_deg", "thetaB0", "theta_b", "thB0"), thB),
        (("phi_a0", "phi_A0", "phA0_deg", "phiA0", "phi_a", "phA0"), phA),
        (("phi_b0", "phi_B0", "phB0_deg", "phiB0", "phi_b", "phB0"), phB),
        (("phi_c0", "phi_C0", "phC0_deg", "phiC0", "phi_c", "phC0"), phC),
        (("kr", "k_r", "Kr"), kr),
        (("k_theta_a", "k_theta_A", "kthA", "KthA", "k_thA", "k_thetaA"), kthA),
        (("k_theta_b", "k_theta_B", "kthB", "KthB", "k_thB", "k_thetaB"), kthB),
        (("k_phi_a", "k_phi_A", "kphA", "KphA", "k_phA", "k_phiA"), kphA),
        (("k_phi_b", "k_phi_B", "kphB", "KphB", "k_phB", "k_phiB"), kphB),
        (("k_phi_c", "k_phi_C", "kphC", "KphC", "k_phC", "k_phiC"), kphC),
    ]
    kwargs: dict[str, Any] = {}
    used: set[str] = set()
    for aliases, val in alias_groups:
        for name in aliases:
            if name in params and name not in used:
                kwargs[name] = val
                used.add(name)
                break
    return BoreschParams(**kwargs)


# ---------------------------------------------------------------------------
# Test 1: Crooks fluctuation theorem & BAR recovery + Hahn-Then overlap
# ---------------------------------------------------------------------------


def test_crooks_bar_and_hahn_then_overlap(neq_mod):
    """Test 1: Crooks-consistent Gaussian ensembles -> exact dG (< 0.05 kcal/mol), slope/beta in [0.85, 1.15], Hahn-Then overlap."""
    from QligFEP.qabfe.neq import hahn_then_overlap, solve_crooks_bar

    rng = np.random.default_rng(2026)
    temp_k = 298.15
    beta = 1.0 / (KB_KCAL * temp_k)
    dg_true = 3.5
    sigma = 1.2
    w_diss = 0.5 * beta * (sigma**2)

    # Crooks-consistent equal-variance Gaussian work ensembles:
    # P_F(W) = N(dG + W_diss, sigma^2), P_R(-W) = N(dG - W_diss, sigma^2)
    # => ln(P_F(W) / P_R(-W)) = beta * (W - dG)
    n_samples = 6000
    w_fwd = rng.normal(dg_true + w_diss, sigma, size=n_samples)
    w_rev = rng.normal(-dg_true + w_diss, sigma, size=n_samples)

    res = solve_crooks_bar(w_fwd, w_rev, temperature=temp_k)
    dg_est = float(res["dg_bar_kcal"])
    assert abs(dg_est - dg_true) < 0.05

    slope_over_beta = float(res["crooks_slope_over_beta"])
    assert 0.85 <= slope_over_beta <= 1.15

    # Hahn-Then overlap: well-converged vs poorly-overlapping distributions
    w_fwd_poor = rng.normal(12.0, 1.0, size=2000)
    w_rev_poor = rng.normal(12.0, 1.0, size=2000)  # -W_rev centered at -12.0 => 24 sigma apart

    ov_good = hahn_then_overlap(w_fwd, w_rev, temperature=temp_k)
    ov_poor = hahn_then_overlap(w_fwd_poor, w_rev_poor, temperature=temp_k)
    assert bool(ov_good["converged"]) is True
    assert bool(ov_poor["converged"]) is False
    assert float(ov_good["overlap_O"]) > float(ov_poor["overlap_O"])
    assert float(ov_good["hahn_then_A"]) > float(ov_poor["hahn_then_A"])


# ---------------------------------------------------------------------------
# Test 2: Kabsch alignment, SBC outer consistency, & decoupled superpositioning
# ---------------------------------------------------------------------------


def test_kabsch_sbc_consistency_and_superposition(tmp_path: Path, sup_mod):
    """Test 2: Kabsch exact rigid recovery (< 1e-10), SBC outer shell check, and decoupled frame placement."""
    from QligFEP.qabfe.superposition import (
        check_sbc_outer_consistency,
        kabsch_align,
        superpose_decoupled_frame,
    )

    rng = np.random.default_rng(1337)
    r_true = _rotation_matrix_so3(np.array([1.0, -2.0, 0.5]), 1.15)
    t_true = np.array([12.3, -4.5, 7.8])

    # Part A: Kabsch rigid-body recovery
    p_cloud = rng.normal(scale=4.0, size=(24, 3))
    q_cloud = p_cloud @ r_true.T + t_true
    r_fit, t_fit, rmsd_kabsch = kabsch_align(p_cloud, q_cloud)
    aligned = p_cloud @ r_fit.T + t_fit
    assert rmsd_kabsch < 1e-10
    assert float(np.sqrt(np.mean(np.sum((aligned - q_cloud) ** 2, axis=-1)))) < 1e-10

    # Part B: SBC outer shell consistency check on PDB files
    center = np.zeros(3, dtype=float)
    r_free = 16.0
    core_dirs = rng.normal(size=(15, 3))
    core_dirs /= np.linalg.norm(core_dirs, axis=1, keepdims=True)
    core_xyz = core_dirs * rng.uniform(2.0, 10.0, size=(15, 1))
    outer_dirs = rng.normal(size=(30, 3))
    outer_dirs /= np.linalg.norm(outer_dirs, axis=1, keepdims=True)
    outer_xyz = outer_dirs * rng.uniform(19.0, 24.0, size=(30, 1))
    coords_ref = np.vstack([core_xyz, outer_xyz])
    coords_match = coords_ref.copy()
    coords_match[:15] += rng.normal(scale=0.3, size=(15, 3))
    coords_match[15:] += rng.normal(scale=0.01, size=(30, 3))
    coords_bad = coords_ref.copy()
    coords_bad[15:] += outer_dirs * 5.0

    def _write_prot_pdb(p: Path, xyz: np.ndarray) -> None:
        lines = [
            f"ATOM  {i+1:5d}  CA  ALA A{i+1:4d}    {c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00           C"
            for i, c in enumerate(xyz)
        ]
        p.write_text("\n".join(lines) + "\nEND\n")

    p_ref = tmp_path / "apo.pdb"
    p_ok = tmp_path / "holo_ok.pdb"
    p_bad = tmp_path / "holo_bad.pdb"
    _write_prot_pdb(p_ref, coords_ref)
    _write_prot_pdb(p_ok, coords_match)
    _write_prot_pdb(p_bad, coords_bad)

    res_ok = check_sbc_outer_consistency(p_ref, p_ok, center=center, r_free=r_free, tol_A=0.25)
    assert bool(res_ok["consistent"]) is True
    res_bad = check_sbc_outer_consistency(p_ref, p_bad, center=center, r_free=r_free, tol_A=0.25)
    assert bool(res_bad["consistent"]) is False

    # Part C: Decoupled frame superpositioning
    rec_ref = rng.normal(loc=[-2.0, 0.0, 0.0], scale=2.5, size=(15, 3))
    lig_ref = np.array(
        [
            [4.5, 0.2, 0.3],
            [5.8, 0.6, 0.1],
            [6.1, 1.9, -0.4],
            [4.9, 2.4, -1.0],
            [3.8, 1.5, -0.8],
            [5.2, -0.9, 0.8],
        ],
        dtype=float,
    )
    holo_xyz = np.vstack([rec_ref, lig_ref]) @ r_true.T + t_true
    r_lig = _rotation_matrix_so3(np.array([0.3, 1.0, -0.7]), 2.1)
    lig_decoupled = lig_ref @ r_lig.T + np.array([-20.0, 15.0, 5.0])
    apo_out, lig_out, diag = superpose_decoupled_frame(
        apo_xyz=rec_ref,
        holo_xyz=holo_xyz,
        lig_decoupled_xyz=lig_decoupled,
        ca_indices=list(range(len(rec_ref))),
        holo_lig_heavy_indices=list(range(len(rec_ref), len(rec_ref) + len(lig_ref))),
        lig_heavy_indices=list(range(len(lig_ref))),
        center=center,
        r_free=20.0,
    )
    assert apo_out.shape == rec_ref.shape
    assert lig_out.shape == lig_ref.shape
    assert float(np.sqrt(np.mean(np.sum((lig_out - lig_ref) ** 2, axis=-1)))) < 1e-10
    assert diag["ca_rmsd_A"] < 1e-10 and diag["lig_rmsd_A"] < 1e-10


# ---------------------------------------------------------------------------
# Test 3: A priori Boresch Boltzmann sampling & post-hoc decorrelation parity
# ---------------------------------------------------------------------------


def test_apriori_boresch_sampling_and_posthoc_decorrelation(sup_mod):
    """Test 3: a priori Boresch 3D pose reconstruction (< 1e-6) & post-hoc decorrelation harmonic parity."""
    from QligFEP.qabfe.restraint_math import BoreschParams, compute_boresch_coords
    from QligFEP.qabfe.superposition import (
        apriori_boresch_sample_reweight,
        posthoc_decorrelation_correction,
    )

    # Part A: A priori Boresch Boltzmann sampling & 3D pose reconstruction
    pA = np.array([0.0, 0.0, 0.0], dtype=float)
    pB = np.array([-1.5, 1.0, 0.2], dtype=float)
    pC = np.array([-2.5, -0.5, 1.0], dtype=float)
    rec_anchors = np.vstack([pA, pB, pC])

    lig_template = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.2, 0.0],
            [2.0, 1.5, 0.3],
            [0.8, 2.2, -0.4],
        ],
        dtype=float,
    )
    b_params = _make_boresch_params(
        BoreschParams,
        anchors=(1, 2, 3, 4, 5, 6),
        r0=4.5,
        thA=80.0,
        thB=95.0,
        phA=40.0,
        phB=-60.0,
        phC=110.0,
        kr=20.0,
        kthA=80.0,
        kthB=80.0,
        kphA=80.0,
        kphB=80.0,
        kphC=80.0,
    )

    n_poses = 200
    temp_k = 298.15
    rng = np.random.default_rng(77)

    samp_res = apriori_boresch_sample_reweight(
        boresch_params=b_params,
        lig_conformer_xyz=lig_template,
        apo_anchor_xyz=rec_anchors,
        n_samples=n_poses,
        temperature=temp_k,
        rng=rng,
    )
    poses = np.asarray(samp_res["poses_xyz"], dtype=float)
    internals = np.asarray(samp_res["sampled_dofs"], dtype=float)
    assert poses.shape == (n_poses, lig_template.shape[0], 3)
    assert internals.shape == (n_poses, 6)

    # Recompute 6-DOF internals from reconstructed 3D poses
    full_frames = np.concatenate([np.broadcast_to(rec_anchors[None, :, :], (n_poses, 3, 3)), poses], axis=1)
    recomputed = compute_boresch_coords(full_frames, (0, 1, 2, 3, 4, 5), one_based=False)
    np.testing.assert_allclose(recomputed[:, :3], internals[:, :3], atol=1e-6, rtol=0.0)
    dih_diff = ((recomputed[:, 3:] - internals[:, 3:] + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(dih_diff, 0.0, atol=1e-6, rtol=0.0)

    # Part B: Post-hoc decorrelation check on sampled poses with zero/synthetic reverse work
    work_rev_raw = np.zeros(n_poses, dtype=float)
    dec_res = posthoc_decorrelation_correction(
        boresch_params=b_params,
        decoupled_coords_list=full_frames,
        work_rev_raw=work_rev_raw,
        temperature=temp_k,
        one_based=False,
        anchor_indices=(0, 1, 2, 3, 4, 5),
    )
    assert np.isfinite(float(dec_res["dg_insert_zwanzig_kcal"]))
    assert len(dec_res["boresch_energies_kcal"]) == n_poses
    # Mean U_boresch on exact 6-DOF harmonic Boltzmann sample should match equipartition 3 k_B T (~1.78 kcal/mol)
    assert float(dec_res["mean_boresch_energy_kcal"]) == pytest.approx(3.0 * KB_KCAL * temp_k, abs=0.25)


# ---------------------------------------------------------------------------
# Test 4: .work parser & QNEQABFESetup dry-run generation (neutral & coion +1)
# ---------------------------------------------------------------------------


def _prepare_charged_tyk2_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """Copy TYK2 ejm_31 ligand and protein to ``tmp_path``, shifting ligand charge to +1 and adding a bulk HOH."""
    lig_dir = tmp_path / "lig_plus1"
    lig_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".pdb", ".prm", ".sdf"):
        shutil.copy2(TYK2_DIR / f"ejm_31{ext}", lig_dir / f"ejm_31{ext}")

    # Shift first atom's partial charge in [atoms] by +1.000
    lib_lines = (TYK2_DIR / "ejm_31.lib").read_text().splitlines()
    out_lib: list[str] = []
    in_atoms = False
    shifted = False
    for line in lib_lines:
        s = line.strip()
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            out_lib.append(line)
            continue
        if in_atoms and not shifted and s and not s.startswith(("!", "*")):
            parts = line.split()
            if len(parts) >= 4:
                new_q = float(parts[3]) + 1.0
                out_lib.append(f"   {parts[0]:<4s}{parts[1]:<10s}{parts[2]:<15s}{new_q:>7.3f}")
                shifted = True
                continue
        out_lib.append(line)
    assert shifted
    lib_path = lig_dir / "ejm_31.lib"
    lib_path.write_text("\n".join(out_lib) + "\n")

    # Add a bulk HOH ~16 A from ligand COM (-3.3, 22.5, -29.5) and inside sphere_radius=25 A
    prot_copy = tmp_path / "protein_with_wat.pdb"
    prot_text = (TYK2_DIR / "protein_neutralized.pdb").read_text().rstrip() + "\n"
    bulk_wat = (
        "ATOM   4671  O   HOH A 901      12.700  22.500 -29.500  1.00  0.00           O  \n"
        "ATOM   4672  H1  HOH A 901      13.460  23.080 -29.500  1.00  0.00           H  \n"
        "ATOM   4673  H2  HOH A 901      11.940  23.080 -29.500  1.00  0.00           H  \n"
    )
    prot_copy.write_text(prot_text + bulk_wat)
    return lig_dir / "ejm_31.sdf", prot_copy


@pytest.mark.parametrize("mode,charge", [("neutral", 0), ("coion", 1)])
def test_neq_work_parser_and_setup_dry_run(tmp_path: Path, neq_mod, mode: str, charge: int):
    """Test 4: parse_neq_work_file & QNEQABFESetup dry-run for neutral (0) and coion (+1) modes."""
    from QligFEP.qabfe.neq import (
        QNEQABFEConfig,
        QNEQABFESetup,
        analyze_neq_abfe,
        parse_neq_work_file,
    )

    assert callable(analyze_neq_abfe)

    # Part A: .work parser
    work_path = tmp_path / "sample.work"
    work_path.write_text(
        """# Q_NEQ_ABFE_WORK_V1
# direction forward
# columns: step u lam_restr lam_elec lam_vdw dW W_total
   100  0.200000000000E+00  0.200000000000E+00  0.500000000000E+00  0.000000000000E+00 -0.500000000000E+00 -0.500000000000E+00
   200  0.400000000000E+00  0.400000000000E+00  0.100000000000E+01  0.000000000000E+00 -0.800000000000E+00 -0.130000000000E+01
   300  0.600000000000E+00  0.600000000000E+00  0.100000000000E+01  0.333333333333E+00 -0.400000000000E+00 -0.170000000000E+01
   400  0.800000000000E+00  0.800000000000E+00  0.100000000000E+01  0.666666666667E+00 -0.345678900000E+00 -0.204567890000E+01
   500  0.100000000000E+01  0.100000000000E+01  0.100000000000E+01  0.100000000000E+01 -0.300000000000E+00 -0.234567890000E+01
# FINAL_WORK  -0.234567890000E+01
"""
    )
    parsed = parse_neq_work_file(work_path)
    fw = float(parsed["final_work_kcal"])
    assert fw == pytest.approx(-2.3456789, abs=1e-9)

    with pytest.raises((FileNotFoundError, OSError, ValueError)):
        parse_neq_work_file(tmp_path / "does_not_exist.work")

    # Part B: QNEQABFESetup dry-run
    if not TYK2_DIR.is_dir():
        pytest.skip("Tyk2 test fixtures unavailable")

    if charge == 0:
        lig_sdf = TYK2_DIR / "ejm_31.sdf"
        prot_pdb = TYK2_DIR / "protein_neutralized.pdb"
    else:
        lig_sdf, prot_pdb = _prepare_charged_tyk2_inputs(tmp_path)

    workdir = tmp_path / f"neq_setup_{mode}"
    sig = inspect.signature(QNEQABFEConfig)
    params = sig.parameters
    charge_corr = "none" if mode == "neutral" else "coion"
    cfg_candidates = [
        (("out_dir", "work_dir", "workdir", "output_dir", "root_dir", "project_dir"), workdir),
        (("ligand_sdf", "ligand", "ligand_path", "lig_file"), lig_sdf),
        (("protein_pdb", "protein", "receptor", "receptor_pdb"), prot_pdb),
        (("mode", "abfe_mode", "cycle_mode"), "abfe"),
        (("charge_mode", "charge_correction", "charge_method"), charge_corr),
        (("ligand_charge", "net_charge", "charge"), charge),
        (("dry_run",), True),
        (("run_pb",), False),
        (("smoke",), True),
    ]
    cfg_kwargs: dict[str, Any] = {}
    for aliases, val in cfg_candidates:
        for k in aliases:
            if k in params:
                cfg_kwargs[k] = val
                break
    if dataclasses.is_dataclass(QNEQABFEConfig):
        field_names = {f.name for f in dataclasses.fields(QNEQABFEConfig)}
        cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in field_names}

    cfg = QNEQABFEConfig(**cfg_kwargs)
    setup = QNEQABFESetup(cfg)
    result = setup.run()
    assert isinstance(result, dict)

    # Verify generated .inp files contain [neq_abfe] section
    inp_files = list(workdir.rglob("*.inp"))
    neq_inps = [p for p in inp_files if "[neq_abfe]" in p.read_text()]
    assert neq_inps, f"Expected generated .inp files with [neq_abfe] under {workdir}"

    if mode == "coion":
        assert result.get("charge_mode") == "coion"
        fep_files = list(workdir.rglob("*.fep"))
        assert any("[decouple_groups]" in p.read_text() for p in fep_files), (
            "Expected [decouple_groups] in coion (+1) .fep files"
        )
