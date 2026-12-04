"""Unit and workflow tests for QligFEP.qabfe math, anchors, analysis, charge corrections, and setup."""

from __future__ import annotations

import dataclasses
import inspect
import logging
import math
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

KB_KCAL = 0.00198720425864083
ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"
GPCR_PDB = Path(os.environ.get("QABFE_TEST_GPCR_PDB", str(ROOT / "tutorials" / "membrane" / "inputs" / "protein_processed.pdb")))
APBS_BIN = Path("/projects/ilfgrid/apps/pymol/bin/apbs")


@pytest.fixture
def qabfe_pkg():
    """Require QligFEP.qabfe once merged at Gate 1; skip cleanly before merge."""
    return pytest.importorskip("QligFEP.qabfe")


def _extract_float(result, keys: tuple[str, ...]) -> float:
    if isinstance(result, (int, float, np.floating)):
        return float(result)
    if isinstance(result, dict):
        for k in keys:
            if k in result and result[k] is not None:
                return float(result[k])
    for k in keys:
        if hasattr(result, k):
            val = getattr(result, k)
            if val is not None:
                return float(val)
    if isinstance(result, tuple) and result:
        return float(result[0])
    raise AssertionError(f"Could not extract scalar float from {result!r} using keys {keys}")


def _make_boresch_params(
    BoreschParams,
    *,
    r0: float = 5.0,
    thA: float = 90.0,
    thB: float = 90.0,
    phA: float = 0.0,
    phB: float = 0.0,
    phC: float = 0.0,
    kr: float = 20.0,
    kthA: float = 100.0,
    kthB: float = 100.0,
    kphA: float = 100.0,
    kphB: float = 100.0,
    kphC: float = 100.0,
):
    """Construct BoreschParams regardless of minor field-naming conventions."""
    sig = inspect.signature(BoreschParams)
    params = sig.parameters
    alias_groups = [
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
        (("iA", "rec_a", "a_rec", "atom_A"), 1),
        (("iB", "rec_b", "b_rec", "atom_B"), 2),
        (("iC", "rec_c", "c_rec", "atom_C"), 3),
        (("ia", "lig_a", "a_lig", "atom_a"), 4),
        (("ib", "lig_b", "b_lig", "atom_b"), 5),
        (("ic", "lig_c", "c_lig", "atom_c"), 6),
    ]
    kwargs = {}
    used = set()
    for names, val in alias_groups:
        for name in names:
            if name in params and name not in used:
                kwargs[name] = val
                used.add(name)
                break
        else:
            # Case-insensitive fallback match
            lower_map = {p.lower(): p for p in params if p not in used}
            for name in names:
                if name.lower() in lower_map:
                    matched = lower_map[name.lower()]
                    kwargs[matched] = val
                    used.add(matched)
                    break

    # Fill any remaining required positional-or-keyword params with defaults
    for name, p in params.items():
        if name not in kwargs and p.default is inspect.Parameter.empty:
            if "anchor" in name.lower() or "atoms" in name.lower():
                kwargs[name] = (1, 2, 3, 4, 5, 6)
    return BoreschParams(**kwargs)


def _call_with_temp(fn, arg, temperature: float = 298.15):
    sig = inspect.signature(fn)
    kwargs = {}
    for tkey in ("temperature", "T", "temp", "temperature_K"):
        if tkey in sig.parameters:
            kwargs[tkey] = temperature
            break
    return fn(arg, **kwargs)


def _reference_boresch_analytical_abs(
    r0: float, thA_deg: float, thB_deg: float, kr: float, kthA: float, kthB: float, kphA: float, kphB: float, kphC: float, T: float
) -> float:
    """Reference |Delta G_restr| from Boresch et al. (2003) Eq. 32 in kcal/mol."""
    kbt = KB_KCAL * T
    v0 = 1660.53906660  # 1 M standard state volume in A^3
    sin_a = math.sin(math.radians(thA_deg))
    sin_b = math.sin(math.radians(thB_deg))
    k_prod = kr * kthA * kthB * kphA * kphB * kphC
    arg = (8.0 * math.pi**2 * v0 / (r0**2 * sin_a * sin_b)) * math.sqrt(k_prod) / ((2.0 * math.pi * kbt) ** 3)
    return abs(kbt * math.log(arg))


# ---------------------------------------------------------------------------
# 1. restraint_math tests
# ---------------------------------------------------------------------------


def test_analytical_vs_numerical_dg_restr_stiff_and_soft(qabfe_pkg, caplog):
    from QligFEP.qabfe.restraint_math import (
        BoreschParams,
        analytical_dg_restr,
        numerical_dg_restr,
    )

    T = 298.15
    stiff = _make_boresch_params(BoreschParams, r0=5.0, thA=90.0, thB=90.0, kr=20.0, kthA=100.0, kthB=100.0, kphA=100.0, kphB=100.0, kphC=100.0)
    dg_ana_stiff = float(_call_with_temp(analytical_dg_restr, stiff, T))
    dg_num_stiff, dg_ana_chk, abs_diff_stiff, warn_stiff = _call_with_temp(numerical_dg_restr, stiff, T)
    assert dg_ana_chk == pytest.approx(dg_ana_stiff, abs=1e-12)
    assert abs_diff_stiff < 0.05
    assert warn_stiff == ""

    expected_mag = _reference_boresch_analytical_abs(5.0, 90.0, 90.0, 20.0, 100.0, 100.0, 100.0, 100.0, 100.0, T)
    assert abs(dg_ana_stiff) == pytest.approx(expected_mag, rel=1e-3, abs=1e-2)
    assert dg_ana_stiff == pytest.approx(dg_num_stiff, abs=0.05)
    assert math.copysign(1.0, dg_ana_stiff) == math.copysign(1.0, dg_num_stiff)

    soft = _make_boresch_params(BoreschParams, r0=5.0, thA=60.0, thB=110.0, kr=2.0, kthA=2.0, kthB=2.0, kphA=2.0, kphB=2.0, kphC=2.0)
    dg_ana_soft = float(_call_with_temp(analytical_dg_restr, soft, T))
    dg_num_soft, _, abs_diff_soft, warn_soft = _call_with_temp(numerical_dg_restr, soft, T)

    assert np.isfinite(dg_ana_soft) and np.isfinite(dg_num_soft)
    assert math.copysign(1.0, dg_ana_soft) == math.copysign(1.0, dg_num_soft)
    assert math.copysign(1.0, dg_ana_soft) == math.copysign(1.0, dg_ana_stiff)
    assert abs(dg_num_soft) < abs(dg_num_stiff)
    assert warn_soft != "" or abs_diff_soft > 0.01

    # Collinearity warning near 0 or 180 deg
    near_collinear = _make_boresch_params(BoreschParams, r0=5.0, thA=2.0, thB=90.0)
    _, _, _, warn_col = _call_with_temp(numerical_dg_restr, near_collinear, T)
    assert warn_col != "", "Expected collinearity/anharmonicity warning for thetaA=2 deg"


def test_ligand_symmetry_correction_and_boresch_coords(qabfe_pkg):
    from rdkit import Chem
    from QligFEP.qabfe.restraint_math import (
        compute_boresch_coords,
        ligand_symmetry_correction,
    )

    T = 298.15
    mol_benz = Chem.MolFromSmiles("c1ccccc1")
    mol_asym = Chem.MolFromSmiles("CC(F)(Cl)Br")
    dg_benz = float(_call_with_temp(ligand_symmetry_correction, mol_benz, T))
    dg_asym = float(_call_with_temp(ligand_symmetry_correction, mol_asym, T))
    assert dg_asym == pytest.approx(0.0, abs=1e-12)
    assert abs(dg_benz) == pytest.approx(KB_KCAL * T * math.log(12.0), abs=1e-6)

    # Known orthogonal / 90-deg Boresch geometry (A, B, C, a, b, c) where r=|A-a|, thA=B-A-a, thB=A-a-b
    pA = np.array([1.0, 0.0, 0.0])
    pB = np.array([0.0, 0.0, 0.0])
    pC = np.array([0.0, 1.0, 0.0])
    pa = np.array([1.0, 0.0, 4.0])
    pb = np.array([2.0, 0.0, 4.0])
    pc = np.array([2.0, 1.0, 4.0])
    coords = np.vstack([pA, pB, pC, pa, pb, pc])
    res = compute_boresch_coords(coords, (0, 1, 2, 3, 4, 5))
    r_val, thA_val, thB_val = float(res[0]), float(res[1]), float(res[2])
    assert r_val == pytest.approx(4.0, abs=1e-6)
    assert thA_val == pytest.approx(90.0, abs=1e-4)
    assert thB_val == pytest.approx(90.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. anchors selection tests
# ---------------------------------------------------------------------------


def test_select_boresch_anchors_rejects_collinear_and_handles_wraparound(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.anchors import select_boresch_anchors

    rng = np.random.default_rng(7)
    n_frames = 30

    # Build a synthetic multi-model PDB with 5 protein residues (CA/C/N) + 4-atom LIG,
    # including collinear candidate atoms and a dihedral crossing +/-180 deg across frames.
    prot_base = [
        ("CA", "ALA", 1, np.array([-5.0, 0.0, 0.0])),
        ("CA", "ALA", 2, np.array([0.0, 2.0, 0.0])),
        ("CA", "ALA", 3, np.array([0.0, 0.0, 0.0])),
        ("CA", "ALA", 4, np.array([1.5, 0.0, 0.0])),
        ("CA", "ALA", 5, np.array([3.0, 0.0, 0.0])),
        ("CA", "ALA", 6, np.array([8.0, 0.0, 0.0])),
    ]
    lig_base = [
        ("C1", "LIG", 10, np.array([5.0, 0.0, 0.0])),
        ("C2", "LIG", 10, np.array([5.0, 2.0, 0.0])),
        ("C3", "LIG", 10, np.array([6.5, 2.0, 0.0])),
        ("C4", "LIG", 10, np.array([6.5, 3.5, 0.2])),
    ]
    all_base = prot_base + lig_base
    topo_pdb = tmp_path / "complex.pdb"
    traj_pdb = tmp_path / "traj.pdb"

    def _fmt_frame(coords: np.ndarray) -> list[str]:
        out = []
        for idx, ((aname, rname, resid, _), xyz) in enumerate(zip(all_base, coords), start=1):
            rec = "HETATM" if rname == "LIG" else "ATOM  "
            out.append(
                f"{rec}{idx:5d}  {aname:<3s} {rname:>3s} A{resid:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C"
            )
        return out

    base_xyz = np.array([x[3] for x in all_base], dtype=float)
    topo_pdb.write_text("\n".join(_fmt_frame(base_xyz)) + "\nEND\n")

    models: list[str] = []
    for fi in range(n_frames):
        xyz = base_xyz + rng.normal(0.0, 0.03, size=base_xyz.shape)
        xyz[1, 2] = 0.04 if fi % 2 == 0 else -0.04
        models.append(f"MODEL     {fi + 1:4d}")
        models.extend(_fmt_frame(xyz))
        models.append("ENDMDL")
    traj_pdb.write_text("\n".join(models) + "\nEND\n")

    params, diag = select_boresch_anchors(topo_pdb, trajectory_path=traj_pdb, lig_resname="LIG")
    anchors = (params.iA, params.iB, params.iC, params.ia, params.ib, params.ic)
    assert len(set(anchors[:3])) == 3
    assert len(set(anchors[3:])) == 3
    assert 45.0 < params.thA0_deg < 135.0
    assert 45.0 < params.thB0_deg < 135.0
    assert 3.0 <= params.r0 <= 12.0
    assert diag["n_frames"] == n_frames


# ---------------------------------------------------------------------------
# 3. analysis (BAR, MBAR, statistical_inefficiency, stage/cycle) tests
# ---------------------------------------------------------------------------


def test_bar_mbar_gaussian_ensembles_and_stat_ineff(qabfe_pkg):
    from QligFEP.qabfe.analysis import (
        analyze_abfe,
        analyze_stage,
        solve_bar,
        solve_mbar,
        statistical_inefficiency,
    )

    assert callable(analyze_stage) and callable(analyze_abfe)

    rng = np.random.default_rng(2026)
    T = 298.15
    beta = 1.0 / (KB_KCAL * T)

    # 4 overlapping harmonic states with identical curvature k=2.0 -> exact dF = c_k
    k = 2.0
    mus = [0.0, 0.8, 1.6, 2.4]
    offsets = [0.0, 0.5, 1.2, 2.0]
    n_per_state = 4000
    sigma = 1.0 / math.sqrt(beta * k)

    samples = [rng.normal(mu, sigma, size=n_per_state) for mu in mus]

    # Pairwise BAR across adjacent states
    bar_sum = 0.0
    for idx in range(len(mus) - 1):
        x_f = samples[idx]
        x_r = samples[idx + 1]
        w_fwd = (0.5 * k * (x_f - mus[idx + 1]) ** 2 + offsets[idx + 1]) - (
            0.5 * k * (x_f - mus[idx]) ** 2 + offsets[idx]
        )
        w_rev = (0.5 * k * (x_r - mus[idx]) ** 2 + offsets[idx]) - (
            0.5 * k * (x_r - mus[idx + 1]) ** 2 + offsets[idx + 1]
        )
        res_bar = _call_with_temp(
            lambda wf, **kw: solve_bar(wf, w_rev, **kw),
            w_fwd,
            T,
        )
        df_pair = _extract_float(res_bar, ("delta_g", "delta_f", "df", "dG", "delta_g_kcal"))
        assert df_pair == pytest.approx(offsets[idx + 1] - offsets[idx], abs=0.05)
        bar_sum += df_pair
    assert bar_sum == pytest.approx(offsets[-1] - offsets[0], abs=0.06)

    # MBAR on the full potential matrix u_kn (shape K x N_tot) in PHYSICAL units (kcal/mol).
    # solve_mbar applies beta internally and returns kcal/mol; verify that contract against
    # (a) the analytic harmonic free energies and (b) an independent self-consistent MBAR
    # iteration on reduced potentials, at two temperatures with UNEQUAL curvatures (a
    # units/beta error cannot cancel there, unlike a constant-offset equal-curvature case).
    def _independent_reduced_mbar(u_red: np.ndarray, n_k: np.ndarray, n_iter: int = 20000) -> np.ndarray:
        from scipy.special import logsumexp as _lse

        f = np.zeros(u_red.shape[0])
        log_n = np.log(n_k.astype(float))
        for _ in range(n_iter):
            log_den = _lse((f + log_n)[:, None] - u_red, axis=0)
            f_new = -_lse(-u_red - log_den[None, :], axis=1)
            f_new -= f_new[0]
            if np.max(np.abs(f_new - f)) < 1e-12:
                f = f_new
                break
            f = f_new
        return f  # reduced (dimensionless) free energies, f[0] == 0

    curvatures = [1.0, 1.7, 2.6, 4.0]
    centers = [0.0, 0.3, 0.6, 0.9]
    consts = [0.0, 0.4, 0.9, 1.5]
    for T_m in (298.15, 400.0):
        beta_m = 1.0 / (KB_KCAL * T_m)
        rng_m = np.random.default_rng(int(T_m))
        n_m = 3000
        xs = np.concatenate(
            [rng_m.normal(mu, 1.0 / math.sqrt(beta_m * kk), size=n_m) for mu, kk in zip(centers, curvatures)]
        )
        u_phys = np.vstack([0.5 * kk * (xs - mu) ** 2 + c for mu, kk, c in zip(centers, curvatures, consts)])
        n_k = np.array([n_m] * len(curvatures), dtype=int)

        f_k, df_k, overlap = solve_mbar(u_phys, n_k, temperature=T_m)  # kcal/mol in, kcal/mol out
        f_ref = _independent_reduced_mbar(beta_m * u_phys, n_k) / beta_m
        np.testing.assert_allclose(f_k, f_ref, atol=1e-6)

        # Analytic: F_k = c_k - kT ln sqrt(2 pi kT / k_k)  ->  dF_0k = dc + (kT/2) ln(k_k / k_0)
        f_exact = np.array(
            [c - consts[0] + 0.5 / beta_m * math.log(kk / curvatures[0]) for c, kk in zip(consts, curvatures)]
        )
        np.testing.assert_allclose(f_k, f_exact, atol=0.03)
        assert np.all(np.isfinite(df_k)) and df_k[0] == 0.0 and np.all(df_k[1:] > 0.0)

        ov = np.asarray(overlap, dtype=float)
        assert ov.shape == (len(curvatures), len(curvatures))
        assert np.all(ov >= -1e-12)
        np.testing.assert_allclose(ov.sum(axis=1), 1.0, atol=1e-6)
        assert np.all(np.diag(ov, k=1) > 0.05)

    # Statistical inefficiency: white noise ~ 1.0, AR(1) rho=0.8 ~ (1+rho)/(1-rho) = 9.0
    iid = rng.normal(size=5000)
    g_iid = float(statistical_inefficiency(iid))
    assert 1.0 <= g_iid < 1.3

    rho = 0.8
    ar = np.empty(10000, dtype=float)
    ar[0] = rng.normal()
    eps = rng.normal(scale=math.sqrt(1.0 - rho**2), size=len(ar))
    for t in range(1, len(ar)):
        ar[t] = rho * ar[t - 1] + eps[t]
    g_ar = float(statistical_inefficiency(ar))
    assert 6.0 < g_ar < 13.0


# ---------------------------------------------------------------------------
# 4. charge_correction & APBS validation tests
# ---------------------------------------------------------------------------


def _write_synthetic_membrane_pdb(path: Path) -> None:
    """Create a synthetic membrane+water PDB with POPC slab in z in [-15, 15] and bulk HOH."""
    lines: list[str] = []
    serial = 1
    # Protein / ligand core near origin
    for res_id, (x, y, z) in enumerate([(0.0, 0.0, 0.0), (2.0, 1.0, 1.0), (-2.0, -1.0, -1.0)], start=1):
        lines.append(
            f"ATOM  {serial:5d}  CA  ALA A{res_id:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
        serial += 1

    # Lipid slab (POPC) spanning z in [-15, 15]
    resid = 10
    for ix in (-14.0, -7.0, 7.0, 14.0):
        for iy in (-14.0, -7.0, 7.0, 14.0):
            for iz in (-14.0, -5.0, 5.0, 14.0):
                lines.append(
                    f"ATOM  {serial:5d}  P   POPC {resid:4d}    {ix:8.3f}{iy:8.3f}{iz:8.3f}  1.00  0.00           P"
                )
                serial += 1
                resid += 1

    # Bulk water molecules above and below the slab (|z| in [21, 28], well inside 35 A sphere)
    for ix, iy, iz in [
        (5.0, 5.0, 23.0),
        (-6.0, 4.0, 24.0),
        (12.0, -10.0, 25.0),
        (-10.0, -10.0, -24.0),
        (0.0, 0.0, 2.0),  # pore water inside membrane / near origin (should NOT be chosen)
    ]:
        lines.append(f"ATOM  {serial:5d}  O   HOH  {resid:4d}    {ix:8.3f}{iy:8.3f}{iz:8.3f}  1.00  0.00           O")
        lines.append(
            f"ATOM  {serial+1:5d}  H1  HOH  {resid:4d}    {ix+0.76:8.3f}{iy+0.58:8.3f}{iz:8.3f}  1.00  0.00           H"
        )
        lines.append(
            f"ATOM  {serial+2:5d}  H2  HOH  {resid:4d}    {ix-0.76:8.3f}{iy+0.58:8.3f}{iz:8.3f}  1.00  0.00           H"
        )
        serial += 3
        resid += 1

    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def test_coion_water_selection_and_membrane_detection(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.charge_correction import (
        build_coion_water_leg_position,
        detect_membrane_slab,
        select_coion_water,
    )

    syn_pdb = tmp_path / "membrane_sys.pdb"
    _write_synthetic_membrane_pdb(syn_pdb)

    slab = detect_membrane_slab(syn_pdb)
    assert slab is not None
    if isinstance(slab, dict):
        zmin = float(slab.get("z_min", slab.get("zmin")))
        zmax = float(slab.get("z_max", slab.get("zmax")))
    elif hasattr(slab, "z_min"):
        zmin, zmax = float(slab.z_min), float(slab.z_max)
    else:
        zmin, zmax = float(slab[0]), float(slab[1])
    assert zmin <= -10.0 and zmax >= 10.0

    sel = select_coion_water(syn_pdb, center=(0.0, 0.0, 0.0), sphere_radius=35.0)
    if isinstance(sel, dict):
        xyz = np.asarray(sel.get("xyz", sel.get("coord", sel.get("coords"))), dtype=float)
    elif hasattr(sel, "xyz"):
        xyz = np.asarray(sel.xyz, dtype=float)
    elif hasattr(sel, "coords"):
        xyz = np.asarray(sel.coords, dtype=float)
    else:
        xyz = np.asarray(sel, dtype=float)

    if xyz.ndim == 2:
        xyz = xyz[0]
    if xyz.size == 3:
        assert abs(xyz[2]) > 15.0, f"Selected co-ion water z={xyz[2]} lies inside membrane slab"
        assert np.linalg.norm(xyz) > 10.0

    # Test real membrane GPCR PDB if present on cluster (reference pocket sphere center)
    if GPCR_PDB.is_file():
        gpcr_slab = detect_membrane_slab(GPCR_PDB)
        assert gpcr_slab is not None
        gpcr_water = select_coion_water(GPCR_PDB, center=(-2.061, 2.551, 10.682), sphere_radius=25.0)
        assert gpcr_water is not None

    pos_info = build_coion_water_leg_position(center=(0.0, 0.0, 0.0), r_ion=18.0)
    pos = np.asarray(pos_info["O"] if isinstance(pos_info, dict) and "O" in pos_info else pos_info["xyz"] if isinstance(pos_info, dict) else pos_info, dtype=float)
    assert pos.shape == (3,)
    assert np.linalg.norm(pos) == pytest.approx(18.0, abs=1e-6)


def test_analytical_born_sphere_and_apbs_validation(tmp_path: Path, qabfe_pkg):
    from QligFEP.qabfe.charge_correction import (
        analytical_born_sphere,
        compute_pb_outer_sphere_correction,
    )

    assert callable(compute_pb_outer_sphere_correction)

    # Exact Born sphere check: -332.0637 * (q2^2 - q1^2) / (2 * R) * (1/eps_in - 1/eps_out)
    r_sphere = 20.0
    eps_in, eps_out = 1.0, 80.0
    sig = inspect.signature(analytical_born_sphere)
    if len(sig.parameters) >= 4:
        dg_1 = float(analytical_born_sphere(1.0, r_sphere, eps_in, eps_out))
        dg_2 = float(analytical_born_sphere(2.0, r_sphere, eps_in, eps_out))
    else:
        dg_1 = float(analytical_born_sphere(1.0, r_sphere))
        dg_2 = float(analytical_born_sphere(2.0, r_sphere))

    expected_mag = 332.0637 / (2.0 * r_sphere) * (1.0 / eps_in - 1.0 / eps_out)
    assert abs(dg_1) == pytest.approx(expected_mag, rel=1e-3)
    assert dg_2 == pytest.approx(4.0 * dg_1, rel=1e-6)

    if APBS_BIN.is_file():
        # Run a quick APBS 1.5 sphere validation with a +1e test ion inside R=20 A cavity
        pqr = tmp_path / "sphere_ion.pqr"
        pqr.write_text("ATOM      1  NA   SOD     1       0.000   0.000   0.000  1.0000 20.0000\nEND\n")
        in_file = tmp_path / "apbs.in"
        in_file.write_text(
            f"""read
    mol pqr {pqr.name}
end
elec name solv
    mg-auto
    dime 65 65 65
    cglen 90.0 90.0 90.0
    fglen 60.0 60.0 60.0
    cgcent mol 1
    fgcent mol 1
    mol 1
    lpbe
    bcfl sdh
    pdie 1.0
    sdie 80.0
    srfm mol
    chgm spl2
    sdens 10.0
    srad 0.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce no
end
elec name vac
    mg-auto
    dime 65 65 65
    cglen 90.0 90.0 90.0
    fglen 60.0 60.0 60.0
    cgcent mol 1
    fgcent mol 1
    mol 1
    lpbe
    bcfl sdh
    pdie 1.0
    sdie 1.0
    srfm mol
    chgm spl2
    sdens 10.0
    srad 0.0
    swin 0.3
    temp 298.15
    calcenergy total
    calcforce no
end
print elecEnergy solv - vac end
quit
"""
        )
        proc = subprocess.run([str(APBS_BIN), str(in_file.name)], cwd=tmp_path, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, proc.stderr
        # APBS outputs kJ/mol -> convert to kcal/mol (divide by 4.184)
        kj_vals = [float(line.split()[-2]) for line in proc.stdout.splitlines() if "Global net ELEC energy" in line]
        assert kj_vals, proc.stdout
        apbs_kcal = abs(kj_vals[-1]) / 4.184
        assert apbs_kcal == pytest.approx(abs(dg_1), rel=0.15)


# ---------------------------------------------------------------------------
# 5. QABFEConfig & QABFESetup dry-run workflow tests
# ---------------------------------------------------------------------------


def _build_qabfe_config(QABFEConfig, workdir: Path, *, mode: str, charge: int):
    """Instantiate QABFEConfig for neutral, coion (+1), pb (+1), or hydration modes."""
    prot_pdb = TYK2_DIR / "protein_neutralized.pdb"
    lig_sdf = TYK2_DIR / "ejm_31.sdf"
    lig_pdb = TYK2_DIR / "ejm_31.pdb"

    sig = inspect.signature(QABFEConfig)
    params = sig.parameters
    kwargs: dict = {}

    is_hydration = mode == "hydration"
    charge_corr = "none" if mode in {"neutral", "hydration"} else mode

    candidates = {
        ("out_dir", "work_dir", "workdir", "output_dir", "root_dir", "project_dir"): workdir,
        ("ligand", "ligand_path", "ligand_sdf", "ligand_pdb", "lig_file"): lig_sdf if lig_sdf.is_file() else lig_pdb,
        ("protein", "protein_pdb", "receptor", "receptor_pdb"): None if is_hydration else prot_pdb,
        ("mode", "abfe_mode", "cycle_mode", "leg_mode"): "hydration" if is_hydration else "abfe",
        ("charge_correction", "charge_method", "charge_mode"): charge_corr,
        ("ligand_charge", "net_charge", "charge"): charge,
        ("dry_run",): True,
        ("run_pb",): False,
    }
    for keys, val in candidates.items():
        for k in keys:
            if k in params:
                kwargs[k] = val
                break

    if dataclasses.is_dataclass(QABFEConfig):
        field_names = {f.name for f in dataclasses.fields(QABFEConfig)}
        kwargs = {k: v for k, v in kwargs.items() if k in field_names}

    return QABFEConfig(**kwargs)


@pytest.mark.parametrize(
    "mode,charge",
    [
        ("neutral", 0),
        ("coion", 1),
        ("pb", 1),
        ("hydration", 0),
    ],
)
def test_qabfe_setup_dry_run_modes(tmp_path: Path, qabfe_pkg, mode: str, charge: int):
    from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

    if not TYK2_DIR.is_dir():
        pytest.skip("Tyk2 test fixtures unavailable")

    workdir = tmp_path / f"run_{mode}"
    cfg = _build_qabfe_config(QABFEConfig, workdir, mode=mode, charge=charge)
    setup = QABFESetup(cfg)
    result = setup.run()
    assert isinstance(result, dict)
    assert result.get("mode") == ("hydration" if mode == "hydration" else "abfe")
    assert result.get("charge_mode") == ("none" if mode in {"neutral", "hydration"} else mode)
