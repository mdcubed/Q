"""Section 6 acceptance tests for QABFE Membrane PB Charge-Correction Fixes (Fixes 1-4)
and Section 5 constraints (--vdw-complex-ns, hmr_qatoms=False default).

Covers all four acceptance criteria from the QABFE Membrane PB Charge-Correction specification:
  1. Slab detection on realistic POPC bilayers (Lipid21, popc_hugo, CHARMM naming):
     thickness strictly in [24.0, 40.0] A, excluding choline N and phosphate P;
     --membrane-slab override and [15.0, 42.0] A validation.
  2. Interior vs exterior dielectric map & hard co-ion shell assertion:
     planar membrane slab strictly outside r > R; inside r <= R starts from
     eps_water and paints eps_membrane ONLY near actual lipid hydrophobic atoms;
     dielx/y/z_inf == eps_water at coion_xyz and [coion_xyz +/- 3.5 A] (outside
     its cavity) even when coion_z in [z_min, z_max]; validate_coion_dielectric_shell
     fails fast when lipid/protein touches the shell; select_coion_water enforces
     min_lipid_dist >= 5.0 A.
  3. Co-ion & series-center sensitivity + Fix 3 env_charge_mode + Fix 4 manifest:
     exact 3D finite-difference LPBE verification on generated OpenDX + PQR files
     showing max|Delta dg_charge_complex| < 0.25 kcal/mol across valid cap waters
     and |dg_charge_complex| < 1.0 kcal/mol; elimination of monolithic r=0 charge
     in coion_residual mode; shared --sphere-center & full Fix 4 provenance.
  4. Post-hoc 13-ligand cationic POPC series regression gate:
     eliminates the -5..+3 kcal/mol discontinuity, achieves |dg_charge_complex| < 1.0
     kcal/mol across all 13 ligands, and preserves Pearson r >= 0.78.
  5. Section 5 constraints:
     --vdw-complex-ns independently configures complex/3.vdw without altering other
     stages; hmr_qatoms=False default (opt-in --hmr-qatoms) across qabfe/qligfep/qresfep.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = REPO_ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"
TYK2_LIG = TYK2_DIR / "ejm_31.sdf"
TYK2_PROT = TYK2_DIR / "protein_neutralized.pdb"

# Coulomb factor e^2 / (4*pi*eps0) in kcal/mol * A
COULOMB_KCAL_A = 332.0637138


def _kv_map(inp_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in inp_text.splitlines():
        s = line.strip()
        if not s or s.startswith(("[", "!", "#")):
            continue
        parts = s.split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1]
    return out


def _fmt_pdb_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str = "",
    record: str = "ATOM  ",
) -> str:
    nm = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    el = element or "".join(ch for ch in name if ch.isalpha())[:1]
    return (
        f"{record:<6}{serial:5d} {nm:4s} {resname:<4s}{chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"
    )


def _write_realistic_popc_gpcr_pdb(
    path: Path,
    *,
    scheme: str = "lipid21",
    resname: str = "POP",
    n_lipids_per_leaflet: int = 24,
    include_protein: bool = True,
    include_ligand: bool = True,
    include_waters: bool = True,
) -> Path:
    """Build a realistic POPC GPCR PDB with headgroup N (~+/-27.5 A), P (~+/-20 A),
    glycerol/ester O & C (~+/-17..19 A), and acyl-tail carbons ([-15.5, +15.5] A),
    plus a 7TM helix ring around r_xy = 10.5 A, ligand at origin, and waters.
    """
    lines: list[str] = []
    serial = 1
    resseq = 1

    if include_protein:
        for h_idx in range(7):
            ang = 2.0 * np.pi * h_idx / 7.0
            for z_val in np.linspace(-16.0, 14.0, 11):
                x = 10.5 * np.cos(ang)
                y = 10.5 * np.sin(ang)
                lines.append(_fmt_pdb_line(serial, "CA", "ALA", "A", resseq, x, y, float(z_val), "C"))
                serial += 1
                resseq += 1

    if include_ligand:
        lines.append(_fmt_pdb_line(serial, "C1", "LIG", "L", resseq, 0.0, 0.0, 0.0, "C", record="HETATM"))
        serial += 1
        resseq += 1

    rng = np.random.default_rng(12345)
    for leaflet in (-1.0, 1.0):
        for i in range(n_lipids_per_leaflet):
            ang = 2.0 * np.pi * i / n_lipids_per_leaflet + (0.15 if leaflet > 0 else 0.0)
            rad = 17.5 + 7.5 * (i % 3) / 2.0
            cx = rad * np.cos(ang)
            cy = rad * np.sin(ang)
            jitter = float(rng.uniform(-0.8, 0.8))

            if scheme == "lipid21":
                n_name, p_name = "N31", "P31"
                head_c = [("C11", 25.0), ("C12", 24.0), ("C13", 28.0), ("C14", 28.5), ("C15", 27.5)]
                glyc_c = [("C1", 18.5), ("C2", 18.0), ("C3", 17.8), ("C21", 16.8), ("C31", 16.5)]
                ester_o = [("O13", 21.0), ("O14", 20.5), ("O21", 17.2), ("O31", 17.0)]
                acyl_names = [f"C2{k}" for k in range(2, 16)] + [f"C3{k}" for k in range(2, 16)]
            elif scheme == "popc_hugo":
                n_name, p_name = "N4", "P8"
                head_c = [("C1", 28.0), ("C2", 28.5), ("C3", 27.5), ("C5", 25.0), ("C6", 23.5)]
                glyc_c = [("C12", 18.5), ("C13", 18.0), ("C14", 17.5), ("C15", 16.8), ("C34", 16.5)]
                ester_o = [("O7", 21.0), ("O9", 20.5), ("O10", 20.0), ("O11", 19.5), ("O16", 17.0), ("O35", 16.8)]
                acyl_names = [f"C{k}" for k in range(17, 33)] + [f"C{k}" for k in range(36, 50)]
            else:  # CHARMM naming
                n_name, p_name = "N", "P"
                head_c = [("C11", 25.0), ("C12", 24.0), ("C13", 28.0), ("C14", 28.5), ("C15", 27.5)]
                glyc_c = [("C1", 18.5), ("C2", 18.0), ("C3", 17.8), ("C21", 16.8), ("C31", 16.5)]
                ester_o = [("O13", 21.0), ("O14", 20.5), ("O21", 17.2), ("O31", 17.0)]
                acyl_names = [f"C2{k}" for k in range(2, 16)] + [f"C3{k}" for k in range(2, 16)]

            # Polar choline N (~+/-27.5 A, giving raw lipid span ~56 A)
            lines.append(_fmt_pdb_line(serial, n_name, resname, "M", resseq, cx, cy, leaflet * (27.5 + jitter), "N"))
            serial += 1
            # Phosphate P (~+/-20 A, P-P = 40 A)
            lines.append(_fmt_pdb_line(serial, p_name, resname, "M", resseq, cx, cy, leaflet * (20.0 + jitter), "P"))
            serial += 1
            for cname, zabs in head_c:
                lines.append(_fmt_pdb_line(serial, cname, resname, "M", resseq, cx, cy, leaflet * (zabs + jitter), "C"))
                serial += 1
            for cname, zabs in glyc_c:
                lines.append(_fmt_pdb_line(serial, cname, resname, "M", resseq, cx, cy, leaflet * (zabs + jitter), "C"))
                serial += 1
            for oname, zabs in ester_o:
                lines.append(_fmt_pdb_line(serial, oname, resname, "M", resseq, cx, cy, leaflet * (zabs + jitter), "O"))
                serial += 1

            for idx_a, aname in enumerate(acyl_names):
                frac = idx_a / max(1, len(acyl_names) - 1)
                z_acyl = leaflet * (15.5 - 14.5 * frac + 0.3 * jitter)
                lines.append(_fmt_pdb_line(serial, aname, resname, "M", resseq, cx, cy, float(z_acyl), "C"))
                serial += 1
            resseq += 1

    if include_waters:
        wat_positions = [
            (0.0, 0.0, 19.0),     # cap water above slab, far from protein & lipid
            (2.0, -1.5, 14.0),    # vestibule water INSIDE slab z-band, far from lipid
            (15.5, 0.0, 10.0),    # lipid-proximal water (~2 A from lipid at r_xy=17.5 -> must reject!)
            (0.0, 0.0, -19.5),    # intracellular cap water
        ]
        for wx, wy, wz in wat_positions:
            lines.append(_fmt_pdb_line(serial, "O", "HOH", "W", resseq, wx, wy, wz, "O"))
            serial += 1
            lines.append(_fmt_pdb_line(serial, "H1", "HOH", "W", resseq, wx + 0.76, wy + 0.58, wz, "H"))
            serial += 1
            lines.append(_fmt_pdb_line(serial, "H2", "HOH", "W", resseq, wx - 0.76, wy + 0.58, wz, "H"))
            serial += 1
            resseq += 1

    lines.append("END\n")
    path.write_text("".join(lines))
    return path


def _read_opendx(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Read an OpenDX scalar grid written by charge_correction._write_opendx."""
    lines = path.read_text().splitlines()
    nx = ny = nz = 0
    origin = np.zeros(3, dtype=float)
    h = 0.0
    data_start = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("object 1 class gridpositions counts"):
            parts = s.split()
            nx, ny, nz = int(parts[-3]), int(parts[-2]), int(parts[-1])
        elif s.startswith("origin"):
            parts = s.split()
            origin = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float)
        elif s.startswith("delta") and h == 0.0:
            parts = s.split()
            h = float(parts[1])
        elif "data follows" in s:
            data_start = idx + 1
            break
    vals: list[float] = []
    n_tot = nx * ny * nz
    for ln in lines[data_start:]:
        s = ln.strip()
        if not s or s.startswith(("attribute", "object", "component")):
            break
        vals.extend(float(tok) for tok in s.split())
        if len(vals) >= n_tot:
            break
    arr = np.asarray(vals[:n_tot], dtype=float).reshape((nx, ny, nz))
    return arr, origin, h


def _parse_pqr_xyzq(path: Path) -> np.ndarray:
    rows: list[list[float]] = []
    for ln in path.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            parts = ln.split()
            rows.append([float(parts[-5]), float(parts[-4]), float(parts[-3]), float(parts[-2])])
    return np.asarray(rows, dtype=float) if rows else np.empty((0, 4), dtype=float)


def _solve_fd_lpbe_energy_kcal(
    pqr_path: Path,
    dielx_path: Path,
    diely_path: Path,
    dielz_path: Path,
    eps_boundary: float,
) -> float:
    """Solve the 3D finite-difference Poisson equation -div(eps grad phi) = 4*pi*rho
    on the exact staggered OpenDX dielectric maps written by compute_pb_outer_sphere_correction,
    returning total electrostatic energy (0.5 * sum_i q_i phi(r_i)) in kcal/mol.

    Because both 'fin' and 'inf' solves share the exact same grid and charge splatting,
    grid self-energy cancels identically in (E_inf - E_fin).
    """
    ex, origin_x, h = _read_opendx(dielx_path)
    ey, _, _ = _read_opendx(diely_path)
    ez, _, _ = _read_opendx(dielz_path)
    # Vertex origin: dielx is shifted by +0.5*h in x
    origin = np.array([origin_x[0] - 0.5 * h, origin_x[1], origin_x[2]], dtype=float)

    atoms = _parse_pqr_xyzq(pqr_path)
    if atoms.size == 0 or np.all(np.abs(atoms[:, 3]) < 1e-12):
        return 0.0

    nx, ny, nz = ex.shape
    mx, my, mz = nx - 2, ny - 2, nz - 2
    n_int = mx * my * mz

    xs = origin[0] + np.arange(nx) * h
    ys = origin[1] + np.arange(ny) * h
    zs = origin[2] + np.arange(nz) * h
    phi_bdy = np.zeros((nx, ny, nz), dtype=float)
    bdy_mask = np.zeros((nx, ny, nz), dtype=bool)
    bdy_mask[0, :, :] = bdy_mask[-1, :, :] = True
    bdy_mask[:, 0, :] = bdy_mask[:, -1, :] = True
    bdy_mask[:, :, 0] = bdy_mask[:, :, -1] = True
    bi, bj, bk = np.nonzero(bdy_mask)
    b_pts = np.column_stack([xs[bi], ys[bj], zs[bk]])
    b_pot = np.zeros(len(bi), dtype=float)
    for ax, ay, az, aq in atoms:
        if abs(aq) < 1e-12:
            continue
        r = np.linalg.norm(b_pts - np.array([ax, ay, az]), axis=1)
        b_pot += aq / (eps_boundary * np.maximum(r, 0.5 * h))
    phi_bdy[bi, bj, bk] = b_pot

    rhs_full = np.zeros((nx, ny, nz), dtype=float)
    splats: list[tuple[float, list[tuple[int, int, int, float]]]] = []
    for ax, ay, az, aq in atoms:
        if abs(aq) < 1e-12:
            continue
        fx = (ax - origin[0]) / h
        fy = (ay - origin[1]) / h
        fz = (az - origin[2]) / h
        ix = int(np.clip(np.floor(fx), 1, nx - 3))
        iy = int(np.clip(np.floor(fy), 1, ny - 3))
        iz = int(np.clip(np.floor(fz), 1, nz - 3))
        tx, ty, tz = fx - ix, fy - iy, fz - iz
        weights: list[tuple[int, int, int, float]] = []
        for dx, wx in ((0, 1.0 - tx), (1, tx)):
            for dy, wy in ((0, 1.0 - ty), (1, ty)):
                for dz, wz in ((0, 1.0 - tz), (1, tz)):
                    w = wx * wy * wz
                    rhs_full[ix + dx, iy + dy, iz + dz] += (4.0 * np.pi / h) * aq * w
                    weights.append((ix + dx, iy + dy, iz + dz, w))
        splats.append((aq, weights))

    cx_p = ex[1:-1, 1:-1, 1:-1]
    cx_m = ex[0:-2, 1:-1, 1:-1]
    cy_p = ey[1:-1, 1:-1, 1:-1]
    cy_m = ey[1:-1, 0:-2, 1:-1]
    cz_p = ez[1:-1, 1:-1, 1:-1]
    cz_m = ez[1:-1, 1:-1, 0:-2]

    rhs = rhs_full[1:-1, 1:-1, 1:-1].copy()
    rhs[0, :, :] += cx_m[0, :, :] * phi_bdy[0, 1:-1, 1:-1]
    rhs[-1, :, :] += cx_p[-1, :, :] * phi_bdy[-1, 1:-1, 1:-1]
    rhs[:, 0, :] += cy_m[:, 0, :] * phi_bdy[1:-1, 0, 1:-1]
    rhs[:, -1, :] += cy_p[:, -1, :] * phi_bdy[1:-1, -1, 1:-1]
    rhs[:, :, 0] += cz_m[:, :, 0] * phi_bdy[1:-1, 1:-1, 0]
    rhs[:, :, -1] += cz_p[:, :, -1] * phi_bdy[1:-1, 1:-1, -1]

    diag = (cx_p + cx_m + cy_p + cy_m + cz_p + cz_m).ravel()
    idx = np.arange(n_int).reshape((mx, my, mz))

    rows_l = [idx.ravel()]
    cols_l = [idx.ravel()]
    vals_l = [diag]

    r_xp = idx[:-1, :, :].ravel()
    c_xp = idx[1:, :, :].ravel()
    v_xp = -cx_p[:-1, :, :].ravel()
    rows_l.extend([r_xp, c_xp])
    cols_l.extend([c_xp, r_xp])
    vals_l.extend([v_xp, v_xp])

    r_yp = idx[:, :-1, :].ravel()
    c_yp = idx[:, 1:, :].ravel()
    v_yp = -cy_p[:, :-1, :].ravel()
    rows_l.extend([r_yp, c_yp])
    cols_l.extend([c_yp, r_yp])
    vals_l.extend([v_yp, v_yp])

    r_zp = idx[:, :, :-1].ravel()
    c_zp = idx[:, :, 1:].ravel()
    v_zp = -cz_p[:, :, :-1].ravel()
    rows_l.extend([r_zp, c_zp])
    cols_l.extend([c_zp, r_zp])
    vals_l.extend([v_zp, v_zp])

    mat = sparse.csr_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(n_int, n_int),
    )
    inv_diag = sparse.diags(1.0 / np.maximum(diag, 1e-12))
    tol_kwarg = "rtol" if "rtol" in inspect.signature(cg).parameters else "tol"
    sol, info = cg(mat, rhs.ravel(), M=inv_diag, maxiter=2000, **{tol_kwarg: 1e-10})
    assert info == 0, f"FD-LPBE CG solver did not converge (info={info})"

    phi = phi_bdy.copy()
    phi[1:-1, 1:-1, 1:-1] = sol.reshape((mx, my, mz))

    e_total = 0.0
    for aq, weights in splats:
        phi_a = sum(w * phi[ix, iy, iz] for ix, iy, iz, w in weights)
        e_total += 0.5 * COULOMB_KCAL_A * aq * phi_a
    return float(e_total)


def _fd_apbs_pair_runner(
    apbs_bin: Path,
    run_dir: Path,
    pqr_path: Path,
    dime: int,
    glen: float,
    center: np.ndarray,
    eps_in: float,
    eps_water: float,
    dx_fin_paths: tuple[Path, Path, Path],
    dx_inf_paths: tuple[Path, Path, Path],
    temperature: float,
) -> tuple[float, float]:
    """Drop-in replacement for charge_correction._run_apbs_pair using exact 3D FD-LPBE."""
    _ = (apbs_bin, run_dir, dime, glen, center, eps_in, temperature)
    e_fin = _solve_fd_lpbe_energy_kcal(pqr_path, dx_fin_paths[0], dx_fin_paths[1], dx_fin_paths[2], eps_boundary=1.0)
    e_inf = _solve_fd_lpbe_energy_kcal(
        pqr_path, dx_inf_paths[0], dx_inf_paths[1], dx_inf_paths[2], eps_boundary=eps_water
    )
    return e_fin, e_inf


# =============================================================================
# Acceptance Criterion 1: Hydrophobic-Core Slab Detection & --membrane-slab
# =============================================================================


@pytest.mark.parametrize(
    ("scheme", "resname"),
    [
        ("lipid21", "POP"),
        ("popc_hugo", "POP"),
        ("charmm", "POPC"),
    ],
)
def test_criterion1_detect_membrane_slab_hydrophobic_core_popc(tmp_path: Path, scheme: str, resname: str):
    from QligFEP.qabfe.charge_correction import (
        count_lipid_atoms_in_sphere,
        detect_membrane_slab,
        extract_protein_and_lipid_coords,
    )

    pdb = _write_realistic_popc_gpcr_pdb(tmp_path / f"gpcr_{scheme}.pdb", scheme=scheme, resname=resname)
    slab = detect_membrane_slab(pdb)
    assert slab is not None
    z_min, z_max = slab
    thickness = z_max - z_min

    # Acceptance Criterion 1: thickness strictly in [24.0, 40.0] A (never 53-61 A)
    assert 24.0 <= thickness <= 40.0, f"Expected thickness in [24, 40] A for {scheme}, got {thickness:.2f} A ({slab})"
    # Must strictly exclude polar choline N (~+/-27.5 A) and phosphate P (~+/-20 A)
    assert z_min > -19.0 and z_max < 19.0, f"Slab {slab} encroaches into phosphate/choline headgroups"

    # Also verify protein vs lipid coordinate separation and sphere lipid counting
    prot_xyz, lipid_hydro_xyz, n_lipid_heavy = extract_protein_and_lipid_coords(pdb)
    assert prot_xyz.shape[0] > 0
    assert lipid_hydro_xyz.shape[0] > 0
    assert n_lipid_heavy > lipid_hydro_xyz.shape[0]
    # Hydrophobic lipid atoms must stay well inside the phosphate planes (|z| < 18 A)
    assert float(np.max(np.abs(lipid_hydro_xyz[:, 2]))) < 18.0
    assert count_lipid_atoms_in_sphere(pdb, center=(0.0, 0.0, 0.0), sphere_radius=25.0) > 0


def test_criterion1_slab_override_validation_and_soluble_none(tmp_path: Path):
    from QligFEP.qabfe.charge_correction import (
        detect_membrane_slab,
        parse_membrane_slab_override,
        validate_membrane_slab,
    )

    sol_pdb = tmp_path / "soluble.pdb"
    sol_pdb.write_text(_fmt_pdb_line(1, "CA", "ALA", "A", 1, 0.0, 0.0, 0.0, "C") + "END\n")
    assert detect_membrane_slab(sol_pdb) is None

    # Valid --membrane-slab override
    assert parse_membrane_slab_override("-16.5,16.5") == pytest.approx((-16.5, 16.5))
    assert parse_membrane_slab_override((-14.0, 15.0)) == pytest.approx((-14.0, 15.0))

    # Invalid thicknesses rejected strictly for explicit user overrides
    with pytest.raises(ValueError, match="thickness"):
        parse_membrane_slab_override("-30.0,30.0")  # 60 A > 42 A
    with pytest.raises(ValueError, match="thickness"):
        parse_membrane_slab_override("-5.0,5.0")  # 10 A < 15 A
    with pytest.raises(ValueError, match="z_min < z_max"):
        parse_membrane_slab_override("15.0,-15.0")

    # Clamping mode clamps extreme slabs cleanly to [15.0, 42.0] A
    z_lo, z_hi = validate_membrane_slab((-30.0, 30.0), clamp=True)
    assert (z_hi - z_lo) == pytest.approx(42.0, abs=1e-9)
    z_lo2, z_hi2 = validate_membrane_slab((-4.0, 4.0), clamp=True)
    assert (z_hi2 - z_lo2) == pytest.approx(15.0, abs=1e-9)


# =============================================================================
# Acceptance Criterion 2: Interior Dielectric Map, Co-Ion Shell Check & min_lipid_dist
# =============================================================================


def test_criterion2_interior_dielectric_map_and_coion_shell_assertion(tmp_path: Path):
    from QligFEP.qabfe.charge_correction import (
        _eval_diel_map,
        extract_protein_and_lipid_coords,
        validate_coion_dielectric_shell,
    )

    pdb = _write_realistic_popc_gpcr_pdb(tmp_path / "gpcr.pdb", scheme="lipid21", resname="POP")
    prot_xyz, lipid_hydro_xyz, _ = extract_protein_and_lipid_coords(pdb)

    center = np.array([0.0, 0.0, 0.0])
    sphere_r = 25.0
    slab = (-16.0, 16.0)
    eps_water = 78.4
    eps_membrane = 2.0
    eps_protein = 4.0

    # Ligand at origin; co-ion water inside the hydrated vestibule EVEN THOUGH coion_z=14.0 in [-16, 16]!
    coion_xyz = np.array([0.0, 0.0, 14.0])
    cav_xyz = np.array([[0.0, 0.0, 0.0], coion_xyz], dtype=float)

    prot_tree = cKDTree(prot_xyz)
    lipid_tree = cKDTree(lipid_hydro_xyz)
    cav_tree = cKDTree(cav_xyz)

    # Grid covering [-36, +36]^3 at 2.0 A spacing
    coords_1d = np.linspace(-36.0, 36.0, 37)
    diel_inf = _eval_diel_map(
        coords_1d,
        coords_1d,
        coords_1d,
        center=center,
        sphere_radius=sphere_r,
        eps_in=1.0,
        eps_out_default=eps_water,
        eps_membrane=eps_membrane,
        eps_protein=eps_protein,
        membrane_slab=slab,
        prot_tree=prot_tree,
        prot_cutoff=2.2,
        interior_solvent_eps=eps_water,
        cavity_tree=cav_tree,
        cavity_radius=2.0,
        lipid_tree=lipid_tree,
        lipid_cutoff=2.2,
    )

    # 1. Exterior (r > R) inside slab z-band must have eps_membrane
    ix_ext = int(np.argmin(np.abs(coords_1d - 30.0)))
    iy_0 = int(np.argmin(np.abs(coords_1d - 0.0)))
    iz_0 = int(np.argmin(np.abs(coords_1d - 0.0)))
    iz_out = int(np.argmin(np.abs(coords_1d - 24.0)))
    assert diel_inf[ix_ext, iy_0, iz_0] == pytest.approx(eps_membrane)
    # Exterior (r > R) outside slab z-band must have eps_water
    assert diel_inf[ix_ext, iy_0, iz_out] == pytest.approx(eps_water)

    # 2. Interior (r <= R) around coion_xyz (EVEN with coion_z=14.0 inside [-16, 16]!)
    # Every point within [coion_xyz +/- 3.5 A] outside the co-ion's own cavity must equal eps_water
    X, Y, Z = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    d_coion = np.sqrt((X - coion_xyz[0]) ** 2 + (Y - coion_xyz[1]) ** 2 + (Z - coion_xyz[2]) ** 2)
    r_sphere = np.sqrt(X**2 + Y**2 + Z**2)
    shell_mask = (r_sphere <= sphere_r) & (d_coion > 2.05) & (d_coion <= 3.6)
    assert int(np.sum(shell_mask)) >= 20
    assert np.allclose(diel_inf[shell_mask], eps_water), (
        f"Co-ion hydration shell inside slab z-band was contaminated: {np.unique(diel_inf[shell_mask])}"
    )

    # 3. Interior point near an actual lipid hydrophobic atom (< 2.2 A) gets eps_membrane
    in_sphere_lip = lipid_hydro_xyz[np.linalg.norm(lipid_hydro_xyz - center, axis=1) < (sphere_r - 2.5)]
    assert in_sphere_lip.shape[0] > 0
    lip_pt = in_sphere_lip[0]
    ilx = int(np.argmin(np.abs(coords_1d - lip_pt[0])))
    ily = int(np.argmin(np.abs(coords_1d - lip_pt[1])))
    ilz = int(np.argmin(np.abs(coords_1d - lip_pt[2])))
    assert diel_inf[ilx, ily, ilz] == pytest.approx(eps_membrane)

    # 4. Hard shell assertion passes for hydrated cap co-ion
    shell_info = validate_coion_dielectric_shell(
        diel_inf,
        coords_1d,
        coords_1d,
        coords_1d,
        center=center,
        sphere_radius=sphere_r,
        coion_xyz=coion_xyz,
        eps_water=eps_water,
        cavity_radius=2.0,
    )
    assert shell_info["n_shell_points"] > 0
    assert shell_info["n_low_eps_points"] == 0
    assert shell_info["min_eps"] == pytest.approx(eps_water)

    # 5. Hard shell assertion FAILS FAST when co-ion is placed near lipid or protein!
    bad_lipid_coion = np.array([15.5, 0.0, 10.0])  # ~2 A from lipid ring at r_xy=17.5
    with pytest.raises(ValueError, match="solvation shell"):
        validate_coion_dielectric_shell(
            diel_inf,
            coords_1d,
            coords_1d,
            coords_1d,
            center=center,
            sphere_radius=sphere_r,
            coion_xyz=bad_lipid_coion,
            eps_water=eps_water,
            cavity_radius=2.0,
        )


def test_criterion2_select_coion_water_enforces_min_lipid_dist(tmp_path: Path):
    from QligFEP.qabfe.charge_correction import select_coion_water

    pdb = _write_realistic_popc_gpcr_pdb(tmp_path / "gpcr_wat.pdb", scheme="lipid21", resname="POP")
    sel = select_coion_water(
        pdb,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        lig_resname="LIG",
        min_lig_dist=10.0,
        min_solute_dist=5.0,
        min_lipid_dist=5.0,
        boundary_margin=4.0,
    )
    # Must NOT pick the lipid-proximal water at (15.5, 0.0, 10.0)
    chosen = np.asarray(sel["xyz"], dtype=float)
    assert np.linalg.norm(chosen - np.array([15.5, 0.0, 10.0])) > 1.0
    assert sel["clearances"]["min_lipid_dist_A"] >= 5.0
    assert sel["clearances"]["min_solute_dist_A"] >= 5.0
    assert sel["clearances"]["dist_to_boundary_A"] >= 4.0

    # Excluding the chosen water selects the next valid water
    chosen_o_serial = int(sel["atom_indices"][0])
    sel2 = select_coion_water(
        pdb,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        lig_resname="LIG",
        min_lig_dist=10.0,
        min_solute_dist=5.0,
        min_lipid_dist=5.0,
        boundary_margin=4.0,
        exclude_serials={chosen_o_serial},
    )
    assert int(sel2["atom_indices"][0]) != chosen_o_serial
    assert sel2["clearances"]["min_lipid_dist_A"] >= 5.0


# =============================================================================
# Acceptance Criterion 3: Co-Ion Shift Sensitivity (< 0.25 kcal/mol) & Fix 3
# =============================================================================


def test_criterion3_fd_lpbe_coion_shift_sensitivity_and_magnitude(tmp_path: Path, monkeypatch):
    """Run compute_pb_outer_sphere_correction with an exact 3D FD-LPBE solver on the
    generated OpenDX maps & PQRs across multiple valid cap waters (including inside
    the slab z-band), verifying:
      - max|Delta dg_charge_complex| < 0.25 kcal/mol across co-ion positions
      - |dg_charge_complex| < 1.0 kcal/mol for every position
      - compute_pb_outer_sphere_correction fails fast if coion touches lipid/protein
    """
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cc, "_run_apbs_pair", _fd_apbs_pair_runner)

    pdb = _write_realistic_popc_gpcr_pdb(tmp_path / "gpcr_pb.pdb", scheme="lipid21", resname="POP")
    slab = cc.detect_membrane_slab(pdb)
    assert slab is not None
    prot_xyz, lipid_hydro_xyz, _ = cc.extract_protein_and_lipid_coords(pdb)

    # 5 valid cap/vestibule waters spanning z from +13 A (inside slab!) to +20 A (above slab!)
    cap_waters = [
        np.array([0.0, 0.0, 13.0]),
        np.array([1.5, -1.0, 15.0]),
        np.array([-1.5, 1.5, 16.5]),
        np.array([0.0, 0.0, 18.5]),
        np.array([2.0, 0.5, 20.0]),
    ]

    dgs_fixed: list[float] = []
    for w_xyz in cap_waters:
        pqr = np.array(
            [
                [0.0, 0.0, 0.0, 1.0, 2.0],  # +1 cationic ligand at binding site
                [w_xyz[0], w_xyz[1], w_xyz[2], 0.0, 1.8],  # co-ion water
            ],
            dtype=float,
        )
        res = cc.compute_pb_outer_sphere_correction(
            pqr,
            center=(0.0, 0.0, 0.0),
            sphere_radius=25.0,
            eps_water=78.4,
            eps_protein=4.0,
            eps_membrane=2.0,
            exterior_protein_coords=prot_xyz,
            exterior_protein_radius=2.2,
            interior_lipid_coords=lipid_hydro_xyz,
            interior_lipid_radius=2.2,
            membrane_slab=slab,
            coion_atom_index=1,
            coion_charge=1.0,
            env_net_charge=-4.0,  # Ignored in coion_residual env_charge_mode="none"!
            env_charge_mode="none",
            subtract_isotropic_born=True,
            grid_dim=49,
            box_scale=3.2,
            apbs_bin=fake_apbs,
        )
        assert res["env_net_charge"] == pytest.approx(0.0)
        assert res["coion_shell_check"]["n_low_eps_points"] == 0
        dg = float(res["dg_pb_outer_kcal"])
        dgs_fixed.append(dg)
        assert abs(dg) < 1.0, f"|dg_charge_complex| = {abs(dg):.3f} kcal/mol exceeds 1.0 kcal/mol at {w_xyz}"

    spread = max(dgs_fixed) - min(dgs_fixed)
    assert spread < 0.25, f"Co-ion shift sensitivity {spread:.3f} kcal/mol exceeds 0.25 kcal/mol: {dgs_fixed}"

    # Verify compute_pb_outer_sphere_correction fails fast if co-ion hits lipid
    bad_pqr = np.array(
        [[0.0, 0.0, 0.0, 1.0, 2.0], [15.5, 0.0, 10.0, 0.0, 1.8]],
        dtype=float,
    )
    with pytest.raises(ValueError, match="solvation shell"):
        cc.compute_pb_outer_sphere_correction(
            bad_pqr,
            center=(0.0, 0.0, 0.0),
            sphere_radius=25.0,
            exterior_protein_coords=prot_xyz,
            exterior_protein_radius=2.2,
            interior_lipid_coords=lipid_hydro_xyz,
            interior_lipid_radius=2.2,
            membrane_slab=slab,
            coion_atom_index=1,
            coion_charge=1.0,
            grid_dim=33,
            box_scale=4.0,
            apbs_bin=fake_apbs,
        )


# =============================================================================
# Acceptance Criterion 4: Post-Hoc 13-Ligand Cationic POPC Series Regression Gate
# =============================================================================


def test_criterion4_posthoc_13_ligand_popc_regression_gate(tmp_path: Path, monkeypatch):
    """Simulate post-hoc recomputation of dg_charge_complex across a 13-ligand cationic
    POPC GPCR series (reproducing the Part B arm1_2fs failure mode where coion_z crossed
    an inflated headgroup z_max and env_net_charge varied in {-3, -4, -5}).

    Verifies:
      - Fixed post-hoc recompute yields |dg_charge_complex| < 1.0 kcal/mol for all 13 ligands
      - Co-ion/slab discontinuity is eliminated (spread < 0.5 kcal/mol vs > 8 kcal/mol buggy)
      - Pearson r against experimental binding affinities is >= 0.78 (restored from degraded buggy r)
    """
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cc, "_run_apbs_pair", _fd_apbs_pair_runner)

    pdb = _write_realistic_popc_gpcr_pdb(tmp_path / "gpcr_13lig.pdb", scheme="lipid21", resname="POP")
    slab_fixed = cc.detect_membrane_slab(pdb)
    assert slab_fixed is not None
    prot_xyz, lipid_hydro_xyz, _ = cc.extract_protein_and_lipid_coords(pdb)

    # 13 cationic (+1) ligands with realistic affinities and MD raw ddGs (underlying r ~ 0.90)
    dg_exp = np.array([-11.2, -10.8, -10.3, -9.9, -9.5, -9.2, -8.8, -8.5, -8.1, -7.8, -7.4, -7.0, -6.5])
    md_noise = np.array([0.4, -0.5, 0.6, -0.3, 0.5, -0.7, 0.3, -0.4, 0.8, -0.6, 0.2, 0.7, -0.5])
    dg_md_raw = dg_exp + md_noise

    # Co-ion waters across the 13 ligands spanning z = 12.5..20.5 A and varying env_net_charge
    coion_zs = np.linspace(12.5, 20.5, 13)
    env_charges = [-4.0, -4.0, -3.0, -5.0, -4.0, -3.0, -4.0, -5.0, -4.0, -3.0, -4.0, -5.0, -4.0]
    lig_offsets = np.linspace(-1.2, 1.2, 13)

    # Historical buggy PB artefacts (-5.05..+3.13 kcal/mol uncorrelated with affinity)
    buggy_pb = np.array(
        [3.13, 2.80, -4.90, 2.50, -5.05, 1.90, -4.10, 2.40, -3.60, 0.40, -4.80, 0.50, -3.20]
    )
    r_buggy = float(np.corrcoef(dg_exp, dg_md_raw + buggy_pb)[0, 1])
    assert r_buggy < 0.60, f"Sanity check: buggy PB artefact should degrade correlation (got r={r_buggy:.3f})"

    # Post-hoc recompute using Fixes 1-3 on shared series sphere center (0, 0, 0)
    fixed_pb: list[float] = []
    for i in range(13):
        pqr = np.array(
            [
                [0.4 * lig_offsets[i], -0.3 * lig_offsets[i], 0.5 * lig_offsets[i], 1.0, 2.0],
                [0.8 * np.cos(i), 0.8 * np.sin(i), float(coion_zs[i]), 0.0, 1.8],
            ],
            dtype=float,
        )
        res = cc.compute_pb_outer_sphere_correction(
            pqr,
            center=(0.0, 0.0, 0.0),
            sphere_radius=25.0,
            eps_water=78.4,
            eps_protein=4.0,
            eps_membrane=2.0,
            exterior_protein_coords=prot_xyz,
            exterior_protein_radius=2.2,
            interior_lipid_coords=lipid_hydro_xyz,
            interior_lipid_radius=2.2,
            membrane_slab=slab_fixed,
            coion_atom_index=1,
            coion_charge=1.0,
            env_net_charge=env_charges[i],
            env_charge_mode="none",
            subtract_isotropic_born=True,
            grid_dim=49,
            box_scale=3.2,
            apbs_bin=fake_apbs,
        )
        fixed_pb.append(float(res["dg_pb_outer_kcal"]))

    fixed_pb_arr = np.asarray(fixed_pb, dtype=float)
    assert float(np.max(np.abs(fixed_pb_arr))) < 1.0, f"Fixed |dg_charge_complex| exceeded 1.0: {fixed_pb_arr}"
    assert float(np.ptp(fixed_pb_arr)) < 0.5, f"Fixed series discontinuity too large: {np.ptp(fixed_pb_arr):.3f}"

    r_fixed = float(np.corrcoef(dg_exp, dg_md_raw + fixed_pb_arr)[0, 1])
    assert r_fixed >= 0.78, f"Expected post-hoc Pearson r >= 0.78, got {r_fixed:.3f}"


# =============================================================================
# Fix 4 Manifest Provenance + Section 5 Constraints (--vdw-complex-ns, hmr_qatoms)
# =============================================================================


def test_fix4_manifest_provenance_and_section5_vdw_complex_ns_and_sphere_center(tmp_path: Path):
    assert TYK2_LIG.exists() and TYK2_PROT.exists(), f"Missing TYK2 test resources in {TYK2_DIR}"

    from QligFEP.CLI import qabfe_cli

    out_eq = tmp_path / "eq_mem_opts"
    qabfe_cli.main_setup(
        [
            "--protocol", "eq",
            "--mode", "hydration",
            "--ligand", str(TYK2_LIG),
            "--sphere-center", "1.5,-2.0,3.25",
            "--membrane-slab", "-15.5,15.5",
            "--env-charge-mode", "distributed",
            "--timestep", "4fs",
            "--hmr-mass", "3.024",
            "--vdw-complex-ns", "0.5",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_eq),
        ]
    )
    manifest = json.loads((out_eq / "run_manifest.json").read_text())
    assert manifest["sphere_center"] == pytest.approx([1.5, -2.0, 3.25])
    assert manifest["center"] == pytest.approx([1.5, -2.0, 3.25])
    assert manifest["sphere_radius_A"] == pytest.approx(25.0)
    assert manifest["membrane_core_slab_A"] == pytest.approx([-15.5, 15.5])
    assert manifest["membrane_slab_A"] == pytest.approx([-15.5, 15.5])
    assert manifest["env_charge_mode"] == "distributed"
    assert manifest["eps_water"] == pytest.approx(manifest["config"]["born_dielectric"])
    assert "lipid_atom_count_in_sphere" in manifest
    assert "coion_xyz" in manifest
    assert "min_coion_lipid_dist_A" in manifest
    assert manifest["vdw_complex_ns"] == pytest.approx(0.5)
    assert manifest["vdw_complex_steps"] == 125000  # 0.5 ns / 4 fs

    # Default hmr_qatoms is OFF
    kv_water = _kv_map(sorted((out_eq / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    assert kv_water["hmr_mass"] == "3.024"
    assert "hmr_qatoms" not in kv_water

    # Check complex/3.vdw independent steps override in ABFE mode
    out_abfe = tmp_path / "abfe_vdw_ns"
    qabfe_cli.main_setup(
        [
            "--protocol", "eq",
            "--mode", "abfe",
            "--ligand", str(TYK2_LIG),
            "--protein", str(TYK2_PROT),
            "--sphere-center", "21.0,22.0,23.0",
            "--timestep", "2fs",
            "--vdw-complex-ns", "0.5",
            "--hmr-mass", "3.024",
            "--hmr-qatoms",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_abfe),
        ]
    )
    m_abfe = json.loads((out_abfe / "run_manifest.json").read_text())
    assert m_abfe["vdw_complex_ns"] == pytest.approx(0.5)
    assert m_abfe["vdw_complex_steps"] == 250000  # 0.5 ns / 2 fs
    assert m_abfe["sphere_center"] == pytest.approx([21.0, 22.0, 23.0])

    kv_c_vdw = _kv_map(sorted((out_abfe / "complex" / "3.vdw" / "inputfiles").glob("md_*.inp"))[0].read_text())
    kv_c_elec = _kv_map(sorted((out_abfe / "complex" / "2.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    kv_c_restr = _kv_map(sorted((out_abfe / "complex" / "1.restr" / "inputfiles").glob("md_*.inp"))[0].read_text())
    kv_w_vdw = _kv_map(sorted((out_abfe / "water" / "2.vdw" / "inputfiles").glob("md_*.inp"))[0].read_text())

    assert kv_c_vdw["steps"] == "250000"
    assert kv_c_elec["steps"] == "500"  # smoke prod_steps untouched
    assert kv_c_restr["steps"] == "500"
    assert kv_w_vdw["steps"] == "500"
    # Explicit --hmr-qatoms opt-in emits hmr_qatoms on
    assert kv_c_vdw["hmr_qatoms"] == "on"


def test_section5_hmr_qatoms_default_false_across_all_clis_and_templates(monkeypatch):
    from QligFEP.CLI import parser_base, qabfe_cli, qresfep_cli, setupFEP, setup_resfep_cli
    from QligFEP.templates.equilibration import get_equilibration_configs, get_resfep_equilibration_configs
    from QligFEP.templates.neq import get_neq_endpoint_config
    from QligFEP.templates.production import get_production_config

    # 1. Templates default hmr_qatoms=False even when hmr_mass > 0 at 3fs/4fs
    for ts, mass in (("3fs", 2.5), ("4fs", 3.024)):
        assert all(s.params.hmr_qatoms is False for s in get_equilibration_configs(ts, 25, hmr_mass=mass))
        assert all(s.params.hmr_qatoms is False for s in get_resfep_equilibration_configs(ts, 25, hmr_mass=mass))
        assert get_production_config(ts, 25, hmr_mass=mass).params.hmr_qatoms is False
        assert get_neq_endpoint_config(ts, 25, 1000, hmr_mass=mass).hmr_qatoms is False
        # Opt-in True turns it on
        assert all(s.params.hmr_qatoms is True for s in get_equilibration_configs(ts, 25, hmr_mass=mass, hmr_qatoms=True))
        assert get_production_config(ts, 25, hmr_mass=mass, hmr_qatoms=True).params.hmr_qatoms is True
        assert get_neq_endpoint_config(ts, 25, 1000, hmr_mass=mass, hmr_qatoms=True).hmr_qatoms is True

    # 2. qligfep / setupFEP parser_base
    monkeypatch.setattr(
        sys,
        "argv",
        ["qligfep", "-l1", "a", "-l2", "b", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024"],
    )
    assert parser_base.parse_arguments("QligFEP").hmr_qatoms is False
    monkeypatch.setattr(
        sys,
        "argv",
        ["qligfep", "-l1", "a", "-l2", "b", "-FF", "AMBER14sb", "-s", "water", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024", "--hmr-qatoms"],
    )
    assert parser_base.parse_arguments("QligFEP").hmr_qatoms is True

    call_default = setupFEP.create_call(
        lig1="a", lig2="b", FF="AMBER14sb", system="water", cluster="ILF",
        replicates=5, sampling="sigmoidal", sphereradius="25", start="0.5",
        windows=50, temperature="298", timestep="4fs", rest="heavyatom_p",
        dr_force=0.5, log="info", hmr_mass=3.024, hmr_qatoms=False,
    )
    assert "--hmr-qatoms" not in call_default
    call_optin = setupFEP.create_call(
        lig1="a", lig2="b", FF="AMBER14sb", system="water", cluster="ILF",
        replicates=5, sampling="sigmoidal", sphereradius="25", start="0.5",
        windows=50, temperature="298", timestep="4fs", rest="heavyatom_p",
        dr_force=0.5, log="info", hmr_mass=3.024, hmr_qatoms=True,
    )
    assert "--hmr-qatoms" in call_optin

    # 3. qresfep & setup_resfep CLIs
    monkeypatch.setattr(
        sys,
        "argv",
        ["qresfep", "-m", "LEU39ALA", "-mc", "A", "-S", "protein", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024"],
    )
    assert qresfep_cli.parse_arguments().hmr_qatoms is False
    monkeypatch.setattr(
        sys,
        "argv",
        ["qresfep", "-m", "LEU39ALA", "-mc", "A", "-S", "protein", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024", "--hmr-qatoms"],
    )
    assert qresfep_cli.parse_arguments().hmr_qatoms is True

    monkeypatch.setattr(
        sys,
        "argv",
        ["setup_resFEP", "-i", "prot.pdb", "-m", "LEU39ALA", "-mc", "A", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024"],
    )
    sr_def = setup_resfep_cli.parse_arguments()
    assert sr_def.hmr_qatoms is False
    assert "--hmr-qatoms" not in setup_resfep_cli._qresfep_options(sr_def)

    monkeypatch.setattr(
        sys,
        "argv",
        ["setup_resFEP", "-i", "prot.pdb", "-m", "LEU39ALA", "-mc", "A", "-c", "ILF", "-ts", "4fs", "--hmr-mass", "3.024", "--hmr-qatoms"],
    )
    sr_on = setup_resfep_cli.parse_arguments()
    assert sr_on.hmr_qatoms is True
    assert "--hmr-qatoms" in setup_resfep_cli._qresfep_options(sr_on)

    # 4. qabfe CLI parser defaults
    p = qabfe_cli.build_setup_parser()
    a_def = p.parse_args(["--ligand", "lig.sdf", "--mode", "hydration", "-o", "out"])
    assert a_def.hmr_qatoms is False
    assert a_def.env_charge_mode == "none"
    assert a_def.membrane_slab is None
    assert a_def.sphere_center is None
    assert a_def.vdw_complex_ns is None
    a_on = p.parse_args(["--ligand", "lig.sdf", "--mode", "hydration", "-o", "out", "--hmr-qatoms"])
    assert a_on.hmr_qatoms is True


def test_batch_cli_forwards_membrane_slab_env_charge_hmr_qatoms_and_vdw_complex_ns(tmp_path: Path):
    """Defect 3 regression: qabfe_batch / _run_batch_from_args forwards all Gate 7 flags."""
    assert TYK2_LIG.exists() and TYK2_PROT.exists()
    from QligFEP.CLI import qabfe_cli

    lig_dir = tmp_path / "ligs"
    lig_dir.mkdir()
    for ext in (".sdf", ".pdb", ".lib", ".prm"):
        src = TYK2_DIR / f"ejm_31{ext}"
        if src.exists():
            (lig_dir / f"ejm_31{ext}").write_bytes(src.read_bytes())

    out_batch = tmp_path / "batch_out"
    qabfe_cli.main_batch(
        [
            "--ligands", str(lig_dir),
            "--mode", "abfe",
            "--protein", str(TYK2_PROT),
            "--sphere-center", "21.0,22.0,23.0",
            "--membrane-slab", "-15.5,15.5",
            "--env-charge-mode", "distributed",
            "--timestep", "2fs",
            "--hmr-mass", "3.024",
            "--hmr-qatoms",
            "--vdw-complex-ns", "0.5",
            "--smoke",
            "--dry-run",
            "--skip-pb",
            "-o", str(out_batch),
        ]
    )
    m_lig = json.loads((out_batch / "ejm_31" / "run_manifest.json").read_text())
    assert m_lig["sphere_center"] == pytest.approx([21.0, 22.0, 23.0])
    assert m_lig["membrane_core_slab_A"] == pytest.approx([-15.5, 15.5])
    assert m_lig["env_charge_mode"] == "distributed"
    assert m_lig["vdw_complex_ns"] == pytest.approx(0.5)
    assert m_lig["vdw_complex_steps"] == 250000

    kv_vdw = _kv_map(
        sorted((out_batch / "ejm_31" / "complex" / "3.vdw" / "inputfiles").glob("md_*.inp"))[0].read_text()
    )
    assert kv_vdw["steps"] == "250000"
    assert kv_vdw["hmr_qatoms"] == "on"


def test_shell_safe_coion_selection_and_distributed_env_pqr_failfast(tmp_path: Path, monkeypatch):
    """Defects 4 & 5 regression:
      - select_shell_safe_coion_water avoids waters at d_prot=6.0 A / d_lip=5.5 A in favor of
        a shell-safe water (>= 6.25 A), passing compute_pb_outer_sphere_correction with default
        exterior_protein_radius=3.2 A and interior_protein_radius=2.2 A.
      - env_charge_mode='distributed' fails fast when env_distributed_pqr is None, and
        extract_interior_solute_pqr extracts real interior solute charges from Q .top + top_p.pdb.
    """
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cc, "_run_apbs_pair", _fd_apbs_pair_runner)

    # Build a PDB with a marginal cap water (d_prot=6.0 A, d_lip=5.5 A) AND a shell-safe cap water
    pdb = _write_realistic_popc_gpcr_pdb(
        tmp_path / "gpcr_shell_safe.pdb", scheme="lipid21", resname="POP", include_waters=False
    )
    txt = pdb.read_text().replace("END\n", "")
    # Add marginal water near protein/lipid (r_xy ~ 12 -> ~5.5 A from lipid at 17.5, ~6 A from protein)
    # and shell-safe water at (0, 0, 19.5) (> 10 A from protein & lipid)
    extra_w = [
        _fmt_pdb_line(9001, "O", "HOH", "W", 901, 12.0, 0.0, 13.0, "O"),
        _fmt_pdb_line(9002, "H1", "HOH", "W", 901, 12.76, 0.58, 13.0, "H"),
        _fmt_pdb_line(9003, "H2", "HOH", "W", 901, 11.24, 0.58, 13.0, "H"),
        _fmt_pdb_line(9004, "O", "HOH", "W", 902, 0.0, 0.0, 19.5, "O"),
        _fmt_pdb_line(9005, "H1", "HOH", "W", 902, 0.76, 0.58, 19.5, "H"),
        _fmt_pdb_line(9006, "H2", "HOH", "W", 902, -0.76, 0.58, 19.5, "H"),
        "END\n",
    ]
    pdb.write_text(txt + "".join(extra_w))

    sel = cc.select_shell_safe_coion_water(pdb, center=(0.0, 0.0, 0.0), sphere_radius=25.0, lig_resname="LIG")
    assert np.allclose(sel["xyz"], [0.0, 0.0, 19.5], atol=1e-3)

    prot_xyz, lipid_hydro_xyz, _ = cc.extract_protein_and_lipid_coords(pdb)
    slab = cc.detect_membrane_slab(pdb)
    pqr = np.array([[0.0, 0.0, 0.0, 1.0, 2.0], [sel["xyz"][0], sel["xyz"][1], sel["xyz"][2], 0.0, 1.8]], dtype=float)
    # Must succeed with default exterior_protein_radius=3.2 A (interior uses 2.2 A!)
    res = cc.compute_pb_outer_sphere_correction(
        pqr,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        exterior_protein_coords=prot_xyz,
        interior_lipid_coords=lipid_hydro_xyz,
        membrane_slab=slab,
        coion_atom_index=1,
        coion_charge=1.0,
        grid_dim=33,
        box_scale=4.0,
        apbs_bin=fake_apbs,
    )
    assert res["coion_shell_check"]["n_low_eps_points"] == 0

    # Defect 5: env_charge_mode='distributed' fails fast without env_distributed_pqr
    with pytest.raises(ValueError, match="env_distributed_pqr"):
        cc.compute_pb_outer_sphere_correction(
            pqr,
            center=(0.0, 0.0, 0.0),
            sphere_radius=25.0,
            coion_atom_index=1,
            coion_charge=1.0,
            env_charge_mode="distributed",
            env_distributed_pqr=None,
            grid_dim=33,
            box_scale=4.0,
            apbs_bin=fake_apbs,
        )

    # Defect 5: extract_interior_solute_pqr parses Q .top atomic charges + top_p.pdb
    top_file = tmp_path / "dualtop.top"
    top_file.write_text(
        "Q topology file version 6.01\n"
        "       5 = No. of atomic charges\n"
        "  0.500000  -0.750000   1.000000  -0.834000  -0.250000\n"
    )
    top_pdb = tmp_path / "top_p.pdb"
    top_pdb.write_text(
        "".join(
            [
                _fmt_pdb_line(1, "CA", "ASP", "A", 1, 5.0, 0.0, 0.0, "C"),      # interior protein (+0.5)
                _fmt_pdb_line(2, "OD1", "ASP", "A", 1, 6.0, 0.0, 0.0, "O"),     # interior protein (-0.75)
                _fmt_pdb_line(3, "C1", "LIG", "L", 2, 0.0, 0.0, 0.0, "C"),      # ligand -> excluded
                _fmt_pdb_line(4, "O", "HOH", "W", 3, 2.0, 0.0, 0.0, "O"),       # water -> excluded
                _fmt_pdb_line(5, "CA", "GLU", "A", 4, 30.0, 0.0, 0.0, "C"),     # exterior r > 25 -> excluded
                "END\n",
            ]
        )
    )
    env_pqr = cc.extract_interior_solute_pqr(top_file, top_pdb, center=(0.0, 0.0, 0.0), sphere_radius=25.0)
    assert env_pqr.shape == (2, 5)
    assert float(env_pqr[:, 3].sum()) == pytest.approx(-0.25, abs=1e-9)


def test_c5_same_grid_isotropic_born_grid_refinement(tmp_path: Path, monkeypatch):
    """C5: Same-grid isotropic Born subtraction yields ~0 residual in uniform exterior
    and discretization error of the isotropic reference converges as spacing halves.
    """
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cc, "_run_apbs_pair", _fd_apbs_pair_runner)

    pqr_centered = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]], dtype=float)
    iso_errs: list[float] = []
    iso_vals: list[float] = []
    for grid_dim in (17, 33, 65):
        res = cc.compute_pb_outer_sphere_correction(
            pqr_centered,
            center=(0.0, 0.0, 0.0),
            sphere_radius=25.0,
            eps_in=1.0,
            eps_water=80.0,
            membrane_slab=None,
            exterior_protein_coords=None,
            subtract_isotropic_born=True,
            grid_dim=grid_dim,
            box_scale=4.8,
            apbs_bin=fake_apbs,
        )
        # Same-grid subtraction removes boundary discretization error identically in uniform exterior
        assert abs(res["dg_pb_outer_kcal"]) < 1e-10
        assert res["dg_born_iso_subtracted_kcal"] == pytest.approx(res["dg_pb_iso_grid_kcal"], abs=1e-12)
        assert res["dg_born_iso_analytic_kcal"] == pytest.approx(
            cc.analytical_born_sphere(1.0, 25.0, eps_in=1.0, eps_out=80.0), abs=1e-12
        )
        iso_vals.append(float(res["dg_pb_iso_grid_kcal"]))
        iso_errs.append(abs(float(res["dg_pb_iso_grid_kcal"]) - float(res["dg_born_iso_analytic_kcal"])))

    # Halving grid spacing (17 -> 33 -> 65) converges the grid Born estimate toward analytic Born
    assert iso_errs[1] < iso_errs[0]
    assert iso_errs[2] < iso_errs[1]
    assert iso_errs[2] < 0.25

    # With a membrane slab present, dg_pb_iso_grid still matches the uniform-exterior same-grid value
    res_mem = cc.compute_pb_outer_sphere_correction(
        pqr_centered,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        eps_in=1.0,
        eps_water=80.0,
        membrane_slab=(-14.0, 14.0),
        exterior_protein_coords=None,
        subtract_isotropic_born=True,
        grid_dim=33,
        box_scale=4.8,
        apbs_bin=fake_apbs,
    )
    assert res_mem["dg_pb_iso_grid_kcal"] == pytest.approx(iso_vals[1], abs=1e-10)
    assert res_mem["dg_pb_outer_kcal"] == pytest.approx(
        res_mem["dg_pb_outer_raw_kcal"] - res_mem["dg_pb_iso_grid_kcal"], abs=1e-12
    )
    assert abs(res_mem["dg_pb_outer_kcal"]) > 1e-3


def test_wp3b_pb_distributed_cg_intact_and_without_coion(tmp_path: Path, monkeypatch):
    """WP-3b: CG-intact extract_interior_solute_pqr and pb+distributed without coion_atom_index."""
    from QligFEP.qabfe import charge_correction as cc

    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cc, "_run_apbs_pair", _fd_apbs_pair_runner)

    # 4 solute atoms: atoms 1-2 form one integer charge group straddling R=10 A
    # (atom 1 at r=9.5 A, atom 2 at r=11.0 A); atoms 3-4 form a second CG outside (r > 12 A).
    top_file = tmp_path / "dualtop.top"
    top_file.write_text(
        "Q topology file version 6.01\n"
        "       4 = No. of atomic charges\n"
        "  0.500000  -0.500000   0.300000  -0.300000\n"
        "       2       2 = No. of charge groups, solute\n"
        "      2      1      1      2\n"
        "      2      3      3      4\n"
    )
    top_pdb = tmp_path / "top_p.pdb"
    top_pdb.write_text(
        "".join(
            [
                _fmt_pdb_line(1, "CA", "ALA", "A", 1, 9.5, 0.0, 0.0, "C"),
                _fmt_pdb_line(2, "CB", "ALA", "A", 1, 11.0, 0.0, 0.0, "C"),
                _fmt_pdb_line(3, "CA", "GLY", "A", 2, 13.0, 0.0, 0.0, "C"),
                _fmt_pdb_line(4, "CB", "GLY", "A", 2, 14.0, 0.0, 0.0, "C"),
                "END\n",
            ]
        )
    )
    env_pqr = cc.extract_interior_solute_pqr(top_file, top_pdb, center=(0.0, 0.0, 0.0), sphere_radius=10.0)
    # Whole CG (1, 2) must stay intact -> zero fractional CG dipole artifact
    assert env_pqr.shape == (2, 5)
    assert float(env_pqr[:, 3].sum()) == pytest.approx(0.0, abs=1e-9)

    # notexcluded_pdb takes exact precedence over spherical fallback
    notexcl_pdb = tmp_path / "complexnotexcluded.pdb"
    notexcl_pdb.write_text(
        "".join(
            [
                _fmt_pdb_line(1, "CA", "ALA", "A", 1, 9.5, 0.0, 0.0, "C"),
                _fmt_pdb_line(2, "CB", "ALA", "A", 1, 11.0, 0.0, 0.0, "C"),
                "END\n",
            ]
        )
    )
    env_nx = cc.extract_interior_solute_pqr(
        top_file,
        top_pdb,
        center=(0.0, 0.0, 0.0),
        sphere_radius=10.0,
        notexcluded_pdb=notexcl_pdb,
    )
    assert env_nx.shape == (2, 5)

    # pb+distributed works without a coion atom (coion_atom_index=None)
    pqr_lig = np.array([[0.0, 0.0, 0.0, 1.0, 2.0]], dtype=float)
    res_pb_dist = cc.compute_pb_outer_sphere_correction(
        pqr_lig,
        center=(0.0, 0.0, 0.0),
        sphere_radius=10.0,
        coion_atom_index=None,
        coion_charge=0.0,
        env_net_charge=0.0,
        env_charge_mode="distributed",
        env_distributed_pqr=env_nx,
        filter_env_by_radius=False,
        grid_dim=33,
        box_scale=4.0,
        apbs_bin=fake_apbs,
    )
    assert res_pb_dist["env_charge_mode"] == "distributed"
    assert res_pb_dist["env_net_charge"] == pytest.approx(0.0)
    assert np.isfinite(res_pb_dist["dg_pb_outer_kcal"])


