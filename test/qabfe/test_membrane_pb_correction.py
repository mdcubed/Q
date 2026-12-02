"""Tests for membrane APBS continuum handling, conserved co-ion charge, and HMR Q-atom control."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from QligFEP.CLI import qabfe_cli
from QligFEP.qabfe import charge_correction as cc
from QligFEP.qabfe import neq as neq_mod
from QligFEP.qabfe import setup as setup_mod
from QligFEP.qabfe.charge_correction import (
    _eval_diel_map,
    detect_membrane_slab,
    split_receptor_heavy_coords,
    validate_membrane_slab,
)
from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"


def _write_pdb_atom(
    idx: int,
    name: str,
    resname: str,
    resid: int,
    xyz: tuple[float, float, float],
) -> str:
    return (
        f"ATOM  {idx:5d} {name:<4s} {resname:<4s}A{resid:4d}    "
        f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           {name[0]:>1s}\n"
    )


def _require_tyk2() -> tuple[Path, Path]:
    lig = TYK2_DIR / "ejm_31.sdf"
    prot = TYK2_DIR / "protein_neutralized.pdb"
    if not lig.is_file() or not prot.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")
    return lig, prot


def _make_plus1_tyk2_ligand(tmp_path: Path) -> Path:
    lig_dir = tmp_path / "lig_plus1"
    lig_dir.mkdir(exist_ok=True)
    for ext in (".pdb", ".prm", ".sdf"):
        (lig_dir / f"ejm_31{ext}").write_text((TYK2_DIR / f"ejm_31{ext}").read_text())
    lib_lines = (TYK2_DIR / "ejm_31.lib").read_text().splitlines()
    out_lib: list[str] = []
    in_atoms = False
    shifted = False
    for ln in lib_lines:
        s = ln.strip()
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            out_lib.append(ln)
        elif in_atoms and not shifted and s and not s.startswith(("!", "*")):
            parts = ln.split()
            out_lib.append(f"   {parts[0]:<4s}{parts[1]:<10s}{parts[2]:<15s}{float(parts[3]) + 1.0:>7.3f}")
            shifted = True
        else:
            out_lib.append(ln)
    (lig_dir / "ejm_31.lib").write_text("\n".join(out_lib) + "\n")
    return lig_dir / "ejm_31.sdf"


def test_detect_membrane_slab_trims_phospholipid_headgroups(tmp_path: Path):
    """Realistic POPC bilayer with P headgroups at +/-19 A trims to the ~+/-15 A hydrocarbon core."""
    pdb = tmp_path / "bilayer.pdb"
    lines: list[str] = []
    idx = 1
    lines.append(_write_pdb_atom(idx, "CA", "ALA", 1, (0.0, 0.0, 0.0)))
    idx += 1

    # 8 lipid residues across upper and lower leaflets with P at +/-19 A and acyl C in [-15, +15]
    for r_idx in range(4):
        x = float(r_idx * 5)
        lines.append(_write_pdb_atom(idx, "P", "POPC", 10 + r_idx, (x, 0.0, 19.0)))
        idx += 1
        for k, z in enumerate((15.0, 10.0, 5.0, 1.0)):
            lines.append(_write_pdb_atom(idx, f"C2{k}", "POPC", 10 + r_idx, (x, 1.0, z)))
            idx += 1

        lines.append(_write_pdb_atom(idx, "P", "POPC", 20 + r_idx, (x, 0.0, -19.0)))
        idx += 1
        for k, z in enumerate((-15.0, -10.0, -5.0, -1.0)):
            lines.append(_write_pdb_atom(idx, f"C3{k}", "POPC", 20 + r_idx, (x, -1.0, z)))
            idx += 1

    # Include a hydrogen that split_receptor_heavy_coords should exclude
    lines.append(_write_pdb_atom(idx, "H1", "POPC", 20, (0.0, 0.0, -12.0)))
    lines.append("END\n")
    pdb.write_text("".join(lines))

    slab = detect_membrane_slab(pdb)
    assert slab is not None
    zmin, zmax = slab
    # Upper/lower P medians are +/-19.0 -> inset +/-4.0 A gives (-15.0, 15.0)
    assert zmin == pytest.approx(-15.0, abs=0.5)
    assert zmax == pytest.approx(15.0, abs=0.5)

    prot_heavy, lipid_heavy = split_receptor_heavy_coords(pdb)
    assert prot_heavy.shape == (1, 3)
    assert lipid_heavy.shape == (40, 3)  # 8 P + 32 acyl C; H excluded

    # Synthetic P-only bilayer retains min/max fallback for backward compatibility
    p_only = tmp_path / "p_only.pdb"
    p_only.write_text(
        "".join(
            [
                _write_pdb_atom(1, "P", "POPC", 1, (0.0, 0.0, 14.0)),
                _write_pdb_atom(2, "P", "POPC", 2, (5.0, 0.0, -14.0)),
                "END\n",
            ]
        )
    )
    assert detect_membrane_slab(p_only) == pytest.approx((-14.0, 14.0))

    assert validate_membrane_slab((-14.0, 14.0)) == (-14.0, 14.0)
    with pytest.raises(ValueError):
        validate_membrane_slab((14.0, -14.0))


def test_eval_diel_map_preserves_aqueous_coion_cap_inside_sphere():
    """Inside r <= R, lipid exclusions use explicit lipid_coords rather than a planar slab wall."""
    center = (0.0, 0.0, 0.0)
    sphere_radius = 25.0
    membrane_slab = (-15.0, 15.0)
    eps_water = 78.4
    eps_mem = 2.0
    eps_prot = 4.0

    # Protein TM bundle at x,y in [-4, 4], z in [-15, 15]
    prot_coords = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]], dtype=float)
    # Bilayer lipids near x=20 inside the Z slab, while (0, 0, 12) is an aqueous cap over the pocket
    lipid_coords = np.array([[20.0, 0.0, 0.0], [20.0, 0.0, 12.0]], dtype=float)

    prot_tree = cKDTree(prot_coords)
    lipid_tree = cKDTree(lipid_coords)
    cav_tree = cKDTree(np.empty((0, 3)))

    pts = np.array(
        [
            [0.0, 0.0, 12.0],    # 0: inside R=25, inside z-slab, away from protein and lipids -> water!
            [2.0, 0.0, 12.0],    # 1: 2 A from aqueous co-ion site -> still water!
            [20.0, 0.0, 0.0],    # 2: inside R=25, occupied by lipid atom -> eps_membrane!
            [30.0, 0.0, 0.0],    # 3: outside R=25, inside membrane slab -> eps_membrane!
            [30.0, 0.0, 22.0],   # 4: outside R=25, outside membrane slab -> eps_water!
            [0.0, 0.0, 0.0],     # 5: on protein heavy atom -> eps_protein!
        ],
        dtype=float,
    )

    eps_vals = [
        _eval_diel_map(
            np.array([px], dtype=float),
            np.array([py], dtype=float),
            np.array([pz], dtype=float),
            center=np.asarray(center, dtype=float),
            sphere_radius=sphere_radius,
            eps_in=1.0,
            eps_out_default=eps_water,
            eps_membrane=eps_mem,
            eps_protein=eps_prot,
            membrane_slab=membrane_slab,
            prot_tree=prot_tree,
            prot_cutoff=2.5,
            interior_solvent_eps=eps_water,
            cavity_tree=cav_tree,
            lipid_tree=lipid_tree,
            lipid_cutoff=2.5,
        ).item()
        for px, py, pz in pts
    ]

    assert eps_vals[0] == pytest.approx(eps_water)
    assert eps_vals[1] == pytest.approx(eps_water)
    assert eps_vals[2] == pytest.approx(eps_mem)
    assert eps_vals[3] == pytest.approx(eps_mem)
    assert eps_vals[4] == pytest.approx(eps_water)
    assert eps_vals[5] == pytest.approx(eps_prot)


@pytest.mark.parametrize("protocol", ["eq", "neq"])
def test_coion_setup_uses_conserved_zero_env_charge_and_lipid_coords(
    tmp_path: Path, monkeypatch, protocol: str
):
    """In co-ion mode, complex APBS passes env_net_charge=0.0, lipid_coords, and membrane_slab override."""
    _require_tyk2()
    lig_sdf = _make_plus1_tyk2_ligand(tmp_path)

    # Append synthetic POP membrane heavy atoms far from pocket plus a bulk HOH inside r <= 24 A
    base_lines = (TYK2_DIR / "protein_neutralized.pdb").read_text().splitlines(keepends=True)
    body = [ln for ln in base_lines if not ln.startswith("END")]
    prot_coords = np.array(
        [[float(ln[30:38]), float(ln[38:46]), float(ln[46:54])] for ln in body if ln.startswith(("ATOM  ", "HETATM"))],
        dtype=float,
    )
    lig_center = np.array([-4.0, 23.0, -30.0], dtype=float)
    best_wat = None
    best_d = -1.0
    for dx in (-14.0, 0.0, 14.0):
        for dy in (-14.0, 0.0, 14.0):
            for dz in (-14.0, 0.0, 14.0):
                if dx == dy == dz == 0.0:
                    continue
                cand = lig_center + np.array([dx, dy, dz])
                if np.linalg.norm(cand - lig_center) > 20.0:
                    continue
                d_min = float(np.min(np.linalg.norm(prot_coords - cand, axis=1)))
                if d_min > best_d:
                    best_d = d_min
                    best_wat = tuple(cand)
    assert best_wat is not None

    lipid_lines: list[str] = [
        _write_pdb_atom(8997, "O", "HOH", 899, best_wat),
        _write_pdb_atom(8998, "H1", "HOH", 899, (best_wat[0] + 0.9, best_wat[1], best_wat[2])),
        _write_pdb_atom(8999, "H2", "HOH", 899, (best_wat[0], best_wat[1] + 0.9, best_wat[2])),
    ]
    idx = 9000
    for r in range(4):
        lipid_lines.append(_write_pdb_atom(idx, "P", "POP", 900 + r, (60.0 + r * 3.0, 60.0, 19.0)))
        idx += 1
        lipid_lines.append(_write_pdb_atom(idx, "C21", "POP", 900 + r, (60.0 + r * 3.0, 60.0, 14.0)))
        idx += 1
        lipid_lines.append(_write_pdb_atom(idx, "P", "POP", 910 + r, (60.0 + r * 3.0, 60.0, -19.0)))
        idx += 1
        lipid_lines.append(_write_pdb_atom(idx, "C31", "POP", 910 + r, (60.0 + r * 3.0, 60.0, -14.0)))
        idx += 1
    prot_mem = tmp_path / "protein_membrane.pdb"
    prot_mem.write_text("".join([*body, *lipid_lines, "END\n"]))

    fake_qbin = tmp_path / "qbin"
    fake_qbin.mkdir()
    (fake_qbin / "qprep").write_text("#!/bin/sh\nexit 0\n")
    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\nexit 0\n")

    def fake_subprocess_run(cmd, *args, **kwargs):
        cwd = Path(kwargs.get("cwd", "."))
        is_water = "water" in cwd.parts
        rwat_val = 24.4 if is_water else 24.0
        tot_q = 1.0 if is_water else 0.0
        stdout_fh = kwargs.get("stdout")
        if stdout_fh is not None:
            stdout_fh.write(
                f"Effective water radius                     : {rwat_val:.2f}\n"
                f"Eff. solvent radius     =     {rwat_val:.3f}\n"
                f"total charge of not excluded:  {tot_q:.4f}\n"
            )
            stdout_fh.flush()
        src_pdb = cwd / "system_abfe.pdb"
        if src_pdb.exists():
            (cwd / "top_p.pdb").write_bytes(src_pdb.read_bytes())

        class _Proc:
            returncode = 0

        return _Proc()

    monkeypatch.setattr("subprocess.run", fake_subprocess_run)

    # Intercept low-level _run_apbs_pair so compute_pb_outer_sphere_correction runs end-to-end
    def fake_apbs_pair(apbs_path, workdir, pqr_path, dime, glen, center, eps_in, eps_water, dx_fin, dx_inf, temp):
        return 0.0, 0.0

    monkeypatch.setattr(cc, "_run_apbs_pair", fake_apbs_pair)

    captured_calls: list[dict] = []
    real_compute = cc.compute_pb_outer_sphere_correction

    def spy_compute(*args, **kwargs):
        captured_calls.append(dict(kwargs))
        return real_compute(*args, **kwargs)

    monkeypatch.setattr(setup_mod, "compute_pb_outer_sphere_correction", spy_compute)
    monkeypatch.setattr(neq_mod, "compute_pb_outer_sphere_correction", spy_compute)

    out_dir = tmp_path / f"out_{protocol}"
    if protocol == "eq":
        cfg = QABFEConfig(
            mode="abfe",
            ligand_sdf=lig_sdf,
            protein_pdb=prot_mem,
            out_dir=out_dir,
            charge_mode="coion",
            run_pb=True,
            dry_run=False,
            q_bin=fake_qbin,
            apbs_bin=fake_apbs,
            membrane_slab=(-14.5, 14.5),
            replicates=1,
            restr_lambdas=[0.0, 1.0],
            elec_lambdas=[0.0, 1.0],
            vdw_lambdas=[0.0, 1.0],
        )
        manifest = QABFESetup(cfg).run()
    else:
        cfg = QNEQABFEConfig(
            mode="abfe",
            ligand_sdf=lig_sdf,
            protein_pdb=prot_mem,
            out_dir=out_dir,
            charge_mode="coion",
            run_pb=True,
            dry_run=False,
            q_bin=fake_qbin,
            apbs_bin=fake_apbs,
            membrane_slab=(-14.5, 14.5),
            replicates=1,
            n_switches=1,
        )
        manifest = QNEQABFESetup(cfg).run()

    assert manifest["membrane_slab_A"] == pytest.approx([-14.5, 14.5])
    assert manifest["pb_env_net_charge_mode"] == "coion_conserved_zero"
    assert len(captured_calls) == 2  # water leg + complex leg
    complex_call = captured_calls[1]
    assert complex_call["env_net_charge"] == pytest.approx(0.0)
    assert complex_call["coion_charge"] == pytest.approx(1.0)
    assert complex_call["membrane_slab"] == pytest.approx((-14.5, 14.5))
    assert complex_call["lipid_coords"] is not None
    assert len(complex_call["lipid_coords"]) == 16


@pytest.mark.parametrize("protocol", ["eq", "neq"])
def test_hmr_qatoms_off_cli_and_setup(tmp_path: Path, monkeypatch, protocol: str):
    """CLI --hmr-qatoms off excludes Q-atoms from HMR while defaulting to on."""
    _require_tyk2()
    lig_sdf = TYK2_DIR / "ejm_31.sdf"
    monkeypatch.setattr(sys, "argv", ["qabfe_setup"])

    for setting, expect_on in [("off", False), ("on", True)]:
        out = tmp_path / f"{protocol}_{setting}"
        qabfe_cli.main_setup(
            [
                "--protocol",
                protocol,
                "--mode",
                "hydration",
                "--ligand",
                str(lig_sdf),
                "--timestep",
                "4fs",
                "--hmr-mass",
                "3.024",
                "--hmr-qatoms",
                setting,
                "--membrane-slab",
                "-14",
                "14",
                "--dry-run",
                "--skip-pb",
                "-o",
                str(out),
            ]
        )

        manifest = json.loads((out / "run_manifest.json").read_text())
        assert manifest["hmr_qatoms"] is expect_on
        assert manifest["config"]["membrane_slab"] == pytest.approx([-14.0, 14.0])

        if protocol == "eq":
            eq_in = out / "water" / "1.elec" / "inputfiles"
            inp_files = [
                eq_in / "eq1.inp",
                sorted(eq_in.glob("md_*.inp"))[0],
            ]
        else:
            eq_dir = Path(manifest["legs"]["water"]["water_coupled_eq"]["dir"])
            inp_files = [
                eq_dir / "inputfiles" / "eq5.inp",
                out / "water" / "forward" / "inputfiles" / "switch.inp",
            ]
        for inp in inp_files:
            txt = inp.read_text()
            assert "hmr_mass                  3.024" in txt
            if expect_on:
                assert "hmr_qatoms                on" in txt
            else:
                assert "hmr_qatoms" not in txt

    batch_args = qabfe_cli.build_batch_parser().parse_args(
        [
            "--ligands",
            "lig1.sdf",
            "-o",
            "batch_out",
            "--mode",
            "hydration",
            "--membrane-slab",
            "-14.0",
            "14.0",
            "--hmr-qatoms",
            "off",
        ]
    )
    assert batch_args.membrane_slab == [-14.0, 14.0]
    assert batch_args.hmr_qatoms == "off"


def test_compute_pb_filters_interior_lipids_to_hydrocarbon_slab(tmp_path: Path, monkeypatch):
    """Hydrated lipid headgroups outside membrane_slab stay aqueous while acyl tails inside slab stay eps_membrane."""
    fake_apbs = tmp_path / "apbs"
    fake_apbs.write_text("#!/bin/sh\nexit 0\n")

    seen_lipid_z: list[np.ndarray] = []
    real_eval = cc._eval_diel_map

    def spy_eval(*args, **kwargs):
        lt = kwargs.get("lipid_tree")
        if lt is not None and not seen_lipid_z:
            seen_lipid_z.append(lt.data[:, 2].copy())
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(cc, "_eval_diel_map", spy_eval)
    monkeypatch.setattr(cc, "_run_apbs_pair", lambda *a, **k: (0.0, 0.0))

    pqr = [
        [0.0, 0.0, 0.0, 1.0, 2.0],
        [0.0, 0.0, 18.0, 0.0, 2.0],  # co-ion near hydrated headgroup z=+18
    ]
    lipid_coords = np.array(
        [
            [2.0, 0.0, 18.0],   # headgroup outside slab (-14, 14) -> excluded
            [2.0, 0.0, -18.5],  # headgroup outside slab (-14, 14) -> excluded
            [12.0, 0.0, 5.0],   # acyl carbon inside slab -> kept
            [12.0, 0.0, -6.0],  # acyl carbon inside slab -> kept
        ],
        dtype=float,
    )

    res = cc.compute_pb_outer_sphere_correction(
        pqr,
        center=(0.0, 0.0, 0.0),
        sphere_radius=25.0,
        eps_water=80.0,
        membrane_slab=(-14.0, 14.0),
        lipid_coords=lipid_coords,
        coion_atom_index=1,
        coion_charge=1.0,
        env_net_charge=0.0,
        grid_dim=33,
        apbs_bin=fake_apbs,
    )

    assert len(seen_lipid_z) == 1
    assert np.all((seen_lipid_z[0] >= -14.0) & (seen_lipid_z[0] <= 14.0))
    assert seen_lipid_z[0].tolist() == pytest.approx([5.0, -6.0])
    assert res["coion_shell_water_fraction"] == pytest.approx(1.0)
