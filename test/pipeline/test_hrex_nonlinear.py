"""Unit and live-qdyn tests for true nonlinear (.fhe foreign-energy) HREX."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

import QligFEP.pipeline.hrex_driver as hd
from QligFEP.analyze_fhe import read_fhe
from QligFEP.qabfe.analysis import analyze_stage
from QligFEP.qabfe.restraint_math import KB_KCAL
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
from QligFEP.templates.md_template import MDParameters, render_md_input

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QPREP_BIN = _REPO_ROOT / "src" / "q6" / "bin" / "q6" / "qprep"
_QDYN_BIN = _REPO_ROOT / "src" / "q6" / "bin" / "q6" / "qdyn"


def _write_fake_fhe(
    path: Path,
    *,
    src_l1: float,
    src_l2: float,
    targets: list[float],
    values: np.ndarray,
    method: str = "beutler",
    sc_params: tuple[float, ...] = (0.5, 0.5),
) -> None:
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        "# units kcal/mol",
        f"# method {method}",
        f"# softcore_parameters {' '.join(f'{v:.16e}' for v in sc_params)}",
        f"# target_state2_weights {' '.join(f'{t:.16e}' for t in targets)}",
        "# columns frame source_lambda1 source_lambda2 W...",
    ]
    for idx, row in enumerate(values, start=1):
        vals = " ".join(f"{float(v):.16e}" for v in row)
        lines.append(f"{idx:10d} {src_l1:.16e} {src_l2:.16e} {vals}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_en_two_state(path: Path, lam12: tuple[float, float], n_rows: int) -> None:
    """Write minimal valid Q6 binary .en records readable by QligFEP.estimators.read_en."""
    import struct

    buf = bytearray()
    for k in range(n_rows):
        energies = [-10.0, -9.0 + 0.1 * k]
        for state_idx, (lm, val) in enumerate(zip(lam12, energies), start=1):
            payload = struct.pack("<i15d", state_idx, float(lm), float(val), *([0.0] * 13))
            marker = struct.pack("<i", len(payload))
            buf.extend(marker)
            buf.extend(payload)
            buf.extend(marker)
    path.write_bytes(bytes(buf))


def test_compute_foreign_work_metropolis_delta_exact_nonharmonic_identity():
    # Exact analytical double check: two non-harmonic nonlinear potentials U_i(x), U_j(x)
    def u_state(lam: float, x: float) -> float:
        return (1.0 - lam) * (x ** 2) + (lam ** 2) * ((x - 1.5) ** 4 + 0.3 * math.cos(x))

    li, lj = 0.25, 0.75
    xi, xj = 0.4, 1.1
    w_ij = u_state(lj, xi) - u_state(li, xi)
    w_ji = u_state(li, xj) - u_state(lj, xj)
    temp = 300.0

    expected_delta = ((u_state(lj, xi) + u_state(li, xj)) - (u_state(li, xi) + u_state(lj, xj))) / (KB_KCAL * temp)
    got_delta = hd.compute_foreign_work_metropolis_delta(w_ij, w_ji, temp)
    assert got_delta == pytest.approx(expected_delta, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("method", ["beutler", "gapsys"])
def test_run_hrex_nonlinear_fhe_mock_injects_targets_swaps_and_consolidates(
    tmp_path: Path, monkeypatch, method: str
):
    fep_file = tmp_path / "FEP1.fep"
    fep_file.write_text(
        f"[FEP]\nstates 2\nsoftcore_method {method}\n\n[atoms]\n1 1\n\n[softcore]\n1 1 0\n",
        encoding="utf-8",
    )
    (tmp_path / "dualtop.top").write_text("mock-top\n", encoding="utf-8")

    # Intentionally omit [foreign_lambdas] in base .inp to test automatic neighbor injection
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
    (tmp_path / "md_1000_0000.inp").write_text(render_md_input(p, "1.000", "0.000", None, "w0.re"))
    (tmp_path / "md_0500_0500.inp").write_text(render_md_input(p, "0.500", "0.500", None, "w1.re"))
    (tmp_path / "md_0000_1000.inp").write_text(render_md_input(p, "0.000", "1.000", None, "w2.re"))

    seen_foreign: dict[str, list[float]] = {}

    def _fake_qdyn(qdyn_parts, inp_name, cwd, log_path):
        txt = (cwd / inp_name).read_text(encoding="utf-8")
        lams = hd.extract_lambdas_from_inp(cwd / inp_name)
        flams = hd.extract_foreign_lambdas_from_inp(txt)
        seen_foreign[f"{cwd.name}/{inp_name}"] = flams
        assert any(abs(fl - float(lams[1])) < 1e-6 for fl in flams)

        stem = Path(inp_name).stem
        _write_en_two_state(cwd / f"{stem}.en", (float(lams[0]), float(lams[1])), 2)

        # Construct favorable overlap works around w -> target
        src_l2 = float(lams[1])
        rows = []
        for frame_k in range(2):
            row = []
            for tgt_l2 in flams:
                if abs(tgt_l2 - src_l2) < 1e-6:
                    row.append(0.0)
                else:
                    # Slight negative/favorable dW so swaps accept reliably
                    row.append(-0.2 + 0.05 * frame_k)
            rows.append(row)
        _write_fake_fhe(
            cwd / f"{stem}.en.fhe",
            src_l1=float(lams[0]),
            src_l2=src_l2,
            targets=flams,
            values=np.asarray(rows, dtype=float),
            method=method,
            sc_params=(0.5, 0.5) if method == "beutler" else (0.25, 0.25, 1.0),
        )
        (cwd / f"{stem}.re").write_bytes(f"RESTART_{cwd.name}_{stem}".encode())
        log_path.write_text("terminated normally\n", encoding="utf-8")

    monkeypatch.setattr(hd, "_run_qdyn", _fake_qdyn)

    res = hd.run_hrex(
        hd.HREXConfig(
            workdir=tmp_path,
            qdyn_cmd="mock_qdyn",
            n_segments=3,
            segment_steps=20,
            energy_interval=10,
            energy_final=True,
            temperature=300.0,
            measure_overhead=False,
            max_workers=1,
        )
    )
    assert res.nonlinear_fhe is True
    assert len(res.fhe_files) == 3
    assert res.overall_acceptance > 0.0

    # Verify neighbor [foreign_lambdas] targets were injected for each window
    assert seen_foreign["hrex_win_00/seg_0000.inp"] == pytest.approx([0.0, 0.5], abs=1e-6)
    assert seen_foreign["hrex_win_01/seg_0000.inp"] == pytest.approx([0.0, 0.5, 1.0], abs=1e-6)
    assert seen_foreign["hrex_win_02/seg_0000.inp"] == pytest.approx([0.5, 1.0], abs=1e-6)

    # Consolidated .fhe sidecars pass strict analyze_fhe.read_fhe() validation
    for fhe_p in res.fhe_files:
        parsed = read_fhe(fhe_p)
        assert parsed.method == method
        assert parsed.values.shape[0] == 6  # 3 segments x 2 rows

    summary = json.loads(res.summary_json.read_text())
    assert summary["nonlinear_fhe"] is True
    assert len(summary["fhe_files"]) == 3


def test_run_hrex_still_rejects_lambda_scaling(tmp_path: Path):
    (tmp_path / "FEP1.fep").write_text("[FEP]\nstates 2\n\n[lambda_scaling]\nscaling_parameter 0.0\n")
    p = MDParameters(
        steps=20,
        stepsize=2.0,
        temperature=300.0,
        bath_coupling=100.0,
        thermostat="csvr",
        fep_file="FEP1.fep",
    )
    (tmp_path / "md_1000_0000.inp").write_text(render_md_input(p, "1.000", "0.000", None, "a.re"))
    (tmp_path / "md_0000_1000.inp").write_text(render_md_input(p, "0.000", "1.000", None, "b.re"))
    with pytest.raises(ValueError, match="lambda_scaling"):
        hd.run_hrex(hd.HREXConfig(workdir=tmp_path, qdyn_cmd="mock", n_segments=2, segment_steps=20, measure_overhead=False))


@pytest.mark.skipif(not (_QPREP_BIN.is_file() and _QDYN_BIN.is_file()), reason="Q6 qprep/qdyn binaries required")
def test_live_qdyn_nonlinear_beutler_fhe_hrex_end_to_end(tmp_path: Path):
    """Run live 3-window Beutler softcore HREX through qprep + qdyn + .fhe analysis."""
    lig_dir = tmp_path / "lig"
    lig_dir.mkdir()
    mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    conf = mol.GetConformer()
    pts = np.asarray(conf.GetPositions(), dtype=float)
    pts -= pts.mean(axis=0, keepdims=True)
    for idx in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(idx, tuple(float(v) for v in pts[idx]))
    mol.SetProp("_Name", "ethane")

    sdf_p = lig_dir / "ethane.sdf"
    w = Chem.SDWriter(str(sdf_p))
    w.SetKekulize(False)
    w.write(mol)
    w.close()

    pdb_lines, lib_atoms, lib_bonds = [], [], []
    for idx in range(mol.GetNumAtoms()):
        sym = mol.GetAtomWithIdx(idx).GetSymbol()
        aname = f"{sym}{idx + 1}"
        atype = "ET_C" if sym == "C" else "ET_H"
        pos = conf.GetAtomPosition(idx)
        nm = f" {aname:<3}"
        pdb_lines.append(
            f"HETATM{idx + 1:5d} {nm:4s} {'LIG':<4s}L{1:4d}    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {sym:>2s}\n"
        )
        lib_atoms.append(f"  {idx + 1:3d} {aname:<5s} {atype:<6s}   0.00000")
    for b in mol.GetBonds():
        lib_bonds.append(f"  {mol.GetAtomWithIdx(b.GetBeginAtomIdx()).GetSymbol()}{b.GetBeginAtomIdx() + 1} {mol.GetAtomWithIdx(b.GetEndAtomIdx()).GetSymbol()}{b.GetEndAtomIdx() + 1}")
    pdb_p = lig_dir / "ethane.pdb"
    pdb_p.write_text("".join(pdb_lines) + "END\n")
    lib_p = lig_dir / "ethane.lib"
    lib_p.write_text("{LIG}\n[atoms]\n" + "\n".join(lib_atoms) + "\n[bonds]\n" + "\n".join(lib_bonds) + "\n")
    prm_p = lig_dir / "ethane.prm"
    prm_p.write_text(
        "[atom_types]\n"
        "ET_C       1.9080 0.0 0.0860 1.9080 0.0430 12.0110\n"
        "ET_H       1.4870 0.0 0.0157 1.4870 0.0078  1.0080\n"
        "\n[bonds]\n"
        "ET_C       ET_C       310.0 1.52\n"
        "ET_C       ET_H       340.0 1.09\n"
        "\n[angles]\n"
        "ET_C       ET_C       ET_H       50.0 109.5\n"
        "ET_H       ET_C       ET_H       35.0 107.8\n"
        "\n[torsions]\n"
        "ET_H       ET_C       ET_C       ET_H       0.15 3.0 0.0 1.0\n"
    )

    proj_dir = tmp_path / "proj_hrex"
    cfg = QABFEConfig(
        ligand_sdf=sdf_p,
        ligand_pdb=pdb_p,
        ligand_lib=lib_p,
        ligand_prm=prm_p,
        out_dir=proj_dir,
        mode="hydration",
        charge_mode="none",
        softcore_method="beutler",
        hrex_stages=("water/2.vdw",),
        hrex_workers=1,
        sphere_radius=12.0,
        elec_lambdas=[0.0, 1.0],
        vdw_lambdas=[0.0, 0.5, 1.0],
        replicates=1,
        smoke=True,
        q_bin=_QPREP_BIN.parent,
        run_pb=False,
    )
    QABFESetup(cfg).run()

    vdw_dir = proj_dir / "water" / "2.vdw"
    rep_dir = vdw_dir / "FEP1" / "298.15" / "1"
    rep_dir.mkdir(parents=True)
    in_dir = vdw_dir / "inputfiles"
    for f in list(in_dir.glob("md_*.inp")) + [in_dir / "dualtop.top", in_dir / "FEP1.fep"]:
        txt = f.read_text(encoding="utf-8") if f.suffix in {".inp", ".fep"} else None
        if txt is not None:
            txt = txt.replace("T_VAR", "298.15").replace("FEP_VAR", "FEP1.fep").replace("restart                   eq5.re\n", "")
            if f.suffix == ".inp":
                txt = txt.replace("[MD]\n", "[MD]\ninitial_temperature       298.15\n", 1)
            (rep_dir / f.name).write_text(txt, encoding="utf-8")
        else:
            (rep_dir / f.name).write_bytes(f.read_bytes())

    res = hd.run_hrex(
        hd.HREXConfig(
            workdir=rep_dir,
            qdyn_cmd=str(_QDYN_BIN),
            n_segments=2,
            segment_steps=20,
            energy_interval=10,
            energy_final=True,
            temperature=298.15,
            thermostat="csvr",
            tau_t=100.0,
            measure_overhead=False,
            max_workers=1,
        )
    )
    assert res.nonlinear_fhe is True
    n_win_smoke = res.lambdas.shape[0]
    assert n_win_smoke == 5  # smoke=True sets 5 vdw windows [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(res.fhe_files) == n_win_smoke
    for fp in res.fhe_files:
        samples = read_fhe(fp)
        assert samples.method == "beutler"
        assert samples.values.shape[0] == 4  # 2 segments x 2 records

    stage_stats = analyze_stage(
        vdw_dir,
        temperature=298.15,
        expected_windows=res.lambdas[:, 1].tolist(),
        expected_replicates=1,
    )
    assert stage_stats["complete"] is True
    assert np.isfinite(stage_stats["mean_dg_kcal"])
