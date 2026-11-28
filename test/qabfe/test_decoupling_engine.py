"""Engine tests for Q6 decouple_only: vacuum invariance, multi-group, and solvent sanity."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from QligFEP.analyze_fhe import read_fhe

from .conftest import (
    TOPO_DIR,
    parse_energy_summaries,
    read_en_records,
    run_qdyn,
)


def _benzene_fep_sections(
    *,
    method: str,
    decouple_only: bool = True,
    extra_atoms: list[tuple[int, str, str, float, float, int]] | None = None,
) -> str:
    """Build a geometric-rule benzene (12 atoms) FEP file with optional extra Q-atoms."""
    atoms = [(i, "C" if i <= 6 else "H", "DUM", -0.115 if i <= 6 else 0.115, 0.0, 1) for i in range(1, 13)]
    if extra_atoms:
        atoms.extend(extra_atoms)

    lines = [
        "[FEP]",
        "states 2",
        f"softcore_method {method}",
        "softcore_use_max_potential off",
    ]
    if decouple_only:
        lines.append("decouple_only on")

    lines.append("[atoms]")
    for idx, (topno, *_) in enumerate(atoms, start=1):
        lines.append(f"{idx} {topno}")

    lines.extend(
        [
            "[atom_types]",
            "C   1059.13 23.67 0 0 748.92 16.74 12.011",
            "H     69.58  4.91 0 0  49.20  3.47  1.008",
            "OW   762.84 24.39 0 0 539.41 17.25 15.999",
            "HW     0.00  0.00 0 0   0.00  0.00  1.008",
            "SOD 1036.96  6.81 0 0 733.24  4.82 22.990",
            "DUM    0.00  0.00 0 0   0.00  0.00  1.008",
            "[change_atoms]",
        ]
    )
    for idx, (_, t1, t2, _, _, _) in enumerate(atoms, start=1):
        lines.append(f"{idx} {t1} {t2}")

    lines.append("[change_charges]")
    for idx, (_, _, _, q1, q2, _) in enumerate(atoms, start=1):
        lines.append(f"{idx} {q1:.4f} {q2:.4f}")

    lines.append("[softcore]")
    for idx, (_, _, _, _, _, sc1) in enumerate(atoms, start=1):
        lines.append(f"{idx} {sc1} 0")

    return "\n".join(lines) + "\n"


def _write_md_inp(
    workdir: Path,
    *,
    lam2: float,
    solvent: bool,
    foreign: bool,
    steps: int = 4,
    stepsize: float = 0.0001,
) -> None:
    foreign_block = "[foreign_lambdas]\n0.0\n0.5\n1.0\n" if foreign else ""
    constraints = (
        "constrain_solvent on\nconstrain_hydrogens on\nconstraint_algorithm lincs settle\nlrf on"
        if solvent
        else "constrain_solvent off\nconstrain_solute off\nconstrain_hydrogens off\nlrf off"
    )
    sphere = "[sphere]\nshell_radius 18\nshell_force 10\n" if solvent else ""
    (workdir / "test.inp").write_text(
        f"""[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               1.0
initial_temperature       1.0
random_seed               1
bath_coupling             10.0
{constraints}

[cut-offs]
solute_solute             {"10" if solvent else "99"}
solute_solvent            {"10" if solvent else "99"}
solvent_solvent           {"10" if solvent else "99"}
q_atom                    99
lrf                       99

{sphere}[intervals]
non_bond                  2
output                    1
energy                    1

[files]
topology                  test.top
fep                       test.fep
final                     test.re
energy                    test.en

[lambdas]
{1.0 - lam2:.6f} {lam2:.6f}

{foreign_block}"""
    )


def _promote_water_res2_close_to_benzene(src_top: Path, dst_top: Path) -> None:
    """Create a valid Q topology from benzene-water.top with water res 2 promoted to solute near benzene.

    Q6 requires Q-atoms in [atoms] to have topology index <= nat_solute. Promoting
    water residue 2 (atoms 13, 14, 15) into solute (nat_solute=15, nres_solute=2)
    and swapping its coordinates with the close water residue 570 (atoms 1717..1719)
    produces a clean two-residue solute (benzene + 1 water) in explicit solvent.
    """
    lines = src_top.read_text().splitlines()

    # Extract coordinates block and swap atoms 13..15 with atoms 1717..1719
    coord_hdr = next(i for i, l in enumerate(lines) if "Total no. of atoms" in l)
    iac_hdr = next(i for i, l in enumerate(lines) if "No. of integer atom codes" in l)
    coords: list[float] = []
    for l in lines[coord_hdr + 1 : iac_hdr]:
        coords.extend(float(x) for x in l.split())
    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
    xyz_13_15 = xyz[12:15].copy()
    xyz[12:15] = xyz[1716:1719]
    xyz[1716:1719] = xyz_13_15

    coord_lines = []
    flat = xyz.ravel()
    for i in range(0, len(flat), 6):
        chunk = flat[i : i + 6]
        coord_lines.append("".join(f"{v:10.3f}" for v in chunk))

    lines[coord_hdr] = re.sub(r"(\s*\d+\s+)12(\s*= Total no\. of atoms)", r"\g<1>15\g<2>", lines[coord_hdr])
    lines = lines[: coord_hdr + 1] + coord_lines + lines[iac_hdr:]

    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "No. of bonds, no of solute bonds" in line:
            out.append(re.sub(r"(\s*\d+\s+)12(\s*= No\. of bonds)", r"\g<1>15\g<2>", line))
            i += 1
        elif "No. of angles, no of solute angles" in line:
            out.append(re.sub(r"(\s*\d+\s+)18(\s*= No\. of angles)", r"\g<1>19\g<2>", line))
            i += 1
        elif "No. of charge groups, no of solvent cgps" in line:
            out.append(re.sub(r"(\s*\d+\s+)1(\s+1\s*= No\. of charge groups)", r"\g<1>2\g<2>", line))
            i += 1
        elif "No. of residues, No of solute residues" in line:
            out.append(re.sub(r"(\s*\d+\s+)1(\s*= No\. of residues)", r"\g<1>2\g<2>", line))
            i += 1
        elif "No. of 1-4 neighbours" in line:
            out.append(line)
            i += 1
            bits = ""
            while i < len(lines) and "No. of long 1-4 nbrs" not in lines[i]:
                bits += lines[i].strip()
                i += 1
            bits += "0" * (3 * 25)
            out.extend(bits[j : j + 80] for j in range(0, len(bits), 80))
        elif "No. of exclusions" in line:
            out.append(line)
            i += 1
            bits = ""
            while i < len(lines) and "No. of long exclusions" not in lines[i]:
                bits += lines[i].strip()
                i += 1
            # Atom 13 excludes 14,15; atom 14 excludes 15; atom 15 excludes none.
            bits += ("11" + "0" * 23) + ("1" + "0" * 24) + ("0" * 25)
            out.extend(bits[j : j + 80] for j in range(0, len(bits), 80))
        else:
            out.append(line)
            i += 1

    dst_top.write_text("\n".join(out) + "\n")


@pytest.mark.parametrize("method", ["standard", "beutler", "gapsys"])
def test_vacuum_decoupling_invariance(tmp_path: Path, qdyn_bin: Path, method: str):
    """Test 1: benzene-vacuum with decouple_only on is invariant across lambdas; foreign work == 0."""
    fep_text = _benzene_fep_sections(method=method, decouple_only=True)
    use_foreign = method in {"beutler", "gapsys"}

    step0_pots: list[float] = []
    eq1_totals: list[float] = []
    eq2_totals: list[float] = []

    for lam2 in (0.0, 0.5, 1.0):
        d = tmp_path / f"{method}_lam_{lam2}"
        d.mkdir()
        shutil.copy(TOPO_DIR / "benzene-vacuum.top", d / "test.top")
        (d / "test.fep").write_text(fep_text)
        _write_md_inp(d, lam2=lam2, solvent=False, foreign=use_foreign)

        log = run_qdyn(d, mpi=False)
        step0 = parse_energy_summaries(log)[0]
        assert step0["step"] == 0
        step0_pots.append(step0["potential"])

        en = read_en_records(d / "test.en", nstates=2)
        eq1_totals.append(float(en["total"][0, 0]))
        eq2_totals.append(float(en["total"][0, 1]))
        assert float(en["total"][0, 0]) == pytest.approx(float(en["total"][0, 1]), abs=1e-9)
        assert float(en["qq_el"][0, 0]) == pytest.approx(float(en["qq_el"][0, 1]), abs=1e-9)
        assert float(en["qq_vdw"][0, 0]) == pytest.approx(float(en["qq_vdw"][0, 1]), abs=1e-9)

        if use_foreign:
            fhe = read_fhe(d / "test.en.fhe")
            np.testing.assert_allclose(fhe.values, 0.0, atol=1e-9, rtol=0.0)

    np.testing.assert_allclose(step0_pots, step0_pots[0], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(eq1_totals, eq1_totals[0], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(eq2_totals, eq2_totals[0], atol=1e-9, rtol=0.0)


def test_multigroup_lig_cwt_decoupling(tmp_path: Path, qdyn_bin: Path):
    """Test 2: benzene (res 1) + 1 water (res 2) with decouple_only on keeps benz-benz fixed and scales benz-wat."""
    top_multi = tmp_path / "benzene_cwt.top"
    _promote_water_res2_close_to_benzene(TOPO_DIR / "benzene-water.top", top_multi)

    # Baseline: benzene-only (res 1) at lambda=(1,0) to measure exact intramolecular benz-benz Q-Q
    base_dir = tmp_path / "benz_only"
    base_dir.mkdir()
    shutil.copy(top_multi, base_dir / "test.top")
    (base_dir / "test.fep").write_text(_benzene_fep_sections(method="standard", decouple_only=True))
    _write_md_inp(base_dir, lam2=0.0, solvent=True, foreign=False)
    run_qdyn(base_dir, mpi=False)
    en_base = read_en_records(base_dir / "test.en", nstates=2)
    benz_qq_el = float(en_base["qq_el"][0, 0])
    benz_qq_vdw = float(en_base["qq_vdw"][0, 0])
    assert abs(benz_qq_el) + abs(benz_qq_vdw) > 0.1

    # Also measure standalone intra-water Q-Q energy (since promoted solvent water has no
    # solute bonds in this synthetic fixture, its intra-residue Q-Q stays fixed at state 1).
    wat_only_dir = tmp_path / "wat_only"
    wat_only_dir.mkdir()
    shutil.copy(top_multi, wat_only_dir / "test.top")
    (wat_only_dir / "test.fep").write_text(
        """[FEP]
states 2
softcore_method standard
softcore_use_max_potential off
decouple_only on
[atoms]
1 13
2 14
3 15
[atom_types]
OW 762.84 24.39 0 0 539.41 17.25 15.999
HW   0.00  0.00 0 0   0.00  0.00  1.008
DUM  0.00  0.00 0 0   0.00  0.00  1.008
[change_atoms]
1 OW DUM
2 HW DUM
3 HW DUM
[change_charges]
1 -0.820 0.0
2  0.410 0.0
3  0.410 0.0
"""
    )
    _write_md_inp(wat_only_dir, lam2=0.0, solvent=True, foreign=False)
    run_qdyn(wat_only_dir, mpi=False)
    en_wat = read_en_records(wat_only_dir / "test.en", nstates=2)
    expected_intra_el = benz_qq_el + float(en_wat["qq_el"][0, 0])
    expected_intra_vdw = benz_qq_vdw + float(en_wat["qq_vdw"][0, 0])

    # Multi-group: benzene (res 1) + water (res 2, atoms 13..15) both in [atoms]
    cwt_atoms = [
        (13, "OW", "DUM", -0.820, 0.0, 1),
        (14, "HW", "DUM", 0.410, 0.0, 1),
        (15, "HW", "DUM", 0.410, 0.0, 1),
    ]
    fep_std = _benzene_fep_sections(method="standard", decouple_only=True, extra_atoms=cwt_atoms)

    eff_qq_el: dict[float, float] = {}
    eff_qq_vdw: dict[float, float] = {}
    for lam2 in (0.0, 0.5, 1.0):
        d = tmp_path / f"multi_std_{lam2}"
        d.mkdir()
        shutil.copy(top_multi, d / "test.top")
        (d / "test.fep").write_text(fep_std)
        _write_md_inp(d, lam2=lam2, solvent=True, foreign=False)
        run_qdyn(d, mpi=False)
        en = read_en_records(d / "test.en", nstates=2)

        # State 2 keeps same-residue intramolecular pairs fixed while inter-residue benz-wat vanishes.
        assert float(en["qq_el"][0, 1]) == pytest.approx(expected_intra_el, abs=1e-4)
        assert float(en["qq_vdw"][0, 1]) == pytest.approx(expected_intra_vdw, abs=1e-4)

        lam1 = 1.0 - lam2
        eff_qq_el[lam2] = lam1 * float(en["qq_el"][0, 0]) + lam2 * float(en["qq_el"][0, 1])
        eff_qq_vdw[lam2] = lam1 * float(en["qq_vdw"][0, 0]) + lam2 * float(en["qq_vdw"][0, 1])

    inter_el = eff_qq_el[0.0] - eff_qq_el[1.0]
    inter_vdw = eff_qq_vdw[0.0] - eff_qq_vdw[1.0]
    assert abs(inter_el) > 0.1
    assert eff_qq_el[0.5] == pytest.approx(eff_qq_el[1.0] + 0.5 * inter_el, abs=1e-4)
    assert eff_qq_vdw[0.5] == pytest.approx(eff_qq_vdw[1.0] + 0.5 * inter_vdw, abs=1e-4)


def test_multigroup_lig_na_ion_decoupling(tmp_path: Path, qdyn_bin: Path):
    """Multi-group sanity on unmodified Na-benzene-water.top (res 1 benzene + res 2 Na+)."""
    na_atom = [(13, "SOD", "DUM", 1.0, 0.0, 1)]
    fep_text = _benzene_fep_sections(method="beutler", decouple_only=True, extra_atoms=na_atom)

    # Benzene-only reference
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    shutil.copy(TOPO_DIR / "Na-benzene-water.top", ref_dir / "test.top")
    (ref_dir / "test.fep").write_text(_benzene_fep_sections(method="beutler", decouple_only=True))
    _write_md_inp(ref_dir, lam2=0.0, solvent=True, foreign=True)
    run_qdyn(ref_dir, mpi=False)
    en_ref = read_en_records(ref_dir / "test.en", nstates=2)

    # Endpoints (1,0) and (0,1) with benzene + Na+ (charge-changing requires perstate_born_correction)
    qq_totals = {}
    for lam2 in (0.0, 1.0):
        d = tmp_path / f"na_{lam2}"
        d.mkdir()
        shutil.copy(TOPO_DIR / "Na-benzene-water.top", d / "test.top")
        (d / "test.fep").write_text(fep_text)
        _write_md_inp(d, lam2=lam2, solvent=True, foreign=True)
        inp = (d / "test.inp").read_text() + (
            "\n[solvent]\n"
            "charge_correction         off\n"
            "perstate_born_correction  on\n"
            "polarization_adaptation   off\n"
            "polarization_zero_offsets on\n"
        )
        (d / "test.inp").write_text(inp)
        run_qdyn(d, mpi=False)
        en = read_en_records(d / "test.en", nstates=2)
        if lam2 == 1.0:
            assert float(en["qq_el"][0, 1]) == pytest.approx(float(en_ref["qq_el"][0, 0]), abs=1e-4)
            assert float(en["qq_vdw"][0, 1]) == pytest.approx(float(en_ref["qq_vdw"][0, 0]), abs=1e-4)
        qq_totals[lam2] = float(en["qq_el"][0, int(lam2)] + en["qq_vdw"][0, int(lam2)])

    assert abs(qq_totals[0.0] - qq_totals[1.0]) > 0.1


@pytest.mark.parametrize("method", ["standard", "beutler", "gapsys"])
def test_solvent_decoupling_sanity(tmp_path: Path, qdyn_bin: Path, method: str):
    """Test 3: benzene-water with decouple_only on -> Q-W vanishes at (0,1), Q-Q fixed to (1,0)."""
    fep_text = _benzene_fep_sections(method=method, decouple_only=True)
    use_foreign = method in {"beutler", "gapsys"}

    d0 = tmp_path / f"{method}_1_0"
    d1 = tmp_path / f"{method}_0_1"
    for d, lam2 in ((d0, 0.0), (d1, 1.0)):
        d.mkdir()
        shutil.copy(TOPO_DIR / "benzene-water.top", d / "test.top")
        (d / "test.fep").write_text(fep_text)
        _write_md_inp(d, lam2=lam2, solvent=True, foreign=use_foreign)

    run_qdyn(d0, mpi=False)
    run_qdyn(d1, mpi=False)

    en0 = read_en_records(d0 / "test.en", nstates=2)
    en1 = read_en_records(d1 / "test.en", nstates=2)

    # At lambda=(1,0), Q-W interaction is nonzero.
    assert abs(float(en0["qw_el"][0, 0])) + abs(float(en0["qw_vdw"][0, 0])) > 0.5

    # At lambda=(0,1), Q-W interaction vanishes completely.
    assert float(en1["qw_el"][0, 1]) == pytest.approx(0.0, abs=1e-9)
    assert float(en1["qw_vdw"][0, 1]) == pytest.approx(0.0, abs=1e-9)

    # Intramolecular Q-Q remains nonzero and identical to lambda=(1,0).
    assert abs(float(en1["qq_el"][0, 1])) + abs(float(en1["qq_vdw"][0, 1])) > 0.1
    assert float(en1["qq_el"][0, 1]) == pytest.approx(float(en0["qq_el"][0, 0]), abs=1e-5)
    assert float(en1["qq_vdw"][0, 1]) == pytest.approx(float(en0["qq_vdw"][0, 0]), abs=1e-5)
