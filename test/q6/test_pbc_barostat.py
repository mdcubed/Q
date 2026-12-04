"""Tests for WP-P1 qprep large-CG guard, PBC minimum-image fix, and barostat modes."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
Q6_BIN = Q6_SRC / "bin" / "q6"

QPREP = Path(os.environ.get("QPREP", str(Q6_BIN / "qprep")))
if not QPREP.is_file():
    QPREP = Q6_SRC / "qprep"

QDYN = Path(os.environ.get("QDYN", str(Q6_BIN / "qdyn")))
if not QDYN.is_file():
    QDYN = Q6_SRC / "qdyn"

QDYNP = Path(os.environ.get("QDYNP", str(Q6_BIN / "qdynp")))
if not QDYNP.is_file():
    QDYNP = Q6_SRC / "qdynp"


def _require_qprep() -> Path:
    if not QPREP.is_file():
        pytest.skip("qprep binary not built")
    return QPREP


def _require_qdyn() -> Path:
    if not QDYN.is_file():
        pytest.skip("qdyn binary not built")
    return QDYN


def _run_qprep(workdir: Path, script: str) -> str:
    res = subprocess.run(
        [str(_require_qprep())],
        input=script,
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, out[-2000:]
    return out


def _run_qdyn(workdir: Path, inp_name: str = "test.inp", *, mpi: bool = False, expect_fail: bool = False) -> str:
    if mpi:
        if os.environ.get("Q_TEST_MPI", "0") != "1":
            pytest.skip("Q_TEST_MPI=1 not set")
        if not QDYNP.is_file() or shutil.which("mpirun") is None:
            pytest.skip("qdynp or mpirun not available")
        cmd = ["mpirun", "-np", "2", str(QDYNP), inp_name]
    else:
        cmd = [str(_require_qdyn()), inp_name]
    res = subprocess.run(cmd, cwd=str(workdir), capture_output=True, text=True, timeout=180)
    out = res.stdout + res.stderr
    if expect_fail:
        assert res.returncode != 0 or "terminated normally" not in res.stdout
        return out
    assert res.returncode == 0, out[-3000:]
    assert "terminated normally" in res.stdout, out[-3000:]
    return res.stdout


def _write_probe_ff(workdir: Path, *, switch_atoms: str = "on") -> None:
    (workdir / "probe.lib").write_text(
        "{PRB} ! generic neutral probe\n"
        "[info]\n"
        "SYBYLtype RESIDUE\n"
        "[atoms]\n"
        "  1  P1  prb  0.2500\n"
        "  2  P2  prb -0.2500\n"
        "[bonds]\n"
        "  P1  P2\n"
        "[charge_groups]\n"
        "  P1 P2\n"
        "*----\n"
        "{HOH} ! TIP3P water\n"
        "[info]\n"
        "solvent 1\n"
        "density 0.0335\n"
        "[atoms]\n"
        "  1 O  OW -0.8340\n"
        "  2 H1 HW  0.4170\n"
        "  3 H2 HW  0.4170\n"
        "[bonds]\n"
        "  O H1\n"
        "  O H2\n"
        "  H1 H2\n"
    )
    (workdir / "probe.prm").write_text(
        "[options]\n"
        "name                           Probe-FF\n"
        "type                           AMBER\n"
        "vdw_rule                       arithmetic\n"
        "scale_14                       0.8333\n"
        f"switch_atoms                   {switch_atoms}\n"
        "improper_potential             periodic\n"
        "improper_definition            explicit\n"
        "\n"
        "[atom_types]\n"
        "prb               1.8000      0.0     0.1500     1.8000    0.0750      12.01\n"
        "OW                1.7683      0.0     0.1520     1.7683    0.0760      16.00\n"
        "HW                0.0000      0.0     0.0000     0.0000    0.0000       1.008\n"
        "\n"
        "[bonds]\n"
        "prb  prb   500.0   1.5000\n"
        "HW   OW   1106.0   0.9572\n"
        "HW   HW   1106.0   1.5136\n"
        "\n"
        "[angles]\n"
        "prb  prb  prb  100.0  109.50\n"
        "HW   OW   HW   200.0  104.52\n"
        "OW   HW   HW     0.0   37.74\n"
        "\n"
        "[torsions]\n"
        "prb  prb  prb  prb  0.0  1.0  0.0  1\n"
        "\n"
        "[impropers]\n"
        "prb  prb  prb  prb  0.0  180.0\n"
    )


def _write_two_probe_pdb(path: Path, shift_xyz: tuple[float, float, float]) -> None:
    sx, sy, sz = shift_xyz
    lines = [
        f"ATOM      1  P1  PRB     1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n",
        f"ATOM      2  P2  PRB     1    {1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n",
        f"ATOM      3  P1  PRB     2    {sx:8.3f}{sy:8.3f}{sz:8.3f}  1.00  0.00\n",
        f"ATOM      4  P2  PRB     2    {sx+1.5:8.3f}{sy:8.3f}{sz:8.3f}  1.00  0.00\n",
        "END\n",
    ]
    path.write_text("".join(lines))


def _parse_nonbond_pp(out: str) -> tuple[float, float]:
    """Parse initial-step solute nonbonded el and vdW energies from qdyn output."""
    m = re.search(
        r"Energy summary at step\s+0\s+=+.*?\bsolute\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        out,
        flags=re.DOTALL,
    )
    assert m, f"Missing solute energy line in output:\n{out[-2000:]}"
    return float(m.group(1)), float(m.group(2))


def _parse_boxlengths(out: str) -> list[tuple[float, float, float]]:
    boxes = []
    for m in re.finditer(
        r"Final boxlength:\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)\s+([+-]?\d+\.\d+)",
        out,
    ):
        boxes.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return boxes


def _build_water_box(workdir: Path, box_xyz: tuple[float, float, float]) -> None:
    _write_probe_ff(workdir, switch_atoms="off")
    # Single neutral solute probe at origin so ncgp_solute >= 1 and nmol > 1
    (workdir / "solute.pdb").write_text(
        f"ATOM      1  P1  PRB     1    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        f"ATOM      2  P2  PRB     1    {1.5:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00\n"
        "END\n"
    )
    lx, ly, lz = box_xyz
    _run_qprep(
        workdir,
        "rl probe.lib\n"
        "rprm probe.prm\n"
        "rp solute.pdb\n"
        f"boundary box 0 0 0 {lx:.3f} {ly:.3f} {lz:.3f}\n"
        "solvate 1 HOH\n"
        "mt box.top\n"
        "wt box.top\n"
        "q\n",
    )
    assert (workdir / "box.top").is_file()


def _write_barostat_inp(
    workdir: Path,
    *,
    steps: int,
    pressure_coupling: str | None,
    volume_change: int = 5,
    max_vol_displ: float = 200.0,
    pressure_seed: int = 4242,
) -> str:
    pc_line = f"pressure_coupling {pressure_coupling}\n" if pressure_coupling is not None else ""
    name = f"md_{pressure_coupling or 'default'}.inp"
    (workdir / name).write_text(
        "[MD]\n"
        f"steps {steps}\n"
        "stepsize 1.0\n"
        "temperature 300.0\n"
        "initial_temperature 300.0\n"
        "thermostat csvr\n"
        "bath_coupling 100.0\n"
        "random_seed 101\n"
        "constrain_solvent on\n"
        "constraint_algorithm LINCS SETTLE\n"
        "lrf off\n"
        "[PBC]\n"
        "constant_pressure on\n"
        f"max_volume_displ {max_vol_displ}\n"
        f"pressure_seed {pressure_seed}\n"
        "pressure 1.0\n"
        f"{pc_line}"
        "put_solvent_back_in_box on\n"
        "put_solute_back_in_box on\n"
        "[cut-offs]\n"
        "solute_solute 9.0\n"
        "solute_solvent 9.0\n"
        "solvent_solvent 9.0\n"
        "q_atom 9.0\n"
        "[intervals]\n"
        "non_bond 5\n"
        "output 5\n"
        f"volume_change {volume_change}\n"
        "[files]\n"
        "topology box.top\n"
        "final md.re\n"
    )
    return name


def test_qprep_warns_on_large_residue_without_charge_groups(tmp_path: Path) -> None:
    """WP-P1: qprep emits clear WARNING when a >40 atom residue uses ncgp=1 fallback."""
    nat = 45
    atoms_lib = "\n".join(f"  {i:2d}  A{i:02d}  prb  0.0000" for i in range(1, nat + 1))
    bonds_lib = "\n".join(f"  A{i:02d}  A{i+1:02d}" for i in range(1, nat))
    (tmp_path / "large.lib").write_text(
        "{LRG} ! synthetic >40 atom residue with no [charge_groups]\n"
        "[info]\n"
        "SYBYLtype RESIDUE\n"
        "[atoms]\n"
        f"{atoms_lib}\n"
        "[bonds]\n"
        f"{bonds_lib}\n"
    )
    (tmp_path / "large.prm").write_text(
        "[options]\n"
        "name LargeTest\n"
        "type AMBER\n"
        "vdw_rule arithmetic\n"
        "scale_14 0.8333\n"
        "switch_atoms off\n"
        "improper_potential periodic\n"
        "improper_definition explicit\n"
        "[atom_types]\n"
        "prb 1.8000 0.0 0.1500 1.8000 0.0750 12.01\n"
        "[bonds]\n"
        "prb prb 500.0 1.5000\n"
        "[angles]\n"
        "prb prb prb 100.0 109.50\n"
        "[torsions]\n"
        "prb prb prb prb 0.0 1.0 0.0 1\n"
        "[impropers]\n"
        "prb prb prb prb 0.0 180.0\n"
    )
    pdb_lines = [
        f"ATOM  {i:5d}  A{i:02d} LRG     1     {0.1*i:7.3f}   0.000   0.000  1.00  0.00\n"
        for i in range(1, nat + 1)
    ]
    pdb_lines.append("END\n")
    (tmp_path / "large.pdb").write_text("".join(pdb_lines))

    out = _run_qprep(
        tmp_path,
        "rl large.lib\n"
        "rprm large.prm\n"
        "rp large.pdb\n"
        "boundary sphere 2.0 0.0 0.0 15.0\n"
        "mt large.top\n"
        "wt large.top\n"
        "q\n",
    )
    assert "WARNING:" in out
    assert "LRG" in out
    assert "ncgp=1" in out
    assert "Spherical boundary mode" in out


@pytest.mark.parametrize("axis", ["y", "z"])
def test_pbc_make_pp_list_minimum_image_dy_dz_fix(tmp_path: Path, axis: str) -> None:
    """Verify make_pp_list (switch_atoms on) wraps dy and dz using dy/dz rather than dx."""
    box = 30.0
    if axis == "y":
        wrap_shift = (0.0, 25.0, 0.0)
        direct_shift = (0.0, -5.0, 0.0)
    else:
        wrap_shift = (0.0, 0.0, 25.0)
        direct_shift = (0.0, 0.0, -5.0)

    results = {}
    for label, shift in (("wrap", wrap_shift), ("direct", direct_shift)):
        d = tmp_path / f"{axis}_{label}"
        d.mkdir()
        _write_probe_ff(d, switch_atoms="on")
        _write_two_probe_pdb(d / "two.pdb", shift)
        _run_qprep(
            d,
            "rl probe.lib\n"
            "rprm probe.prm\n"
            "rp two.pdb\n"
            f"boundary box 0 0 0 {box} {box} {box}\n"
            "mt two.top\n"
            "wt two.top\n"
            "q\n",
        )
        (d / "test.inp").write_text(
            "[MD]\n"
            "steps 1\n"
            "stepsize 0.5\n"
            "temperature 300.0\n"
            "initial_temperature 300.0\n"
            "random_seed 11\n"
            "lrf off\n"
            "[PBC]\n"
            "constant_pressure off\n"
            "put_solute_back_in_box off\n"
            "put_solvent_back_in_box off\n"
            "[cut-offs]\n"
            "solute_solute 12.0\n"
            "solute_solvent 12.0\n"
            "solvent_solvent 12.0\n"
            "q_atom 12.0\n"
            "[intervals]\n"
            "non_bond 5\n"
            "output 1\n"
            "[files]\n"
            "topology two.top\n"
            "final md.re\n"
        )
        out = _run_qdyn(d, "test.inp")
        results[label] = _parse_nonbond_pp(out)

    el_w, vdw_w = results["wrap"]
    el_d, vdw_d = results["direct"]
    # Non-zero interaction proves pair was NOT dropped at r=25 A due to dx=0 bug
    assert abs(el_d) > 0.05
    assert el_w == pytest.approx(el_d, abs=1e-6)
    assert vdw_w == pytest.approx(vdw_d, abs=1e-6)


def test_pbc_pressure_coupling_modes_and_validation(tmp_path: Path) -> None:
    """Test invalid token rejection, isotropic invariance, semiisotropic Lx/Ly lock, and anisotropic."""
    _build_water_box(tmp_path, (24.0, 28.0, 30.0))

    # 1. Invalid token fails fast
    bad_inp = _write_barostat_inp(tmp_path, steps=5, pressure_coupling="triclinic_bad")
    out_bad = _run_qdyn(tmp_path, bad_inp, expect_fail=True)
    assert "pressure_coupling must be" in out_bad

    # 2. Isotropic (default vs explicit) preserves Lx/Ly and Lx/Lz ratios
    def_inp = _write_barostat_inp(tmp_path, steps=40, pressure_coupling=None, volume_change=2, max_vol_displ=300.0)
    iso_inp = _write_barostat_inp(tmp_path, steps=40, pressure_coupling="isotropic", volume_change=2, max_vol_displ=300.0)
    out_def = _run_qdyn(tmp_path, def_inp)
    out_iso = _run_qdyn(tmp_path, iso_inp)
    boxes_def = _parse_boxlengths(out_def)
    boxes_iso = _parse_boxlengths(out_iso)
    assert len(boxes_iso) >= 5
    assert boxes_def == boxes_iso
    ratio_xy0 = boxes_iso[0][0] / boxes_iso[0][1]
    ratio_xz0 = boxes_iso[0][0] / boxes_iso[0][2]
    for lx, ly, lz in boxes_iso:
        assert lx / ly == pytest.approx(ratio_xy0, abs=1e-3)
        assert lx / lz == pytest.approx(ratio_xz0, abs=1e-3)

    # 3. Semi-isotropic preserves Lx/Ly strictly while varying Lz independently
    semi_inp = _write_barostat_inp(
        tmp_path, steps=80, pressure_coupling="semiisotropic", volume_change=2, max_vol_displ=400.0
    )
    out_semi = _run_qdyn(tmp_path, semi_inp)
    assert "Semi-isotropic XY area move" in out_semi
    assert "Semi-isotropic Z axis move" in out_semi
    boxes_semi = _parse_boxlengths(out_semi)
    assert len(boxes_semi) >= 10
    ratio_xy_semi = boxes_semi[0][0] / boxes_semi[0][1]
    for lx, ly, lz in boxes_semi:
        assert lx / ly == pytest.approx(ratio_xy_semi, abs=1e-3)
    # Check that Lz and Lx both actually changed across accepted moves (or Lz/Lx changed)
    xz_ratios = [lx / lz for lx, _, lz in boxes_semi]
    assert max(xz_ratios) - min(xz_ratios) > 1e-3

    # 4. Anisotropic scales axes independently (Lx/Ly is not locked)
    aniso_inp = _write_barostat_inp(
        tmp_path, steps=80, pressure_coupling="anisotropic", volume_change=2, max_vol_displ=400.0
    )
    out_aniso = _run_qdyn(tmp_path, aniso_inp)
    assert "Anisotropic axis" in out_aniso
    boxes_aniso = _parse_boxlengths(out_aniso)
    xy_ratios = [lx / ly for lx, ly, _ in boxes_aniso]
    assert max(xy_ratios) - min(xy_ratios) > 1e-3

    # 5. MPI parity for semiisotropic barostat
    d_mpi = tmp_path / "mpi_run"
    d_mpi.mkdir()
    shutil.copy(tmp_path / "box.top", d_mpi / "box.top")
    semi_mpi = _write_barostat_inp(
        d_mpi, steps=20, pressure_coupling="semiisotropic", volume_change=2, max_vol_displ=300.0
    )
    out_ser = _run_qdyn(d_mpi, semi_mpi, mpi=False)
    out_mpi = _run_qdyn(d_mpi, semi_mpi, mpi=True)
    assert _parse_boxlengths(out_ser) == _parse_boxlengths(out_mpi)
