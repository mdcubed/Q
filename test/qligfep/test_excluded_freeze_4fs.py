"""Tests for [sphere] excluded_force and freeze_exterior_excluded at 4 fs."""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from QligFEP.qabfe.neq import QNEQABFEConfig, QNEQABFESetup
from QligFEP.qabfe.setup import QABFEConfig, QABFESetup
from QligFEP.templates.equilibration import get_equilibration_configs
from QligFEP.templates.md_template import MDParameters, render_md_input
from QligFEP.templates.neq import get_neq_endpoint_config
from QligFEP.templates.production import get_production_config

ROOT = Path(__file__).resolve().parents[2]
TYK2_DIR = ROOT / "test" / "qligfep" / "resources" / "tyk2_ejm_31_ejm_45"
Q6_BIN_DIR = ROOT / "src" / "q6" / "bin" / "q6"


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


def _read_q6_restart(re_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read (x, v) as (natom, 3) float64 arrays from a Q6 unformatted .re file."""
    raw = re_path.read_bytes()
    reclen1, nat3 = struct.unpack_from("<ii", raw, 0)
    x = np.frombuffer(raw, dtype=np.float64, count=nat3, offset=8).reshape(-1, 3).copy()
    off2 = 8 + reclen1
    _reclen2, nat3_2 = struct.unpack_from("<ii", raw, off2)
    assert nat3_2 == nat3
    v = np.frombuffer(raw, dtype=np.float64, count=nat3_2, offset=off2 + 8).reshape(-1, 3).copy()
    return x, v


def _find_q6_bin(name: str) -> Path | None:
    cand = Q6_BIN_DIR / name
    if cand.is_file():
        return cand
    alt = ROOT / "src" / "q6" / name
    if alt.is_file():
        return alt
    return None


def test_4fs_sphere_templates_emit_excluded_freeze_and_force(tmp_path: Path):
    for bad in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="excluded_force"):
            MDParameters(
                steps=100,
                stepsize=2.0,
                temperature=298,
                bath_coupling=10.0,
                excluded_force=bad,  # type: ignore[arg-type]
            )

    for ts, hmr in (("1fs", 0.0), ("2fs", 0.0), ("3fs", 2.5)):
        p = get_production_config(ts, shell_radius=25, hmr_mass=hmr)
        assert p.params.freeze_exterior_excluded is None
        assert p.params.excluded_force is None
        kv = _kv_map(
            render_md_input(
                p.params,
                lambda1="0.500",
                lambda2="0.500",
                trajectory_file=None,
                final_file="md.re",
            )
        )
        assert "freeze_exterior_excluded" not in kv
        assert "excluded_force" not in kv

    p4 = get_production_config("4fs", shell_radius=25, hmr_mass=3.024)
    assert p4.params.freeze_exterior_excluded is True
    assert p4.params.excluded_force == pytest.approx(50.0)
    kv4 = _kv_map(
        render_md_input(
            p4.params,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file=None,
            final_file="md.re",
        )
    )
    assert kv4["freeze_exterior_excluded"] == "on"
    assert kv4["excluded_force"] == "50.0"

    # Explicit overrides work cleanly
    p4_off = get_production_config(
        "4fs",
        shell_radius=25,
        hmr_mass=3.024,
        freeze_exterior_excluded=False,
        excluded_force=120.0,
    )
    assert p4_off.params.freeze_exterior_excluded is False
    assert p4_off.params.excluded_force == pytest.approx(120.0)

    # 4 fs equilibration stages omit freeze_exterior_excluded / excluded_force
    for stage in get_equilibration_configs("4fs", shell_radius=25, hmr_mass=3.024):
        assert stage.params.freeze_exterior_excluded is None
        assert stage.params.excluded_force is None

    # NEQ endpoint templates: 4fs defaults on/50.0; 2fs omits them
    n2 = get_neq_endpoint_config("2fs", shell_radius=25, steps=100, hmr_mass=0.0)
    n4 = get_neq_endpoint_config("4fs", shell_radius=25, steps=100, hmr_mass=3.024)
    assert "freeze_exterior_excluded" not in _kv_map(
        render_md_input(
            n2,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file=None,
            final_file="md.re",
        )
    )
    kv_n4 = _kv_map(
        render_md_input(
            n4,
            lambda1="0.500",
            lambda2="0.500",
            trajectory_file=None,
            final_file="md.re",
        )
    )
    assert kv_n4["freeze_exterior_excluded"] == "on"
    assert kv_n4["excluded_force"] == "50.0"

    lig = TYK2_DIR / "ejm_31.sdf"
    if not lig.is_file():
        pytest.skip("Tyk2 test fixtures unavailable")

    out_sbc_4 = tmp_path / "abfe_sbc_4fs"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_sbc_4,
            mode="hydration",
            timestep="4fs",
            hmr_mass=3.024,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    inp_dir = out_sbc_4 / "water" / "1.elec" / "inputfiles"
    eq5_kv = _kv_map((inp_dir / "eq5.inp").read_text())
    md_kv = _kv_map(sorted(inp_dir.glob("md_*.inp"))[0].read_text())
    assert "freeze_exterior_excluded" not in eq5_kv
    assert md_kv["freeze_exterior_excluded"] == "on"
    assert md_kv["excluded_force"] == "50.0"

    out_sbc_2 = tmp_path / "abfe_sbc_2fs"
    QABFESetup(
        QABFEConfig(
            ligand_sdf=lig,
            out_dir=out_sbc_2,
            mode="hydration",
            timestep="2fs",
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    md2_kv = _kv_map(sorted((out_sbc_2 / "water" / "1.elec" / "inputfiles").glob("md_*.inp"))[0].read_text())
    assert "freeze_exterior_excluded" not in md2_kv
    assert "excluded_force" not in md2_kv

    out_neq_4 = tmp_path / "neq_sbc_4fs"
    QNEQABFESetup(
        QNEQABFEConfig(
            ligand_sdf=lig,
            out_dir=out_neq_4,
            mode="hydration",
            timestep="4fs",
            hmr_mass=3.024,
            smoke=True,
            dry_run=True,
            run_pb=False,
        )
    ).run()
    sw_kv = _kv_map((out_neq_4 / "water" / "forward" / "inputfiles" / "switch.inp").read_text())
    assert sw_kv["freeze_exterior_excluded"] == "on"
    assert sw_kv["excluded_force"] == "50.0"


_LIB = """\
{HOH}
    [info]
        solvent 1
        density 0.0335
    [atoms]
         1 O       OW         -0.834000
         2 H1      HW          0.417000
         3 H2      HW          0.417000
    [bonds]
       O    H1
       O    H2
       H1   H2
{LIG}
    [info]
        SYBYLtype RESIDUE
    [atoms]
         1 C1      ca          0.000000
         2 C2      ca          0.000000
         3 C3      cA          0.000000
         4 H3      hE          0.000000
    [bonds]
        C1   C2
        C2   C3
        C3   H3
    [charge_groups]
        C1
        C2
        C3 H3
{EXT}
    [info]
        SYBYLtype RESIDUE
    [atoms]
         1 C4      cA          0.000000
         2 C5      cA          0.000000
         3 H4      hE          0.000000
         4 H5      hE          0.000000
         5 H6      hE          0.000000
    [bonds]
        C4   C5
        C4   H4
        C4   H5
        C4   H6
    [charge_groups]
        C4 C5 H4 H5 H6
"""

_PRM = """\
[options]
name                           TestExclFreeze
type                           AMBER
vdw_rule                       arithmetic
scale_14                       0.8333
switch_atoms                   off
improper_potential             periodic
improper_definition            explicit

[atom_types]
ca               1.9080      0.0   0.0860   1.9080  0.04300   12.011
cA               1.9080      0.0   0.0860   1.9080  0.04300   12.011
hE               1.4590      0.0   0.0150   1.4590  0.00750    1.008
OW               1.7683      0.0   0.1520   1.7683  0.07600   16.000
HW               0.0000      0.0   0.0000   0.0000  0.00000    1.008

[bonds]
ca   ca    620.0   1.5000
ca   cA    606.2   1.5000
cA   cA    606.2   1.5000
cA   hE    680.0   1.0900
OW   HW   1106.0   0.9572
HW   HW      0.0   1.5136

[angles]
ca   ca   cA   126.0   120.00
ca   cA   hE   100.0   109.50
cA   cA   hE   100.0   109.50
hE   cA   hE   100.0   109.50
HW   OW   HW   110.0   104.52

[torsions]
?    ca   cA   ?     1.4000   1.0   0.0000   1
?    cA   cA   ?     1.4000   1.0   0.0000   1
?    ?    ?    ?     1.4000   1.0   0.0000   1

[impropers]
"""

_PDB = """\
ATOM      1  C1  LIG     1       3.450   1.299   0.000  1.00  0.00           C
ATOM      2  C2  LIG     1       4.200   0.000   0.000  1.00  0.00           C
ATOM      3  C3  LIG     1       5.700   0.000   0.000  1.00  0.00           C
ATOM      4  H3  LIG     1       6.063   1.027   0.000  1.00  0.00           H
TER
ATOM      5  C4  EXT     2      12.000   0.000   0.000  1.00  0.00           C
ATOM      6  C5  EXT     2      13.500   0.000   0.000  1.00  0.00           C
ATOM      7  H4  EXT     2      11.637   1.027   0.000  1.00  0.00           H
ATOM      8  H5  EXT     2      11.637  -0.514   0.890  1.00  0.00           H
ATOM      9  H6  EXT     2      11.637  -0.514  -0.890  1.00  0.00           H
END
"""


def _build_sphere_top(work: Path, qprep_bin: Path) -> None:
    (work / "test.lib").write_text(_LIB)
    (work / "test.prm").write_text(_PRM)
    (work / "solute.pdb").write_text(_PDB)
    prep_inp = (
        "rl test.lib\n"
        "rprm test.prm\n"
        "rp solute.pdb\n"
        "boundary 1 0.0 0.0 0.0 5.5\n"
        "solvate 0.0 0.0 0.0 5.5 1 HOH\n"
        "maketop sphere\n"
        "writetop system.top\n"
        "q\n"
    )
    res = subprocess.run(
        [str(qprep_bin)],
        input=prep_inp,
        text=True,
        cwd=work,
        capture_output=True,
        check=True,
    )
    assert "Topology successfully generated." in res.stdout, res.stdout + res.stderr


def _md_inp(steps: int, sphere_extra: str, thermostat: str = "csvr", bath: float = 100.0) -> str:
    return (
        "[MD]\n"
        f"steps                     {steps}\n"
        "stepsize                  4.0\n"
        "temperature               300.0\n"
        "initial_temperature       300.0\n"
        "random_seed               202612\n"
        "hmr_mass                  3.024\n"
        f"thermostat                {thermostat}\n"
        f"bath_coupling             {bath}\n"
        "constrain_hydrogens       on\n"
        "constrain_solvent         on\n"
        "constrain_solute          off\n"
        "constraint_algorithm      LINCS SETTLE\n"
        "lincs_order               8\n"
        "lincs_iter                2\n"
        "lincs_tol                 1.0e-6\n"
        "lrf                       on\n\n"
        "[cut-offs]\n"
        "solute_solute             10.0\n"
        "solute_solvent            10.0\n"
        "solvent_solvent           10.0\n"
        "lrf                       99.0\n\n"
        "[sphere]\n"
        "shell_radius              0.85\n"
        "shell_force               10.0\n"
        f"{sphere_extra}"
        "\n[solvent]\n"
        "radius                    5.5\n"
        "radial_force              60.0\n"
        "polarization              off\n\n"
        "[intervals]\n"
        "non_bond                  6\n"
        f"output                    {max(1, steps)}\n\n"
        "[files]\n"
        "topology                  system.top\n"
        "final                     final.re\n"
    )


def test_fortran_qdyn_freeze_exterior_excluded_and_validation(tmp_path: Path):
    qprep_bin = _find_q6_bin("qprep")
    qdyn_bin = _find_q6_bin("qdyn")
    if qprep_bin is None or qdyn_bin is None:
        pytest.skip("Compiled Q6 binaries unavailable")

    _build_sphere_top(tmp_path, qprep_bin)

    # Topology reference coordinates for EXT atoms (indices 4..8, zero-based)
    ref_ext = np.array(
        [
            [12.000, 0.000, 0.000],
            [13.500, 0.000, 0.000],
            [11.637, 1.027, 0.000],
            [11.637, -0.514, 0.890],
            [11.637, -0.514, -0.890],
        ],
        dtype=np.float64,
    )

    # 1. freeze_exterior_excluded on + excluded_force 50.0 across CSVR and Berendsen
    for thermo, bath in (("csvr", 100.0), ("berendsen", 10.0)):
        run_dir = tmp_path / f"run_{thermo}"
        run_dir.mkdir()
        shutil.copy2(tmp_path / "system.top", run_dir / "system.top")
        (run_dir / "md.inp").write_text(
            _md_inp(
                20,
                "excluded_force            50.0\nfreeze_exterior_excluded  on\n",
                thermostat=thermo,
                bath=bath,
            )
        )
        proc = subprocess.run(
            [str(qdyn_bin), "md.inp"],
            cwd=run_dir,
            text=True,
            capture_output=True,
            check=True,
        )
        log = proc.stdout + proc.stderr
        assert "5 strictly-exterior frozen, excluded_force =    50.00" in log
        assert "stiff excluded boundary bonds may fail LINCS" not in log

        x, v = _read_q6_restart(run_dir / "final.re")
        assert np.allclose(x[4:9], ref_ext, atol=1e-12, rtol=0.0)
        assert np.all(v[4:9] == 0.0)
        # Bridging excluded C3 (index 2) remains mobile
        assert not np.allclose(x[2], np.array([5.700, 0.000, 0.000]), atol=1e-10)

    # 2. Default 4 fs without freeze_exterior_excluded or softened excluded_force emits warning
    warn_dir = tmp_path / "run_warn"
    warn_dir.mkdir()
    shutil.copy2(tmp_path / "system.top", warn_dir / "system.top")
    (warn_dir / "md.inp").write_text(_md_inp(5, ""))
    warn_proc = subprocess.run(
        [str(qdyn_bin), "md.inp"],
        cwd=warn_dir,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "stiff excluded boundary bonds may fail LINCS at >= 4 fs." in (
        warn_proc.stdout + warn_proc.stderr
    )

    # 3. Negative excluded_force fails input validation cleanly
    bad_dir = tmp_path / "run_bad"
    bad_dir.mkdir()
    shutil.copy2(tmp_path / "system.top", bad_dir / "system.top")
    (bad_dir / "md.inp").write_text(_md_inp(5, "excluded_force -5.0\n"))
    bad_proc = subprocess.run(
        [str(qdyn_bin), "md.inp"],
        cwd=bad_dir,
        text=True,
        capture_output=True,
    )
    assert bad_proc.returncode != 0
    assert "ERROR: excluded_force must be finite and >= 0.0." in (
        bad_proc.stdout + bad_proc.stderr
    )

    # 4. MPI parity check with qdynp (if built and mpirun present)
    qdynp_bin = _find_q6_bin("qdynp")
    mpirun_bin = shutil.which("mpirun")
    if qdynp_bin is not None and mpirun_bin is not None:
        mpi_dir = tmp_path / "run_mpi"
        mpi_dir.mkdir()
        shutil.copy2(tmp_path / "system.top", mpi_dir / "system.top")
        (mpi_dir / "md.inp").write_text(
            _md_inp(20, "excluded_force            50.0\nfreeze_exterior_excluded  on\n")
        )
        mpi_proc = subprocess.run(
            [mpirun_bin, "-np", "2", str(qdynp_bin), "md.inp"],
            cwd=mpi_dir,
            text=True,
            capture_output=True,
            check=True,
        )
        mpi_log = mpi_proc.stdout + mpi_proc.stderr
        assert "5 strictly-exterior frozen, excluded_force =    50.00" in mpi_log
        x_mpi, v_mpi = _read_q6_restart(mpi_dir / "final.re")
        assert np.allclose(x_mpi[4:9], ref_ext, atol=1e-12, rtol=0.0)
        assert np.all(v_mpi[4:9] == 0.0)
