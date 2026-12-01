"""Regression tests for dynamic ljcod(natyps, natyps) allocation (natyps > 255).

Before the fix, src/q6/md.f90 hardcoded `max_atyp = 255` and
`ljcod(max_atyp, max_atyp)`. Topologies with >255 atom types (e.g. OFF300rc1
protein/POPC/OPC3 + a 32-47 atom ligand -> natyps = 257..271) read out of
bounds of `ljcod` in nonbonded list construction / kernels and could SIGSEGV.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _qio import read_en_records

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
TOPOLOGY = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"


def _resolve_q6_bin(name: str, env_var: str) -> Path:
    if env_var in os.environ:
        return Path(os.environ[env_var])
    for cand in (Q6_SRC / name, Q6_SRC / "bin" / "q6" / name):
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else (Q6_SRC / name)


QDYN = _resolve_q6_bin("qdyn", "QDYN")
QDYNP = _resolve_q6_bin("qdynp", "QDYNP")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not QDYN.is_file(),
        reason="qdyn must be compiled in src/q6 (or set QDYN env var)",
    ),
]


def _format_block(vals: list[str], per_line: int, width: int) -> list[str]:
    lines: list[str] = []
    for i in range(0, len(vals), per_line):
        lines.append(" ".join(f"{v:>{width}s}" if width > 0 else v for v in vals[i : i + per_line]))
    return lines


def _format_left_block(vals: list[str], per_line: int, width: int) -> list[str]:
    lines: list[str] = []
    for i in range(0, len(vals), per_line):
        lines.append(" ".join(f"{v:<{width}s}" for v in vals[i : i + per_line]))
    return lines


def _expand_topology_natyps(src_top: Path, target_natyps: int = 280, vdw_rule: int = 2) -> str:
    """Expand ala_wat.top from 84 atom types to `target_natyps` (> 255) and assign high iac codes."""
    lines = src_top.read_text(encoding="utf-8", errors="replace").splitlines()

    def find_idx(substr: str, start: int = 0) -> int:
        for i in range(start, len(lines)):
            if substr in lines[i]:
                return i
        raise AssertionError(f"Could not find {substr!r} in {src_top}")

    # 1. Patch iac array: reassign solute atoms 1..10 (leaving water iac intact) to high type indices > 255
    idx_iac_hdr = find_idx("No. of integer atom codes. iac's:")
    n_atoms = int(lines[idx_iac_hdr].split()[0])
    iac_vals: list[int] = []
    cur = idx_iac_hdr + 1
    while len(iac_vals) < n_atoms:
        iac_vals.extend(int(tok) for tok in lines[cur].split())
        cur += 1
    idx_iac_end = cur

    # Remap solute atoms (1..22) to types 256..277 while copying their original parameters
    orig_types_for_solute = iac_vals[:22]
    extra_start = 85
    # Build table of parameters for original 84 types first
    idx_natyps = find_idx("= No. of atom types")
    orig_natyps = int(lines[idx_natyps].split()[0])
    assert target_natyps > 255 and target_natyps >= orig_natyps + 196

    def read_floats_after(header_substr: str, count: int) -> tuple[int, int, list[float]]:
        h = find_idx(header_substr, idx_natyps)
        vals: list[float] = []
        p = h + 1
        while len(vals) < count:
            vals.extend(float(x) for x in lines[p].split())
            p += 1
        return h, p, vals

    _, idx_masses_end, masses = read_floats_after("Masses:", orig_natyps)
    _, _, a_norm = read_floats_after("sqrt (Aii) normal:", orig_natyps)
    _, _, b_norm = read_floats_after("sqrt (Bii) normal:", orig_natyps)
    _, _, a_pol = read_floats_after("sqrt (Aii) polar:", orig_natyps)
    _, _, b_pol = read_floats_after("sqrt (Bii) polar:", orig_natyps)
    _, _, a_14 = read_floats_after("sqrt (Aii) 1-4:", orig_natyps)
    _, idx_b14_end, b_14 = read_floats_after("sqrt (Bii) 1-4:", orig_natyps)

    # Extend parameter arrays to target_natyps (clone solute types at 256..277 and type 1 elsewhere)
    n_extra = target_natyps - orig_natyps
    for arr in (masses, a_norm, b_norm, a_pol, b_pol, a_14, b_14):
        base_val = arr[0]
        arr.extend([base_val] * n_extra)

    for k, orig_t in enumerate(orig_types_for_solute):
        new_t = 256 + k  # 1-based: 256..277 (> 255)
        for arr in (masses, a_norm, b_norm, a_pol, b_pol, a_14, b_14):
            arr[new_t - 1] = arr[orig_t - 1]
        iac_vals[k] = new_t

    # Also ensure the last type (target_natyps = 280) is assigned to atom 23 (solute)
    if len(iac_vals) >= 23:
        orig_23 = iac_vals[22]
        for arr in (masses, a_norm, b_norm, a_pol, b_pol, a_14, b_14):
            arr[target_natyps - 1] = arr[orig_23 - 1]
        iac_vals[22] = target_natyps

    if vdw_rule == 2:
        # Convert geometric (sqrt(A_ii), sqrt(B_ii)) -> arithmetic (R*/2, eps)
        for a_arr, b_arr in ((a_norm, b_norm), (a_pol, b_pol), (a_14, b_14)):
            for idx in range(target_natyps):
                sa, sb = a_arr[idx], b_arr[idx]
                if sa > 0.0 and sb > 0.0:
                    a_ii = sa * sa
                    b_ii = sb * sb
                    a_arr[idx] = 0.5 * ((2.0 * a_ii / b_ii) ** (1.0 / 6.0))
                    b_arr[idx] = (b_ii * b_ii) / (4.0 * a_ii)
                else:
                    a_arr[idx] = 0.0
                    b_arr[idx] = 0.0

    idx_names_hdr = find_idx("= No. of atom types:", idx_b14_end)
    names: list[str] = []
    cur = idx_names_hdr + 1
    while len(names) < orig_natyps:
        names.extend(lines[cur].split())
        cur += 1
    idx_names_end = cur
    for e_idx in range(extra_start, target_natyps + 1):
        names.append(f"X{e_idx:03d}")

    idx_sybyl_hdr = find_idx("= No. of SYBYL atom types:", idx_names_end)
    n_sybyl_lines = (orig_natyps + 12) // 13
    idx_sybyl_end = idx_sybyl_hdr + 1 + n_sybyl_lines
    sybyls: list[str] = []
    for ln in lines[idx_sybyl_hdr + 1 : idx_sybyl_end]:
        sybyls.extend(ln.split())
    if len(sybyls) < orig_natyps:
        sybyls.extend(["1"] * (orig_natyps - len(sybyls)))
    sybyls = sybyls[:orig_natyps] + ["1"] * n_extra

    new_lines: list[str] = []
    new_lines.extend(lines[: idx_iac_hdr + 1])
    new_lines.extend(_format_block([str(v) for v in iac_vals], 16, 4))
    new_lines.extend(lines[idx_iac_end:idx_natyps])
    new_lines.append(f"{target_natyps:8d} = No. of atom types")
    new_lines.append(f"{vdw_rule:8d} = vdW combination rule (1 = Geom. / 2 = Arit.)")
    new_lines.append(lines[idx_natyps + 2])
    new_lines.append("Masses:")
    new_lines.extend(_format_block([f"{v:7.3f}" for v in masses], 10, 7))
    if vdw_rule == 1:
        new_lines.append("sqrt (Aii) normal:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in a_norm], 8, 8))
        new_lines.append("sqrt (Bii) normal:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in b_norm], 8, 8))
        new_lines.append("sqrt (Aii) polar:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in a_pol], 8, 8))
        new_lines.append("sqrt (Bii) polar:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in b_pol], 8, 8))
        new_lines.append("sqrt (Aii) 1-4:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in a_14], 8, 8))
        new_lines.append("sqrt (Bii) 1-4:")
        new_lines.extend(_format_block([f"{v:8.2f}" for v in b_14], 8, 8))
    else:
        new_lines.append("sqrt (Aii) normal:")
        new_lines.extend(_format_block([f"{v:7.4f}" for v in a_norm], 8, 7))
        new_lines.append("sqrt (Bii) normal:")
        new_lines.extend(_format_block([f"{v:10.7f}" for v in b_norm], 8, 10))
        new_lines.append("sqrt (Aii) polar:")
        new_lines.extend(_format_block([f"{v:8.4f}" for v in a_pol], 8, 8))
        new_lines.append("sqrt (Bii) polar:")
        new_lines.extend(_format_block([f"{v:10.7f}" for v in b_pol], 8, 10))
        new_lines.append("sqrt (Aii) 1-4:")
        new_lines.extend(_format_block([f"{v:8.4f}" for v in a_14], 8, 8))
        new_lines.append("sqrt (Bii) 1-4:")
        new_lines.extend(_format_block([f"{v:10.7f}" for v in b_14], 8, 10))
    new_lines.extend(lines[idx_b14_end:idx_names_hdr])
    new_lines.append(f"{target_natyps:8d} = No. of atom types:")
    new_lines.extend(_format_left_block(names, 8, 8))
    new_lines.append(f"{target_natyps:8d} = No. of SYBYL atom types:")
    new_lines.extend(_format_left_block(sybyls, 13, 5))
    new_lines.extend(lines[idx_sybyl_end:])
    return "\n".join(new_lines) + "\n"


def _write_fep(fep_path: Path) -> None:
    fep_path.write_text(
        """[FEP]
states 2
decouple_only on

[atoms]
1 1
2 2
3 3
4 4
5 5

[change_charges]
1  0.1000  0.0000
2 -0.1000  0.0000
3  0.0500  0.0000
4 -0.0500  0.0000
5  0.0000  0.0000

[atom_types]
q1 1.700000 0.080000 0 0 1.700000 0.040000 12.011
q2 1.700000 0.080000 0 0 1.700000 0.040000 12.011

[change_atoms]
1 q1 q1
2 q2 q2
3 q1 q1
4 q2 q2
5 q1 q1

[softcore]
1 5.0 5.0
2 5.0 5.0
3 5.0 5.0
4 5.0 5.0
5 5.0 5.0
""",
        encoding="utf-8",
    )


def _make_inp(extra_md: str) -> str:
    return f"""[MD]
steps                     10
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               101
initial_temperature       298.0
constrain_solvent         on
constrain_hydrogens       on
constrain_solute          off
constraint_algorithm      lincs settle
lrf                       on
separate_scaling          on
{extra_md}

[cut-offs]
solute_solvent            10
solute_solute             10
solvent_solvent           10
q_atom                    99
lrf                       99

[sphere]
shell_force               10.0
shell_radius              15

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0

[intervals]
output                    5
energy                    1
trajectory                0
non_bond                  5

[files]
topology                  high_natyps.top
energy                    md.en
final                     md.re
fep                       test.fep

[lambdas]
0.500 0.500
"""


def _run_md(run_dir: Path, top_text: str, extra_md: str, use_mpi: bool = False) -> np.ndarray:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "high_natyps.top").write_text(top_text, encoding="utf-8")
    _write_fep(run_dir / "test.fep")
    (run_dir / "md.inp").write_text(_make_inp(extra_md), encoding="utf-8")
    if use_mpi:
        cmd = ["mpirun", "--oversubscribe", "-np", "2", str(QDYNP), "md.inp"]
    else:
        cmd = [str(QDYN), "md.inp"]
    res = subprocess.run(cmd, cwd=str(run_dir), capture_output=True, text=True, timeout=120)
    out = res.stdout + res.stderr
    assert res.returncode == 0, f"Run failed (rc={res.returncode}):\n{out[-2000:]}"
    assert "terminated normally" in out, f"Abnormal exit:\n{out[-2000:]}"
    assert "No. of atom types       =        280" in out
    recs = read_en_records(run_dir / "md.en")
    assert recs["total"].shape[0] >= 2
    return np.column_stack(
        [recs["total"], recs["qp_el"], recs["qp_vdw"], recs["qw_el"], recs["qw_vdw"]]
    )


@pytest.mark.parametrize("vdw_rule", [1, 2])
def test_ljcod_natyps_over_255_serial_and_fast(tmp_path: Path, vdw_rule: int) -> None:
    """Topology with natyps=280 (>255) and iac=256..280 runs cleanly with fast_nonbond on and off."""
    top_text = _expand_topology_natyps(TOPOLOGY, target_natyps=280, vdw_rule=vdw_rule)
    en_off = _run_md(tmp_path / f"rule{vdw_rule}_off", top_text, "fast_nonbond              off")
    en_on = _run_md(
        tmp_path / f"rule{vdw_rule}_on",
        top_text,
        "fast_nonbond              on\nnb_precision              double",
    )
    assert np.all(np.isfinite(en_off))
    assert np.all(np.isfinite(en_on))
    max_diff = float(np.max(np.abs(en_on - en_off)))
    assert max_diff < 1e-8, f"vdw_rule={vdw_rule} fast_on vs fast_off max_diff={max_diff}"


def test_ljcod_natyps_over_255_mpi(tmp_path: Path) -> None:
    """2-rank MPI qdynp allocates and broadcasts dynamic ljcod(280, 280) and matches serial."""
    if os.environ.get("Q_TEST_MPI") != "1":
        pytest.skip("Set Q_TEST_MPI=1 to run 2-rank MPI ljcod test")
    if not QDYNP.is_file() or shutil.which("mpirun") is None:
        pytest.skip("qdynp or mpirun unavailable")

    top_text = _expand_topology_natyps(TOPOLOGY, target_natyps=280, vdw_rule=2)
    en_ser = _run_md(
        tmp_path / "serial",
        top_text,
        "fast_nonbond              on\nnb_precision              double",
        use_mpi=False,
    )
    en_mpi = _run_md(
        tmp_path / "mpi",
        top_text,
        "fast_nonbond              on\nnb_precision              double",
        use_mpi=True,
    )
    max_diff = float(np.max(np.abs(en_mpi - en_ser)))
    assert max_diff < 1e-8, f"MPI vs serial max_diff={max_diff}"
