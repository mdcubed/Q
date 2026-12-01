"""Regression tests for qprep max_imps allocation (4 * nat_pro) and bounds guards.

Verifies:
  1. Byte-identical .top output on existing AMBER14sb (T4L) and OPLS (test1)
     topologies compared against the pre-fix baseline qprep binary.
  2. Clean vacuum .top generation and 1-step qdyn MD for benzene (12 atoms)
     and phenol (13 atoms) using 3-line trefoil impropers (nimps = 18 > nat_pro).
  3. Clean bounds-guard error, topo_ok = .false., and nimps clamping when
     nimps > max_imps (4 * nat_pro) on a synthetic 4-atom residue with 17 impropers.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

try:
    import pytest
except ImportError:  # Allow standalone execution without pytest
    pytest = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Q6_SRC = PROJECT_ROOT / "src" / "q6"
Q6_BIN = Q6_SRC / "bin" / "q6"

T4L_PDB = PROJECT_ROOT / "test" / "ff" / "data" / "t4l_181l_amber.pdb"
TYK2_PDB = PROJECT_ROOT / "tutorials" / "Tyk2" / "setupFEP" / "amber" / "protein.pdb"
AMBER_LIB = PROJECT_ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.lib"
AMBER_PRM = PROJECT_ROOT / "src" / "QligFEP" / "FF" / "AMBER14sb.prm"

BENZENE_DIR = PROJECT_ROOT / "test" / "ff" / "data"
TEST1_PREP = PROJECT_ROOT / "test" / "q6" / "test1" / "prep"

DEFAULT_BASELINE_QPREP = Path(
    "/Users/xfk930/01_research/mdcubed/mdcubed_dev/Q/src/q6/bin/q6/qprep"
)


def _skip(msg: str) -> None:
    if pytest is not None:
        pytest.skip(msg)
    raise RuntimeError(f"SKIP: {msg}")


def _locate_qprep() -> Path:
    candidates = []
    if env_val := os.environ.get("QPREP"):
        candidates.append(Path(env_val))
    candidates.extend([Q6_BIN / "qprep", Q6_SRC / "qprep"])
    for cand in candidates:
        if cand.is_file():
            return cand
    _skip(f"qprep binary not compiled (checked {candidates})")
    raise AssertionError("unreachable")


def _locate_qdyn() -> Path:
    candidates = []
    if env_val := os.environ.get("QDYN"):
        candidates.append(Path(env_val))
    candidates.extend([Q6_BIN / "qdyn", Q6_SRC / "qdyn"])
    for cand in candidates:
        if cand.is_file():
            return cand
    _skip(f"qdyn binary not compiled (checked {candidates})")
    raise AssertionError("unreachable")


def _locate_baseline_qprep() -> Path:
    cand = Path(os.environ.get("BASELINE_QPREP", str(DEFAULT_BASELINE_QPREP)))
    if not cand.is_file():
        _skip(f"Baseline qprep binary not found at {cand}")
    return cand


def _run_qprep(qprep_bin: Path, workdir: Path, script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(qprep_bin)],
        input=script,
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _parse_top_impropers(top_path: Path) -> Tuple[int, int, List[Tuple[int, int, int, int, int]]]:
    """Return (nat_pro, nimps, [(i, j, k, l, cod), ...]) from a Q .top file."""
    lines = top_path.read_text().splitlines()
    nat_pro = 0
    nimps = 0
    imps: List[Tuple[int, int, int, int, int]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if "Total no. of atoms, no. of solute atoms" in line:
            nat_pro = int(line.split()[0])
        elif "No. of impropers, solute impr." in line:
            nimps = int(line.split()[0])
            i += 1
            tokens: List[int] = []
            while i < len(lines) and len(tokens) < 5 * nimps:
                s = lines[i].strip()
                if s and not s.startswith("!"):
                    tokens.extend(int(tok) for tok in s.split())
                i += 1
            for k in range(0, min(len(tokens), 5 * nimps), 5):
                imps.append(tuple(tokens[k : k + 5]))  # type: ignore[arg-type]
            break
        i += 1
    return nat_pro, nimps, imps


def _run_vacuum_qdyn_1step(qdyn_bin: Path, workdir: Path, top_name: str) -> str:
    inp = f"""[MD]
steps                     1
stepsize                  0.5
temperature               298.0
bath_coupling             10.0
random_seed               101
initial_temperature       298.0
constrain_solvent         off
constrain_hydrogens       off
constrain_solute          off
lrf                       off

[cut-offs]
solute_solvent            99
solute_solute             99
solvent_solvent           99
q_atom                    99
lrf                       99

[sphere]
shell_force               10.0
shell_radius              50

[intervals]
output                    1
energy                    0
trajectory                0
non_bond                  25

[files]
topology                  {top_name}
final                     md.re
"""
    (workdir / "md.inp").write_text(inp)
    res = subprocess.run(
        [str(qdyn_bin), "md.inp"],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = res.stdout + res.stderr
    assert res.returncode == 0, f"qdyn failed in {workdir}:\n{out[-2000:]}"
    assert "terminated normally" in res.stdout, f"qdyn did not terminate normally:\n{out[-2000:]}"
    m = re.search(
        r"^\s*improper\s+([+-]?\d+\.\d+)\s*$",
        res.stdout,
        re.MULTILINE,
    )
    if m is not None:
        assert abs(float(m.group(1))) < 1e6
    assert "NaN" not in res.stdout and "Infinity" not in res.stdout
    return res.stdout


def _t4l_renumbered_pdb_text() -> str:
    """Return t4l_181l_amber.pdb with sequential 1-based residue numbers for direct qprep."""
    out_lines: List[str] = []
    prev_res = None
    res_num = 0
    for line in T4L_PDB.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            res_key = (line[21:22], line[22:27])
            if res_key != prev_res:
                prev_res = res_key
                res_num += 1
            out_lines.append(f"{line[:22]}{res_num:4d} {line[27:]}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def test_amber14sb_topology_byte_identical(tmp_path: Path) -> None:
    """New qprep produces byte-identical AMBER14sb and OPLS topologies vs baseline."""
    new_qprep = _locate_qprep()
    old_qprep = _locate_baseline_qprep()

    t4l_renum = tmp_path / "t4l_renum.pdb"
    t4l_renum.write_text(_t4l_renumbered_pdb_text())

    benzene_auto_prm = tmp_path / "benzene_auto.prm"
    benzene_auto_prm.write_text(
        (BENZENE_DIR / "benzene.prm")
        .read_text()
        .replace(
            "[options]\n",
            _AMBER_OPTIONS.replace("explicit", "automatic"),
            1,
        )
    )

    cases = [
        (
            "benzene_auto_makeimps",
            {
                "benzene.lib": BENZENE_DIR / "benzene.lib",
                "benzene_auto.prm": benzene_auto_prm,
                "benzene.pdb": BENZENE_DIR / "benzene.pdb",
            },
            (
                "rl benzene.lib\n"
                "rprm benzene_auto.prm\n"
                "rp benzene.pdb\n"
                "boundary 1 26.828 5.999 4.222 50.0\n"
                "maketop benzene_auto\n"
                "writetop out.top\n"
                "q\n"
            ),
        ),
        (
            "t4l_amber14sb",
            {
                "AMBER14sb.lib": AMBER_LIB,
                "AMBER14sb.prm": AMBER_PRM,
                "t4l_181l_amber.pdb": t4l_renum,
            },
            (
                "rl AMBER14sb.lib\n"
                "rprm AMBER14sb.prm\n"
                "rp t4l_181l_amber.pdb\n"
                "boundary 1 25.0 25.0 25.0 60.0\n"
                "maketop t4l_amber\n"
                "writetop out.top\n"
                "q\n"
            ),
        ),
        (
            "test1_opls",
            {
                "lig.lib": TEST1_PREP / "lig.lib",
                "qoplsaa.lib": TEST1_PREP / "qoplsaa.lib",
                "qoplsaa.prm": TEST1_PREP / "qoplsaa.prm",
                "lig.pdb": TEST1_PREP / "lig.pdb",
            },
            (
                "rl lig.lib\n"
                "rl qoplsaa.lib\n"
                "rprm qoplsaa.prm\n"
                "rp lig.pdb\n"
                "boundary 1 9.911 4.984 -2.011 30.0\n"
                "maketop test1_vac\n"
                "writetop out.top\n"
                "q\n"
            ),
        ),
    ]
    if TYK2_PDB.is_file():
        cases.append(
            (
                "tyk2_amber14sb",
                {
                    "AMBER14sb.lib": AMBER_LIB,
                    "AMBER14sb.prm": AMBER_PRM,
                    "protein.pdb": TYK2_PDB,
                },
                (
                    "rl AMBER14sb.lib\n"
                    "rprm AMBER14sb.prm\n"
                    "rp protein.pdb\n"
                    "boundary 1 0.0 0.0 0.0 80.0\n"
                    "maketop tyk2_amber\n"
                    "writetop out.top\n"
                    "q\n"
                ),
            )
        )

    for case_name, files, script in cases:
        old_dir = tmp_path / f"{case_name}_old"
        new_dir = tmp_path / f"{case_name}_new"
        for d in (old_dir, new_dir):
            d.mkdir(parents=True, exist_ok=True)
            for fname, src in files.items():
                (d / fname).symlink_to(src)

        res_old = _run_qprep(old_qprep, old_dir, script)
        res_new = _run_qprep(new_qprep, new_dir, script)
        assert res_old.returncode == 0, res_old.stdout + res_old.stderr
        assert res_new.returncode == 0, res_new.stdout + res_new.stderr
        assert "Topology successfully generated." in res_old.stdout
        assert "Topology successfully generated." in res_new.stdout

        old_bytes = (old_dir / "out.top").read_bytes()
        new_bytes = (new_dir / "out.top").read_bytes()
        assert new_bytes == old_bytes, f"{case_name}: .top differs from baseline qprep"


def _expand_trefoil_lib(src_lib_text: str) -> str:
    """Expand each [impropers] line (a, center, b, c) into 3 cyclic trefoil lines."""
    out_lines: List[str] = []
    in_imps = False
    for line in src_lib_text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_imps = s.lower() == "[impropers]"
            out_lines.append(line)
            continue
        if in_imps and s and not s.startswith("!"):
            a, center, b, c = s.split()[:4]
            out_lines.append(f"{a:<10s}{center:<10s}{b:<10s}{c}")
            out_lines.append(f"{b:<10s}{center:<10s}{c:<10s}{a}")
            out_lines.append(f"{c:<10s}{center:<10s}{a:<10s}{b}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


_AMBER_OPTIONS = """\
[options]
name                           test-amber
type                           AMBER
vdw_rule                       arithmetic
scale_14                       0.8333
switch_atoms                   off
improper_potential             periodic
improper_definition            explicit
"""


def test_benzene_trefoil_vacuum_top_and_qdyn(tmp_path: Path) -> None:
    """Benzene (nat_pro=12) with 3-line trefoil impropers (nimps=18 > 12) builds & runs."""
    qprep_bin = _locate_qprep()
    qdyn_bin = _locate_qdyn()

    wdir = tmp_path / "benzene"
    wdir.mkdir()
    lib_text = _expand_trefoil_lib((BENZENE_DIR / "benzene.lib").read_text())
    (wdir / "benzene_trefoil.lib").write_text(lib_text)
    prm_raw = (BENZENE_DIR / "benzene.prm").read_text()
    prm_text = prm_raw.replace("[options]\n", _AMBER_OPTIONS, 1)
    (wdir / "benzene.prm").write_text(prm_text)
    (wdir / "benzene.pdb").symlink_to(BENZENE_DIR / "benzene.pdb")

    script = (
        "rl benzene_trefoil.lib\n"
        "rprm benzene.prm\n"
        "rp benzene.pdb\n"
        "boundary 1 26.828 5.999 4.222 50.0\n"
        "maketop benzene_trefoil\n"
        "writetop benzene.top\n"
        "q\n"
    )
    res = _run_qprep(qprep_bin, wdir, script)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Topology successfully generated." in res.stdout, res.stdout
    assert re.search(r"Made\s+18\s+solute impropers\.", res.stdout), res.stdout

    nat_pro, nimps, imps = _parse_top_impropers(wdir / "benzene.top")
    assert nat_pro == 12
    assert nimps == 18
    assert len(imps) == 18
    for a, b, c, d, cod in imps:
        assert all(1 <= idx <= nat_pro for idx in (a, b, c, d))
        assert cod >= 1

    _run_vacuum_qdyn_1step(qdyn_bin, wdir, "benzene.top")


def test_phenol_trefoil_vacuum_top_and_qdyn(tmp_path: Path) -> None:
    """Phenol (nat_pro=13) with 3-line trefoil impropers (nimps=18 > 13) builds & runs."""
    qprep_bin = _locate_qprep()
    qdyn_bin = _locate_qdyn()

    wdir = tmp_path / "phenol"
    wdir.mkdir()

    # Planar phenol (13 atoms: C1..C6, O7, H8..H13)
    pdb_text = """\
HETATM    1 C1   PHN     1       1.395   0.000   0.000  1.00  0.00           C
HETATM    2 C2   PHN     1       0.697   1.208   0.000  1.00  0.00           C
HETATM    3 C3   PHN     1      -0.697   1.208   0.000  1.00  0.00           C
HETATM    4 C4   PHN     1      -1.395   0.000   0.000  1.00  0.00           C
HETATM    5 C5   PHN     1      -0.697  -1.208   0.000  1.00  0.00           C
HETATM    6 C6   PHN     1       0.697  -1.208   0.000  1.00  0.00           C
HETATM    7 O7   PHN     1       2.755   0.000   0.000  1.00  0.00           O
HETATM    8 H8   PHN     1       1.237   2.143   0.000  1.00  0.00           H
HETATM    9 H9   PHN     1      -1.237   2.143   0.000  1.00  0.00           H
HETATM   10 H10  PHN     1      -2.475   0.000   0.000  1.00  0.00           H
HETATM   11 H11  PHN     1      -1.237  -2.143   0.000  1.00  0.00           H
HETATM   12 H12  PHN     1       1.237  -2.143   0.000  1.00  0.00           H
HETATM   13 H13  PHN     1       3.100   0.900   0.000  1.00  0.00           H
END
"""
    lib_text = """\
{PHN}    ! atoms no 13   total charge 0.000

[info]
 SYBYLtype RESIDUE

[atoms]
   1   C1        ca             0.150
   2   C2        ca            -0.150
   3   C3        ca            -0.115
   4   C4        ca            -0.115
   5   C5        ca            -0.115
   6   C6        ca            -0.150
   7   O7        oh            -0.550
   8   H8        ha             0.130
   9   H9        ha             0.115
  10   H10       ha             0.115
  11   H11       ha             0.115
  12   H12       ha             0.130
  13   H13       ho             0.440

[bonds]
C1        C2
C2        C3
C3        C4
C4        C5
C5        C6
C6        C1
C1        O7
C2        H8
C3        H9
C4        H10
C5        H11
C6        H12
O7        H13

[impropers]
! 6 aromatic carbons * 3 trefoil lines = 18 impropers (> nat_pro = 13)
C2        C1        C6        O7
C6        C1        O7        C2
O7        C1        C2        C6
C1        C2        C3        H8
C3        C2        H8        C1
H8        C2        C1        C3
C2        C3        C4        H9
C4        C3        H9        C2
H9        C3        C2        C4
C3        C4        C5        H10
C5        C4        H10       C3
H10       C4        C3        C5
C4        C5        C6        H11
C6        C5        H11       C4
H11       C5        C4        C6
C1        C6        C5        H12
C5        C6        H12       C1
H12       C6        C1        C5

[charge_groups]
C1 C2 C3 C4 C5 C6 O7 H8 H9 H10 H11 H12 H13
"""
    prm_text = _AMBER_OPTIONS + """
[atom_types]
ca               1.9080      0.0   0.0860   1.9080  0.04300   12.011
oh               1.7210      0.0   0.2104   1.7210  0.10520   15.999
ha               1.4590      0.0   0.0150   1.4590  0.00750    1.008
ho               0.0001      0.0   0.0000   0.0001  0.00000    1.008

[bonds]
ca   ca    938.0   1.3950
ca   oh    734.0   1.3600
ca   ha    734.0   1.0800
oh   ho   1106.0   0.9600

[angles]
ca   ca   ca   126.0   120.00
ca   ca   oh   140.0   120.00
ca   ca   ha   100.0   120.00
ca   oh   ho   100.0   108.50

[torsions]
ca   ca   ca   ca     3.6250   2.0   180.00   1
ca   ca   ca   oh     3.6250   2.0   180.00   1
ca   ca   ca   ha     3.6250   2.0   180.00   1
oh   ca   ca   ha     3.6250   2.0   180.00   1
ha   ca   ca   ha     3.6250   2.0   180.00   1
ca   ca   oh   ho     0.9000   2.0   180.00   1

[impropers]
ca   ca   ca   oh     0.367   180.00
ca   ca   ca   ha     0.367   180.00
"""
    (wdir / "phenol.pdb").write_text(pdb_text)
    (wdir / "phenol.lib").write_text(lib_text)
    (wdir / "phenol.prm").write_text(prm_text)

    script = (
        "rl phenol.lib\n"
        "rprm phenol.prm\n"
        "rp phenol.pdb\n"
        "boundary 1 0.0 0.0 0.0 50.0\n"
        "maketop phenol_trefoil\n"
        "writetop phenol.top\n"
        "q\n"
    )
    res = _run_qprep(qprep_bin, wdir, script)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Topology successfully generated." in res.stdout, res.stdout
    assert re.search(r"Made\s+18\s+solute impropers\.", res.stdout), res.stdout

    nat_pro, nimps, imps = _parse_top_impropers(wdir / "phenol.top")
    assert nat_pro == 13
    assert nimps == 18
    assert len(imps) == 18
    for a, b, c, d, cod in imps:
        assert all(1 <= idx <= nat_pro for idx in (a, b, c, d))
        assert cod >= 1

    _run_vacuum_qdyn_1step(qdyn_bin, wdir, "phenol.top")


def test_makeimps_explicit_bounds_guard(tmp_path: Path) -> None:
    """nimps > 4*nat_pro triggers clean error, topo_ok=.false., and nimps clamping."""
    qprep_bin = _locate_qprep()
    wdir = tmp_path / "bounds_guard"
    wdir.mkdir()

    # 4 atoms -> max_imps = 4 * 4 = 16; define 17 impropers to trip the guard.
    pdb_text = """\
HETATM    1 A1   SYN     1       0.000   0.000   0.000  1.00  0.00           C
HETATM    2 A2   SYN     1       1.400   0.000   0.000  1.00  0.00           C
HETATM    3 A3   SYN     1      -0.700   1.200   0.000  1.00  0.00           C
HETATM    4 A4   SYN     1      -0.700  -1.200   0.000  1.00  0.00           C
END
"""
    imp_lines = "\n".join("A2        A1        A3        A4" for _ in range(17))
    lib_text = f"""\
{{SYN}}    ! atoms no 4   total charge 0.000

[info]
 SYBYLtype RESIDUE

[atoms]
   1   A1        ca             0.000
   2   A2        ca             0.000
   3   A3        ca             0.000
   4   A4        ca             0.000

[bonds]
A1        A2
A1        A3
A1        A4

[impropers]
{imp_lines}

[charge_groups]
A1 A2 A3 A4
"""
    prm_text = _AMBER_OPTIONS + """
[atom_types]
ca               1.9080      0.0   0.0860   1.9080  0.04300   12.011

[bonds]
ca   ca    938.0   1.4000

[angles]
ca   ca   ca   126.0   120.00

[torsions]
ca   ca   ca   ca     0.0000   1.0     0.00   1

[impropers]
ca   ca   ca   ca     1.100   180.00
"""
    (wdir / "syn.pdb").write_text(pdb_text)
    (wdir / "syn.lib").write_text(lib_text)
    (wdir / "syn.prm").write_text(prm_text)

    # First check: maketop reports bounds error & topo_ok=.false.; writetop aborts on 'no'
    res_no = _run_qprep(
        qprep_bin,
        wdir,
        (
            "rl syn.lib\n"
            "rprm syn.prm\n"
            "rp syn.pdb\n"
            "boundary 1 0.0 0.0 0.0 20.0\n"
            "maketop syn_overflow\n"
            "writetop syn.top\n"
            "no\n"
            "q\n"
        ),
    )
    assert res_no.returncode == 0, res_no.stdout + res_no.stderr
    assert ">>>>> ERROR: Number of impropers exceeds max_imps (16)." in res_no.stdout, res_no.stdout
    assert "Topology successfully generated." not in res_no.stdout, res_no.stdout
    assert "WARNING: The topology is incomplete" in res_no.stdout, res_no.stdout
    assert not (wdir / "syn.top").exists()

    # Second check: forcing writetop ('yes') proves nimps was clamped to max_imps=16
    res_yes = _run_qprep(
        qprep_bin,
        wdir,
        (
            "rl syn.lib\n"
            "rprm syn.prm\n"
            "rp syn.pdb\n"
            "boundary 1 0.0 0.0 0.0 20.0\n"
            "maketop syn_overflow\n"
            "writetop\n"
            "yes\n"
            "syn_clamped.top\n"
            "q\n"
        ),
    )
    assert res_yes.returncode == 0, res_yes.stdout + res_yes.stderr
    assert ">>>>> ERROR: Number of impropers exceeds max_imps (16)." in res_yes.stdout, res_yes.stdout
    nat_pro, nimps, imps = _parse_top_impropers(wdir / "syn_clamped.top")
    assert nat_pro == 4
    assert nimps == 16
    assert len(imps) == 16


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        for fn in (
            test_amber14sb_topology_byte_identical,
            test_benzene_trefoil_vacuum_top_and_qdyn,
            test_phenol_trefoil_vacuum_top_and_qdyn,
            test_makeimps_explicit_bounds_guard,
        ):
            sub = base / fn.__name__
            sub.mkdir()
            fn(sub)
            print(f"PASS: {fn.__name__}")
    print("ALL TESTS PASSED")
