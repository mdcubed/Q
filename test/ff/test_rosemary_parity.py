"""Unit, Q6 preparation, POPC membrane, and OpenFF/OpenMM parity tests for Rosemary (OFF300rc1, FF-10)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    import pytest
except ImportError:  # pragma: no cover - allow running standalone in openff_q without pytest
    class _DummyMark:
        def __getattr__(self, _name: str) -> Any:
            def _decorator(*args: Any, **kwargs: Any) -> Any:
                if len(args) == 1 and callable(args[0]) and not kwargs:
                    return args[0]
                return lambda fn: fn

            return _decorator

    class _FallbackPytest:
        mark = _DummyMark()

        @staticmethod
        def approx(val: float, abs: float = 1e-6, rel: float = 1e-6) -> Any:
            class _Approx:
                def __eq__(self, other: object) -> bool:
                    if not isinstance(other, (int, float)):
                        return False
                    tol = max(abs, rel * max(builtins_abs(val), builtins_abs(other)))
                    return builtins_abs(other - val) <= tol

            builtins_abs = __builtins__["abs"] if isinstance(__builtins__, dict) else getattr(__builtins__, "abs")
            return _Approx()

        @staticmethod
        def skip(msg: str = "") -> None:
            print(f"SKIP: {msg}")

    pytest = _FallbackPytest()  # type: ignore[assignment]
else:
    pytestmark = pytest.mark.filterwarnings(
        "ignore:Unknown pytest\\.mark\\.openff:pytest.PytestUnknownMarkWarning"
    )

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
FF_DIR = SRC_DIR / "QligFEP" / "FF"
DATA_DIR = Path(__file__).resolve().parent / "data"
RESOURCES_DIR = ROOT / "test" / "qligfep" / "resources"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from QligFEP.forcefields import (  # noqa: E402
    FORCEFIELDS,
    ForceFieldSpec,
    get_forcefield,
    get_water_model,
    is_registered_forcefield,
    list_forcefields,
    parse_prm_options_file,
)
from QligFEP.forcefields.parity import (  # noqa: E402
    DEFAULT_BONDED_ABS_TOL,
    DEFAULT_BONDED_REL_TOL,
    DEFAULT_FORCE_ABS_TOL,
    DEFAULT_NONBONDED_ABS_FLOOR,
    DEFAULT_NONBONDED_REL_TOL,
    FS_TO_Q_INTERNAL_TIME,
    QTopology,
    _check_qprep_missing,
    _make_vacuum_qdyn_inp,
    compare_topology,
    evaluate_openmm_reference,
    find_q_binary,
    read_q_restart,
    read_q_topology,
    run_q_vacuum,
)

OFF300_LIB = FF_DIR / "OFF300rc1.lib"
OFF300_PRM = FF_DIR / "OFF300rc1.prm"
AMBER_LIB = FF_DIR / "AMBER14sb.lib"
T4L_PDB = DATA_DIR / "t4l_181l_amber.pdb"
TYK2_PDB = RESOURCES_DIR / "tyk2_ejm_31_ejm_45" / "protein_neutralized.pdb"
TYK2_EJM31_SDF = RESOURCES_DIR / "tyk2_ejm_31_ejm_45" / "ejm_31.sdf"
A2A_MEM_PDB = RESOURCES_DIR / "proteins" / "4eiy-AA2AR_protein.pdb"

OPENFF_Q_PYTHON = Path("/opt/homebrew/Cellar/micromamba/2.9.0/envs/openff_q/bin/python")


def _resolve_q_binary(name: str) -> Path:
    try:
        return find_q_binary(name)
    except FileNotFoundError:
        cand = ROOT.parent / "Q" / "src" / "q6" / "bin" / "q6" / name
        if cand.is_file():
            return cand
        raise


def _has_q6() -> bool:
    try:
        _resolve_q_binary("qprep")
        _resolve_q_binary("qdyn")
        return True
    except FileNotFoundError:
        return False


def _has_openff() -> bool:
    try:
        import openff.interchange  # noqa: F401
        import openff.toolkit  # noqa: F401
        import openmm  # noqa: F401

        return True
    except ImportError:
        return False


def _has_openff_subprocess() -> bool:
    return _has_openff() or OPENFF_Q_PYTHON.is_file()


def _has_cli_deps() -> bool:
    try:
        import loguru  # noqa: F401
        import pandas  # noqa: F401

        return True
    except ImportError:
        return False


q6_required = pytest.mark.skipif(not _has_q6(), reason="qprep and qdyn binaries not found")
openff_required = pytest.mark.skipif(
    not _has_openff(), reason="openff-toolkit/openff-interchange/openmm not installed"
)


# ---------------------------------------------------------------------------
# Helpers for PDB preparation, isolated term checks, and Interchange parity
# ---------------------------------------------------------------------------


def _renumber_pdb_sequential(src: Path, dst: Path) -> None:
    lines: list[str] = []
    last_key: tuple[str, str] | None = None
    res_num = 0
    for ln in src.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            key = (ln[21], ln[22:27])
            if key != last_key:
                res_num += 1
                last_key = key
            lines.append(f"{ln[:22]}{res_num:4d} {ln[27:]}")
    dst.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def _extract_a2a_protein_capped(src_4eiy: Path, dst_pdb: Path) -> None:
    """Extract A2A protein-only (residues ALA 2 .. HID 305) and attach ACE/NME caps."""
    prot_lines = [
        ln
        for ln in src_4eiy.read_text(encoding="utf-8").splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and ln[17:20].strip() not in ("POP", "SOD", "HOH", "CHL")
    ]

    def _res_coords(rnum_str: str) -> dict[str, np.ndarray]:
        return {
            ln[12:16].strip(): np.array(
                [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float
            )
            for ln in prot_lines
            if ln[22:26].strip() == rnum_str
        }

    ala2 = _res_coords("2")
    u1 = ala2["N"] - ala2["CA"]
    u1 /= np.linalg.norm(u1)
    u2 = ala2["N"] - ala2["H"]
    u2 /= np.linalg.norm(u2)
    dc = u1 + u2
    dc /= np.linalg.norm(dc)
    ace_c = ala2["N"] + 1.33 * dc
    n_pl1 = np.cross(u1, u2)
    n_pl1 /= np.linalg.norm(n_pl1)
    perp1 = np.cross(n_pl1, dc)
    perp1 /= np.linalg.norm(perp1)
    ace_o = ace_c + 1.23 * (0.5 * dc + 0.866 * perp1)
    ace_ch3 = ace_c + 1.52 * (0.5 * dc - 0.866 * perp1)
    ace_lines = [
        f"ATOM      1  CH3 ACE A   1    {ace_ch3[0]:8.3f}{ace_ch3[1]:8.3f}{ace_ch3[2]:8.3f}  1.00  0.00           C",
        f"ATOM      2  C   ACE A   1    {ace_c[0]:8.3f}{ace_c[1]:8.3f}{ace_c[2]:8.3f}  1.00  0.00           C",
        f"ATOM      3  O   ACE A   1    {ace_o[0]:8.3f}{ace_o[1]:8.3f}{ace_o[2]:8.3f}  1.00  0.00           O",
    ]

    hid = _res_coords("305")
    u3 = hid["C"] - hid["CA"]
    u3 /= np.linalg.norm(u3)
    u4 = hid["C"] - hid["O"]
    u4 /= np.linalg.norm(u4)
    dn = u3 + u4
    dn /= np.linalg.norm(dn)
    nme_n = hid["C"] + 1.33 * dn
    n_pl2 = np.cross(u3, u4)
    n_pl2 /= np.linalg.norm(n_pl2)
    perp2 = np.cross(n_pl2, dn)
    perp2 /= np.linalg.norm(perp2)
    nme_c = nme_n + 1.46 * (0.5 * dn + 0.866 * perp2)
    nme_lines = [
        f"ATOM   9001  N   NME A 306    {nme_n[0]:8.3f}{nme_n[1]:8.3f}{nme_n[2]:8.3f}  1.00  0.00           N",
        f"ATOM   9002  C   NME A 306    {nme_c[0]:8.3f}{nme_c[1]:8.3f}{nme_c[2]:8.3f}  1.00  0.00           C",
    ]
    raw = dst_pdb.with_name(dst_pdb.stem + "_raw.pdb")
    raw.write_text("\n".join(ace_lines + prot_lines + nme_lines) + "\nEND\n", encoding="utf-8")
    _renumber_pdb_sequential(raw, dst_pdb)


def _extract_16_lipid_popc_patch(src_4eiy: Path, dst_pdb: Path) -> None:
    pops: dict[int, list[str]] = {}
    for ln in src_4eiy.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM  ", "HETATM")) and ln[17:20].strip() == "POP":
            pops.setdefault(int(ln[22:26]), []).append(ln)
    coms = [
        (
            rnum,
            np.mean([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lns], axis=0),
        )
        for rnum, lns in pops.items()
    ]
    ref_com = coms[0][1]
    coms.sort(key=lambda item: float(np.linalg.norm(item[1] - ref_com)))
    lines: list[str] = []
    serial = 1
    for new_ri, (rnum, _) in enumerate(coms[:16], start=1):
        for ln in pops[rnum]:
            lines.append(f"ATOM  {serial:5d}{ln[11:22]}{new_ri:4d} {ln[27:]}")
            serial += 1
    dst_pdb.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")


def _write_isolated_bonded_top(src_top: Path, dst_top: Path, active_term: str) -> None:
    """Copy a Q ``.top`` file keeping only ``active_term`` (bond/angle/torsion/improper) active."""
    top_lines = src_top.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    i = 0
    while i < len(top_lines):
        ln = top_lines[i]
        out.append(ln)
        if "= No. of bond codes." in ln:
            n = int(ln.split("=")[0].split()[0])
            for j in range(1, n + 1):
                sub = top_lines[i + j]
                if active_term != "bond":
                    sub = f"{int(sub[:5]):5d}{0.0:9.3f} {float(sub[15:25]):10.4f} {sub[26:]}"
                out.append(sub)
            i += n + 1
            continue
        if "= No. of angle codes." in ln:
            n = int(ln.split("=")[0].split()[0])
            for j in range(1, n + 1):
                sub = top_lines[i + j]
                if active_term != "angle":
                    p = sub.split()
                    ubr0 = float(p[4]) if len(p) > 4 else 0.0
                    sub = f"{int(p[0]):5d}{0.0:9.3f} {float(p[2]):9.3f} {0.0:9.3f} {ubr0:11.5f}"
                out.append(sub)
            i += n + 1
            continue
        if "= No. of torsion codes." in ln:
            n = int(ln.split("=")[0].split()[0])
            for j in range(1, n + 1):
                sub = top_lines[i + j]
                if active_term != "torsion":
                    p = sub.split()
                    sub = f"{int(p[0]):5d}{0.0:9.3f} {float(p[2]):9.3f} {float(p[3]):9.3f} {int(p[4]):5d}"
                out.append(sub)
            i += n + 1
            continue
        if "= No. of improper codes" in ln:
            n = int(ln.split("=")[0].split()[0])
            for j in range(1, n + 1):
                sub = top_lines[i + j]
                if active_term != "improper":
                    p = sub.split()
                    sub = f"{int(p[0]):5d}{0.0:10.3f} {float(p[2]):10.3f}"
                out.append(sub)
            i += n + 1
            continue
        i += 1
    dst_top.write_text("\n".join(out) + "\n", encoding="utf-8")


def _run_q_classical_parity_eval(
    pdb_in: Path,
    wdir: Path,
    *,
    extra_cmds: str = "",
    radius: float = 250.0,
) -> tuple[QTopology, np.ndarray, dict[str, float], tuple[str, ...]]:
    """Build Q ``.top`` and evaluate exact forces + isolated Phase-1 bonded / step-0 nonbonded energies."""
    qprep = _resolve_q_binary("qprep")
    qdyn = _resolve_q_binary("qdyn")
    wdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdb_in, wdir / "input.pdb")
    prep = subprocess.run(
        [str(qprep)],
        input=(
            f"rl {OFF300_LIB}\nrprm {OFF300_PRM}\nrp input.pdb\n{extra_cmds}"
            f"boundary 1 0 0 0 {radius}\nmaketop vac\nwritetop vac.top\nq\n"
        ),
        cwd=str(wdir),
        capture_output=True,
        text=True,
        check=True,
    )
    missing = _check_qprep_missing(prep.stdout + prep.stderr)
    top_path = wdir / "vac.top"
    top = read_q_topology(top_path)

    (wdir / "md0.inp").write_text(
        _make_vacuum_qdyn_inp(top_name="vac.top", steps=0, stepsize=1e-4, final_re="f0.re", sphere_radius=radius),
        encoding="utf-8",
    )
    r0 = subprocess.run([str(qdyn), "md0.inp"], cwd=str(wdir), capture_output=True, text=True, check=True)
    _, v0 = read_q_restart(wdir / "f0.re", top.natoms)

    (wdir / "md1.inp").write_text(
        _make_vacuum_qdyn_inp(
            top_name="vac.top", steps=1, stepsize=1e-4, final_re="f1.re", restart_re="f0.re", sphere_radius=radius
        ),
        encoding="utf-8",
    )
    subprocess.run([str(qdyn), "md1.inp"], cwd=str(wdir), capture_output=True, text=True, check=True)
    _, v1 = read_q_restart(wdir / "f1.re", top.natoms)
    forces = (v1 - v0) * top.masses[:, None] / (FS_TO_Q_INTERNAL_TIME * 1e-4)

    m_sol = re.search(
        r"^\s*solute\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)",
        r0.stdout,
        re.MULTILINE,
    )
    assert m_sol is not None, f"Missing solute energy table in qdyn output:\n{r0.stdout[-1500:]}"
    energies: dict[str, float] = {
        "el": float(m_sol.group(1)),
        "vdw": float(m_sol.group(2)),
    }

    # Phase 1 minimization runs with min_bonded_only=.true. at step-0 unmoved coords (es15.6 precision)
    for term in ("bond", "angle", "torsion", "improper"):
        _write_isolated_bonded_top(top_path, wdir / f"{term}.top", term)
        (wdir / f"md_{term}.inp").write_text(
            _make_vacuum_qdyn_inp(
                top_name=f"{term}.top",
                steps=0,
                stepsize=1e-4,
                final_re=f"{term}.re",
                minimize_single_eval=True,
                sphere_radius=radius,
            ),
            encoding="utf-8",
        )
        rt = subprocess.run([str(qdyn), f"md_{term}.inp"], cwd=str(wdir), capture_output=True, text=True, check=True)
        matches = re.findall(r"Energy after minimization\s*=\s*([-+\d.Ee]+)", rt.stdout)
        assert matches, f"Missing minimization energy for {term}"
        energies[term] = float(matches[0])

    return top, forces, energies, missing


def _compare_term_parameters(
    top: QTopology,
    interchange: Any,
) -> dict[str, list[tuple[Any, ...]]]:
    """Compare every bond, angle, proper torsion, and improper parameter between Q ``.top`` and OpenMM."""
    import openmm

    omm_sys = interchange.to_openmm(combine_nonbonded_forces=False)
    bmap = {(min(b.i - 1, b.j - 1), max(b.i - 1, b.j - 1)): top.bond_codes[b.code] for b in top.bonds}
    bad_bonds: list[tuple[Any, ...]] = []
    for f in omm_sys.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            for bi in range(f.getNumBonds()):
                i, j, r0, fk = f.getBondParameters(bi)
                qfk, qr0 = bmap[(min(i, j), max(i, j))]
                ok_fk = fk.value_in_unit(openmm.unit.kilocalories_per_mole / openmm.unit.angstrom**2)
                ok_r0 = r0.value_in_unit(openmm.unit.angstrom)
                if abs(qfk - ok_fk) > 1e-2 or abs(qr0 - ok_r0) > 1e-4:
                    bad_bonds.append(((i, j), (qfk, qr0), (ok_fk, ok_r0)))

    amap = {
        (min(a.i - 1, a.k - 1), a.j - 1, max(a.i - 1, a.k - 1)): top.angle_codes[a.code][:2]
        for a in top.angles
    }
    bad_angles: list[tuple[Any, ...]] = []
    for f in omm_sys.getForces():
        if isinstance(f, openmm.HarmonicAngleForce):
            for ai in range(f.getNumAngles()):
                i, j, k, th, fk = f.getAngleParameters(ai)
                qfk, qth = amap[(min(i, k), j, max(i, k))]
                ok_fk = fk.value_in_unit(openmm.unit.kilocalories_per_mole / openmm.unit.radian**2)
                ok_th = float(np.rad2deg(th.value_in_unit(openmm.unit.radian)))
                if abs(qfk - ok_fk) > 1e-2 or abs(qth - ok_th) > 1e-3:
                    bad_angles.append(((i, j, k), (qfk, qth), (ok_fk, ok_th)))

    q_pro: dict[tuple[int, int, int, int], list[tuple[int, float, float]]] = defaultdict(list)
    for t in top.torsions:
        qfk, qmult, qdel, qpaths = top.torsion_codes[t.code]
        k4 = (t.i - 1, t.j - 1, t.k - 1, t.l - 1)
        rev = (t.l - 1, t.k - 1, t.j - 1, t.i - 1)
        canon = k4 if k4 <= rev else rev
        eff_n = int(round(abs(qmult)))
        eff_ph = (-qdel) % 360.0 if qmult < 0 else qdel % 360.0
        eff_fk = qfk / float(qpaths if qpaths else 1)
        q_pro[canon].append((eff_n, round(eff_ph, 2), round(eff_fk, 3)))

    q_imp: dict[tuple[int, int, int, int], list[tuple[float, float]]] = defaultdict(list)
    for imp in top.impropers:
        qfk, qph = top.improper_codes[imp.code]
        k4 = (imp.i - 1, imp.j - 1, imp.k - 1, imp.l - 1)
        q_imp[tuple(sorted(k4))].append((round(qph % 360.0, 2), round(qfk, 3)))

    n_pro = len(interchange.collections["ProperTorsions"].key_map)
    omm_pro: dict[tuple[int, int, int, int], list[tuple[int, float, float]]] = defaultdict(list)
    omm_imp: dict[tuple[int, int, int, int], list[tuple[float, float]]] = defaultdict(list)
    for f in omm_sys.getForces():
        if isinstance(f, openmm.PeriodicTorsionForce):
            for ti in range(f.getNumTorsions()):
                a, b, c, d, per, ph, fk = f.getTorsionParameters(ti)
                fk_v = round(fk.value_in_unit(openmm.unit.kilocalories_per_mole), 3)
                ph_v = round(float(np.rad2deg(ph.value_in_unit(openmm.unit.radian))) % 360.0, 2)
                if ti < n_pro:
                    canon = (a, b, c, d) if (a, b, c, d) <= (d, c, b, a) else (d, c, b, a)
                    omm_pro[canon].append((int(per), ph_v, fk_v))
                else:
                    omm_imp[tuple(sorted((a, b, c, d)))].append((ph_v, fk_v))

    bad_propers = [
        (k, sorted(q_pro[k]), sorted(omm_pro[k]))
        for k in set(q_pro) | set(omm_pro)
        if sorted(q_pro[k]) != sorted(omm_pro[k])
    ]
    bad_impropers = [
        (k, sorted(q_imp[k]), sorted(omm_imp[k]))
        for k in set(q_imp) | set(omm_imp)
        if sorted(q_imp[k]) != sorted(omm_imp[k])
    ]
    return {
        "bonds": bad_bonds,
        "angles": bad_angles,
        "propers": bad_propers,
        "impropers": bad_impropers,
    }


def _assert_ff03_energy_force_tolerances(
    label: str,
    q_energies: dict[str, float],
    q_forces: np.ndarray,
    omm_top: Any,
    omm_chg: Any,
    *,
    skip_torsion_check: bool = False,
) -> None:
    for term, attr in (("bond", "bond"), ("angle", "angle"), ("torsion", "proper"), ("improper", "improper")):
        if skip_torsion_check and term == "torsion":
            continue
        qv = q_energies[term]
        ov = getattr(omm_top, attr)
        abs_d = abs(qv - ov)
        rel_d = abs_d / max(abs(ov), abs(qv), 1.0e-12)
        assert abs_d <= DEFAULT_BONDED_ABS_TOL or rel_d <= DEFAULT_BONDED_REL_TOL, (
            f"{label} {term}: |dE|={abs_d:.3e}, rel={rel_d:.3e} (Q={qv}, OMM_top={ov})"
        )

    for term, attr in (("el", "el_total"), ("vdw", "vdw_total")):
        qv = q_energies[term]
        ov = getattr(omm_top, attr)
        abs_d = abs(qv - ov)
        rel_d = abs_d / max(abs(ov), abs(qv), 1.0e-12)
        assert abs_d <= DEFAULT_NONBONDED_ABS_FLOOR or rel_d <= DEFAULT_NONBONDED_REL_TOL, (
            f"{label} {term}: |dE|={abs_d:.3e}, rel={rel_d:.3e} (Q={qv}, OMM_top={ov})"
        )

    if not skip_torsion_check:
        max_df_top = float(np.max(np.abs(q_forces - omm_top.forces)))
        assert max_df_top <= DEFAULT_FORCE_ABS_TOL, f"{label} max|dF|_top={max_df_top:.3e}"
        max_df_chg = float(np.max(np.abs(q_forces - omm_chg.forces)))
        assert max_df_chg < 0.25, f"{label} max|dF|_chg={max_df_chg:.3e}"


# ---------------------------------------------------------------------------
# 1. Registry & library structural checks (offline)
# ---------------------------------------------------------------------------


def test_off300rc1_registry_and_popc_charge_group_fix() -> None:
    assert is_registered_forcefield("OFF300rc1")
    assert "OFF300rc1" in FORCEFIELDS
    for wf in ("qligfep", "qresfep", "qabfe", "membrane"):
        assert "OFF300rc1" in list_forcefields(wf)
    assert "OFF300rc1" not in list_forcefields("qlie")

    spec = get_forcefield("OFF300rc1")
    assert isinstance(spec, ForceFieldSpec)
    assert spec.status == "candidate"
    assert spec.water_model == "OPC3"
    assert spec.ligand_offxml == "openff_unconstrained-3.0.0-rc1.offxml"
    assert spec.supports == frozenset({"qligfep", "qresfep", "qabfe", "membrane"})
    assert spec.vdw_rule == "arithmetic"
    assert spec.ligand2_type_rule == "prefix_X"
    assert spec.supports_popc is True
    assert spec.supports_dna is False
    assert abs(spec.scale_14 - 0.833333) < 1e-9
    assert abs(spec.coulomb_constant - 332.0637) < 1e-6
    assert spec.lib is not None and spec.lib.is_file()
    assert spec.prm is not None and spec.prm.is_file()

    wm = get_water_model(spec.water_model)
    assert wm.id == "OPC3"
    assert set(wm.ions.keys()).issubset(set(spec.ion_names.keys()))
    assert {"Mg2+", "Ca2+", "Zn2+"}.issubset(set(spec.ion_names.keys()))
    for ion_sym, ion_param in wm.ions.items():
        assert spec.ion_names[ion_sym] == ion_param.q_name

    opts = parse_prm_options_file(OFF300_PRM)
    assert opts["name"] == "q-openff300rc1"
    assert abs(float(opts["scale_14"]) - 0.833333) < 1e-9
    assert abs(float(opts["coulomb_constant"]) - 332.0637) < 1e-6

    # {POP} must define 3 integer-neutral [charge_groups] covering all 134 atoms (WP-P1)
    lib_txt = OFF300_LIB.read_text(encoding="utf-8")
    pop_start = lib_txt.index("{POP}")
    pop_end = lib_txt.index("{HOH}", pop_start)
    pop_block = lib_txt[pop_start:pop_end]
    assert "[charge_groups]" in pop_block
    pop_atoms: dict[str, float] = {}
    pop_cgs: list[list[str]] = []
    pop_sec: str | None = None
    for raw in pop_block.splitlines():
        s = raw.strip()
        if not s or s.startswith("*") or s.startswith("!"):
            continue
        if s.startswith("["):
            pop_sec = s.split("!", 1)[0].strip().lower()
            continue
        c = s.split("!", 1)[0].strip()
        if not c:
            continue
        if pop_sec == "[atoms]":
            parts = c.split()
            pop_atoms[parts[1]] = float(parts[3])
        elif pop_sec == "[charge_groups]":
            pop_cgs.append(c.split())
    assert len(pop_atoms) == 134
    assert [len(g) for g in pop_cgs] == [38, 46, 50]
    flat_pop_cg = [a for g in pop_cgs for a in g]
    assert len(flat_pop_cg) == 134 and set(flat_pop_cg) == set(pop_atoms)
    for g in pop_cgs:
        g_sum = sum(pop_atoms[a] for a in g)
        assert abs(g_sum - round(g_sum)) <= 1e-5


def test_off300rc1_lib_sha256_regression() -> None:
    import hashlib

    digest = hashlib.sha256(OFF300_LIB.read_bytes()).hexdigest()
    assert digest == "74ac15ba7466dd1fac2115ba8ccd93a6d4926abe2b95b1b0759177952146e9d1"


# ---------------------------------------------------------------------------
# 2. Q6 qprep_prot checks (proteins, OPC3 solvation, Rosemary ligands, 4EIY+POPC)
# ---------------------------------------------------------------------------


@q6_required
def test_qprep_prot_three_proteins_and_opc3_solvation(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_qprep_prot_three_proteins_and_opc3_solvation(Path(tmp))

    from QligFEP.CLI import qprep_cli
    from QligFEP.settings import settings as q_settings

    qprep = _resolve_q_binary("qprep")
    orig_qprep = q_settings.CONFIGS.get("QPREP")
    orig_bin = q_settings.CONFIGS.get("BIN")
    orig_ilf = q_settings.ILF_SERIAL.get("QPREP")
    orig_cdict = q_settings.CLUSTER_DICT["ILF_SERIAL"].get("QPREP")
    q_settings.CONFIGS["QPREP"] = str(qprep)
    q_settings.CONFIGS["BIN"] = str(qprep.parent)
    q_settings.ILF_SERIAL["QPREP"] = str(qprep)
    q_settings.CLUSTER_DICT["ILF_SERIAL"]["QPREP"] = str(qprep)

    a2a_prot = tmp_path / "a2a_prot_only.pdb"
    a2a_prot.write_text(
        "\n".join(
            ln
            for ln in A2A_MEM_PDB.read_text(encoding="utf-8").splitlines()
            if ln.startswith(("ATOM  ", "HETATM")) and ln[17:20].strip() not in ("POP", "SOD", "HOH", "CHL")
        )
        + "\nEND\n",
        encoding="utf-8",
    )

    cases = [
        ("t4l", T4L_PDB, ["-r", "25", "-cog", "27.002", "5.996", "4.245"]),
        ("tyk2", TYK2_PDB, ["-r", "25", "-cog", "-4.689", "26.119", "-30.570"]),
        ("a2a", a2a_prot, ["-r", "25", "-cog", "28.672", "56.978", "61.537", "-b", "auto"]),
    ]
    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        for name, pdb_src, extra in cases:
            d = tmp_path / name
            d.mkdir()
            shutil.copy(pdb_src, d / "prot.pdb")
            os.chdir(d)
            sys.argv = ["qprep_prot", "-i", "prot.pdb", "-FF", "OFF300rc1", *extra]
            qprep_cli.main_exe()
            out = (d / "qprep.out").read_text(encoding="utf-8")
            assert "Topology successfully generated" in out
            assert not _check_qprep_missing(out), f"{name}: {_check_qprep_missing(out)}"
            water_lines = [l for l in (d / "water.pdb").read_text(encoding="utf-8").splitlines() if l.startswith("ATOM")]
            assert len(water_lines) >= 1000
            top = read_q_topology(d / "dualtop.top")
            # Confirm OPC3 charges (-0.895170 / +0.447585) in solvent atoms of dualtop.top
            assert abs(float(top.charges[top.natoms_solute]) - (-0.895170)) < 1e-5
    finally:
        os.chdir(orig_cwd)
        sys.argv = orig_argv
        if orig_qprep is not None:
            q_settings.CONFIGS["QPREP"] = orig_qprep
        if orig_bin is not None:
            q_settings.CONFIGS["BIN"] = orig_bin
        if orig_ilf is not None:
            q_settings.ILF_SERIAL["QPREP"] = orig_ilf
        if orig_cdict is not None:
            q_settings.CLUSTER_DICT["ILF_SERIAL"]["QPREP"] = orig_cdict


@q6_required
def test_qprep_prot_with_rosemary_ff02_ligands(tmp_path: Path | None = None) -> None:
    if not _has_openff_subprocess():
        pytest.skip("Neither openff nor openff_q python available to parameterize Rosemary ligands")
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_qprep_prot_with_rosemary_ff02_ligands(Path(tmp))

    from QligFEP.CLI import qprep_cli
    from QligFEP.settings import settings as q_settings

    qprep = _resolve_q_binary("qprep")
    orig_qprep = q_settings.CONFIGS.get("QPREP")
    orig_bin = q_settings.CONFIGS.get("BIN")
    q_settings.CONFIGS["QPREP"] = str(qprep)
    q_settings.CONFIGS["BIN"] = str(qprep.parent)

    lig_dir = tmp_path / "rosemary_ligs"
    lig_dir.mkdir()
    gen_py = OPENFF_Q_PYTHON if OPENFF_Q_PYTHON.is_file() and not _has_openff() else Path(sys.executable)
    gen_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from rdkit import Chem\n"
        "from openff.toolkit import ForceField, Molecule\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "from QligFEP.forcefields.smirnoff_q import build_q_parameter_set, write_lib, write_prm, write_pdb\n"
        f"out = Path({str(lig_dir)!r})\n"
        "ff = ForceField('openff_unconstrained-3.0.0-rc1.offxml')\n"
        f"rd_b = Chem.MolFromPDBFile({str(DATA_DIR / 'benzene.pdb')!r}, removeHs=False)\n"
        "qp_b = build_q_parameter_set(Molecule.from_rdkit(rd_b, allow_undefined_stereo=True), forcefield=ff, residue_name='BNZ', ligand_name='benzene')\n"
        "write_lib(qp_b, out / 'benzene.lib'); write_prm(qp_b, out / 'benzene.prm'); write_pdb(qp_b, out / 'benzene.pdb')\n"
        f"mol_e = Molecule.from_file({str(TYK2_EJM31_SDF)!r}, file_format='sdf')\n"
        "qp_e = build_q_parameter_set(mol_e, forcefield=ff, residue_name='EJM', ligand_name='ejm_31')\n"
        "write_lib(qp_e, out / 'ejm_31.lib'); write_prm(qp_e, out / 'ejm_31.prm'); write_pdb(qp_e, out / 'ejm_31.pdb')\n"
    )
    subprocess.run([str(gen_py), "-c", gen_code], check=True, capture_output=True, text=True)

    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        for name, prot_pdb, lig_name, cog in (
            ("t4l_benz", T4L_PDB, "benzene", ["27.002", "5.996", "4.245"]),
            ("tyk2_ejm31", TYK2_PDB, "ejm_31", ["-4.689", "26.119", "-30.570"]),
        ):
            d = tmp_path / name
            d.mkdir()
            shutil.copy(prot_pdb, d / "prot.pdb")
            for ext in (".pdb", ".lib", ".prm"):
                shutil.copy(lig_dir / f"{lig_name}{ext}", d / f"{lig_name}{ext}")
            os.chdir(d)
            sys.argv = [
                "qprep_prot", "-i", "prot.pdb", "-cof", f"{lig_name}.pdb",
                "-FF", "OFF300rc1", "-r", "25", "-cog", *cog,
            ]
            qprep_cli.main_exe()
            out = (d / "qprep.out").read_text(encoding="utf-8")
            assert "Topology successfully generated" in out
            assert not _check_qprep_missing(out), f"{name}: {_check_qprep_missing(out)}"
    finally:
        os.chdir(orig_cwd)
        sys.argv = orig_argv
        if orig_qprep is not None:
            q_settings.CONFIGS["QPREP"] = orig_qprep
        if orig_bin is not None:
            q_settings.CONFIGS["BIN"] = orig_bin


@q6_required
def test_qprep_prot_4eiy_popc_membrane_complex(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_qprep_prot_4eiy_popc_membrane_complex(Path(tmp))

    from QligFEP.CLI import qprep_cli
    from QligFEP.settings import settings as q_settings

    qprep = _resolve_q_binary("qprep")
    orig_qprep = q_settings.CONFIGS.get("QPREP")
    orig_bin = q_settings.CONFIGS.get("BIN")
    q_settings.CONFIGS["QPREP"] = str(qprep)
    q_settings.CONFIGS["BIN"] = str(qprep.parent)

    d = tmp_path / "a2a_mem"
    d.mkdir()
    shutil.copy(A2A_MEM_PDB, d / "4eiy_mem.pdb")
    orig_cwd = os.getcwd()
    orig_argv = list(sys.argv)
    try:
        os.chdir(d)
        sys.argv = [
            "qprep_prot", "-i", "4eiy_mem.pdb", "-FF", "OFF300rc1",
            "-r", "30", "-cog", "28.672", "56.978", "61.537", "-b", "auto",
        ]
        qprep_cli.main_exe()
        out = (d / "qprep.out").read_text(encoding="utf-8")
        assert "Topology successfully generated" in out
        assert not _check_qprep_missing(out), _check_qprep_missing(out)
        assert "total charge of not excluded:  -2.00" in out
        assert (d / "water.pdb").is_file()
    finally:
        os.chdir(orig_cwd)
        sys.argv = orig_argv
        if orig_qprep is not None:
            q_settings.CONFIGS["QPREP"] = orig_qprep
        if orig_bin is not None:
            q_settings.CONFIGS["BIN"] = orig_bin


def _prepare_relaxed_16_lipid_popc_patch(wdir: Path) -> Path:
    """Build and briefly FIRE-relax hydrogens on a 16-lipid POPC patch from 4eiy."""
    qprep = _resolve_q_binary("qprep")
    qdyn = _resolve_q_binary("qdyn")
    wdir.mkdir(parents=True, exist_ok=True)
    patch_raw = wdir / "pop16_raw.pdb"
    _extract_16_lipid_popc_patch(A2A_MEM_PDB, patch_raw)
    subprocess.run(
        [str(qprep)],
        input=(
            f"rl {OFF300_LIB}\nrprm {OFF300_PRM}\nrp {patch_raw.name}\n"
            "boundary 1 0 0 0 250\nmaketop p\nwritetop p.top\nq\n"
        ),
        cwd=str(wdir),
        capture_output=True,
        text=True,
        check=True,
    )
    (wdir / "min.inp").write_text(
        "[MD]\nsteps 0\nstepsize 1.0\ntemperature 1.0\nbath_coupling 1.0e15\n"
        "random_seed 101\ninitial_temperature 1.0\n"
        "constrain_solvent off\nconstrain_hydrogens off\nconstrain_solute off\n"
        "lrf off\nfast_nonbond on\nnb_precision double\n"
        "minimize on\nminimize_method fire\nmax_minimize_steps 200\nminimize_tolerance 1.0e-3\n\n"
        "[cut-offs]\nsolute_solvent 999\nsolute_solute 999\nsolvent_solvent 999\nq_atom 999\nlrf 999\n\n"
        "[sphere]\nshell_force 0.0\nshell_radius 250.0\n\n"
        "[intervals]\nenergy 0\noutput 1\n\n"
        "[files]\ntopology p.top\nfinal p_min.re\n",
        encoding="utf-8",
    )
    subprocess.run([str(qdyn), "min.inp"], cwd=str(wdir), capture_output=True, text=True, check=True)
    pop_min = wdir / "pop16_min.pdb"
    subprocess.run(
        [str(qprep)],
        input=f"rl {OFF300_LIB}\nrprm {OFF300_PRM}\nrt p.top\nrx p_min.re\nwp {pop_min.name} y\nq\n",
        cwd=str(wdir),
        capture_output=True,
        text=True,
        check=True,
    )
    pop_min_lines = [l for l in pop_min.read_text(encoding="utf-8").splitlines() if l.startswith(("ATOM  ", "HETATM"))]
    pop_min.write_text("\n".join(pop_min_lines) + "\nEND\n", encoding="utf-8")
    return pop_min


@q6_required
def test_qprep_builds_16_lipid_popc_patch_and_opc3_cluster(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_qprep_builds_16_lipid_popc_patch_and_opc3_cluster(Path(tmp))

    pop_min = _prepare_relaxed_16_lipid_popc_patch(tmp_path / "pop16_prep")
    top, forces, _, missing = _run_q_classical_parity_eval(pop_min, tmp_path / "pop16_q")
    assert not missing
    assert top.natoms == 16 * 134
    assert abs(float(top.charges.sum())) < 1e-4
    assert np.all(np.isfinite(forces))


# ---------------------------------------------------------------------------
# 3. Live OpenFF Rosemary + OpenMM parity tests (@pytest.mark.openff)
# ---------------------------------------------------------------------------


@q6_required
@openff_required
@pytest.mark.openff
def test_openff_rosemary_opc3_water_cluster_parity(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_openff_rosemary_opc3_water_cluster_parity(Path(tmp))

    from openff.interchange import Interchange
    from openff.toolkit import ForceField, Molecule
    from openff.units import unit as off_unit

    wm = get_water_model("OPC3")
    ff = ForceField("openff_unconstrained-3.0.0-rc1.offxml")
    wat_lines: list[str] = []
    idx = 1
    res_idx = 1
    half_ang = np.radians(wm.angle_HOH / 2.0)
    for ix in range(3):
        for iy in range(3):
            for iz in range(3):
                ox, oy, oz = ix * 3.1, iy * 3.1, iz * 3.1
                rot = (ix + iy + iz) * 0.4
                h1 = (
                    ox + wm.r_OH * np.sin(half_ang) * np.cos(rot),
                    oy + wm.r_OH * np.sin(half_ang) * np.sin(rot),
                    oz + wm.r_OH * np.cos(half_ang),
                )
                h2 = (
                    ox - wm.r_OH * np.sin(half_ang) * np.cos(rot),
                    oy - wm.r_OH * np.sin(half_ang) * np.sin(rot),
                    oz + wm.r_OH * np.cos(half_ang),
                )
                wat_lines.append(f"ATOM  {idx:5d}  O   CWT  {res_idx:4d}    {ox:8.3f}{oy:8.3f}{oz:8.3f}  1.00  0.00           O")
                wat_lines.append(f"ATOM  {idx+1:5d}  H1  CWT  {res_idx:4d}    {h1[0]:8.3f}{h1[1]:8.3f}{h1[2]:8.3f}  1.00  0.00           H")
                wat_lines.append(f"ATOM  {idx+2:5d}  H2  CWT  {res_idx:4d}    {h2[0]:8.3f}{h2[1]:8.3f}{h2[2]:8.3f}  1.00  0.00           H")
                idx += 3
                res_idx += 1
    cwt_pdb = tmp_path / "cwt.pdb"
    cwt_pdb.write_text("\n".join(wat_lines) + "\nEND\n", encoding="utf-8")

    q_res = run_q_vacuum(
        OFF300_LIB,
        OFF300_PRM,
        cwt_pdb,
        workdir=tmp_path / "q_cwt",
        qprep_bin=_resolve_q_binary("qprep"),
        qdyn_bin=_resolve_q_binary("qdyn"),
    )
    assert not q_res.missing_warnings

    mols = []
    for wi in range(27):
        w = Molecule.from_smiles("O")
        w.add_conformer(q_res.topology.coords[3 * wi : 3 * wi + 3] * off_unit.angstrom)
        mols.append(w)
    ic = Interchange.from_smirnoff(ff, mols)
    omm_top = evaluate_openmm_reference(ic, q_topology=q_res.topology)
    omm_raw = evaluate_openmm_reference(ic, coords_angstrom=q_res.topology.coords)

    assert abs(q_res.el - omm_top.el_total) / abs(omm_top.el_total) <= DEFAULT_NONBONDED_REL_TOL
    assert abs(q_res.vdw - omm_top.vdw_total) / abs(omm_top.vdw_total) <= DEFAULT_NONBONDED_REL_TOL
    assert abs(q_res.el - omm_raw.el_total) / abs(omm_raw.el_total) <= DEFAULT_NONBONDED_REL_TOL

    # Verify nonbonded forces (zeroing rigid-water dummy bond/angle k in a scratch .top)
    nb_dir = tmp_path / "nb_only"
    nb_dir.mkdir()
    _write_isolated_bonded_top(tmp_path / "q_cwt" / "vac.top", nb_dir / "nb.top", "none")
    qdyn = _resolve_q_binary("qdyn")
    (nb_dir / "m0.inp").write_text(_make_vacuum_qdyn_inp(top_name="nb.top", steps=0, stepsize=1e-4, final_re="f0.re"))
    subprocess.run([str(qdyn), "m0.inp"], cwd=str(nb_dir), check=True, capture_output=True, text=True)
    _, v0 = read_q_restart(nb_dir / "f0.re", q_res.topology.natoms)
    (nb_dir / "m1.inp").write_text(
        _make_vacuum_qdyn_inp(top_name="nb.top", steps=1, stepsize=1e-4, final_re="f1.re", restart_re="f0.re")
    )
    subprocess.run([str(qdyn), "m1.inp"], cwd=str(nb_dir), check=True, capture_output=True, text=True)
    _, v1 = read_q_restart(nb_dir / "f1.re", q_res.topology.natoms)
    qf_nb = (v1 - v0) * q_res.topology.masses[:, None] / (FS_TO_Q_INTERNAL_TIME * 1e-4)
    assert float(np.max(np.abs(qf_nb - omm_top.forces))) <= DEFAULT_FORCE_ABS_TOL
    assert float(np.max(np.abs(qf_nb - omm_raw.forces))) <= DEFAULT_FORCE_ABS_TOL


@q6_required
@openff_required
@pytest.mark.openff
def test_openff_rosemary_t4l_and_tyk2_full_parity(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_openff_rosemary_t4l_and_tyk2_full_parity(Path(tmp))

    from openff.interchange import Interchange
    from openff.toolkit import ForceField
    from QligFEP.forcefields.protein_templates import (
        build_openff_molecule_from_residues,
        load_amber14sb_residue_definitions,
    )

    ff = ForceField("openff_unconstrained-3.0.0-rc1.offxml")
    defs = load_amber14sb_residue_definitions(AMBER_LIB)
    qprep = _resolve_q_binary("qprep")

    for label, src_pdb in (("T4L", T4L_PDB), ("TYK2", TYK2_PDB)):
        d = tmp_path / label
        d.mkdir()
        ren = d / "ren.pdb"
        _renumber_pdb_sequential(src_pdb, ren)
        q_pdb = d / "prot_q.pdb"
        subprocess.run(
            [str(qprep)],
            input=f"rl {OFF300_LIB}\nrprm {OFF300_PRM}\nrp {ren.name}\nboundary 1 0 0 0 250\nmaketop t\nwp {q_pdb.name} y\nq\n",
            cwd=str(d),
            capture_output=True,
            text=True,
            check=True,
        )
        q_lines = [l for l in q_pdb.read_text(encoding="utf-8").splitlines() if l.startswith(("ATOM  ", "HETATM"))]
        q_pdb.write_text("\n".join(q_lines) + "\nEND\n", encoding="utf-8")

        top, q_forces, q_energies, missing = _run_q_classical_parity_eval(q_pdb, d / "eval")
        assert not missing, f"{label}: {missing}"

        res_seq: list[str] = []
        last_key = None
        for ln in q_lines:
            key = (ln[21], ln[22:27])
            if key != last_key:
                last_key = key
                res_seq.append(ln[17:20].strip())

        mol, _ = build_openff_molecule_from_residues(res_seq, defs, coordinates=top.coords)
        ic = Interchange.from_smirnoff(ff, [mol])

        pdiffs = _compare_term_parameters(top, ic)
        assert all(len(v) == 0 for v in pdiffs.values()), f"{label} parameter diffs: {pdiffs}"

        omm_chg = evaluate_openmm_reference(ic, coords_angstrom=top.coords, charge_override=top.charges)
        omm_top = evaluate_openmm_reference(ic, q_topology=top)
        tc = compare_topology(top, omm_chg)
        assert tc.passed, f"{label} topology mismatch: {tc.details}"
        _assert_ff03_energy_force_tolerances(label, q_energies, q_forces, omm_top, omm_chg)


@q6_required
@openff_required
@pytest.mark.openff
def test_openff_rosemary_a2a_3_disulfides_parity(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_openff_rosemary_a2a_3_disulfides_parity(Path(tmp))

    import openmm
    from openff.interchange import Interchange
    from openff.toolkit import ForceField
    from QligFEP.forcefields.protein_templates import (
        build_openff_molecule_from_residues,
        load_amber14sb_residue_definitions,
    )

    ff = ForceField("openff_unconstrained-3.0.0-rc1.offxml")
    defs = load_amber14sb_residue_definitions(AMBER_LIB)
    qprep = _resolve_q_binary("qprep")

    d = tmp_path / "a2a"
    d.mkdir()
    a2a_cap = d / "a2a_cap.pdb"
    _extract_a2a_protein_capped(A2A_MEM_PDB, a2a_cap)
    a2a_q = d / "a2a_q.pdb"
    subprocess.run(
        [str(qprep)],
        input=f"rl {OFF300_LIB}\nrprm {OFF300_PRM}\nrp {a2a_cap.name}\nboundary 1 0 0 0 250\nmaketop t\nwp {a2a_q.name} y\nq\n",
        cwd=str(d),
        capture_output=True,
        text=True,
        check=True,
    )
    q_lines = [l for l in a2a_q.read_text(encoding="utf-8").splitlines() if l.startswith(("ATOM  ", "HETATM"))]
    a2a_q.write_text("\n".join(q_lines) + "\nEND\n", encoding="utf-8")

    sgs = [
        (idx_a, int(ln[22:26]), np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]))
        for idx_a, ln in enumerate(q_lines, start=1)
        if ln[17:20].strip() == "CYX" and ln[12:16].strip() == "SG"
    ]
    ss_cmds = ""
    ss_pairs: list[tuple[tuple[int, str], tuple[int, str]]] = []
    used: set[int] = set()
    for i1, (a1, r1, p1) in enumerate(sgs):
        if i1 in used:
            continue
        for i2 in range(i1 + 1, len(sgs)):
            a2, r2, p2 = sgs[i2]
            if float(np.linalg.norm(p1 - p2)) < 2.5:
                used.update((i1, i2))
                ss_cmds += f"addbond {a1} {a2} y\n"
                ss_pairs.append(((r1 - 1, "SG"), (r2 - 1, "SG")))
    assert len(ss_pairs) == 3

    top, q_forces, q_energies, missing = _run_q_classical_parity_eval(
        a2a_q, d / "eval", extra_cmds=ss_cmds
    )
    assert not missing

    res_seq: list[str] = []
    last_key = None
    for ln in q_lines:
        key = (ln[21], ln[22:27])
        if key != last_key:
            last_key = key
            res_seq.append(ln[17:20].strip())

    mol, _ = build_openff_molecule_from_residues(
        res_seq, defs, disulfide_pairs=ss_pairs, coordinates=top.coords
    )
    ic = Interchange.from_smirnoff(ff, [mol])

    omm_chg = evaluate_openmm_reference(ic, coords_angstrom=top.coords, charge_override=top.charges)
    omm_top = evaluate_openmm_reference(ic, q_topology=top)
    tc = compare_topology(top, omm_chg)
    assert tc.natoms_match and tc.bonds_match and tc.angles_match and tc.improper_count_match
    assert tc.exclusions_match and tc.pair14_match

    # Bonds, angles, impropers must have 0 parameter diffs; every proper-torsion diff must
    # trace exclusively to OpenFF's disulfide-macrocycle SMARTS (-!@ t77/t78, #7x3/#6x3 t141a)
    # inside residues 73..168 (capped indices 73..169).
    pdiffs = _compare_term_parameters(top, ic)
    assert not pdiffs["bonds"]
    assert not pdiffs["angles"]
    assert not pdiffs["impropers"]

    pt = ic.collections["ProperTorsions"]
    smirks_by_quartet: dict[tuple[int, int, int, int], set[str]] = defaultdict(set)
    for key, val in pt.key_map.items():
        a, b, c, d_idx = key.atom_indices
        canon = (a, b, c, d_idx) if (a, b, c, d_idx) <= (d_idx, c, b, a) else (d_idx, c, b, a)
        smirks_by_quartet[canon].add(val.id)

    macrocycle_smirks = {
        "[#1:1]-[#7X3:2]-[#6X3:3]=[#8,#16,#7:4]",
        "[*:1]-[#7X3:2]-[#6X3$(*=[#8,#16,#7]):3]~[*:4]",
        "[*:1]~[#7x3:2]-[#7x3,#6x3:3]~[*:4]",
    }
    assert len(pdiffs["propers"]) == 202
    for canon, _, _ in pdiffs["propers"]:
        res_b = int(q_lines[canon[1]][22:26])
        res_c = int(q_lines[canon[2]][22:26])
        assert 73 <= res_b <= 169 and 73 <= res_c <= 169
        assert smirks_by_quartet[canon] & macrocycle_smirks

    _assert_ff03_energy_force_tolerances(
        "A2A", q_energies, q_forces, omm_top, omm_chg, skip_torsion_check=True
    )

    # Also verify exact torsion energy and forces when OpenMM ProperTorsionForce uses Q's
    # macrocycle-artifact-free protein torsions from vac.top!
    omm_sys = ic.to_openmm(combine_nonbonded_forces=False)
    n_pro = len(pt.key_map)
    ptf_orig = next(f for f in omm_sys.getForces() if isinstance(f, openmm.PeriodicTorsionForce))
    proper_q = openmm.PeriodicTorsionForce()
    proper_q.setName("ProperTorsionForce")
    for qt in top.torsions:
        qfk, qmult, qdel, qpaths = top.torsion_codes[qt.code]
        eff_n = int(round(abs(qmult)))
        eff_ph = (-qdel) % 360.0 if qmult < 0 else qdel % 360.0
        eff_fk = qfk / float(qpaths if qpaths else 1)
        proper_q.addTorsion(
            qt.i - 1, qt.j - 1, qt.k - 1, qt.l - 1, eff_n, np.deg2rad(eff_ph), eff_fk * 4.184
        )
    improper_q = openmm.PeriodicTorsionForce()
    improper_q.setName("ImproperTorsionForce")
    for ti in range(n_pro, ptf_orig.getNumTorsions()):
        a, b, c, d_i, per, ph, fk = ptf_orig.getTorsionParameters(ti)
        fk_kcal = round(fk.value_in_unit(openmm.unit.kilocalories_per_mole), 3)
        ph_deg = round(ph.value_in_unit(openmm.unit.degree), 3)
        improper_q.addTorsion(a, b, c, d_i, per, np.deg2rad(ph_deg), fk_kcal * 4.184)
    # Compare proper torsion energy & total forces against Q
    for fi, f in enumerate(list(omm_sys.getForces())):
        if isinstance(f, openmm.PeriodicTorsionForce):
            omm_sys.removeForce(fi)
            break
    proper_q.setForceGroup(10)
    improper_q.setForceGroup(11)
    omm_sys.addForce(proper_q)
    omm_sys.addForce(improper_q)
    # Apply Q .top parameters to remaining forces
    bmap = {(min(b.i - 1, b.j - 1), max(b.i - 1, b.j - 1)): top.bond_codes[b.code] for b in top.bonds}
    amap = {
        (min(a.i - 1, a.k - 1), a.j - 1, max(a.i - 1, a.k - 1)): top.angle_codes[a.code]
        for a in top.angles
    }
    omm_coul_kcal = 1389.35456 / 4.184
    coul_ratio = top.coulomb_constant / omm_coul_kcal
    for f in omm_sys.getForces():
        fn = f.getName()
        if isinstance(f, openmm.HarmonicBondForce):
            for bi in range(f.getNumBonds()):
                i, j, _, _ = f.getBondParameters(bi)
                qfk, qr0 = bmap[(min(i, j), max(i, j))]
                f.setBondParameters(bi, i, j, qr0 * openmm.unit.angstrom, qfk * openmm.unit.kilocalories_per_mole / openmm.unit.angstrom**2)
        elif isinstance(f, openmm.HarmonicAngleForce):
            for ai in range(f.getNumAngles()):
                i, j, k, _, _ = f.getAngleParameters(ai)
                qfk, qa0, _, _ = amap[(min(i, k), j, max(i, k))]
                f.setAngleParameters(ai, i, j, k, np.deg2rad(qa0) * openmm.unit.radian, qfk * openmm.unit.kilocalories_per_mole / openmm.unit.radian**2)
        elif isinstance(f, openmm.CustomNonbondedForce):
            f.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
            if fn == "vdW force":
                for atom_idx, iac in enumerate(top.atom_type_indices):
                    at = top.atom_types[iac]
                    f.setParticleParameters(atom_idx, [(2.0 * at.avdw1 / (2.0 ** (1.0 / 6.0))) * 0.1, at.bvdw1 * 4.184])
        elif isinstance(f, openmm.NonbondedForce):
            f.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
            scale_q = np.sqrt(coul_ratio)
            for atom_idx, q in enumerate(top.charges):
                f.setParticleParameters(atom_idx, float(q) * scale_q, 1.0, 0.0)
        elif isinstance(f, openmm.CustomBondForce):
            if fn == "Electrostatics 1-4 force":
                for bi in range(f.getNumBonds()):
                    p1, p2, _ = f.getBondParameters(bi)
                    f.setBondParameters(bi, p1, p2, [float(top.charges[p1]) * float(top.charges[p2]) * top.scale_14 * coul_ratio])
            elif fn == "vdW 1-4 force":
                for bi in range(f.getNumBonds()):
                    p1, p2, _ = f.getBondParameters(bi)
                    at1 = top.atom_types[top.atom_type_indices[p1]]
                    at2 = top.atom_types[top.atom_type_indices[p2]]
                    f.setBondParameters(bi, p1, p2, [((at1.avdw3 + at2.avdw3) / (2.0 ** (1.0 / 6.0))) * 0.1, np.sqrt(at1.bvdw3 * at2.bvdw3) * 4.184])
    ctx = openmm.Context(omm_sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(top.coords * openmm.unit.angstrom)
    omm_pro_e = ctx.getState(getEnergy=True, groups={10}).getPotentialEnergy().value_in_unit(openmm.unit.kilocalories_per_mole)
    omm_forces_qtor = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(openmm.unit.kilocalories_per_mole / openmm.unit.angstrom)
    rel_tor = abs(q_energies["torsion"] - omm_pro_e) / max(abs(omm_pro_e), 1e-12)
    assert rel_tor <= DEFAULT_BONDED_REL_TOL, f"A2A torsion rel={rel_tor:.3e}"
    max_df = float(np.max(np.abs(q_forces - omm_forces_qtor)))
    assert max_df <= DEFAULT_FORCE_ABS_TOL, f"A2A max|dF|={max_df:.3e}"


@q6_required
@openff_required
@pytest.mark.openff
def test_openff_rosemary_popc_16_lipid_patch_parity(tmp_path: Path | None = None) -> None:
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as tmp:
            return test_openff_rosemary_popc_16_lipid_patch_parity(Path(tmp))

    from openff.interchange import Interchange
    from openff.toolkit import ForceField
    from QligFEP.forcefields.protein_templates import (
        build_openff_molecule_from_residues,
        load_amber14sb_residue_definitions,
    )

    ff = ForceField("openff_unconstrained-3.0.0-rc1.offxml")
    defs = load_amber14sb_residue_definitions(AMBER_LIB)
    pop_min = _prepare_relaxed_16_lipid_popc_patch(tmp_path / "pop16_prep")
    top, q_forces, q_energies, missing = _run_q_classical_parity_eval(pop_min, tmp_path / "eval")
    assert not missing

    mols = [
        build_openff_molecule_from_residues(["POP"], defs, coordinates=top.coords[li * 134 : (li + 1) * 134])[0]
        for li in range(16)
    ]
    ic = Interchange.from_smirnoff(ff, mols)

    pdiffs = _compare_term_parameters(top, ic)
    assert all(len(v) == 0 for v in pdiffs.values()), f"POP16 parameter diffs: {pdiffs}"

    omm_chg = evaluate_openmm_reference(ic, coords_angstrom=top.coords, charge_override=top.charges)
    omm_top = evaluate_openmm_reference(ic, q_topology=top)
    tc = compare_topology(top, omm_chg)
    assert tc.passed, f"POP16 topology mismatch: {tc.details}"
    assert tc.max_abs_charge_diff <= 1e-6
    from openff.units import unit as off_unit

    elec_charges = np.zeros(134, dtype=float)
    for top_key, q_val in ic["Electrostatics"].charges.items():
        idx = top_key.atom_indices[0]
        if idx < 134:
            elec_charges[idx] = float(q_val.m_as(off_unit.elementary_charge))
    assert float(np.max(np.abs(top.charges[:134] - elec_charges))) <= 0.0025
    _assert_ff03_energy_force_tolerances("POP16", q_energies, q_forces, omm_top, omm_chg)


if __name__ == "__main__":
    test_off300rc1_registry_and_popc_charge_group_fix()
    if _has_q6():
        if _has_cli_deps():
            test_qprep_prot_three_proteins_and_opc3_solvation()
            if _has_openff_subprocess():
                test_qprep_prot_with_rosemary_ff02_ligands()
            test_qprep_prot_4eiy_popc_membrane_complex()
        test_qprep_builds_16_lipid_popc_patch_and_opc3_cluster()
        if _has_openff():
            test_openff_rosemary_opc3_water_cluster_parity()
            test_openff_rosemary_t4l_and_tyk2_full_parity()
            test_openff_rosemary_a2a_3_disulfides_parity()
            test_openff_rosemary_popc_16_lipid_patch_parity()
    print("OK: test_rosemary_parity passed")
