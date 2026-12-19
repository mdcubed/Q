"""Automated membrane/GPCR preparation for Q6 FEP workflows (Track F1).

Provides two backends emitting a unified ``qligfep_setup``-ready PDB and
``membrane_prep_metadata.json``:

1. ``openmm`` (default): orients protein (OPM passthrough or PCA / TMD Z-axis
   alignment), embeds into a lipid bilayer (default ``POPC``) with solvation and
   NaCl ions via ``openmm.app.Modeller.addMembrane``, and runs stepped
   heavy-atom (+ optional GPCR Cα distance) restrained NPT equilibration.
2. ``pymemdyn``: imports a PyMemDyn ``MDoutput.tgz`` archive or unpacked directory
   (``coordinate.pdb`` / ``final.gro`` + optional ``load_gpcr.pml``) and
   normalizes POPC lipid/water atom naming for Q6 topologies.
"""

from __future__ import annotations

import json
import math
import re
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..CLI._popc_utils import (
    convert_pymemdyn_to_unified_dataframe,
    correct_popc_elements,
    df_to_pdb_corrected_element,
    has_pop_residues,
    validate_and_fix_pop_glycerol_naming,
)
from ..logger import logger
from ..pdb_utils import read_pdb_to_dataframe, write_dataframe_to_pdb

WATER_MODEL_XML: dict[str, str] = {
    "TIP3P": "amber14/tip3p.xml",
    "OPC3": "amber14/opc3.xml",
}

LIPID_FF_CANDIDATES: tuple[str, ...] = (
    "amber14/lipid21.xml",
    "lipid21.xml",
    "amber14/lipid17.xml",
    "lipid17.xml",
)


def _build_lipid17_popc_to_q_pop() -> dict[str, str]:
    """Build exact 134-atom OpenMM lipid17 ``POPC`` -> Q unified ``POP`` name map."""
    m: dict[str, str] = {
        # Choline head group & phosphate
        "N": "N31",
        "C12": "C32",
        "H12A": "H2A",
        "H12B": "H2B",
        "C13": "C33",
        "H13A": "H3A",
        "H13B": "H3B",
        "H13C": "H3C",
        "C14": "C34",
        "H14A": "H4A",
        "H14B": "H4B",
        "H14C": "H4C",
        "C15": "C35",
        "H15A": "H5A",
        "H15B": "H5B",
        "H15C": "H5C",
        "C11": "C31",
        "H11A": "H1A",
        "H11B": "H1B",
        "P": "P31",
        "O11": "O31",
        "O12": "O32",
        "O13": "O33",
        "O14": "O34",
        # Glycerol backbone (lipid17 C1/C3 swapped vs Q POP)
        "C1": "C3",
        "HA": "HA",
        "HB": "HB",
        "C2": "C2",
        "HS": "HX",
        "C3": "C1",
        "HX": "HR",
        "HY": "HS",
        # sn-1 palmitoyl ester + chain (lipid17 C31..C316 -> Q C11..C116)
        "O31": "O11",
        "C31": "C11",
        "O32": "O12",
        # sn-2 oleoyl ester (lipid17 O21/C21/O22 match Q POP)
        "O21": "O21",
        "C21": "C21",
        "O22": "O22",
    }
    for k in range(2, 17):
        m[f"C3{k}"] = f"C1{k}"
        m[f"H{k}X"] = f"H{k}R"
        m[f"H{k}Y"] = f"H{k}S"
    m["H16Z"] = "H16T"

    # sn-2 oleoyl chain carbons C22..C218 retain identical names
    for k in range(2, 19):
        m[f"C2{k}"] = f"C2{k}"
    for k in range(2, 9):
        m[f"H{k}R"] = f"H2{k}R"
        m[f"H{k}S"] = f"H2{k}S"
    m["H91"] = "H29R"
    m["H101"] = "H20R"
    m["H11R"] = "H21R"
    m["H11S"] = "H21S"
    for k in range(2, 9):
        m[f"H1{k}R"] = f"H2{k}A"
        m[f"H1{k}S"] = f"H2{k}B"
    m["H18T"] = "H28C"
    return m


LIPID17_POPC_TO_Q_POP: dict[str, str] = _build_lipid17_popc_to_q_pop()

_WATER_RESNAME_MAP: dict[str, str] = {
    "SOL": "HOH",
    "WAT": "HOH",
    "TIP3": "HOH",
    "TP3": "HOH",
    "SPC": "HOH",
}

_WATER_ATOM_MAP: dict[str, str] = {
    "OW": "O",
    "OH2": "O",
    "HW1": "H1",
    "HW2": "H2",
}

_ION_RESNAME_MAP: dict[str, str] = {
    "NA": "SOD",
    "NA+": "SOD",
    "SOD": "SOD",
    "CL": "CHL",
    "CL-": "CHL",
    "CHL": "CHL",
}


@dataclass
class MembranePrepConfig:
    """Configuration for automated membrane / GPCR system preparation."""

    protein_pdb: Path | None = None
    out_dir: Path = Path("membrane_prep")
    backend: Literal["openmm", "pymemdyn"] = "openmm"
    ligand_sdf: Path | None = None
    cofactor_pdb: Path | None = None
    orient_mode: Literal["auto", "opm", "principal_axis", "none"] = "auto"
    tmd_selection: str | None = None
    lipid: str = "POPC"
    water_model: Literal["TIP3P", "OPC3"] = "TIP3P"
    ionic_strength: float = 0.15
    padding_nm: float = 1.0
    membrane_center_z_nm: float = 0.0
    ff_protein: str = "amber14/protein.ff14SB.xml"
    ff_lipid: str | None = None
    ff_water: str | None = None
    equil_ns: float = 5.0
    dt_fs: float = 2.0
    temperature_k: float = 298.15
    pressure_bar: float = 1.0
    heavy_restraint_schedule_kj: tuple[float, ...] = (1000.0, 500.0, 200.0, 50.0)
    gpcr_distance_restraints: bool = False
    gpcr_restraint_k_kj: float = 200.0
    pymemdyn_input: Path | None = None
    normalize_lipids: bool = True
    write_slurm: bool = False
    slurm_partition: str = "gpu"
    slurm_account: str | None = None
    platform: str | None = None
    seed: int = 42
    _extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.protein_pdb is not None:
            self.protein_pdb = Path(self.protein_pdb)
        self.out_dir = Path(self.out_dir)
        if self.ligand_sdf is not None:
            self.ligand_sdf = Path(self.ligand_sdf)
        if self.cofactor_pdb is not None:
            self.cofactor_pdb = Path(self.cofactor_pdb)
        if self.pymemdyn_input is not None:
            self.pymemdyn_input = Path(self.pymemdyn_input)

        self.backend = self.backend.strip().lower()  # type: ignore[assignment]
        if self.backend not in {"openmm", "pymemdyn"}:
            raise ValueError(f"Unsupported backend={self.backend!r}; expected 'openmm' or 'pymemdyn'")

        self.orient_mode = self.orient_mode.strip().lower()  # type: ignore[assignment]
        if self.orient_mode not in {"auto", "opm", "principal_axis", "none"}:
            raise ValueError(
                f"Unsupported orient_mode={self.orient_mode!r}; expected auto/opm/principal_axis/none"
            )

        wm = self.water_model.strip().upper()
        if wm not in WATER_MODEL_XML:
            raise ValueError(
                f"Unsupported water_model={self.water_model!r}; expected one of {sorted(WATER_MODEL_XML)}"
            )
        self.water_model = wm  # type: ignore[assignment]

        if not math.isfinite(self.ionic_strength) or self.ionic_strength < 0.0:
            raise ValueError(f"ionic_strength must be >= 0.0, got {self.ionic_strength!r}")
        if not math.isfinite(self.padding_nm) or self.padding_nm <= 0.0:
            raise ValueError(f"padding_nm must be > 0.0, got {self.padding_nm!r}")
        if not math.isfinite(self.equil_ns) or self.equil_ns < 0.0:
            raise ValueError(f"equil_ns must be >= 0.0, got {self.equil_ns!r}")
        if not math.isfinite(self.dt_fs) or self.dt_fs <= 0.0:
            raise ValueError(f"dt_fs must be > 0.0, got {self.dt_fs!r}")
        if not math.isfinite(self.temperature_k) or self.temperature_k <= 0.0:
            raise ValueError(f"temperature_k must be > 0.0, got {self.temperature_k!r}")


def resolve_water_xml(water_model: str, explicit_water_xml: str | None = None) -> str:
    """Resolve OpenMM water XML path from ``water_model`` or explicit override."""
    if explicit_water_xml:
        return explicit_water_xml
    wm = water_model.strip().upper()
    if wm not in WATER_MODEL_XML:
        raise ValueError(f"Unsupported water_model={water_model!r}; expected {sorted(WATER_MODEL_XML)}")
    return WATER_MODEL_XML[wm]


def _openmm_data_dirs() -> list[Path]:
    """Return candidate directories holding OpenMM force-field XML files."""
    dirs: list[Path] = []
    try:
        import openmm.app as app  # type: ignore

        dirs.append(Path(app.__file__).resolve().parent / "data")
    except Exception:
        pass
    # Fallback inspection of sibling openmm conda env if base env lacks openmm
    conda_openmm = Path("/Users/xfk930/anaconda3/envs/openmm")
    if conda_openmm.is_dir():
        dirs.extend(conda_openmm.glob("lib/python*/site-packages/openmm/app/data"))
    return dirs


def detect_lipid_ff_xml(
    explicit_lipid_xml: str | None = None,
    search_dirs: Sequence[Path] | None = None,
) -> str:
    """Auto-detect available Lipid21 or Lipid17 OpenMM XML filename."""
    if explicit_lipid_xml:
        return explicit_lipid_xml
    dirs = list(search_dirs) if search_dirs is not None else _openmm_data_dirs()
    for d in dirs:
        for candidate in LIPID_FF_CANDIDATES:
            if (d / candidate).is_file():
                return candidate
    return "amber14/lipid17.xml"


def parse_tmd_selection(spec: str | None) -> set[int] | None:
    """Parse residue range string such as ``'10-40,55-85'`` into a set of residue IDs."""
    if spec is None or not spec.strip():
        return None
    resids: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid descending residue range {tok!r}")
            resids.update(range(lo, hi + 1))
        else:
            resids.add(int(tok))
    if not resids:
        raise ValueError(f"Empty TMD residue selection: {spec!r}")
    return resids


def _has_opm_signature(pdb_lines: list[str]) -> bool:
    for line in pdb_lines:
        if line.startswith(("REMARK", "HEADER", "TITLE")) and "OPM" in line.upper():
            return True
        if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() == "DUM":
            return True
    return False


def _rotation_to_z(axis: np.ndarray) -> np.ndarray:
    """Return 3x3 proper rotation matrix aligning unit vector ``axis`` with ``+Z``."""
    v = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.eye(3)
    v = v / norm
    if v[2] < 0.0:
        v = -v
    z = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(v, z))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    cross = np.cross(v, z)
    s = float(np.linalg.norm(cross))
    if s < 1e-12:
        return np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ]
    )
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _update_pdb_coord_line(line: str, xyz: np.ndarray) -> str:
    return f"{line[:30]}{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{line[54:]}"


def orient_pdb_coords(
    pdb_lines: list[str],
    *,
    orient_mode: str = "auto",
    tmd_selection: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Orient a protein PDB so the membrane normal lies along the Z axis.

    Returns ``(transformed_pdb_lines, transform_info)`` where ``transform_info``
    stores ``rotation`` (3x3 list) and ``center`` (3-element list) so holo ligands
    or cofactors can receive the exact same rigid-body transformation
    ``(xyz - center) @ rotation.T``.
    """
    tmd_res = parse_tmd_selection(tmd_selection)
    effective_mode = orient_mode
    if orient_mode == "auto":
        if tmd_res is not None:
            effective_mode = "principal_axis"
        elif _has_opm_signature(pdb_lines):
            effective_mode = "opm"
        else:
            effective_mode = "principal_axis"

    atom_indices: list[int] = []
    coords: list[tuple[float, float, float]] = []
    sel_coords: list[tuple[float, float, float]] = []
    ca_coords: list[tuple[float, float, float]] = []

    for idx, line in enumerate(pdb_lines):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if line[17:20].strip() == "DUM":
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        atom_indices.append(idx)
        coords.append(xyz)
        aname = line[12:16].strip()
        try:
            resid = int(line[22:26].strip())
        except ValueError:
            resid = -1
        if tmd_res is not None and resid in tmd_res:
            sel_coords.append(xyz)
        if aname == "CA":
            ca_coords.append(xyz)

    if not coords or effective_mode in {"none", "opm"}:
        out_lines = [ln for ln in pdb_lines if not (ln.startswith("HETATM") and ln[17:20].strip() == "DUM")]
        return out_lines, {
            "effective_mode": effective_mode,
            "rotation": np.eye(3).tolist(),
            "center": [0.0, 0.0, 0.0],
            "n_atoms": len(coords),
        }

    ref_arr = np.asarray(sel_coords or ca_coords or coords, dtype=float)
    center = ref_arr.mean(axis=0)
    centered_ref = ref_arr - center
    if centered_ref.shape[0] >= 3:
        cov = np.cov(centered_ref.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal_axis = eigvecs[:, int(np.argmax(eigvals))]
        rot = _rotation_to_z(principal_axis)
    else:
        rot = np.eye(3)

    all_arr = np.asarray(coords, dtype=float)
    transformed = (all_arr - center) @ rot.T
    out_lines = list(pdb_lines)
    for line_idx, new_xyz in zip(atom_indices, transformed):
        out_lines[line_idx] = _update_pdb_coord_line(out_lines[line_idx], new_xyz)

    return out_lines, {
        "effective_mode": effective_mode,
        "rotation": rot.tolist(),
        "center": center.tolist(),
        "n_atoms": len(coords),
    }


def _apply_rigid_transform_to_pdb_lines(
    pdb_lines: list[str], rotation: np.ndarray, center: np.ndarray
) -> list[str]:
    out: list[str] = []
    for line in pdb_lines:
        if line.startswith(("ATOM  ", "HETATM")):
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            new_xyz = (xyz - center) @ rotation.T
            out.append(_update_pdb_coord_line(line, new_xyz))
        else:
            out.append(line)
    return out


def _sdf_to_pdb_lines(sdf_path: Path, resname: str = "LIG", chain_id: str = "L", resseq: int = 1) -> list[str]:
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"Failed to read ligand molecule from {sdf_path}")
    conf = mol.GetConformer()
    lines: list[str] = []
    for idx, atom in enumerate(mol.GetAtoms(), start=1):
        sym = atom.GetSymbol().strip()
        pos = conf.GetAtomPosition(idx - 1)
        aname = f"{sym}{idx}"[:4]
        lines.append(
            f"HETATM{idx:5d} {aname:<4s} {resname:>3s} {chain_id:1s}{resseq:4d}    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00          {sym:>2s}"
        )
    return lines


def _extract_holo_hetero_lines(
    cfg: MembranePrepConfig, rotation: np.ndarray, center: np.ndarray
) -> list[str]:
    hetero_lines: list[str] = []
    if cfg.ligand_sdf is not None:
        if not cfg.ligand_sdf.is_file():
            raise FileNotFoundError(f"Ligand file not found: {cfg.ligand_sdf}")
        if cfg.ligand_sdf.suffix.lower() in {".sdf", ".mol", ".mol2"}:
            raw = _sdf_to_pdb_lines(cfg.ligand_sdf)
        else:
            raw = [
                ln
                for ln in cfg.ligand_sdf.read_text().splitlines()
                if ln.startswith(("ATOM  ", "HETATM"))
            ]
        hetero_lines.extend(_apply_rigid_transform_to_pdb_lines(raw, rotation, center))
    if cfg.cofactor_pdb is not None:
        if not cfg.cofactor_pdb.is_file():
            raise FileNotFoundError(f"Cofactor PDB not found: {cfg.cofactor_pdb}")
        raw_cof = [
            ln
            for ln in cfg.cofactor_pdb.read_text().splitlines()
            if ln.startswith(("ATOM  ", "HETATM"))
        ]
        hetero_lines.extend(_apply_rigid_transform_to_pdb_lines(raw_cof, rotation, center))
    return hetero_lines


def select_gpcr_ca_restraint_pairs(
    ca_xyz_nm: np.ndarray,
    ca_resids: Sequence[int],
    *,
    min_seq_sep: int = 8,
    min_dist_nm: float = 0.6,
    max_dist_nm: float = 1.4,
    max_pairs: int = 250,
) -> list[tuple[int, int, float]]:
    """Select conserved-range inter-helical Cα–Cα distance restraint pairs."""
    n = len(ca_resids)
    if n < 2:
        return []
    pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(ca_resids[j] - ca_resids[i]) < min_seq_sep:
                continue
            dist = float(np.linalg.norm(ca_xyz_nm[j] - ca_xyz_nm[i]))
            if min_dist_nm <= dist <= max_dist_nm:
                pairs.append((i, j, dist))
    if len(pairs) > max_pairs:
        stride = max(1, len(pairs) // max_pairs)
        pairs = pairs[::stride][:max_pairs]
    return pairs


def gro_to_pdb_lines(gro_path: Path) -> list[str]:
    """Parse a GROMACS ``.gro`` file into PDB ``ATOM`` lines (coordinates in Å)."""
    raw = gro_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(raw) < 3:
        raise ValueError(f"Malformed .gro file (too few lines): {gro_path}")
    natoms = int(raw[1].strip())
    pdb_lines: list[str] = []
    chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for serial, line in enumerate(raw[2 : 2 + natoms], start=1):
        resnum = int(line[0:5].strip())
        resname = line[5:10].strip()
        aname = line[10:15].strip()
        # GRO coordinates are in nm -> convert to Angstrom
        x_a = float(line[20:28]) * 10.0
        y_a = float(line[28:36]) * 10.0
        z_a = float(line[36:44]) * 10.0
        elem = re.sub(r"[^A-Za-z]", "", aname)[:1] or "C"
        chain_ch = chains[(resnum // 10000) % len(chains)]
        pdb_lines.append(
            f"ATOM  {serial % 100000:5d} {aname:<4s} {resname:>3s} {chain_ch}{resnum % 10000:4d}    "
            f"{x_a:8.3f}{y_a:8.3f}{z_a:8.3f}  1.00  0.00          {elem:>2s}"
        )
    pdb_lines.append("END")
    return pdb_lines


def normalize_membrane_pdb_for_q(
    input_pdb: Path,
    output_pdb: Path,
    *,
    normalize_lipids: bool = True,
) -> dict[str, Any]:
    """Normalize lipid (OpenMM ``POPC`` or PyMemDyn ``POP``), water, and ion naming for Q6."""
    df = read_pdb_to_dataframe(str(input_pdb))
    if df.empty:
        raise ValueError(f"Parsed zero ATOM/HETATM records from {input_pdb}")

    df = df.copy()
    res_upper = df["residue_name"].astype(str).str.strip().str.upper()

    # Standardize water residue and atom names -> HOH (O, H1, H2)
    wat_mask = res_upper.isin(_WATER_RESNAME_MAP) | (res_upper == "HOH")
    if wat_mask.any():
        df.loc[wat_mask, "residue_name"] = "HOH"
        anames = df.loc[wat_mask, "atom_name"].astype(str).str.strip()
        df.loc[wat_mask, "atom_name"] = anames.replace(_WATER_ATOM_MAP)

    # Standardize common monovalent ions -> SOD / CHL
    for src_ion, dst_ion in _ION_RESNAME_MAP.items():
        ion_mask = res_upper == src_ion
        if ion_mask.any():
            df.loc[ion_mask, "residue_name"] = dst_ion

    lipid_style = "none"
    popc_count = 0
    if normalize_lipids:
        # Handle OpenMM lipid17 POPC -> Q/Lipid21 POP
        popc_mask = res_upper == "POPC"
        if popc_mask.any():
            df.loc[popc_mask, "residue_name"] = "POP"
            anames = df.loc[popc_mask, "atom_name"].astype(str).str.strip()
            df.loc[popc_mask, "atom_name"] = anames.replace(LIPID17_POPC_TO_Q_POP)
            df = correct_popc_elements(df)
            lipid_style = "lipid17_to_unified"

        has_pop, popc_count = has_pop_residues(df)
        n_glycerol_fixed = 0
        if has_pop:
            pop_atoms = set(df.loc[df["residue_name"] == "POP", "atom_name"].astype(str).str.strip())
            if {"N4", "P8"} & pop_atoms:
                df = convert_pymemdyn_to_unified_dataframe(df)
                df, n_glycerol_fixed = validate_and_fix_pop_glycerol_naming(df, auto_fix=True)
                df_to_pdb_corrected_element(df, str(output_pdb))
                lipid_style = "pymemdyn_to_unified"
            else:
                df, n_glycerol_fixed = validate_and_fix_pop_glycerol_naming(df, auto_fix=True)
                df = correct_popc_elements(df)
                write_dataframe_to_pdb(df, str(output_pdb))
                if lipid_style == "none":
                    lipid_style = "unified_pop"
        else:
            write_dataframe_to_pdb(df, str(output_pdb))
    else:
        n_glycerol_fixed = 0
        write_dataframe_to_pdb(df, str(output_pdb))
        _, popc_count = has_pop_residues(df)

    n_waters = int(
        df[df["residue_name"] == "HOH"]
        .groupby(["chain_id", "residue_seq_number"])
        .ngroups
    )
    return {
        "total_atoms": int(len(df)),
        "n_lipids": int(popc_count),
        "n_waters": n_waters,
        "lipid_normalization": lipid_style,
        "n_pop_glycerol_fixed": int(n_glycerol_fixed),
    }


def _append_hetero_lines_to_pdb(target_pdb: Path, hetero_lines: list[str]) -> None:
    if not hetero_lines:
        return
    base_lines = [ln for ln in target_pdb.read_text().splitlines() if not ln.startswith("END")]
    max_serial = 0
    for ln in base_lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            try:
                max_serial = max(max_serial, int(ln[6:11]))
            except ValueError:
                pass
    reindexed: list[str] = []
    for offset, ln in enumerate(hetero_lines, start=1):
        serial = (max_serial + offset) % 100000
        reindexed.append(f"{ln[:6]}{serial:5d}{ln[11:]}")
    target_pdb.write_text("\n".join(base_lines + reindexed + ["END"]) + "\n")


def _parse_pymemdyn_pml(pml_path: Path) -> dict[str, Any]:
    """Extract optional sphere/center metadata from PyMemDyn ``load_gpcr.pml``."""
    info: dict[str, Any] = {}
    if not pml_path.is_file():
        return info
    txt = pml_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"pseudoatom[^\n]*pos=\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]", txt)
    if m:
        info["center"] = [float(m.group(1)), float(m.group(2)), float(m.group(3))]
    return info


def import_pymemdyn(cfg: MembranePrepConfig) -> dict[str, Any]:
    """Import PyMemDyn ``MDoutput.tgz`` or unpacked dir and normalize for ``qligfep_setup``."""
    src = cfg.pymemdyn_input or cfg.protein_pdb
    if src is None or not src.exists():
        raise FileNotFoundError(f"PyMemDyn input archive or directory not found: {src}")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qmem_pymemdyn_") as tmp_s:
        tmp_dir = Path(tmp_s)
        if src.is_file():
            if not tarfile.is_tarfile(src):
                raise ValueError(f"Expected tar archive (.tgz/.tar.gz) or directory, got {src}")
            with tarfile.open(src, "r:*") as tf:
                try:
                    tf.extractall(tmp_dir, filter="data")
                except TypeError:
                    tf.extractall(tmp_dir)
            search_root = tmp_dir
        else:
            search_root = src

        pdb_candidates = sorted(search_root.rglob("coordinate.pdb")) or sorted(search_root.rglob("*.pdb"))
        gro_candidates = sorted(search_root.rglob("final.gro")) or sorted(search_root.rglob("*.gro"))
        pml_candidates = sorted(search_root.rglob("load_gpcr.pml"))

        raw_pdb = tmp_dir / "pymemdyn_raw.pdb"
        source_struct: str
        if pdb_candidates:
            raw_pdb.write_text(pdb_candidates[0].read_text(encoding="utf-8", errors="replace"))
            source_struct = pdb_candidates[0].name
        elif gro_candidates:
            raw_pdb.write_text("\n".join(gro_to_pdb_lines(gro_candidates[0])) + "\n")
            source_struct = gro_candidates[0].name
        else:
            raise FileNotFoundError(
                f"No coordinate.pdb, .pdb, final.gro, or .gro found inside PyMemDyn input {src}"
            )

        out_pdb = cfg.out_dir / "membrane_qready.pdb"
        stats = normalize_membrane_pdb_for_q(raw_pdb, out_pdb, normalize_lipids=cfg.normalize_lipids)
        pml_meta = _parse_pymemdyn_pml(pml_candidates[0]) if pml_candidates else {}

    meta = {
        "backend": "pymemdyn",
        "source_input": str(src),
        "source_structure": source_struct,
        "ready_pdb": str(out_pdb),
        "water_model": cfg.water_model,
        "lipid": cfg.lipid,
        "pml_metadata": pml_meta,
        **stats,
    }
    meta_path = cfg.out_dir / "membrane_prep_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    meta["metadata_json"] = str(meta_path)
    return meta


def _require_openmm():
    try:
        import openmm  # type: ignore
        import openmm.app as app  # type: ignore
        import openmm.unit as unit  # type: ignore
    except Exception as exc:
        raise ImportError(
            "OpenMM backend requires a working `openmm` Python environment (`import openmm.app` failed): "
            f"{exc}"
        ) from exc
    return openmm, app, unit


def _resolve_platform(openmm_mod: Any, requested: str | None) -> Any | None:
    if requested:
        return openmm_mod.Platform.getPlatformByName(requested)
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            return openmm_mod.Platform.getPlatformByName(name)
        except Exception:
            continue
    return None


def prepare_membrane_openmm(cfg: MembranePrepConfig) -> dict[str, Any]:
    """Orient receptor, embed in bilayer + water/ions via OpenMM, equilibrate, and normalize."""
    if cfg.protein_pdb is None or not cfg.protein_pdb.is_file():
        raise FileNotFoundError(f"Protein PDB not found: {cfg.protein_pdb}")

    openmm, app, unit = _require_openmm()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    raw_lines = cfg.protein_pdb.read_text(encoding="utf-8", errors="replace").splitlines()
    oriented_lines, orient_info = orient_pdb_coords(
        raw_lines, orient_mode=cfg.orient_mode, tmd_selection=cfg.tmd_selection
    )
    oriented_pdb = cfg.out_dir / "protein_oriented.pdb"
    oriented_pdb.write_text("\n".join(oriented_lines) + "\n")

    rot = np.asarray(orient_info["rotation"], dtype=float)
    center = np.asarray(orient_info["center"], dtype=float)
    hetero_lines = _extract_holo_hetero_lines(cfg, rot, center)

    water_xml = resolve_water_xml(cfg.water_model, cfg.ff_water)
    lipid_xml = detect_lipid_ff_xml(cfg.ff_lipid)
    logger.info(
        f"qmem_prep(openmm): ff_protein={cfg.ff_protein}, ff_lipid={lipid_xml}, "
        f"ff_water={water_xml} ({cfg.water_model})"
    )

    pdb_obj = app.PDBFile(str(oriented_pdb))
    ff = app.ForceField(cfg.ff_protein, lipid_xml, water_xml)
    modeller = app.Modeller(pdb_obj.topology, pdb_obj.positions)
    modeller.addHydrogens(ff)
    modeller.addMembrane(
        ff,
        lipidType=cfg.lipid,
        membraneCenterZ=cfg.membrane_center_z_nm * unit.nanometer,
        minimumPadding=cfg.padding_nm * unit.nanometer,
        positiveIon="Na+",
        negativeIon="Cl-",
        ionicStrength=cfg.ionic_strength * unit.molar,
        neutralize=True,
    )

    embedded_pdb = cfg.out_dir / "membrane_embedded.pdb"
    with embedded_pdb.open("w") as fh:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, fh, keepIds=True)

    final_positions = modeller.positions
    equil_phases: list[dict[str, Any]] = []
    gpcr_pairs_count = 0

    if cfg.equil_ns > 0.0:
        system = ff.createSystem(
            modeller.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=app.HBonds,
        )
        barostat_cls = getattr(openmm, "MonteCarloMembraneBarostat", None)
        if barostat_cls is not None:
            system.addForce(
                barostat_cls(
                    cfg.pressure_bar * unit.bar,
                    0.0 * unit.bar * unit.nanometer,
                    cfg.temperature_k * unit.kelvin,
                    barostat_cls.XYIsotropic,
                    barostat_cls.ZFree,
                )
            )
        else:
            system.addForce(
                openmm.MonteCarloBarostat(cfg.pressure_bar * unit.bar, cfg.temperature_k * unit.kelvin)
            )

        # Heavy-atom position restraints with tunable global k_pos (kJ/mol/nm^2)
        pos_force = openmm.CustomExternalForce(
            "0.5*k_pos*periodicdistance(x, y, z, x0, y0, z0)^2"
        )
        pos_force.addGlobalParameter("k_pos", float(cfg.heavy_restraint_schedule_kj[0]))
        pos_force.addPerParticleParameter("x0")
        pos_force.addPerParticleParameter("y0")
        pos_force.addPerParticleParameter("z0")
        pos_arr = modeller.positions.value_in_unit(unit.nanometer)
        ca_atoms: list[tuple[int, int, tuple[float, float, float]]] = []
        for atom in modeller.topology.atoms():
            elem = atom.element.symbol if atom.element is not None else ""
            resn = atom.residue.name.strip().upper()
            if elem != "H" and resn not in {"HOH", "WAT", "SOL", "NA", "CL", "SOD", "CHL"}:
                x0, y0, z0 = pos_arr[atom.index]
                pos_force.addParticle(atom.index, [float(x0), float(y0), float(z0)])
            if atom.name.strip() == "CA":
                x0, y0, z0 = pos_arr[atom.index]
                ca_atoms.append((atom.index, int(atom.residue.id), (float(x0), float(y0), float(z0))))
        system.addForce(pos_force)

        if cfg.gpcr_distance_restraints and len(ca_atoms) >= 2:
            ca_xyz = np.asarray([c[2] for c in ca_atoms], dtype=float)
            ca_resids = [c[1] for c in ca_atoms]
            pairs = select_gpcr_ca_restraint_pairs(ca_xyz, ca_resids)
            if pairs:
                bond_force = openmm.CustomBondForce("0.5*k_gpcr*(r - r0)^2")
                bond_force.addGlobalParameter("k_gpcr", float(cfg.gpcr_restraint_k_kj))
                bond_force.addPerBondParameter("r0")
                for idx_i, idx_j, r0 in pairs:
                    bond_force.addBond(ca_atoms[idx_i][0], ca_atoms[idx_j][0], [r0])
                system.addForce(bond_force)
                gpcr_pairs_count = len(pairs)

        integrator = openmm.LangevinMiddleIntegrator(
            cfg.temperature_k * unit.kelvin,
            1.0 / unit.picosecond,
            cfg.dt_fs * unit.femtoseconds,
        )
        integrator.setRandomNumberSeed(int(cfg.seed))
        plat = _resolve_platform(openmm, cfg.platform)
        context = (
            openmm.Context(system, integrator, plat)
            if plat is not None
            else openmm.Context(system, integrator)
        )
        context.setPositions(modeller.positions)
        openmm.LocalEnergyMinimizer.minimize(context, 10.0 * unit.kilojoules_per_mole / unit.nanometer, 500)
        context.setVelocitiesToTemperature(cfg.temperature_k * unit.kelvin, int(cfg.seed))

        schedule = cfg.heavy_restraint_schedule_kj or (0.0,)
        total_steps = max(1, int(round((cfg.equil_ns * 1e6) / cfg.dt_fs)))
        phase_steps = max(1, total_steps // len(schedule))
        for phase_idx, k_val in enumerate(schedule, start=1):
            context.setParameter("k_pos", float(k_val))
            n_run = phase_steps if phase_idx < len(schedule) else max(1, total_steps - phase_steps * (len(schedule) - 1))
            integrator.step(n_run)
            equil_phases.append({"phase": phase_idx, "k_pos_kj": float(k_val), "steps": int(n_run)})
        final_positions = context.getState(getPositions=True, enforcePeriodicBox=True).getPositions()

    equil_pdb = cfg.out_dir / "membrane_equilibrated.pdb"
    with equil_pdb.open("w") as fh:
        app.PDBFile.writeFile(modeller.topology, final_positions, fh, keepIds=True)

    ready_pdb = cfg.out_dir / "membrane_qready.pdb"
    stats = normalize_membrane_pdb_for_q(equil_pdb, ready_pdb, normalize_lipids=cfg.normalize_lipids)
    _append_hetero_lines_to_pdb(ready_pdb, hetero_lines)

    meta = {
        "backend": "openmm",
        "protein_pdb": str(cfg.protein_pdb),
        "ready_pdb": str(ready_pdb),
        "oriented_pdb": str(oriented_pdb),
        "orient_mode": orient_info["effective_mode"],
        "ff_protein": cfg.ff_protein,
        "ff_lipid": lipid_xml,
        "ff_water": water_xml,
        "water_model": cfg.water_model,
        "lipid": cfg.lipid,
        "ionic_strength_M": cfg.ionic_strength,
        "padding_nm": cfg.padding_nm,
        "equil_ns": cfg.equil_ns,
        "dt_fs": cfg.dt_fs,
        "equil_phases": equil_phases,
        "gpcr_restraint_pairs": gpcr_pairs_count,
        "preserved_hetero_atoms": len(hetero_lines),
        **stats,
    }
    meta_path = cfg.out_dir / "membrane_prep_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    meta["metadata_json"] = str(meta_path)
    return meta


def render_qmem_prep_slurm(cfg: MembranePrepConfig) -> str:
    """Render a standalone SLURM submission script invoking ``qmem_prep``."""
    account_line = f"#SBATCH --account={cfg.slurm_account}\n" if cfg.slurm_account else ""
    cmd_parts = [
        "qmem_prep",
        "--backend", cfg.backend,
        "--out", str(cfg.out_dir),
        "--water-model", cfg.water_model,
        "--lipid", cfg.lipid,
        "--ionic-strength", str(cfg.ionic_strength),
        "--padding-nm", str(cfg.padding_nm),
        "--equil-ns", str(cfg.equil_ns),
        "--dt-fs", str(cfg.dt_fs),
        "-T", str(cfg.temperature_k),
        "--orient", cfg.orient_mode,
        "--ff-protein", cfg.ff_protein,
    ]
    if cfg.protein_pdb is not None:
        cmd_parts.extend(["-p", str(cfg.protein_pdb)])
    if cfg.pymemdyn_input is not None:
        cmd_parts.extend(["--pymemdyn-input", str(cfg.pymemdyn_input)])
    if cfg.ff_lipid:
        cmd_parts.extend(["--ff-lipid", cfg.ff_lipid])
    if cfg.ff_water:
        cmd_parts.extend(["--ff-water", cfg.ff_water])
    if cfg.ligand_sdf is not None:
        cmd_parts.extend(["--ligand", str(cfg.ligand_sdf)])
    if cfg.tmd_selection:
        cmd_parts.extend(["--tmd-selection", f"'{cfg.tmd_selection}'"])
    if cfg.gpcr_distance_restraints:
        cmd_parts.append("--gpcr-restraints")
    if not cfg.normalize_lipids:
        cmd_parts.append("--no-normalize-lipids")

    return (
        "#!/bin/bash\n"
        "#SBATCH --job-name=qmem_prep\n"
        f"#SBATCH --partition={cfg.slurm_partition}\n"
        f"{account_line}"
        "#SBATCH --gres=gpu:1\n"
        "#SBATCH --cpus-per-task=4\n"
        "#SBATCH --time=06:00:00\n"
        "set -euo pipefail\n\n"
        + " ".join(cmd_parts)
        + "\n"
    )


def run_membrane_prep(cfg: MembranePrepConfig) -> dict[str, Any]:
    """Run membrane/GPCR preparation using ``cfg.backend`` and optionally write SLURM script."""
    if cfg.backend == "pymemdyn":
        result = import_pymemdyn(cfg)
    else:
        result = prepare_membrane_openmm(cfg)

    if cfg.write_slurm:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        slurm_path = cfg.out_dir / "submit_qmem_prep.sh"
        slurm_path.write_text(render_qmem_prep_slurm(cfg))
        result["slurm_script"] = str(slurm_path)
    return result
