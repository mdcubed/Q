"""Multi-ligand batch setup and benchmark analysis driver for QABFE (`qabfe_batch`)."""

from __future__ import annotations

import csv
import dataclasses
import importlib
import json
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from rdkit import Chem
from scipy.stats import kendalltau, pearsonr, spearmanr

from ..logger import logger
from ..qabfe.analysis import (
    QABFEAnalysisContextError,
    analyze_abfe,
    enforce_neq_cycle_completeness,
    resolve_qabfe_analysis_context,
    result_is_publishable,
)
from ..qabfe.charge_correction import has_membrane_lipids
from ..qabfe.neq import QNEQABFEConfig, QNEQABFESetup, analyze_neq_abfe
from ..qabfe.neutralize import audit_batch_neutralization_consistency
from ..qabfe.setup import QABFEConfig, QABFESetup, _default_windows, _parse_pdb_coords
from ..restraints.hydrogen_utils import are_hydrogens_at_end, reindex_hydrogens_to_end

BATCH_SCHEMA_VERSION = "qabfe_batch/v1"
BATCH_MANIFEST_NAME = "batch_manifest.json"
DEFAULT_EXP_KEY = "r_exp_dg"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sanitize_name(raw_name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (raw_name or "").strip()).strip("._")
    return cleaned or fallback


@dataclass
class BatchLigandSpec:
    """Single ligand entry resolved for a QABFE batch campaign."""

    name: str
    sdf_path: Path
    pdb_path: Path | None = None
    lib_path: Path | None = None
    prm_path: Path | None = None
    exp_dg_kcal: float | None = None


def _parse_exp_prop(mol: Chem.Mol, exp_key: str | None) -> float | None:
    if not exp_key or not mol.HasProp(exp_key):
        return None
    raw = str(mol.GetProp(exp_key)).strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if np.isfinite(val) else None


def _load_rdkit_mol(path: Path) -> Chem.Mol | None:
    suffix = path.suffix.lower()
    if suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
        return mol
    sup = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    mols = [m for m in sup if m is not None]
    if not mols:
        sup = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mols = [m for m in sup if m is not None]
    return mols[0] if mols else None


def _ensure_h_at_end(mol: Chem.Mol) -> Chem.Mol:
    if mol.GetNumAtoms() > 0 and not are_hydrogens_at_end(mol):
        return reindex_hydrogens_to_end(mol)
    return mol


def _write_single_sdf(mol: Chem.Mol, out_path: Path, name: str, exp_key: str | None, exp_val: float | None) -> None:
    mol_copy = Chem.Mol(mol)
    mol_copy.SetProp("_Name", name)
    if exp_key and exp_val is not None:
        mol_copy.SetProp(exp_key, f"{exp_val:.6f}")
    writer = Chem.SDWriter(str(out_path))
    writer.SetKekulize(False)
    writer.write(mol_copy)
    writer.close()


def extract_batch_ligands(
    ligands_source: str | Path,
    lig_work_dir: Path,
    *,
    exp_key: str | None = DEFAULT_EXP_KEY,
    resume: bool = False,
) -> list[BatchLigandSpec]:
    """Extract ligands from a multi-mol SDF or directory of SDF/MOL2 files into ``lig_work_dir``."""
    src = Path(ligands_source)
    if not src.exists():
        raise FileNotFoundError(f"Ligand input not found: {src}")

    lig_work_dir.mkdir(parents=True, exist_ok=True)
    raw_entries: list[tuple[str, Chem.Mol, Path | None]] = []

    if src.is_dir():
        seen_stems: set[str] = set()
        candidates: list[Path] = []
        for ext in ("*.sdf", "*.mol", "*.mol2"):
            for p in sorted(src.glob(ext)):
                if p.stem not in seen_stems:
                    candidates.append(p)
                    seen_stems.add(p.stem)
        if not candidates:
            raise ValueError(f"No .sdf/.mol/.mol2 ligand files found in directory: {src}")
        for idx, p in enumerate(candidates, start=1):
            mol = _load_rdkit_mol(p)
            if mol is None:
                raise ValueError(f"Failed to parse ligand structure: {p}")
            mol_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            raw_entries.append((mol_name or p.stem or f"lig_{idx}", mol, p))
    else:
        if src.suffix.lower() == ".mol2":
            mol = _load_rdkit_mol(src)
            if mol is None:
                raise ValueError(f"Failed to parse ligand structure: {src}")
            mol_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            raw_entries.append((mol_name or src.stem, mol, src))
        else:
            sup = Chem.SDMolSupplier(str(src), removeHs=False, sanitize=True)
            mols = list(sup)
            if not any(m is not None for m in mols):
                sup = Chem.SDMolSupplier(str(src), removeHs=False, sanitize=False)
                mols = list(sup)
            for idx, mol in enumerate(mols, start=1):
                if mol is None:
                    logger.warning(f"Skipping unreadable SDF record #{idx} in {src}")
                    continue
                mol_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
                raw_entries.append((mol_name or f"lig_{idx}", mol, None))

    if not raw_entries:
        raise ValueError(f"No valid ligands parsed from {src}")

    used_names: dict[str, int] = {}
    specs: list[BatchLigandSpec] = []
    for idx, (raw_name, mol, origin_path) in enumerate(raw_entries, start=1):
        base = _sanitize_name(raw_name, f"lig_{idx}")
        count = used_names.get(base, 0) + 1
        used_names[base] = count
        name = base if count == 1 else f"{base}_{count}"

        exp_val = _parse_exp_prop(mol, exp_key)
        mol_fixed = _ensure_h_at_end(mol)
        sdf_out = lig_work_dir / f"{name}.sdf"
        if not (resume and sdf_out.is_file() and sdf_out.stat().st_size > 0):
            _write_single_sdf(mol_fixed, sdf_out, name, exp_key, exp_val)

        pdb_out = lig_work_dir / f"{name}.pdb"
        lib_out = lig_work_dir / f"{name}.lib"
        prm_out = lig_work_dir / f"{name}.prm"

        # Reuse pre-existing sidecar files when input is a directory or single stem
        if origin_path is not None:
            for ext, dst in ((".pdb", pdb_out), (".lib", lib_out), (".prm", prm_out)):
                cand = origin_path.with_suffix(ext)
                if cand.is_file() and cand.stat().st_size > 0 and not dst.exists():
                    shutil.copy2(cand, dst)

        specs.append(
            BatchLigandSpec(
                name=name,
                sdf_path=sdf_out,
                pdb_path=pdb_out if pdb_out.is_file() and pdb_out.stat().st_size > 0 else None,
                lib_path=lib_out if lib_out.is_file() and lib_out.stat().st_size > 0 else None,
                prm_path=prm_out if prm_out.is_file() and prm_out.stat().st_size > 0 else None,
                exp_dg_kcal=exp_val,
            )
        )
    return specs


def _has_complete_params(spec: BatchLigandSpec, lig_work_dir: Path) -> bool:
    for ext in (".pdb", ".lib", ".prm"):
        p = lig_work_dir / f"{spec.name}{ext}"
        if not p.is_file() or p.stat().st_size == 0:
            return False
    return True


def _run_openff_on_sdf(
    sdf_path: Path,
    *,
    workers: int,
    use_am1bcc: bool,
    openff_forcefield: str,
    nagl_model: str,
) -> None:
    from ..openff2Q import OpenFF2Q

    openff2q = OpenFF2Q(
        str(sdf_path),
        nagl=not use_am1bcc,
        n_jobs=max(1, int(workers)),
        forcefield=openff_forcefield,
        nagl_model=nagl_model,
    )
    openff2q.process_ligands()
    openff2q.write_ligand_files()


def parameterize_batch_ligands(
    specs: list[BatchLigandSpec],
    lig_work_dir: Path,
    *,
    workers: int = 1,
    resume: bool = False,
    use_am1bcc: bool = False,
    openff_forcefield: str = "openff-2.3.0.offxml",
    nagl_model: str = "openff-gnn-am1bcc-1.0.0.pt",
    qparams_fn: Callable[[BatchLigandSpec, Path], None] | None = None,
) -> dict[str, str]:
    """Ensure ``.pdb/.lib/.prm`` exist for every ligand, running ``qparams`` in parallel where missing."""
    errors: dict[str, str] = {}
    needed: list[BatchLigandSpec] = []
    for spec in specs:
        if _has_complete_params(spec, lig_work_dir):
            spec.pdb_path = lig_work_dir / f"{spec.name}.pdb"
            spec.lib_path = lig_work_dir / f"{spec.name}.lib"
            spec.prm_path = lig_work_dir / f"{spec.name}.prm"
            if resume:
                logger.info(f"[resume] Skipping ligand parameterization for {spec.name}")
            continue
        needed.append(spec)

    if not needed:
        return errors

    if qparams_fn is not None:
        if workers > 1 and len(needed) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(needed))) as pool:
                futs = {pool.submit(qparams_fn, spec, lig_work_dir): spec for spec in needed}
                for fut, spec in futs.items():
                    try:
                        fut.result()
                    except Exception as exc:
                        errors[spec.name] = f"qparams failed: {exc}"
        else:
            for spec in needed:
                try:
                    qparams_fn(spec, lig_work_dir)
                except Exception as exc:
                    errors[spec.name] = f"qparams failed: {exc}"
    else:
        combined_sdf = lig_work_dir / "_batch_qparams_input.sdf"
        writer = Chem.SDWriter(str(combined_sdf))
        writer.SetKekulize(False)
        for spec in needed:
            mol = _load_rdkit_mol(spec.sdf_path)
            if mol is not None:
                mol.SetProp("_Name", spec.name)
                writer.write(mol)
        writer.close()

        try:
            _run_openff_on_sdf(
                combined_sdf,
                workers=workers,
                use_am1bcc=use_am1bcc,
                openff_forcefield=openff_forcefield,
                nagl_model=nagl_model,
            )
        except Exception as batch_exc:
            logger.warning(f"Combined OpenFF2Q parameterization failed ({batch_exc}); retrying per ligand")
            for spec in needed:
                if _has_complete_params(spec, lig_work_dir):
                    continue
                try:
                    _run_openff_on_sdf(
                        spec.sdf_path,
                        workers=1,
                        use_am1bcc=use_am1bcc,
                        openff_forcefield=openff_forcefield,
                        nagl_model=nagl_model,
                    )
                except Exception as single_exc:
                    errors[spec.name] = f"qparams failed: {single_exc}"
        finally:
            combined_sdf.unlink(missing_ok=True)

    for spec in needed:
        if _has_complete_params(spec, lig_work_dir):
            spec.pdb_path = lig_work_dir / f"{spec.name}.pdb"
            spec.lib_path = lig_work_dir / f"{spec.name}.lib"
            spec.prm_path = lig_work_dir / f"{spec.name}.prm"
        elif spec.name not in errors:
            errors[spec.name] = "qparams completed without producing .pdb/.lib/.prm"
    return errors


def _prepare_shared_receptor(
    out_dir: Path,
    *,
    mode: str,
    protein_pdb: Path | None,
    water_pdb: Path | None,
    apo_ref: Path | None,
) -> dict[str, Any]:
    """Validate and record shared receptor / optional apo reference metadata once per batch."""
    shared_dir = out_dir / "_shared_protein"
    shared_dir.mkdir(parents=True, exist_ok=True)
    if mode == "abfe":
        if protein_pdb is None or not Path(protein_pdb).is_file():
            raise FileNotFoundError(f"protein_pdb is required for mode='abfe', got {protein_pdb}")
    if water_pdb is not None and not Path(water_pdb).is_file():
        raise FileNotFoundError(f"water_pdb not found: {water_pdb}")
    if apo_ref is not None and not Path(apo_ref).exists():
        raise FileNotFoundError(f"apo_ref not found: {apo_ref}")

    info = {
        "mode": mode,
        "protein_pdb": str(Path(protein_pdb).resolve()) if protein_pdb is not None else None,
        "water_pdb": str(Path(water_pdb).resolve()) if water_pdb is not None else None,
        "shared_apo_ref": str(Path(apo_ref).resolve()) if apo_ref is not None else None,
        "prepared_at": _utc_now_iso(),
    }
    (shared_dir / "receptor_prep.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def _is_ligand_setup_complete(lig_dir: Path) -> bool:
    manifest_path = lig_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return False
    stages = data.get("stages")
    return isinstance(stages, dict) and len(stages) > 0


def _write_submit_batch_script(out_dir: Path, prepared_dirs: Sequence[Path]) -> Path:
    script_path = out_dir / "submit_batch.sh"
    lines = [
        "#!/usr/bin/env bash",
        "# Unified batch submission script generated by qabfe_batch",
        "set -u",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        "FAILED=0",
        "SUBMITTED=0",
        "",
    ]
    for d in prepared_dirs:
        rel = d.relative_to(out_dir)
        lines.extend(
            [
                f'if [ -f "$SCRIPT_DIR/{rel}/submit_all.sh" ]; then',
                f'    echo "Submitting {rel}..."',
                f'    (cd "$SCRIPT_DIR/{rel}" && bash submit_all.sh) || FAILED=$((FAILED + 1))',
                "    SUBMITTED=$((SUBMITTED + 1))",
                "else",
                f'    echo "WARNING: missing submit_all.sh in {rel}" >&2',
                "    FAILED=$((FAILED + 1))",
                "fi",
            ]
        )
    lines.extend(
        [
            "",
            'echo "qabfe_batch submission summary: $SUBMITTED attempted, $FAILED failed."',
            'exit "$FAILED"',
        ]
    )
    script_path.write_text("\n".join(lines) + "\n")
    script_path.chmod(script_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script_path


def _write_experimental_sidecars(out_dir: Path, exp_map: Mapping[str, float]) -> None:
    if not exp_map:
        return
    (out_dir / "exp_dg.json").write_text(json.dumps(dict(exp_map), indent=2) + "\n")
    with (out_dir / "experimental.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["ligand", "dg_exp_kcal"])
        writer.writeheader()
        for name, val in exp_map.items():
            writer.writerow({"ligand": name, "dg_exp_kcal": float(val)})


def _resolve_config_radius(
    *,
    mode: str,
    sphere_radius: float,
    water_radius: float | None,
    config_cls: type,
) -> tuple[float, dict[str, Any]]:
    """Resolve ``sphere_radius`` and optional ``water_radius`` without breaking existing config classes."""
    extra_kwargs: dict[str, Any] = {}
    field_names = {f.name for f in dataclasses.fields(config_cls)}
    if water_radius is None:
        return float(sphere_radius), extra_kwargs
    if "water_radius" in field_names:
        extra_kwargs["water_radius"] = float(water_radius)
        return float(sphere_radius), extra_kwargs
    if mode == "hydration":
        return float(water_radius), extra_kwargs
    if abs(float(water_radius) - float(sphere_radius)) > 1e-6:
        logger.warning(
            f"{config_cls.__name__} uses a single sphere_radius ({sphere_radius} A) for both complex "
            f"and water legs; recording water_radius={water_radius} A in batch_manifest.json."
        )
    return float(sphere_radius), extra_kwargs


def _compute_batch_ligand_centroid(specs: Sequence[BatchLigandSpec]) -> tuple[float, float, float] | None:
    """Compute a single shared centroid (mean of per-ligand COMs) across a batch."""
    coms: list[np.ndarray] = []
    for spec in specs:
        if spec.pdb_path is not None and spec.pdb_path.is_file():
            try:
                _, coords = _parse_pdb_coords(spec.pdb_path)
                if coords.size > 0:
                    coms.append(coords.mean(axis=0))
                    continue
            except Exception:
                pass
        if spec.sdf_path.is_file():
            mol = _load_rdkit_mol(spec.sdf_path)
            if mol is not None and mol.GetNumConformers() > 0:
                pts = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
                if pts.size > 0:
                    coms.append(pts.mean(axis=0))
    if not coms:
        return None
    centroid = np.mean(np.asarray(coms, dtype=float), axis=0)
    return (float(centroid[0]), float(centroid[1]), float(centroid[2]))


def run_qabfe_batch(
    *,
    ligands: str | Path,
    out_dir: str | Path,
    protein_pdb: str | Path | None = None,
    water_pdb: str | Path | None = None,
    trajectory_path: str | Path | None = None,
    apo_ref: str | Path | None = None,
    protocol: Literal["eq", "neq"] = "eq",
    mode: Literal["abfe", "hydration"] = "abfe",
    forcefield: str | None = None,
    charge_mode: Literal["auto", "coion", "pb", "none"] = "auto",
    softcore_method: Literal["beutler", "gapsys"] = "beutler",
    foreign_targets: Literal["all", "adjacent"] = "adjacent",
    sphere_radius: float | None = None,
    water_radius: float | None = None,
    center: tuple[float, float, float] | None = None,
    per_ligand_center: bool = False,
    membrane_slab: tuple[float, float] | None = None,
    membrane_preset: Literal["auto", "on", "off"] = "off",
    membrane: bool = False,
    env_charge_mode: Literal["none", "distributed"] = "none",
    neutralize_sphere: Literal["off", "boundary_titrate", "counterions"] = "off",
    neutralize_protect_radius_A: float = 16.0,
    coion_env_restraint_k: float = 0.0,
    hrex_stages: Sequence[str] = (),
    hrex_swap_ps: float = 2.5,
    hrex_workers: int | None = None,
    gcmc: bool = False,
    gcmc_stages: Sequence[str] = ("complex/1.restr", "complex/2.elec", "complex/3.vdw"),
    gcmc_radius_A: float = 6.0,
    gcmc_ghost_waters: int = 64,
    gcmc_interval: int = 250,
    gcmc_trials: int = 5,
    gcmc_adams_b: float | None = None,
    gcmc_center: tuple[float, float, float] | None = None,
    cluster: str = "ILF",
    q_bin: str | Path | None = None,
    apbs_bin: str | Path | None = None,
    replicates: int = 5,
    temperature: float = 298.15,
    timestep: Literal["1fs", "2fs", "3fs", "4fs"] = "2fs",
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Literal["on", "off"] | None = None,
    nb_precision: Literal["double", "mixed"] | None = None,
    thermostat: Literal["berendsen", "csvr"] | None = None,
    tau_t: float | None = None,
    compact_outputs: bool | None = None,
    scratch_dir: str | None = None,
    symmetry_correction: Literal["off", "anchor"] = "off",
    ligand_sigma: int | None = None,
    lig_resname: str = "LIG",
    cysbond: str = "auto",
    eq_steps: int | None = None,
    eq_final_steps: int | None = None,
    prod_steps: int | None = None,
    interval_energy: int | None = None,
    vdw_complex_ns: float | None = None,
    eq_prod_steps: int | None = None,
    n_restr_windows: int | None = None,
    n_elec_windows: int | None = None,
    n_vdw_windows: int | None = None,
    n_switches: int = 100,
    switch_steps: int = 250000,
    work_interval: int = 100,
    smoke: bool = False,
    dry_run: bool = False,
    run_pb: bool = True,
    exp_key: str | None = DEFAULT_EXP_KEY,
    workers: int = 1,
    resume: bool = False,
    use_am1bcc: bool = False,
    openff_forcefield: str = "openff-2.3.0.offxml",
    nagl_model: str = "openff-gnn-am1bcc-1.0.0.pt",
    qparams_fn: Callable[[BatchLigandSpec, Path], None] | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Prepare a multi-ligand QABFE (Eq or NEQ-TI) campaign from an SDF or ligand directory."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    prot_path = Path(protein_pdb) if protein_pdb is not None else None
    wat_path = Path(water_pdb) if water_pdb is not None else None
    traj_path = Path(trajectory_path) if trajectory_path is not None else None
    apo_path = Path(apo_ref) if apo_ref is not None else None

    if forcefield is None:
        forcefield = QABFEConfig.__dataclass_fields__["forcefield"].default

    shared_info = _prepare_shared_receptor(
        out_root,
        mode=mode,
        protein_pdb=prot_path,
        water_pdb=wat_path,
        apo_ref=apo_path,
    )
    if traj_path is None and apo_path is not None and apo_path.is_file() and apo_path.suffix.lower() in {".dcd", ".pdb"}:
        traj_path = apo_path

    lig_work_dir = out_root / "_ligands"
    specs = extract_batch_ligands(ligands, lig_work_dir, exp_key=exp_key, resume=resume)

    # Only parameterize ligands not already resumed at setup level
    to_param = [
        spec
        for spec in specs
        if not (resume and _is_ligand_setup_complete(out_root / spec.name))
    ]
    param_errors = parameterize_batch_ligands(
        to_param,
        lig_work_dir,
        workers=max(1, int(workers)),
        resume=resume,
        use_am1bcc=use_am1bcc,
        openff_forcefield=openff_forcefield,
        nagl_model=nagl_model,
        qparams_fn=qparams_fn,
    )

    if center is not None and per_ligand_center:
        raise ValueError("Cannot specify both center/--sphere-center and per_ligand_center=True")
    if membrane and membrane_preset == "off":
        membrane_preset = "on"
    membrane_active = (
        membrane_preset == "on"
        or (membrane_preset == "auto" and mode == "abfe" and prot_path is not None and has_membrane_lipids(prot_path))
    )
    eff_sphere_radius = float(sphere_radius) if sphere_radius is not None else (28.0 if membrane_active else 25.0)
    eff_vdw_complex_ns = vdw_complex_ns if vdw_complex_ns is not None else (0.5 if membrane_active else None)

    config_cls = QNEQABFEConfig if protocol == "neq" else QABFEConfig
    resolved_radius, extra_radius_kw = _resolve_config_radius(
        mode=mode,
        sphere_radius=eff_sphere_radius,
        water_radius=water_radius,
        config_cls=config_cls,
    )

    resolved_center: tuple[float, float, float] | None
    if center is not None:
        resolved_center = tuple(float(v) for v in center)
    elif per_ligand_center:
        logger.warning(
            "per_ligand_center=True enabled: each ligand in the batch will center its sphere on its own COM, "
            "which can vary excluded protein residues and environment net charge across a series."
        )
        resolved_center = None
    else:
        resolved_center = _compute_batch_ligand_centroid(specs)
        if resolved_center is not None:
            logger.info(
                f"Computed shared batch sphere center from {len(specs)} ligand COM(s): "
                f"{[round(v, 3) for v in resolved_center]}"
            )

    def _setup_one(spec: BatchLigandSpec) -> dict[str, Any]:
        lig_dir = out_root / spec.name
        if resume and _is_ligand_setup_complete(lig_dir):
            logger.info(f"[resume] Skipping QABFE setup for {spec.name} ({lig_dir})")
            return {
                "name": spec.name,
                "project_dir": str(lig_dir),
                "status": "resumed",
                "exp_dg_kcal": spec.exp_dg_kcal,
                "ligand_sdf": str(spec.sdf_path),
                "ligand_pdb": str(spec.pdb_path) if spec.pdb_path else None,
                "ligand_lib": str(spec.lib_path) if spec.lib_path else None,
                "ligand_prm": str(spec.prm_path) if spec.prm_path else None,
                "error": None,
            }

        if spec.name in param_errors:
            return {
                "name": spec.name,
                "project_dir": str(lig_dir),
                "status": "failed",
                "exp_dg_kcal": spec.exp_dg_kcal,
                "ligand_sdf": str(spec.sdf_path),
                "ligand_pdb": None,
                "ligand_lib": None,
                "ligand_prm": None,
                "error": param_errors[spec.name],
            }

        try:
            common_kw: dict[str, Any] = {
                "ligand_sdf": spec.sdf_path,
                "ligand_pdb": spec.pdb_path,
                "ligand_lib": spec.lib_path,
                "ligand_prm": spec.prm_path,
                "protein_pdb": prot_path,
                "water_pdb": wat_path,
                "trajectory_path": traj_path,
                "out_dir": lig_dir,
                "mode": mode,
                "forcefield": forcefield,
                "charge_mode": charge_mode,
                "softcore_method": softcore_method,
                "sphere_radius": resolved_radius,
                "center": resolved_center,
                "membrane_slab": tuple(membrane_slab) if membrane_slab is not None else None,
                "env_charge_mode": env_charge_mode,
                "cluster": cluster,
                "q_bin": Path(q_bin) if q_bin is not None else None,
                "membrane_preset": membrane_preset,
                "membrane": membrane,
                "neutralize_sphere": neutralize_sphere,
                "neutralize_protect_radius_A": neutralize_protect_radius_A,
                "coion_env_restraint_k": coion_env_restraint_k,
                "gcmc": bool(gcmc),
                "gcmc_stages": tuple(gcmc_stages),
                "gcmc_radius_A": float(gcmc_radius_A),
                "gcmc_ghost_waters": int(gcmc_ghost_waters),
                "gcmc_interval": int(gcmc_interval),
                "gcmc_trials": int(gcmc_trials),
                "gcmc_adams_b": gcmc_adams_b,
                "gcmc_center": tuple(float(v) for v in gcmc_center) if gcmc_center is not None else None,
                "replicates": replicates,
                "temperature": temperature,
                "timestep": timestep,
                "hmr_mass": hmr_mass,
                "hmr_qatoms": bool(hmr_qatoms),
                "fast_nonbond": fast_nonbond,
                "nb_precision": nb_precision,
                "thermostat": thermostat,
                "tau_t": tau_t,
                "compact_outputs": compact_outputs,
                "scratch_dir": scratch_dir,
                "symmetry_correction": symmetry_correction,
                "ligand_sigma": ligand_sigma,
                "lig_resname": lig_resname,
                "cysbond": cysbond,
                "smoke": smoke,
                "dry_run": dry_run,
                "run_pb": run_pb,
                **extra_radius_kw,
            }
            if apbs_bin is not None:
                common_kw["apbs_bin"] = Path(apbs_bin)

            if protocol == "neq":
                cfg = QNEQABFEConfig(
                    **common_kw,
                    n_switches=n_switches,
                    switch_steps=switch_steps,
                    work_interval=work_interval,
                )
                if eq_steps is not None:
                    cfg.eq_steps = eq_steps
                if eq_final_steps is not None:
                    cfg.eq_final_steps = eq_final_steps
                if eq_prod_steps is not None:
                    cfg.eq_prod_steps = eq_prod_steps
                QNEQABFESetup(cfg).run()
            else:
                cfg = QABFEConfig(
                    **common_kw,
                    foreign_targets=foreign_targets,
                    vdw_complex_ns=eff_vdw_complex_ns,
                    hrex_stages=tuple(hrex_stages),
                    hrex_swap_ps=hrex_swap_ps,
                    hrex_workers=hrex_workers,
                )
                if eq_steps is not None:
                    cfg.eq_steps = eq_steps
                if eq_final_steps is not None:
                    cfg.eq_final_steps = eq_final_steps
                if prod_steps is not None:
                    cfg.prod_steps = prod_steps
                if interval_energy is not None:
                    cfg.interval_energy = int(interval_energy)
                    cfg.auto_scale_energy_interval = False
                if n_restr_windows is not None:
                    cfg.restr_lambdas = _default_windows(n_restr_windows)
                if n_elec_windows is not None:
                    cfg.elec_lambdas = _default_windows(n_elec_windows)
                if n_vdw_windows is not None:
                    cfg.vdw_lambdas = _default_windows(n_vdw_windows)
                QABFESetup(cfg).run()

            return {
                "name": spec.name,
                "project_dir": str(lig_dir),
                "status": "prepared",
                "exp_dg_kcal": spec.exp_dg_kcal,
                "ligand_sdf": str(spec.sdf_path),
                "ligand_pdb": str(spec.pdb_path) if spec.pdb_path else None,
                "ligand_lib": str(spec.lib_path) if spec.lib_path else None,
                "ligand_prm": str(spec.prm_path) if spec.prm_path else None,
                "error": None,
            }
        except Exception as exc:
            if fail_fast:
                raise
            logger.error(f"QABFE setup failed for {spec.name}: {exc}")
            return {
                "name": spec.name,
                "project_dir": str(lig_dir),
                "status": "failed",
                "exp_dg_kcal": spec.exp_dg_kcal,
                "ligand_sdf": str(spec.sdf_path),
                "ligand_pdb": str(spec.pdb_path) if spec.pdb_path else None,
                "ligand_lib": str(spec.lib_path) if spec.lib_path else None,
                "ligand_prm": str(spec.prm_path) if spec.prm_path else None,
                "error": str(exc),
            }

    if workers > 1 and len(specs) > 1:
        with ThreadPoolExecutor(max_workers=min(int(workers), len(specs))) as pool:
            target_records = list(pool.map(_setup_one, specs))
    else:
        target_records = [_setup_one(spec) for spec in specs]

    prepared_dirs = [
        Path(rec["project_dir"])
        for rec in target_records
        if rec["status"] in {"prepared", "resumed"}
    ]
    submit_script = _write_submit_batch_script(out_root, prepared_dirs)

    exp_map = {
        rec["name"]: float(rec["exp_dg_kcal"])
        for rec in target_records
        if rec["exp_dg_kcal"] is not None
    }
    _write_experimental_sidecars(out_root, exp_map)

    neutralization_consistency: dict[str, Any] | None = None
    if mode == "abfe":
        lig_neuts: dict[str, Any] = {}
        for rec in target_records:
            if rec["status"] not in {"prepared", "resumed"}:
                continue
            man_file = Path(rec["project_dir"]) / "run_manifest.json"
            if man_file.is_file():
                try:
                    man_payload = json.loads(man_file.read_text(encoding="utf-8"))
                    neut_meta = man_payload.get("neutralization") or man_payload.get("neutralization_report")
                    if isinstance(neut_meta, dict):
                        lig_neuts[str(rec["name"])] = neut_meta
                except (OSError, ValueError):
                    pass
        if lig_neuts:
            neutralization_consistency = audit_batch_neutralization_consistency(lig_neuts)
            for wmsg in neutralization_consistency["warnings"]:
                logger.warning(wmsg)

    now = _utc_now_iso()
    manifest_path = out_root / BATCH_MANIFEST_NAME
    prev_created = now
    if manifest_path.is_file():
        try:
            prev_created = json.loads(manifest_path.read_text()).get("created_at", now)
        except (OSError, ValueError):
            pass

    n_prepared_only = sum(1 for r in target_records if r["status"] == "prepared")
    n_resumed_only = sum(1 for r in target_records if r["status"] == "resumed")
    batch_manifest: dict[str, Any] = {
        "schema_version": BATCH_SCHEMA_VERSION,
        "created_at": prev_created,
        "updated_at": now,
        "out_dir": str(out_root.resolve()),
        "manifest_path": str(manifest_path),
        "protocol": protocol,
        "mode": mode,
        "forcefield": forcefield,
        "charge_mode": charge_mode,
        "softcore_method": softcore_method,
        "sphere_radius_A": float(resolved_radius),
        "water_radius_A": float(water_radius if water_radius is not None else resolved_radius),
        "sphere_center": list(resolved_center) if resolved_center is not None else None,
        "per_ligand_center": bool(per_ligand_center),
        "membrane_preset": membrane_preset,
        "membrane_preset_active": bool(membrane_active),
        "neutralize_sphere": neutralize_sphere,
        "neutralize_protect_radius_A": float(neutralize_protect_radius_A),
        "neutralization_consistency": neutralization_consistency,
        "coion_env_restraint_k": float(coion_env_restraint_k),
        "hrex_stages": list(hrex_stages),
        "hrex_swap_ps": float(hrex_swap_ps),
        "hrex_workers": hrex_workers,
        "cluster": cluster,
        "replicates": int(replicates),
        "temperature_K": float(temperature),
        "timestep": timestep,
        "hmr_mass": float(hmr_mass),
        "thermostat": thermostat,
        "tau_t": float(tau_t) if tau_t is not None else None,
        "protein_pdb": shared_info["protein_pdb"],
        "water_pdb": shared_info["water_pdb"],
        "shared_apo_ref": shared_info["shared_apo_ref"],
        "ligands_source": str(Path(ligands).resolve()),
        "exp_key": exp_key,
        "submit_script": str(submit_script),
        "n_total": len(target_records),
        "n_prepared": n_prepared_only,
        "n_resumed": n_resumed_only,
        "n_skipped": n_resumed_only,
        "n_failed": sum(1 for r in target_records if r["status"] == "failed"),
        "targets": target_records,
    }
    manifest_path.write_text(json.dumps(batch_manifest, indent=2) + "\n")
    return batch_manifest


def _load_exp_map_for_batch(
    batch_root: Path,
    manifest: Mapping[str, Any] | None,
    exp_data: str | Path | Mapping[str, Any] | None,
) -> dict[str, float]:
    exp_map: dict[str, float] = {}
    if manifest:
        for rec in manifest.get("targets", []):
            if rec.get("name") and rec.get("exp_dg_kcal") is not None:
                exp_map[str(rec["name"])] = float(rec["exp_dg_kcal"])

    if isinstance(exp_data, Mapping):
        for k, v in exp_data.items():
            if isinstance(v, Mapping):
                val = v.get("dg_exp_kcal", v.get("dG_exp_kcal", v.get("dg")))
            else:
                val = v
            if val is not None:
                exp_map[str(k)] = float(val)
        return exp_map

    cand_paths: list[Path] = []
    if exp_data is not None:
        cand_paths.append(Path(exp_data))
    else:
        for fname in ("exp_dg.json", "experimental.json", "experimental.csv", "exp_dg.csv"):
            p = batch_root / fname
            if p.is_file():
                cand_paths.append(p)

    for p in cand_paths:
        if not p.is_file():
            continue
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text())
            if isinstance(data, Mapping):
                exp_map.update(_load_exp_map_for_batch(batch_root, None, data))
        else:
            with p.open(encoding="utf-8", errors="ignore") as fh:
                for row in csv.DictReader(fh):
                    name = (row.get("ligand") or row.get("name") or row.get("id") or "").strip()
                    dg_str = (row.get("dg_exp_kcal") or row.get("dG_exp") or row.get("exp") or "").strip()
                    if name and dg_str:
                        exp_map[name] = float(dg_str)
    return exp_map


def _compute_metrics_point(calc: np.ndarray, exp: np.ndarray) -> dict[str, float]:
    diff = calc - exp
    abs_err = np.abs(diff)
    mue = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff**2)))
    mse = float(np.mean(diff))
    within_1 = float(100.0 * np.mean(abs_err <= 1.0))
    within_2 = float(100.0 * np.mean(abs_err <= 2.0))
    pr = r2 = kt = sr = float("nan")
    if calc.size >= 2 and np.std(calc) > 1e-12 and np.std(exp) > 1e-12:
        pr_val, _ = pearsonr(exp, calc)
        kt_val, _ = kendalltau(exp, calc)
        sr_val, _ = spearmanr(exp, calc)
        pr = float(pr_val)
        r2 = float(pr_val * pr_val)
        kt = float(kt_val)
        sr = float(sr_val)
    return {
        "mue_kcal": mue,
        "rmse_kcal": rmse,
        "mse_kcal": mse,
        "r2": r2,
        "pearson_r": pr,
        "kendall_tau": kt,
        "spearman_rho": sr,
        "pct_within_1kcal": within_1,
        "pct_within_2kcal": within_2,
    }


def _normalize_benchmark_metrics_payload(res: Mapping[str, Any], n_boot: int) -> dict[str, Any]:
    """Flatten Track F2 ``benchmark_metrics.compute_benchmark_metrics`` payloads into batch summary keys."""
    if "metrics" not in res or not isinstance(res["metrics"], Mapping):
        return dict(res)

    inner = res["metrics"]
    key_map = {
        "mue": "mue_kcal",
        "mue_centered": "mue_centered_kcal",
        "rmse": "rmse_kcal",
        "mse": "mse_kcal",
        "r2": "r2",
        "pearson_r": "pearson_r",
        "kendall_tau": "kendall_tau",
        "spearman_rho": "spearman_rho",
        "mcc": "mcc",
        "accuracy": "accuracy",
        "within_1kcal": "pct_within_1kcal",
        "within_2kcal": "pct_within_2kcal",
    }
    out: dict[str, Any] = {
        "n": res.get("n"),
        "n_boot": res.get("n_bootstrap", n_boot),
        "ci95": {},
        "benchmark_metrics": dict(res),
    }
    for extra_k, extra_v in res.items():
        if extra_k not in {"n", "n_bootstrap", "metrics"} and extra_k not in out:
            out[extra_k] = extra_v
    for src_k, dst_k in key_map.items():
        entry = inner.get(src_k)
        if isinstance(entry, Mapping):
            out[dst_k] = entry.get("value")
            lo = entry.get("ci_low")
            hi = entry.get("ci_high")
            out["ci95"][dst_k] = [float(lo), float(hi)] if (lo is not None and hi is not None) else None
    return out


def _compute_batch_benchmark_metrics(
    calc: np.ndarray,
    exp: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimates + 95% bootstrap CIs, delegating to ``QligFEP.benchmark_metrics`` if present."""
    try:
        bm = sys.modules.get("QligFEP.benchmark_metrics")
        if bm is None:
            bm = importlib.import_module("QligFEP.benchmark_metrics")

        cbm = getattr(bm, "compute_benchmark_metrics", None)
        if callable(cbm):
            res = cbm(exp, calc, n_bootstrap=n_boot, seed=seed)
            if isinstance(res, Mapping):
                return _normalize_benchmark_metrics_payload(res, n_boot=n_boot)

        for fn_name in ("compute_regression_metrics", "evaluate_predictions", "bootstrap_benchmark_metrics"):
            fn = getattr(bm, fn_name, None)
            if callable(fn):
                res = fn(exp, calc, n_boot=n_boot, seed=seed)
                if isinstance(res, Mapping):
                    return dict(res)
    except Exception:
        pass

    point = _compute_metrics_point(calc, exp)
    n = int(calc.size)
    ci: dict[str, list[float] | None] = {k: None for k in point}
    if n >= 3 and n_boot > 0:
        rng = np.random.default_rng(int(seed))
        samples: dict[str, list[float]] = {k: [] for k in point}
        for _ in range(int(n_boot)):
            idx = rng.integers(0, n, size=n)
            m = _compute_metrics_point(calc[idx], exp[idx])
            for k, v in m.items():
                if np.isfinite(v):
                    samples[k].append(v)
        for k, vals in samples.items():
            if len(vals) >= 10:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                ci[k] = [float(lo), float(hi)]

    return {
        "n": n,
        "n_boot": int(n_boot),
        **{k: (None if not np.isfinite(v) else v) for k, v in point.items()},
        "ci95": ci,
    }


def _extract_dg_from_result(data: Mapping[str, Any]) -> tuple[float | None, float | None, str]:
    mode = str(data.get("mode", "abfe"))
    key = "dG_hyd_kcal" if mode == "hydration" else "dG_bind_kcal"
    dg = data.get(key)
    if dg is None:
        dg = data.get("dG_bind_kcal") if "dG_bind_kcal" in data else data.get("dG_hyd_kcal")
    sem = data.get("sem_kcal")
    if sem is None:
        sem = data.get("dG_bind_sem_kcal")
    if sem is None:
        sem = data.get("dG_bind_err_kcal")
    return (float(dg) if dg is not None else None), (float(sem) if sem is not None else None), mode


def analyze_qabfe_batch(
    batch_dir: str | Path,
    *,
    protocol: Literal["eq", "neq"] | None = None,
    temperature: float | None = None,
    skip: int = 0,
    stride: int = 1,
    n_boot: int = 200,
    n_bench_boot: int = 1000,
    seed: int = 42,
    symmetry_correction: Literal["off", "anchor"] | None = None,
    ligand_sigma: int | None = None,
    exp_data: str | Path | Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
    recompute: bool = False,
) -> dict[str, Any]:
    """Aggregate finished QABFE batch projects and write ``abfe_benchmark_summary.{csv,json}``.

    Protocol, mode and temperature are resolved per ligand from its ``run_manifest.json``
    (``protocol``/``temperature`` are optional overrides; a conflict marks that ligand
    ``failed`` with the reason). A ligand is ``complete`` only when its analysis
    publishes a final total for a complete thermodynamic cycle; incomplete ligands keep
    ``dg_calc_kcal = None`` and are excluded from benchmark metrics.
    """
    root = Path(batch_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {root}")

    manifest_path = root / BATCH_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    default_proto = protocol or (manifest.get("protocol") if manifest else None)
    exp_map = _load_exp_map_for_batch(root, manifest, exp_data)

    candidate_dirs: list[Path] = []
    seen: set[Path] = set()
    if manifest:
        for rec in manifest.get("targets", []):
            p = Path(rec.get("project_dir") or (root / rec["name"]))
            if not p.is_dir():
                p = root / rec["name"]
            if p.is_dir() and p not in seen:
                seen.add(p)
                candidate_dirs.append(p)
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")) or child in seen:
            continue
        if (
            (child / "run_manifest.json").is_file()
            or (child / "abfe_results.json").is_file()
            or (child / "neq_abfe_results.json").is_file()
            or (child / "water").is_dir()
            or (child / "complex").is_dir()
        ):
            seen.add(child)
            candidate_dirs.append(child)

    rows: list[dict[str, Any]] = []
    for cdir in candidate_dirs:
        name = cdir.name
        run_manifest = None
        if (cdir / "run_manifest.json").is_file():
            try:
                run_manifest = json.loads((cdir / "run_manifest.json").read_text())
            except (OSError, ValueError):
                run_manifest = None

        lig_proto: str | None = None
        ctx: dict[str, Any] | None = None
        status = "incomplete"
        err_msg: str | None = None
        try:
            ctx = resolve_qabfe_analysis_context(cdir, protocol=protocol, temperature=temperature)
            lig_proto = ctx["protocol"]
            if protocol is None and ctx["protocol_source"] in {"tree", "default"} and default_proto:
                lig_proto = str(default_proto)
        except QABFEAnalysisContextError as exc:
            status = "failed"
            err_msg = str(exc)
        if lig_proto is None:
            lig_proto = protocol or (run_manifest or {}).get("protocol") or default_proto or (
                "neq" if (cdir / "neq_abfe_results.json").is_file() else "eq"
            )

        res_file = cdir / ("neq_abfe_results.json" if lig_proto == "neq" else "abfe_results.json")
        res_data: dict[str, Any] | None = None

        if ctx is not None:
            need_compute = (
                recompute or symmetry_correction is not None or ligand_sigma is not None or not res_file.is_file()
            )
            if not need_compute and res_file.is_file():
                try:
                    cached = json.loads(res_file.read_text())
                except (OSError, ValueError) as exc:
                    err_msg = str(exc)
                    need_compute = True
                else:
                    cached_t = cached.get("temperature_K")
                    if cached_t is not None and abs(float(cached_t) - float(ctx["temperature_K"])) > 0.01:
                        need_compute = True  # stale result at another temperature
                    else:
                        res_data = cached
                        if lig_proto == "neq" and (
                            "legs" in res_data
                            or (ctx["mode_source"] == "manifest" and res_data.get("mode") and res_data.get("mode") != ctx["mode"])
                        ):
                            res_data = enforce_neq_cycle_completeness(res_data, ctx)

            if res_data is None and need_compute:
                try:
                    if lig_proto == "neq":
                        res_data = analyze_neq_abfe(
                            cdir,
                            temperature=ctx["temperature_K"],
                            n_boot=n_boot,
                            seed=seed,
                            symmetry_correction=symmetry_correction,
                            ligand_sigma=ligand_sigma,
                        )
                        res_data = enforce_neq_cycle_completeness(res_data, ctx, output_dir=cdir)
                    else:
                        res_data = analyze_abfe(
                            cdir,
                            temperature=ctx["temperature_K"],
                            skip=skip,
                            stride=stride,
                            symmetry_correction=symmetry_correction,
                            ligand_sigma=ligand_sigma,
                        )
                    err_msg = None
                except FileNotFoundError:
                    # No analyzable outputs yet; never resurrect an older result file as complete.
                    status = "incomplete"
                except Exception as exc:
                    status = "failed"
                    err_msg = str(exc)

            if res_data is not None:
                status = "complete" if result_is_publishable(res_data) else "incomplete"

        dg_calc = sem_calc = None
        mode = (ctx or {}).get("mode") or (run_manifest or {}).get("mode", "abfe")
        qc_flags: list[str] = []
        dg_sym = dg_charge = dg_restr_bulk = None
        if res_data is not None:
            dg_calc, sem_calc, mode = _extract_dg_from_result(res_data)
            qc_flags = list(res_data.get("qc_flags", []))
            dg_sym = res_data.get("dg_sym_kcal")
            dg_charge = res_data.get("dg_charge_kcal")
            dg_restr_bulk = res_data.get("dg_restr_on_bulk_kcal")
        if status != "complete":
            # Incomplete totals are never exported, ranked or correlated.
            dg_calc = sem_calc = None

        dg_exp = exp_map.get(name)
        residual = (float(dg_calc) - float(dg_exp)) if (dg_calc is not None and dg_exp is not None) else None
        rows.append(
            {
                "name": name,
                "protocol": lig_proto,
                "mode": mode,
                "status": status,
                "dg_calc_kcal": dg_calc,
                "sem_kcal": sem_calc,
                "dg_exp_kcal": dg_exp,
                "residual_kcal": residual,
                "abs_error_kcal": abs(residual) if residual is not None else None,
                "dg_restr_on_bulk_kcal": dg_restr_bulk,
                "dg_sym_kcal": dg_sym,
                "dg_charge_kcal": dg_charge,
                "qc_flags": ";".join(qc_flags) if qc_flags else ("PASS" if status == "complete" else status.upper()),
                "error": err_msg or "",
                "project_dir": str(cdir),
            }
        )

    paired = [r for r in rows if r["status"] == "complete" and r["dg_calc_kcal"] is not None and r["dg_exp_kcal"] is not None]
    if paired:
        calc_arr = np.asarray([float(r["dg_calc_kcal"]) for r in paired], dtype=float)
        exp_arr = np.asarray([float(r["dg_exp_kcal"]) for r in paired], dtype=float)
        metrics = _compute_batch_benchmark_metrics(calc_arr, exp_arr, n_boot=n_bench_boot, seed=seed)
    else:
        metrics = {"n": 0, "n_boot": int(n_bench_boot), "mue_kcal": None, "rmse_kcal": None, "ci95": {}}

    out_root = Path(output_dir) if output_dir is not None else root
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "abfe_benchmark_summary.csv"
    json_path = out_root / "abfe_benchmark_summary.json"

    fieldnames = [
        "name",
        "protocol",
        "mode",
        "status",
        "dg_calc_kcal",
        "sem_kcal",
        "dg_exp_kcal",
        "residual_kcal",
        "abs_error_kcal",
        "dg_restr_on_bulk_kcal",
        "dg_sym_kcal",
        "dg_charge_kcal",
        "qc_flags",
        "error",
        "project_dir",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"QABFE Batch Summary ({root})",
        f"Targets: {len(rows)} total | {sum(1 for r in rows if r['status'] == 'complete')} complete | {len(paired)} with exp",
        "-" * 72,
    ]
    for r in rows:
        calc_s = f"{r['dg_calc_kcal']:+8.3f}" if r["dg_calc_kcal"] is not None else "     N/A"
        sem_s = f"{r['sem_kcal']:.3f}" if r["sem_kcal"] is not None else " N/A "
        exp_s = f"{r['dg_exp_kcal']:+8.3f}" if r["dg_exp_kcal"] is not None else "     N/A"
        lines.append(f"  {r['name']:<20s} calc={calc_s} +/- {sem_s}  exp={exp_s}  [{r['status']}]")
    if paired:
        lines.append("-" * 72)
        lines.append(
            f"  MUE={metrics.get('mue_kcal'):.3f}  RMSE={metrics.get('rmse_kcal'):.3f}  "
            f"tau={metrics.get('kendall_tau') if metrics.get('kendall_tau') is not None else float('nan'):.3f}  "
            f"r={metrics.get('pearson_r') if metrics.get('pearson_r') is not None else float('nan'):.3f}"
        )
    formatted_summary = "\n".join(lines)

    resolved_proto = default_proto
    if resolved_proto is None and rows:
        protos = {str(r["protocol"]) for r in rows if r.get("protocol")}
        resolved_proto = next(iter(protos)) if len(protos) == 1 else "mixed"

    payload = {
        "schema_version": BATCH_SCHEMA_VERSION,
        "batch_dir": str(root.resolve()),
        "protocol": resolved_proto,
        "n_total": len(rows),
        "n_complete": sum(1 for r in rows if r["status"] == "complete"),
        "n_incomplete": sum(1 for r in rows if r["status"] == "incomplete"),
        "n_failed": sum(1 for r in rows if r["status"] == "failed"),
        "n_with_exp": len(paired),
        "metrics": metrics,
        "targets": rows,
        "summary_csv": str(csv_path),
        "formatted_summary": formatted_summary,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload
