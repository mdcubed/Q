"""Pure-Python service adapter for automated membrane / GPCR preparation (Track F1).

Wraps ``QligFEP.pipeline.membrane_prep`` (OpenMM + Lipid21 bilayer builder and
PyMemDyn ``MDoutput.tgz`` importer) lazily with clean dry-run plan generation
and Stage 1 fallbacks when F1 is not yet merged.

Zero top-level ``dash`` imports.
"""

from __future__ import annotations

import importlib
import inspect
import json
import shlex
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

MEMBRANE_BACKENDS: Tuple[str, ...] = ("openmm", "pymemdyn")
MEMBRANE_WATER_MODELS: Tuple[str, ...] = ("TIP3P", "OPC3")
MEMBRANE_DEFAULT_WATER_MODEL: str = "TIP3P"
MEMBRANE_DEFAULT_LIPID: str = "POPC"
MEMBRANE_DEFAULT_IONIC_STRENGTH: float = 0.15
MEMBRANE_DEFAULT_EQUIL_NS: float = 5.0
MEMBRANE_DEFAULT_PADDING_NM: float = 1.0


def _load_membrane_prep_module() -> Optional[Any]:
    """Lazily import ``QligFEP.pipeline.membrane_prep`` if available."""
    try:
        return importlib.import_module("QligFEP.pipeline.membrane_prep")
    except ImportError:
        return None


def is_membrane_prep_available() -> bool:
    """Return True when ``QligFEP.pipeline.membrane_prep`` is importable."""
    return _load_membrane_prep_module() is not None


def get_membrane_water_models() -> Tuple[str, ...]:
    """Return supported water models for membrane preparation (FF-ready helper)."""
    mod = _load_membrane_prep_module()
    if mod is not None:
        models = getattr(mod, "SUPPORTED_WATER_MODELS", None) or getattr(mod, "WATER_MODELS", None)
        if models:
            return tuple(str(m) for m in models)
    return MEMBRANE_WATER_MODELS


def _call_with_accepted_kwargs(fn: Any, candidate_kwargs: Mapping[str, Any]) -> Any:
    """Invoke ``fn`` passing only parameters accepted by its signature (duck-typed F1 bridge)."""
    sig = inspect.signature(fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(**dict(candidate_kwargs))
    filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters and v is not None}
    return fn(**filtered)


def build_membrane_prep_plan(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate inputs and construct a dry-run / CLI plan for ``qmem_prep``."""
    backend = str(params.get("backend") or "openmm").strip().lower()
    if backend not in MEMBRANE_BACKENDS:
        backend = "openmm"

    input_path_raw = str(
        params.get("input_path")
        or params.get("protein_pdb")
        or params.get("pymemdyn_source")
        or ""
    ).strip()
    out_dir_raw = str(params.get("out_dir") or "./membrane_prep").strip() or "./membrane_prep"
    water_model = str(params.get("water_model") or MEMBRANE_DEFAULT_WATER_MODEL).strip().upper()
    valid_waters = tuple(w.upper() for w in get_membrane_water_models())
    if water_model not in valid_waters:
        water_model = valid_waters[0] if valid_waters else MEMBRANE_DEFAULT_WATER_MODEL

    lipid = str(params.get("lipid") or MEMBRANE_DEFAULT_LIPID).strip().upper()
    try:
        ionic_strength = float(
            params.get("ionic_strength")
            if params.get("ionic_strength") not in (None, "")
            else MEMBRANE_DEFAULT_IONIC_STRENGTH
        )
    except (TypeError, ValueError):
        ionic_strength = MEMBRANE_DEFAULT_IONIC_STRENGTH
    try:
        equil_ns = float(
            params.get("equil_ns")
            if params.get("equil_ns") not in (None, "")
            else MEMBRANE_DEFAULT_EQUIL_NS
        )
    except (TypeError, ValueError):
        equil_ns = MEMBRANE_DEFAULT_EQUIL_NS
    try:
        padding_nm = float(
            params.get("padding_nm")
            if params.get("padding_nm") not in (None, "")
            else MEMBRANE_DEFAULT_PADDING_NM
        )
    except (TypeError, ValueError):
        padding_nm = MEMBRANE_DEFAULT_PADDING_NM

    write_slurm = bool(params.get("write_slurm", False))

    errors: List[str] = []
    warnings: List[str] = []
    if not input_path_raw:
        errors.append(
            "Provide a receptor PDB path (OpenMM) or a PyMemDyn MDoutput.tgz / directory."
        )
    elif not Path(input_path_raw).expanduser().exists():
        warnings.append(f"Input path does not exist locally yet: {input_path_raw}")

    if ionic_strength < 0.0:
        errors.append("NaCl ionic strength must be >= 0.0 M.")
    if equil_ns < 0.0:
        errors.append("Equilibration duration (ns) must be >= 0.0.")

    out_dir = Path(out_dir_raw)
    ready_pdb = out_dir / ("system_membrane.pdb" if backend == "openmm" else "pymemdyn_system.pdb")
    metadata_json = out_dir / "membrane_prep_metadata.json"
    slurm_script = out_dir / "qmem_prep.slurm" if write_slurm else None

    cli_tokens: List[str] = ["qmem_prep", "--backend", backend]
    if backend == "openmm":
        cli_tokens += [
            "--protein",
            input_path_raw or "<receptor.pdb>",
            "--water-model",
            water_model,
            "--ionic-strength",
            f"{ionic_strength:g}",
            "--lipid",
            lipid,
            "--padding-nm",
            f"{padding_nm:g}",
            "--equil-ns",
            f"{equil_ns:g}",
        ]
    else:
        cli_tokens += ["--pymemdyn-input", input_path_raw or "<MDoutput.tgz>"]

    cli_tokens += ["--out", str(out_dir)]
    if write_slurm:
        cli_tokens.append("--write-slurm")

    backend_available = is_membrane_prep_available()
    if not backend_available:
        warnings.append(
            "QligFEP.pipeline.membrane_prep (Track F1) is not merged in this environment; "
            "dry-run plan and CLI preview generated."
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "backend": backend,
        "backend_available": backend_available,
        "input_path": input_path_raw,
        "out_dir": str(out_dir),
        "water_model": water_model,
        "lipid": lipid,
        "ionic_strength": ionic_strength,
        "padding_nm": padding_nm,
        "equil_ns": equil_ns,
        "write_slurm": write_slurm,
        "ready_pdb": str(ready_pdb),
        "metadata_json": str(metadata_json),
        "slurm_script": str(slurm_script) if slurm_script else None,
        "cli_tokens": cli_tokens,
        "cli_command": " ".join(shlex.quote(tok) for tok in cli_tokens),
    }


def _write_membrane_dry_run_artifacts(plan: Mapping[str, Any]) -> None:
    """Write optional SLURM script and plan metadata when running a dry-run plan."""
    out_dir = Path(str(plan["out_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(str(plan["metadata_json"]))
    meta_payload = {
        "backend": plan["backend"],
        "input_path": plan["input_path"],
        "water_model": plan["water_model"],
        "lipid": plan["lipid"],
        "ionic_strength": plan["ionic_strength"],
        "equil_ns": plan["equil_ns"],
        "ready_pdb": plan["ready_pdb"],
        "cli_command": plan["cli_command"],
        "dry_run": True,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    slurm_path = plan.get("slurm_script")
    if slurm_path:
        Path(str(slurm_path)).write_text(
            "#!/bin/bash\n"
            "#SBATCH --job-name=qmem_prep\n"
            "#SBATCH --time=04:00:00\n"
            "#SBATCH --cpus-per-task=4\n"
            "#SBATCH --mem=16G\n"
            "set -euo pipefail\n"
            f"{plan['cli_command']}\n",
            encoding="utf-8",
        )


def run_membrane_prep_service(
    params: Mapping[str, Any],
    *,
    dry_run: bool = False,
    runner: Any = None,
) -> Dict[str, Any]:
    """Execute or plan membrane prep via ``QligFEP.pipeline.membrane_prep`` or dry-run fallback."""
    plan = build_membrane_prep_plan(params)
    if not plan["ok"]:
        return {
            **plan,
            "executed": False,
            "job_id": None,
            "message": "; ".join(plan["errors"]),
        }

    mod = _load_membrane_prep_module()
    if dry_run or mod is None:
        _write_membrane_dry_run_artifacts(plan)
        msg = (
            f"Dry-run membrane prep plan ready ({plan['backend']}); "
            f"target PDB: {plan['ready_pdb']}"
        )
        if mod is None:
            msg += " (Track F1 membrane_prep not merged yet — CLI plan & metadata saved)."
        return {
            **plan,
            "executed": False,
            "job_id": None,
            "message": msg,
        }

    def _invoke() -> Dict[str, Any]:
        out_dir = Path(str(plan["out_dir"]))
        out_dir.mkdir(parents=True, exist_ok=True)
        backend = plan["backend"]
        inp = Path(str(plan["input_path"])).expanduser()
        common_kwargs: Dict[str, Any] = {
            "backend": backend,
            "protein_pdb": inp,
            "pdb_path": inp,
            "input_path": inp,
            "archive_or_dir": inp,
            "pymemdyn_path": inp,
            "out_dir": out_dir,
            "output_dir": out_dir,
            "water_model": plan["water_model"],
            "ionic_strength": plan["ionic_strength"],
            "lipid": plan["lipid"],
            "padding_nm": plan["padding_nm"],
            "equil_ns": plan["equil_ns"],
            "write_slurm": plan["write_slurm"],
        }
        cfg_cls = getattr(mod, "MembranePrepConfig", None)
        if cfg_cls is not None:
            cfg_kwargs: Dict[str, Any] = {
                "out_dir": out_dir,
                "backend": backend,
                "water_model": plan["water_model"],
                "ionic_strength": plan["ionic_strength"],
                "lipid": plan["lipid"],
                "padding_nm": plan["padding_nm"],
                "equil_ns": plan["equil_ns"],
                "write_slurm": plan["write_slurm"],
            }
            if backend == "pymemdyn":
                cfg_kwargs["pymemdyn_input"] = inp
            else:
                cfg_kwargs["protein_pdb"] = inp
            cfg = cfg_cls(**cfg_kwargs)
            fn = getattr(mod, "run_membrane_prep", None)
            if fn is None:
                fn = getattr(mod, "import_pymemdyn" if backend == "pymemdyn" else "prepare_membrane_openmm", None)
            if fn is None:
                raise RuntimeError("QligFEP.pipeline.membrane_prep exposes no supported entrypoint")
            res = fn(cfg)
        else:
            fn = None
            if backend == "pymemdyn":
                fn = getattr(mod, "import_pymemdyn", None) or getattr(mod, "run_membrane_prep", None)
            else:
                fn = getattr(mod, "run_membrane_prep", None) or getattr(mod, "prepare_membrane_openmm", None)
            if fn is None:
                raise RuntimeError("QligFEP.pipeline.membrane_prep exposes no supported entrypoint")
            res = _call_with_accepted_kwargs(fn, common_kwargs)
        ready_pdb = plan["ready_pdb"]
        meta_json = plan["metadata_json"]
        if isinstance(res, Mapping):
            ready_pdb = str(
                res.get("pdb_path")
                or res.get("ready_pdb")
                or res.get("output_pdb")
                or ready_pdb
            )
            meta_json = str(res.get("metadata_json") or res.get("metadata_path") or meta_json)
        elif isinstance(res, (str, Path)):
            ready_pdb = str(res)
        return {
            **plan,
            "ready_pdb": ready_pdb,
            "metadata_json": meta_json,
            "executed": True,
            "result": dict(res) if isinstance(res, Mapping) else {"output": str(res)},
            "message": f"Membrane prep complete ({backend}): {ready_pdb}",
        }

    if runner is not None and hasattr(runner, "submit"):
        job_id = runner.submit(f"Membrane prep ({plan['backend']})", lambda _cb=None: _invoke())
        return {
            **plan,
            "executed": False,
            "job_id": job_id,
            "message": f"Submitted membrane prep job {job_id} ({plan['backend']}).",
        }

    return _invoke()


__all__ = [
    "MEMBRANE_BACKENDS",
    "MEMBRANE_DEFAULT_EQUIL_NS",
    "MEMBRANE_DEFAULT_IONIC_STRENGTH",
    "MEMBRANE_DEFAULT_LIPID",
    "MEMBRANE_DEFAULT_PADDING_NM",
    "MEMBRANE_DEFAULT_WATER_MODEL",
    "MEMBRANE_WATER_MODELS",
    "build_membrane_prep_plan",
    "get_membrane_water_models",
    "is_membrane_prep_available",
    "run_membrane_prep_service",
]
