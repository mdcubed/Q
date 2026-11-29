"""Unified ``qfep_project.json`` manifest I/O and CLI project auto-discovery.

Supports all three Q-FEP workflows without raising uncaught exceptions on partial,
empty, or still-running directories:

- **QligFEP** (``1.water`` / ``2.protein`` + mapping JSON, Eq and ``--neq``).
- **QresFEP** (``protein`` / ``tripeptide`` + ``FEP_<WT><POS><MUT>``).
- **QABFE** (single ``run_manifest.json`` / ``abfe_results.json`` / ``water`` + ``complex``
  stages, OR a multi-ligand batch parent directory containing multiple ABFE projects).
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

QFEP_PROJECT_SCHEMA = "qfep_project/v1"
PROJECT_MANIFEST_NAME = "qfep_project.json"

_RESFEP_DIR_RE = re.compile(r"^FEP_([A-Z]{3})(\d+)([A-Z]{3})$")
_QABFE_STAGE_NAMES = ("1.elec", "2.vdw", "1.restr", "3.vdw")
_QABFE_NEQ_STAGES = (
    "water_coupled_eq",
    "water_decoupled_eq",
    "holo_eq",
    "decoupled_eq",
    "forward",
    "reverse",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_read_json(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Read a JSON object safely without raising on missing or corrupt files."""
    if not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError, TypeError) as exc:
        return None, f"Failed to parse {path.name}: {exc}"
    if not isinstance(data, dict):
        return None, f"Expected JSON object in {path.name}, got {type(data).__name__}"
    return data, None


def _json_sanitize(obj: Any) -> Any:
    """Convert ``Path`` and numpy-like values into JSON-serializable built-ins."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def load_project_manifest(path_or_dir: Union[Path, str]) -> Optional[Dict[str, Any]]:
    """Load ``qfep_project.json`` from a file path or project directory, or ``None``."""
    p = Path(path_or_dir)
    manifest_path = p / PROJECT_MANIFEST_NAME if p.is_dir() else p
    data, _ = _safe_read_json(manifest_path)
    return data


def save_project_manifest(
    project_dir: Union[Path, str],
    manifest: Dict[str, Any],
    *,
    filename: str = PROJECT_MANIFEST_NAME,
) -> Path:
    """Write ``qfep_project.json`` to ``project_dir`` and return the written path."""
    root = Path(project_dir)
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / filename
    payload = _json_sanitize(dict(manifest))
    now = _utc_now_iso()
    payload.setdefault("schema_version", QFEP_PROJECT_SCHEMA)
    payload.setdefault("root", str(root.resolve()))
    payload.setdefault("created_at", now)
    payload["updated_at"] = now
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def _find_mapping_jsons(root: Path) -> List[str]:
    """Return candidate QligFEP mapping JSON paths (excluding ``qfep_project.json`` / ``*_ddG.json``)."""
    candidates = []  # type: List[str]
    for p in sorted(root.glob("*.json")):
        if p.name in {PROJECT_MANIFEST_NAME, "run_manifest.json", "boresch_params.json", "abfe_results.json"}:
            continue
        if p.name.endswith("_ddG.json"):
            continue
        data, _ = _safe_read_json(p)
        if data is not None and ("edges" in data or "nodes" in data or "ligands" in data):
            candidates.append(str(p))
    return candidates


def _discover_qligfep(root: Path) -> Dict[str, Any]:
    """Inspect a ``1.water`` / ``2.protein`` QligFEP directory tree."""
    water_dir = root / "1.water"
    protein_dir = root / "2.protein"
    legs_present = [name for name, d in (("1.water", water_dir), ("2.protein", protein_dir)) if d.is_dir()]

    edge_map = {}  # type: Dict[str, Dict[str, Any]]
    is_neq = False
    temperatures = set()  # type: Set[str]

    for leg_name in legs_present:
        leg_dir = root / leg_name
        for edge_dir in sorted(leg_dir.glob("FEP_*")):
            if not edge_dir.is_dir():
                continue
            entry = edge_map.setdefault(
                edge_dir.name,
                {"name": edge_dir.name, "legs": [], "n_replicates": {}},
            )
            entry["legs"].append(leg_name)
            entry[leg_name] = str(edge_dir)

            if (
                (edge_dir / "inputfiles" / "run_neq.sh").exists()
                or any(edge_dir.glob("**/neq_*.log"))
            ):
                is_neq = True

            rep_count = 0
            fep_stages = sorted(p for p in edge_dir.glob("FEP[0-9]*") if p.is_dir())
            if fep_stages:
                tdirs = sorted(p for p in fep_stages[0].iterdir() if p.is_dir())
            else:
                tdirs = sorted(p for p in edge_dir.iterdir() if p.is_dir() and p.name.isdigit())
            for tdir in tdirs:
                temperatures.add(tdir.name)
                rep_count = max(
                    rep_count,
                    sum(1 for r in tdir.iterdir() if r.is_dir() and r.name.isdigit()),
                )
            entry["n_replicates"][leg_name] = rep_count

    mapping_jsons = _find_mapping_jsons(root)
    ddg_jsons = [str(p) for p in sorted(root.glob("*_ddG.json")) if p.is_file()]
    partial = len(legs_present) < 2 or any(len(v["legs"]) < 2 for v in edge_map.values())

    return {
        "workflow": "qligfep",
        "protocol": "neq" if is_neq else "eq",
        "partial": partial,
        "legs_present": legs_present,
        "missing_legs": [leg for leg in ("1.water", "2.protein") if leg not in legs_present],
        "mapping_jsons": mapping_jsons,
        "ddg_jsons": ddg_jsons,
        "temperatures": sorted(temperatures),
        "edges": list(edge_map.values()),
    }


def _discover_qresfep(root: Path) -> Dict[str, Any]:
    """Inspect a ``protein`` / ``tripeptide`` (or ``holo`` / ``apo``) QresFEP tree."""
    protein_dir = root / "protein"
    tripeptide_dir = root / "tripeptide"
    holo_dir = root / "holo"
    apo_dir = root / "apo"
    legs_present = [
        name
        for name, d in (
            ("protein", protein_dir),
            ("tripeptide", tripeptide_dir),
            ("holo", holo_dir),
            ("apo", apo_dir),
        )
        if d.is_dir()
    ]

    mutations = {}  # type: Dict[str, Dict[str, Any]]
    temperatures = set()  # type: Set[str]

    for leg_name in legs_present:
        leg_dir = root / leg_name
        for fep_dir in sorted(leg_dir.glob("FEP_*")):
            if not fep_dir.is_dir():
                continue
            m = _RESFEP_DIR_RE.match(fep_dir.name)
            mut_name = (
                f"{m.group(1)}{m.group(2)}{m.group(3)}"
                if m
                else (fep_dir.name[4:] if fep_dir.name.startswith("FEP_") else fep_dir.name)
            )
            rec = mutations.setdefault(
                mut_name,
                {
                    "mutation": mut_name,
                    "wild_type": m.group(1) if m else "",
                    "position": int(m.group(2)) if m else None,
                    "mutant": m.group(3) if m else "",
                    "legs": [],
                    "stages": {},
                },
            )
            rec["legs"].append(leg_name)
            rec[leg_name] = str(fep_dir)

            stages = [s.name for s in sorted(fep_dir.glob("FEP[12]")) if s.is_dir()]
            rec["stages"][leg_name] = stages
            if stages:
                first_stage = fep_dir / stages[0]
                for tdir in first_stage.iterdir():
                    if tdir.is_dir():
                        temperatures.add(tdir.name)

    partial = len(legs_present) < 2 or any(len(v["legs"]) < 2 for v in mutations.values())
    return {
        "workflow": "qresfep",
        "protocol": "eq",
        "partial": partial,
        "legs_present": legs_present,
        "missing_legs": [leg for leg in ("protein", "tripeptide") if leg not in legs_present],
        "temperatures": sorted(temperatures),
        "mutations": sorted(
            mutations.values(),
            key=lambda x: (x["position"] is None, x["position"] or 0, x["mutation"]),
        ),
    }


def _looks_like_qabfe_single(directory: Path) -> bool:
    """Return True if ``directory`` directly houses a single QABFE calculation."""
    if (directory / "run_manifest.json").is_file() or (directory / "abfe_results.json").is_file():
        return True
    for leg in ("water", "complex"):
        leg_dir = directory / leg
        if leg_dir.is_dir() and any(
            (leg_dir / stage).is_dir() for stage in (*_QABFE_STAGE_NAMES, *_QABFE_NEQ_STAGES)
        ):
            return True
    return False


def _discover_qabfe_single(root: Path) -> Dict[str, Any]:
    """Inspect a single QABFE directory (eq or neq, abfe or hydration)."""
    warnings = []  # type: List[str]
    manifest, err_m = _safe_read_json(root / "run_manifest.json")
    if err_m:
        warnings.append(err_m)
    results, err_r = _safe_read_json(root / "abfe_results.json")
    if err_r:
        warnings.append(err_r)

    stages_found = []  # type: List[str]
    is_neq = False
    for leg in ("water", "complex"):
        leg_dir = root / leg
        if not leg_dir.is_dir():
            continue
        for child in sorted(p for p in leg_dir.iterdir() if p.is_dir()):
            if child.name in _QABFE_STAGE_NAMES or child.name in _QABFE_NEQ_STAGES:
                stages_found.append(f"{leg}/{child.name}")
                if child.name in _QABFE_NEQ_STAGES:
                    is_neq = True

    mode = None
    if manifest:
        mode = manifest.get("mode") or manifest.get("config", {}).get("mode")
        if manifest.get("protocol") == "neq" or manifest.get("config", {}).get("protocol") == "neq":
            is_neq = True
    elif results:
        mode = results.get("mode")

    if mode is None:
        has_complex = any(s.startswith("complex/") for s in stages_found) or (root / "complex").is_dir()
        mode = "abfe" if has_complex else "hydration"

    expected_count = 2 if mode == "hydration" else (4 if is_neq else 5)
    partial = len(stages_found) < expected_count and results is None

    return {
        "workflow": "qabfe",
        "protocol": "neq" if is_neq else "eq",
        "mode": mode,
        "partial": partial,
        "stages_present": stages_found,
        "has_run_manifest": manifest is not None,
        "has_abfe_results": results is not None,
        "has_boresch_params": (root / "boresch_params.json").is_file(),
        "warnings": warnings,
    }


def discover_project(root_dir: Union[Path, str]) -> Dict[str, Any]:
    """Auto-discover QligFEP, QresFEP, or QABFE project layout from a directory path.

    Safely handles missing, partial, or unrecognized directories without raising uncaught
    exceptions; returns diagnostic ``warnings`` instead and populates ``resolved_root`` when
    descending into canonical layout subdirectories (e.g. ``4_fep/`` or ``legs/``).
    """
    root = Path(root_dir)
    base = {
        "schema_version": QFEP_PROJECT_SCHEMA,
        "name": root.name,
        "root": str(root),
        "resolved_root": str(root),
        "exists": root.is_dir(),
        "workflow": "unknown",
        "protocol": None,
        "partial": False,
        "warnings": [],
    }  # type: Dict[str, Any]
    if not root.is_dir():
        base["warnings"].append(f"Directory does not exist: {root}")
        return base

    manifest, err = _safe_read_json(root / PROJECT_MANIFEST_NAME)
    if err:
        base["warnings"].append(err)

    has_qligfep = (root / "1.water").is_dir() or (root / "2.protein").is_dir()
    sub_4fep = root / "4_fep"
    has_4fep_qligfep = (
        sub_4fep.is_dir() and ((sub_4fep / "1.water").is_dir() or (sub_4fep / "2.protein").is_dir())
    )
    has_qresfep = (
        (root / "protein").is_dir()
        or (root / "tripeptide").is_dir()
        or (root / "holo").is_dir()
        or (root / "apo").is_dir()
    )
    sub_legs = root / "legs"
    has_legs_qresfep = sub_legs.is_dir() and any(
        (sub_legs / leg).is_dir() for leg in ("protein", "tripeptide", "holo", "apo")
    )
    has_qabfe_single = _looks_like_qabfe_single(root)

    if has_qligfep:
        info = _discover_qligfep(root)
    elif has_4fep_qligfep:
        info = _discover_qligfep(sub_4fep)
        base["resolved_root"] = str(sub_4fep)
    elif has_qresfep:
        info = _discover_qresfep(root)
    elif has_legs_qresfep:
        info = _discover_qresfep(sub_legs)
        base["resolved_root"] = str(sub_legs)
    elif has_qabfe_single:
        info = _discover_qabfe_single(root)
    else:
        # Check for batch multi-ligand QABFE parent directory (1 level deep)
        sub_targets = []
        for child in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if _looks_like_qabfe_single(child):
                sub_info = _discover_qabfe_single(child)
                sub_targets.append({"name": child.name, "root": str(child), **sub_info})
        if len(sub_targets) >= 2:
            info = {
                "workflow": "qabfe_batch",
                "protocol": (
                    "neq"
                    if any(t.get("protocol") == "neq" for t in sub_targets)
                    else "eq"
                ),
                "partial": any(t.get("partial") for t in sub_targets),
                "targets": sub_targets,
                "warnings": [w for t in sub_targets for w in t.get("warnings", [])],
            }
        elif len(sub_targets) == 1:
            single = sub_targets[0]
            info = {k: v for k, v in single.items() if k not in {"name", "root"}}
            base["resolved_root"] = str(single["root"])
        else:
            info = {}
            if manifest and manifest.get("workflow"):
                base["workflow"] = str(manifest["workflow"])
                base["protocol"] = manifest.get("protocol")
                base["partial"] = True
            base["warnings"].append(f"No recognized QligFEP, QresFEP, or QABFE layout under {root}")

    warnings = list(base["warnings"]) + list(info.pop("warnings", []))
    merged = {**base, **info, "warnings": warnings}
    if manifest is not None:
        merged["manifest"] = manifest
    return merged


def load_or_discover_project(
    root_dir: Union[Path, str],
    *,
    save_manifest: bool = False,
) -> Dict[str, Any]:
    """Discover a project under ``root_dir``, merge ``qfep_project.json``, optionally save it."""
    discovered = discover_project(root_dir)
    if save_manifest and discovered["exists"]:
        save_project_manifest(root_dir, discovered)
    return discovered
