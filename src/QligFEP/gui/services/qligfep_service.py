"""Pure-Python service layer for QligFEP setup, parallel mtime-cached loading, and analysis."""

import base64
import json
import math
import os
import re
import shlex
import shutil
import stat
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from QligFEP.CLI.parser_base import parse_sphere_center
from QligFEP.forcefields.registry import default_forcefield, get_forcefield, list_forcefields
from QligFEP.settings.settings import CLUSTER_DICT

from ..cache import ProjectCache
from ..components.mol_viewer import build_mol_viewer_spec
from .option_schema import build_cli_tokens_from_schema, validate_schema_options

KB_KCAL = 0.0019872041
DEFAULT_TEMPERATURE_K = 298.15
WORK_TAIL_BYTES = 256 * 1024

QLIGFEP_FORCE_FIELDS: Tuple[str, ...] = list_forcefields("qligfep")
QLIGFEP_FORCE_FIELD: str = default_forcefield("qligfep")


def qligfep_forcefield_options() -> List[Dict[str, str]]:
    """Return QligFEP force-field dropdown options sourced from the registry with status."""
    options: List[Dict[str, str]] = []
    for ff_id in list_forcefields("qligfep"):
        spec = get_forcefield(ff_id)
        options.append({"label": f"{spec.id} ({spec.status})", "value": spec.id})
    return options

ESTIMATOR_LABELS = {
    "dGbar": "BAR",
    "ccc_bar": "CCC-BAR",
    "dGos": "OS",
    "dG": "Zwanzig",
    "neq_bar": "NEQ-BAR",
    "mbar": "MBAR",
    "bar_python": "BAR (Python)",
}


# ---------------------------------------------------------------------------
# Lightweight BAR / NEQ tail-reader (avoids loguru/MDAnalysis on import)
# ---------------------------------------------------------------------------


def _read_neq_final_work(log_path: Union[str, Path]) -> Optional[float]:
    """Read final ``work accumulated`` value from tail of a qdyn NEQ switch log."""
    path = str(log_path)
    try:
        truncated = os.path.getsize(path) > WORK_TAIL_BYTES
        with open(path, "rb") as handle:
            if truncated:
                handle.seek(-WORK_TAIL_BYTES, os.SEEK_END)
            chunk = handle.read()
    except OSError:
        return None

    lines = chunk.decode("utf-8", errors="ignore").splitlines()
    if truncated and lines:
        lines = lines[1:]
    if not lines or "terminated normally" not in "\n".join(lines[-15:]):
        return None

    for line in reversed(lines):
        if "work accumulated" in line:
            try:
                return float(line.split()[6])
            except (IndexError, ValueError):
                return None
    return None


def _solve_bar_work(w_fwd: Sequence[float], w_rev: Sequence[float], temperature: float = 298.15) -> float:
    """Solve log-space BAR for forward/reverse NEQ switching work arrays in kcal/mol."""
    wf_arr = np.asarray(w_fwd, dtype=float).ravel()
    wr_arr = np.asarray(w_rev, dtype=float).ravel()
    if wf_arr.size == 0 or wr_arr.size == 0:
        return float("nan")
    if not (np.isfinite(wf_arr).all() and np.isfinite(wr_arr).all()):
        return float("nan")

    beta = 1.0 / (KB_KCAL * float(temperature))
    wf = beta * wf_arr
    wr = beta * wr_arr
    offset = float(np.log(float(wf.size) / float(wr.size)))

    def _obj(df: float) -> float:
        return float(
            logsumexp(-np.logaddexp(0.0, wf - df + offset))
            - logsumexp(-np.logaddexp(0.0, wr + df - offset))
        )

    if np.allclose(wf, wf[0]) and np.allclose(wr, -wf[0]):
        return float(wf[0] / beta)

    lo = min(float(wf.min()), float(-wr.max())) - 1.0
    hi = max(float(wf.max()), float(-wr.min())) + 1.0
    step = max(1.0, hi - lo)
    for _ in range(40):
        if _obj(lo) <= 0.0:
            break
        lo -= step
        step *= 2.0
    step = max(1.0, hi - lo)
    for _ in range(40):
        if _obj(hi) >= 0.0:
            break
        hi += step
        step *= 2.0

    try:
        df_star = float(brentq(_obj, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))
    except ValueError:
        return float("nan")
    return float(df_star / beta)


# ---------------------------------------------------------------------------
# RDKit 2D MCS-Aligned Depiction Helpers (graceful fallback when absent)
# ---------------------------------------------------------------------------


def depict_ligands_svg_uris(
    molecules: Mapping[str, Any],
    *,
    width: int = 240,
    height: int = 180,
) -> Dict[str, str]:
    """Generate offline aligned SVG data URIs keyed by ligand ID using RDKit if available.

    ``molecules`` maps ``ligand_id -> rdkit.Chem.Mol | SMILES string``.
    """
    if not molecules:
        return {}
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdDepictor, rdFMCS
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError:
        return {}

    parsed = {}  # type: Dict[str, Any]
    for name, item in molecules.items():
        mol = None
        if isinstance(item, str):
            mol = Chem.MolFromSmiles(item)
        elif hasattr(item, "GetNumAtoms"):
            mol = Chem.Mol(item)
        if mol is not None:
            parsed[str(name)] = mol

    if not parsed:
        return {}

    mols_list = list(parsed.values())
    core = None
    if len(mols_list) >= 2:
        try:
            mcs = rdFMCS.FindMCS(
                mols_list,
                matchValences=False,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=3,
            )
            if mcs and mcs.smartsString:
                core = Chem.MolFromSmarts(mcs.smartsString)
                if core is not None:
                    rdDepictor.Compute2DCoords(core)
        except Exception:
            core = None

    uris = {}  # type: Dict[str, str]
    for name, mol in parsed.items():
        try:
            draw_mol = Chem.RemoveHs(mol)
        except Exception:
            draw_mol = Chem.Mol(mol)
        try:
            if core is not None and draw_mol.HasSubstructMatch(core):
                AllChem.GenerateDepictionMatching2DStructure(draw_mol, core)
            else:
                rdDepictor.Compute2DCoords(draw_mol)
            drawer = rdMolDraw2D.MolDraw2DSVG(int(width), int(height))
            opts = drawer.drawOptions()
            opts.clearBackground = False
            drawer.DrawMolecule(draw_mol)
            drawer.FinishDrawing()
            svg = drawer.GetDrawingText()
            encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
            uris[name] = "data:image/svg+xml;base64," + encoded
        except Exception:
            continue
    return uris


# ---------------------------------------------------------------------------
# Parallel Project Parsing & Mtime Caching (Mode B)
# ---------------------------------------------------------------------------


def _load_mapping_payload(root: Path, mapping_json: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load QligFEP mapping JSON if available, or synthesize one from ``FEP_*`` directories."""
    candidates = []  # type: List[Path]
    if mapping_json is not None:
        candidates.append(Path(mapping_json))
    else:
        for name in ("mapping.json", "lomap.json", "qmap.json"):
            if (root / name).is_file():
                candidates.append(root / name)
        for p in sorted(root.glob("*.json")):
            if p.name not in {"qfep_project.json", "run_manifest.json", "abfe_results.json"} and not p.name.endswith(
                "_ddG.json"
            ):
                candidates.append(p)

    for cand in candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict) and "edges" in data:
                    data = dict(data)
                    data["_mapping_path"] = str(cand)
                    return data
            except (OSError, ValueError, TypeError):
                continue

    # Synthesize from subdirectories when user opens raw cluster directory without JSON
    edge_names = set()
    for leg in ("1.water", "2.protein"):
        leg_dir = root / leg
        if leg_dir.is_dir():
            for d in sorted(leg_dir.glob("FEP_*")):
                if d.is_dir():
                    edge_names.add(d.name)

    edges = []
    nodes_seen = set()
    for fname in sorted(edge_names):
        body = fname[4:] if fname.startswith("FEP_") else fname
        parts = body.split("_", 1)
        src, dst = (parts[0], parts[1]) if len(parts) == 2 else (body, body)
        nodes_seen.add(src)
        nodes_seen.add(dst)
        edges.append({"from": src, "to": dst, "fep": fname})

    return {
        "nodes": [{"id": n} for n in sorted(nodes_seen)],
        "edges": edges,
        "_mapping_path": None,
    }


def _emit_progress(
    progress_cb: Optional[Callable[[int, int, str], None]],
    done: int,
    total: int,
    label: str,
) -> None:
    """Safely invoke an optional ``progress_cb(done, total, label)`` callback."""
    if progress_cb is None:
        return
    try:
        progress_cb(int(done), max(1, int(total)), str(label))
    except Exception:
        pass


def _extract_node_metadata(mapping: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Normalize node metadata (experimental dG, SMILES, charge) from mapping JSON."""
    nodes = {}  # type: Dict[str, Dict[str, Any]]
    raw_nodes = mapping.get("nodes")
    items = []  # type: List[Tuple[str, Mapping[str, Any]]]
    if isinstance(raw_nodes, Mapping):
        for key, val in raw_nodes.items():
            if isinstance(val, Mapping):
                node_id = str(val.get("id") or val.get("name") or key or "").strip()
                if node_id:
                    items.append((node_id, val))
    elif isinstance(raw_nodes, Iterable) and not isinstance(raw_nodes, (str, bytes)):
        for raw in raw_nodes:
            if not isinstance(raw, Mapping):
                continue
            node_id = str(raw.get("id") or raw.get("name") or "").strip()
            if node_id:
                items.append((node_id, raw))

    for node_id, raw in items:
        payload = raw.get("payload", {}) if isinstance(raw.get("payload"), Mapping) else {}
        exp_val = None
        for candidate in (
            raw.get("dg_value"),
            raw.get("dGexpt"),
            raw.get("dg_exp"),
            payload.get("dg_value"),
            payload.get("dGexpt"),
            payload.get("dg_exp"),
        ):
            if candidate is not None:
                exp_val = candidate
                break
        try:
            dg_exp = float(exp_val) if exp_val is not None and np.isfinite(float(exp_val)) else None
        except (ValueError, TypeError):
            dg_exp = None
        charge = raw.get("formal_charge")
        if charge is None:
            charge = raw.get("charge", payload.get("formal_charge", payload.get("charge")))
        nodes[node_id] = {
            "node_id": node_id,
            "dg_exp": dg_exp,
            "smiles": raw.get("smiles") or payload.get("smiles"),
            "formal_charge": charge,
        }

    for edge in mapping.get("edges", []) or []:
        if not isinstance(edge, Mapping):
            continue
        for side in ("from", "to"):
            nid = str(edge.get(side) or "")
            if nid and nid not in nodes:
                nodes[nid] = {
                    "node_id": nid,
                    "dg_exp": None,
                    "smiles": None,
                    "formal_charge": None,
                }
    return nodes


def _extract_sdf_smiles(
    root: Union[str, Path],
    needed_nodes: Optional[Iterable[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fallback SMILES and formal charge extractor from ``*.sdf`` ligand files using RDKit."""
    try:
        from rdkit import Chem
    except Exception:
        return {}

    needed_set = (
        {str(n).strip() for n in needed_nodes if str(n).strip()}
        if needed_nodes is not None
        else None
    )
    if needed_set is not None and not needed_set:
        return {}
    needed_lower = {n.lower(): n for n in needed_set} if needed_set is not None else {}

    base = Path(root)
    search_dirs = []  # type: List[Path]
    seen_dirs = set()
    for cand in (base, base / "3_ligands", base.parent / "3_ligands", base.parent / "inputs"):
        try:
            resolved = cand.resolve()
        except OSError:
            resolved = cand
        if resolved in seen_dirs:
            continue
        seen_dirs.add(resolved)
        if cand.is_dir():
            search_dirs.append(cand)

    extracted = {}  # type: Dict[str, Dict[str, Any]]
    for sdir in search_dirs:
        try:
            sdf_paths = sorted(sdir.glob("*.sdf"))
        except OSError:
            continue
        for sdf_path in sdf_paths:
            if needed_set is not None and len(extracted) >= len(needed_set):
                return extracted
            try:
                suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
            except Exception:
                continue
            if suppl is None:
                continue
            stem = sdf_path.stem
            for mol in suppl:
                if mol is None:
                    continue
                mol_name = ""
                try:
                    if mol.HasProp("_Name"):
                        mol_name = str(mol.GetProp("_Name")).strip()
                except Exception:
                    mol_name = ""

                matched_id = None
                if needed_set is None:
                    matched_id = mol_name or stem
                else:
                    for probe in (mol_name, stem):
                        if not probe:
                            continue
                        if probe in needed_set:
                            matched_id = probe
                            break
                        lower_hit = needed_lower.get(probe.lower())
                        if lower_hit:
                            matched_id = lower_hit
                            break
                if not matched_id or matched_id in extracted:
                    continue
                try:
                    charge = int(Chem.GetFormalCharge(mol))
                except Exception:
                    charge = None
                try:
                    draw_mol = Chem.RemoveHs(mol)
                except Exception:
                    draw_mol = mol
                try:
                    smiles = Chem.MolToSmiles(draw_mol)
                except Exception:
                    continue
                if smiles:
                    extracted[matched_id] = {
                        "smiles": smiles,
                        "formal_charge": charge,
                    }
    return extracted


def _normalize_part1_profile(
    part1_df: Any,
    part5_df: Any,
    part6_df: Any,
) -> Optional[Dict[str, List[float]]]:
    """Normalize Part 1 / Part 5 / Part 6 DataFrames onto ``progress`` in ``[0, 1]``."""
    if part1_df is None or part1_df.empty:
        return None

    lam = part1_df["lambda_val"].astype(float).to_numpy()
    progress = 1.0 - lam
    # Rebase reverse sum so progress=0 starts at 0.0 and progress=1 ends at -sum_dGr[start]
    start_idx = int(np.argmax(lam))
    rev_anchor = float(part1_df["sum_dGr"].astype(float).iloc[start_idx])
    fwd = part1_df["sum_dGf"].astype(float).to_numpy()
    rev = part1_df["sum_dGr"].astype(float).to_numpy() - rev_anchor
    mid = part1_df["dG"].astype(float).to_numpy()

    os_vals = (
        part5_df["sum_dG"].astype(float).to_numpy()
        if part5_df is not None and len(part5_df) == len(part1_df)
        else np.full_like(progress, np.nan)
    )
    bar_vals = (
        part6_df["sum_dG"].astype(float).to_numpy()
        if part6_df is not None and len(part6_df) == len(part1_df)
        else np.full_like(progress, np.nan)
    )

    order = np.argsort(progress, kind="mergesort")
    return {
        "progress": [float(x) for x in progress[order]],
        "lambda_val": [float(x) for x in lam[order]],
        "fwd_dG": [float(x) for x in fwd[order]],
        "rev_dG": [float(x) for x in rev[order]],
        "mid_dG": [float(x) for x in mid[order]],
        "os_dG": [float(x) if np.isfinite(x) else None for x in os_vals[order]],
        "bar_dG": [float(x) if np.isfinite(x) else None for x in bar_vals[order]],
    }


def _aggregate_rep_profiles(rep_profiles: Sequence[Dict[str, List[float]]]) -> Optional[Dict[str, Any]]:
    """Aggregate replicate ``ΔG(λ)`` profiles into mean/sd arrays on common progress grid."""
    if not rep_profiles:
        return None
    ref_prog = np.asarray(rep_profiles[0]["progress"], dtype=float)
    out = {
        "progress": [float(x) for x in ref_prog],
        "lambda_val": [float(1.0 - x) for x in ref_prog],
    }  # type: Dict[str, Any]

    for col in ("fwd_dG", "rev_dG", "bar_dG", "os_dG"):
        stacked = []
        for prof in rep_profiles:
            p_arr = np.asarray(prof["progress"], dtype=float)
            y_arr = np.asarray(
                [float("nan") if v is None else float(v) for v in prof[col]],
                dtype=float,
            )
            if len(p_arr) == len(ref_prog) and np.allclose(p_arr, ref_prog, atol=1e-4):
                stacked.append(y_arr)
            else:
                stacked.append(np.interp(ref_prog, p_arr, y_arr))
        mat = np.vstack(stacked)
        with np.errstate(all="ignore"):
            mean_arr = np.nanmean(mat, axis=0)
            std_arr = (
                np.nanstd(mat, axis=0, ddof=1)
                if mat.shape[0] > 1
                else np.zeros_like(ref_prog)
            )
        out[col + "_mean"] = [None if not np.isfinite(v) else float(v) for v in mean_arr]
        out[col + "_std"] = [None if not np.isfinite(v) else float(v) for v in std_arr]

    # Per-window differential δΔG(λ_i) from BAR/fwd where consecutive steps exist
    bar_mean = np.asarray(
        [0.0 if v is None else float(v) for v in out["bar_dG_mean"]], dtype=float
    )
    deltas = np.diff(bar_mean, prepend=bar_mean[0]) if len(bar_mean) else np.empty(0)
    out["window_dG"] = [float(v) for v in deltas]
    return out


def _read_leg_directory(edge_dir: Optional[Path], leg_name: str, is_neq_hint: bool = False) -> Dict[str, Any]:
    """Read one leg directory (`1.water` or `2.protein`) of one QligFEP edge safely."""
    from QligFEP.IO import read_qfep, read_qfep_profiles, read_slurm_diagnostics

    methods = ("dG", "dGf", "dGr", "dGos", "dGbar")
    if edge_dir is None or not edge_dir.is_dir():
        return {
            "exists": False,
            "leg": leg_name,
            "fep_stage": None,
            "temperature": None,
            "input_n_lambdas": None,
            "n_expected": 0,
            "FEP_result": {m: {"energies": []} for m in methods},
            "replicates": [],
            "profiles": None,
            "energy_terms": None,
            "neq_works": None,
            "run_data": [],
        }

    fep_stages = sorted(p.name for p in edge_dir.glob("FEP[0-9]*") if p.is_dir())
    if fep_stages:
        fep_stage = fep_stages[0]  # type: Optional[str]
        stage_dir = edge_dir / fep_stage
        temp_dirs = sorted(p for p in stage_dir.iterdir() if p.is_dir()) if stage_dir.is_dir() else []
    else:
        fep_stage = None
        stage_dir = edge_dir
        temp_dirs = sorted(p for p in edge_dir.iterdir() if p.is_dir() and p.name.isdigit())
    temperature = temp_dirs[0].name if temp_dirs else "298"
    temp_dir = stage_dir / temperature

    inputs = sorted((edge_dir / "inputfiles").glob("md*.inp")) if (edge_dir / "inputfiles").is_dir() else []
    stage_factor = len(fep_stages) if fep_stages else 1
    input_n_lambdas = max(0, stage_factor * (len(inputs) - 1)) if inputs else None

    slurm_by_rep = {}  # type: Dict[str, Dict[str, Any]]
    for slurm_out in sorted(edge_dir.glob("slurm*.out")):
        try:
            info = read_slurm_diagnostics(slurm_out)
            rec = {
                "file": slurm_out.name,
                "replicate": info.replicate,
                "runtime": info.runtime,
                "seed": info.seed,
                "status": info.status,
            }
            if info.replicate:
                slurm_by_rep[str(info.replicate)] = rec
        except OSError:
            continue

    rep_dirs = (
        sorted(
            (p for p in temp_dir.iterdir() if p.is_dir() and p.name.isdigit()),
            key=lambda p: int(p.name),
        )
        if temp_dir.is_dir()
        else []
    )

    is_neq = bool(
        is_neq_hint
        or (edge_dir / "inputfiles" / "run_neq.sh").exists()
        or any(edge_dir.glob("**/neq_*.log"))
    )

    energies_by_method = {m: [] for m in methods}  # type: Dict[str, List[float]]
    rep_records = []  # type: List[Dict[str, Any]]
    rep_profiles = []  # type: List[Dict[str, List[float]]]
    part0_rows = []  # type: List[Dict[str, Any]]
    pooled_fwd_works = []  # type: List[float]
    pooled_rev_works = []  # type: List[float]
    neq_counts = {
        "forward_attempted": 0,
        "forward_completed": 0,
        "reverse_attempted": 0,
        "reverse_completed": 0,
        "failed": 0,
    }

    for rep_dir in rep_dirs:
        rep_id = rep_dir.name
        slurm_info = slurm_by_rep.get(rep_id, {})
        slurm_failed = slurm_info.get("status") not in (None, "SUCCESS")
        rep_entry = {
            "replicate": int(rep_id),
            "rep_dir": str(rep_dir),
            "status": slurm_info.get("status") or "UNKNOWN",
            "runtime": slurm_info.get("runtime") or "",
            "seed": slurm_info.get("seed"),
            "dG": float("nan"),
            "dGf": float("nan"),
            "dGr": float("nan"),
            "dGos": float("nan"),
            "dGbar": float("nan"),
            "profile": None,
            "error": None,
            "estimator_used": None,
        }

        if is_neq:
            fwd_w = []
            rev_w = []
            for p in sorted(rep_dir.glob("neq_1_*.log")):
                neq_counts["forward_attempted"] += 1
                w = _read_neq_final_work(p)
                if w is not None:
                    fwd_w.append(w)
                    pooled_fwd_works.append(w)
                    neq_counts["forward_completed"] += 1
            for p in sorted(rep_dir.glob("neq_0_*.log")):
                neq_counts["reverse_attempted"] += 1
                w = _read_neq_final_work(p)
                if w is not None:
                    rev_w.append(w)
                    pooled_rev_works.append(w)
                    neq_counts["reverse_completed"] += 1
            dg_neq = (
                float("nan")
                if slurm_failed or (rep_dir / "FAILED.log").exists()
                else _solve_bar_work(fwd_w, rev_w, temperature=float(temperature))
            )
            rep_entry["dGbar"] = dg_neq
            rep_entry["estimator_used"] = "neq_bar"
            if slurm_info.get("status") is None:
                rep_entry["status"] = "SUCCESS" if np.isfinite(dg_neq) else "FAILED"
            for m in methods:
                energies_by_method[m].append(rep_entry[m])
            rep_records.append(rep_entry)
            continue

        # Equilibrium replicate: check foreign_bar.json or qfep.out
        qfep_out = rep_dir / "qfep.out"
        foreign_json = rep_dir / "foreign_bar.json"
        if foreign_json.exists():
            try:
                fb = json.loads(foreign_json.read_text(encoding="utf-8"))
                val = float(fb["total_delta_g_kcal"])
                sem_raw = fb.get("total_delta_g_sem_kcal")
                if sem_raw is not None:
                    try:
                        sem_val = float(sem_raw)
                        if np.isfinite(sem_val):
                            rep_entry["bar_sem_kcal"] = sem_val
                    except (TypeError, ValueError):
                        pass
                rep_entry["estimator_used"] = "foreign_bar"
                if not slurm_failed and not (rep_dir / "FAILED.log").exists() and np.isfinite(val):
                    rep_entry["dGbar"] = val
                    if slurm_info.get("status") is None:
                        rep_entry["status"] = "SUCCESS"
                else:
                    rep_entry["status"] = slurm_info.get("status") or "FAILED"
            except (OSError, ValueError, KeyError, TypeError) as exc:
                rep_entry["error"] = str(exc)
                rep_entry["status"] = "FAILED"
        elif qfep_out.is_file() and qfep_out.stat().st_size > 0:
            profiles = read_qfep_profiles(qfep_out)
            rep_entry["estimator_used"] = "bar_qfep"
            rep_entry["error"] = profiles["error"]
            if not slurm_failed and not (rep_dir / "FAILED.log").exists() and profiles["error"] is None:
                try:
                    z, zf, zr, os_val, bar_val = read_qfep(str(qfep_out))
                    rep_entry["dG"] = float(z)
                    rep_entry["dGf"] = float(zf)
                    rep_entry["dGr"] = float(zr)
                    rep_entry["dGos"] = float(os_val)
                    rep_entry["dGbar"] = float(bar_val)
                    if slurm_info.get("status") is None:
                        rep_entry["status"] = "SUCCESS" if np.isfinite(bar_val) else "FAILED"
                except (OSError, IndexError, UnboundLocalError, ValueError) as exc:
                    rep_entry["error"] = str(exc)
                    rep_entry["status"] = slurm_info.get("status") or "FAILED"

                norm_prof = _normalize_part1_profile(
                    profiles["part1"], profiles["part5"], profiles["part6"]
                )
                if norm_prof is not None:
                    rep_entry["profile"] = norm_prof
                    rep_profiles.append(norm_prof)
                if profiles["part0"] is not None and not profiles["part0"].empty and not part0_rows:
                    p0 = profiles["part0"].groupby("lambda_val", as_index=False).mean(numeric_only=True)
                    part0_rows = p0.sort_values("lambda_val", ascending=False).to_dict(orient="records")
            else:
                rep_entry["status"] = slurm_info.get("status") or "FAILED"
        else:
            rep_entry["status"] = slurm_info.get("status") or "MISSING"
            rep_entry["error"] = "missing_or_empty_qfep_out"

        for m in methods:
            energies_by_method[m].append(rep_entry[m])
        rep_records.append(rep_entry)

    neq_counts["failed"] = (neq_counts["forward_attempted"] - neq_counts["forward_completed"]) + (
        neq_counts["reverse_attempted"] - neq_counts["reverse_completed"]
    )

    return {
        "exists": True,
        "has_inputs": bool(
            (edge_dir / "inputfiles").is_dir()
            and (
                bool(inputs)
                or (edge_dir / "inputfiles" / "FEP_submit.sh").exists()
                or (edge_dir / "inputfiles" / "run_neq.sh").exists()
                or (edge_dir / "inputfiles" / "fep_config.json").exists()
                or (edge_dir / "FEP_submit.sh").exists()
            )
        ),
        "leg": leg_name,
        "fep_stage": fep_stage,
        "temperature": temperature,
        "input_n_lambdas": input_n_lambdas,
        "n_expected": len(rep_dirs),
        "is_neq": is_neq,
        "FEP_result": {m: {"energies": vals} for m, vals in energies_by_method.items()},
        "replicates": rep_records,
        "profiles": _aggregate_rep_profiles(rep_profiles),
        "rep_profiles": rep_profiles,
        "energy_terms": part0_rows or None,
        "neq_works": {
            "forward": pooled_fwd_works,
            "reverse": pooled_rev_works,
            "counts": neq_counts,
        }
        if is_neq
        else None,
        "run_data": list(slurm_by_rep.values()),
    }


def _leg_analytical_bar_sem(leg: Mapping[str, Any]) -> Optional[float]:
    """Propagate analytical BAR SEMs across successful replicates in a leg (std error of leg mean)."""
    sems = []  # type: List[float]
    for rep in leg.get("replicates") or []:
        dg = rep.get("dGbar")
        sem = rep.get("bar_sem_kcal")
        if dg is None or sem is None:
            continue
        try:
            dg_f, sem_f = float(dg), float(sem)
            if math.isfinite(dg_f) and math.isfinite(sem_f):
                sems.append(sem_f)
        except (TypeError, ValueError):
            continue
    if not sems:
        return None
    return float(math.sqrt(sum(s * s for s in sems)) / len(sems))


def _compute_pairwise_estimator_stats(water_vals: Sequence[float], prot_vals: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute ΔΔG = ΔG_protein − ΔG_water mean, SEM, STD safely across valid replicates."""
    from QligFEP.analysis_qc import replicate_statistics

    w_stat = replicate_statistics(water_vals)
    p_stat = replicate_statistics(prot_vals)
    if w_stat["mean"] is None or p_stat["mean"] is None:
        return {"avg": None, "sem": None, "std": None}

    ddg_avg = float(p_stat["mean"] - w_stat["mean"])
    # Propagate independent leg SEMs with N>1, or paired replicate SEM if matched length
    if w_stat["sem"] is not None and p_stat["sem"] is not None:
        ddg_sem = float(math.sqrt(w_stat["sem"] ** 2 + p_stat["sem"] ** 2))
        ddg_std = float(math.sqrt(w_stat["std"] ** 2 + p_stat["std"] ** 2))
    else:
        ddg_sem = None
        ddg_std = None
    return {"avg": ddg_avg, "sem": ddg_sem, "std": ddg_std}


def _collect_source_files(root: Path, mapping_path: Optional[str]) -> List[Path]:
    """Collect tracked output/input mtimes for ``ProjectCache`` invalidation."""
    tracked = []  # type: List[Path]
    if mapping_path and Path(mapping_path).is_file():
        tracked.append(Path(mapping_path))
    for pattern in (
        "1.water/**/qfep.out",
        "2.protein/**/qfep.out",
        "1.water/**/energies.npz",
        "2.protein/**/energies.npz",
        "1.water/**/foreign_bar.json",
        "2.protein/**/foreign_bar.json",
        "1.water/**/slurm*.out",
        "2.protein/**/slurm*.out",
        "1.water/**/neq_*.log",
        "2.protein/**/neq_*.log",
        # Failure markers: a newly failed replicate must invalidate cached edge values.
        "1.water/**/FAILED.log",
        "2.protein/**/FAILED.log",
        # Raw inputs consumed by the selectable estimators (compute_replicate_dg).
        "1.water/**/qfep.inp",
        "2.protein/**/qfep.inp",
        "1.water/**/*.en",
        "2.protein/**/*.en",
        "1.water/**/*.fhe",
        "2.protein/**/*.fhe",
        "1.water/**/fep_config.json",
        "2.protein/**/fep_config.json",
    ):
        tracked.extend(root.glob(pattern))
    return tracked


_GUI_ESTIMATORS = {"bar_qfep": "bar", "bar_python": "bar", "pybar": "bar", "mbar": "mbar"}


def _leg_raw_rep_dirs(leg_data: Mapping[str, Any]) -> List[Optional[Path]]:
    out = []  # type: List[Optional[Path]]
    for rep in leg_data.get("replicates") or []:
        rdir_raw = rep.get("rep_dir")
        out.append(Path(str(rdir_raw)) if rdir_raw else None)
    return out


def _compute_raw_leg_estimator_energies(
    leg_data: Mapping[str, Any],
    *,
    estimator: str = "bar_qfep",
    auto_equil: bool = False,
    temperature: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Per-replicate ΔG through the shared :func:`QligFEP.estimators.compute_replicate_dg`.

    The GUI no longer reconstructs work from ``SUM_k`` and Δλ: routing by Hamiltonian (linear
    BAR/MBAR, measured foreign-work BAR for nonlinear soft-core) is done once in the shared
    function used by the CLI and convergence analysis. Returns ``None`` when the requested
    analysis is the stored per-replicate result (``bar_qfep`` without auto-equilibration);
    otherwise a dict with ``values`` (NaN for replicates without a valid estimate),
    ``estimator_used``, ``status`` (``ok`` / ``unsupported`` / ``incomplete`` / ``no_overlap``)
    and ``reason``. A leg on which the requested estimator is unsupported publishes no values.
    """
    est_mode = str(estimator or "bar_qfep").strip().lower()
    if est_mode == "bar_qfep" and not auto_equil:
        return None
    est = _GUI_ESTIMATORS.get(est_mode)
    if est is None:
        raise ValueError("Unknown estimator: " + repr(estimator))
    rep_dirs = _leg_raw_rep_dirs(leg_data)
    if leg_data.get("is_neq"):
        return {
            "values": [float("nan")] * len(rep_dirs),
            "estimator_used": None,
            "status": "unsupported",
            "reason": "NEQ legs are analysed by work-based BAR only",
            "rep_status": ["unsupported"] * len(rep_dirs),
        }
    if not rep_dirs:
        return {"values": [], "estimator_used": None, "status": "incomplete", "reason": "no replicates", "rep_status": []}
    from QligFEP.estimators import compute_replicate_dg

    values = []  # type: List[float]
    rep_status = []  # type: List[str]
    used = set()  # type: Set[str]
    reasons = []  # type: List[str]
    for rdir in rep_dirs:
        if rdir is None or (rdir / "FAILED.log").exists():
            values.append(float("nan"))
            rep_status.append("failed")
            continue
        res = compute_replicate_dg(rdir, estimator=est, auto_equil=bool(auto_equil), temperature=temperature)
        status = str(res.get("status") or "incomplete")
        rep_status.append(status)
        if res.get("estimator_used"):
            used.add(str(res["estimator_used"]))
        if status == "ok" and res.get("dg") is not None and np.isfinite(float(res["dg"])):
            values.append(float(res["dg"]))
        else:
            values.append(float("nan"))
            if res.get("reason"):
                reasons.append("{0}: {1}".format(rdir.name, res["reason"]))
    if "unsupported" in rep_status:
        leg_status = "unsupported"
        values = [float("nan")] * len(values)
    elif any(s == "ok" for s in rep_status):
        leg_status = "ok"
    elif "no_overlap" in rep_status:
        leg_status = "no_overlap"
    else:
        leg_status = "incomplete"
    return {
        "values": values,
        "estimator_used": "+".join(sorted(used)) if used else None,
        "status": leg_status,
        "reason": "; ".join(reasons[:3]) if reasons else None,
        "rep_status": rep_status,
    }


def probe_estimator_support(raw_edges: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Which Results estimators the shared analysis reports as supported for this project.

    One representative replicate per distinct leg type is probed with
    :func:`QligFEP.estimators.compute_replicate_dg`; an estimator is offered only when every
    probe reports anything but ``unsupported`` and at least one probe succeeds.
    """
    support = {"bar_qfep": True, "bar_python": False, "mbar": False, "auto_equil": False, "reasons": {}}
    probes = []  # type: List[Path]
    any_neq = False
    for edge in raw_edges.values():
        for leg_key in ("1.water", "2.protein"):
            leg = edge.get(leg_key) or {}
            if leg.get("is_neq"):
                any_neq = True
                continue
            for rdir in _leg_raw_rep_dirs(leg):
                if rdir is not None and rdir.is_dir() and not (rdir / "FAILED.log").exists():
                    probes.append(rdir)
                    break
            if len(probes) >= 2:
                break
        if len(probes) >= 2:
            break
    if any_neq:
        support["reasons"]["neq"] = "NEQ legs are analysed by work-based BAR only"
    if not probes:
        if not any_neq:
            support["reasons"]["raw"] = "no replicate energy files found"
        return support
    try:
        from QligFEP.estimators import compute_replicate_dg
    except ImportError as exc:  # pragma: no cover - estimators is a core module
        support["reasons"]["import"] = str(exc)
        return support
    for key, est, auto in (("bar_python", "bar", False), ("mbar", "mbar", False), ("auto_equil", "bar", True)):
        statuses = []
        for rdir in probes:
            res = compute_replicate_dg(rdir, estimator=est, auto_equil=auto)
            statuses.append(res.get("status"))
            if res.get("status") != "ok" and res.get("reason"):
                support["reasons"][key] = str(res["reason"])
        support[key] = (not any_neq) and "unsupported" not in statuses and "ok" in statuses
    return support


_ESTIMATOR_STATUS_RANK = {"unsupported": 0, "no_overlap": 1, "incomplete": 2, "ok": 3}


def _combine_leg_estimator_info(
    water: Optional[Mapping[str, Any]], protein: Optional[Mapping[str, Any]]
) -> Dict[str, Any]:
    """Edge-level estimator label/status from the two legs' recomputation results."""
    legs = [water, protein]
    if any(leg is None for leg in legs):
        return {"estimator_used": None, "status": "unsupported", "reason": "no raw replicate energies for this estimator"}
    statuses = [str(leg.get("status") or "incomplete") for leg in legs]  # type: ignore[union-attr]
    worst = min(statuses, key=lambda s: _ESTIMATOR_STATUS_RANK.get(s, 2))
    used = sorted({str(leg.get("estimator_used")) for leg in legs if leg.get("estimator_used")})  # type: ignore[union-attr]
    reasons = [
        "{0}: {1}".format(name, leg.get("reason"))  # type: ignore[union-attr]
        for name, leg in zip(("water", "protein"), legs)
        if leg.get("reason")  # type: ignore[union-attr]
    ]
    return {
        "estimator_used": "+".join(used) if used else None,
        "status": worst,
        "reason": "; ".join(reasons) if reasons else None,
    }


def _stored_estimator_info(water_leg: Mapping[str, Any], prot_leg: Mapping[str, Any]) -> Dict[str, Any]:
    """Label of the stored per-replicate estimates (qfep BAR, foreign BAR, NEQ BAR)."""
    used = set()  # type: Set[str]
    n_ok = {"water": 0, "protein": 0}
    for name, leg in (("water", water_leg), ("protein", prot_leg)):
        for rep in leg.get("replicates") or []:
            if rep.get("estimator_used"):
                used.add(str(rep["estimator_used"]))
            try:
                if np.isfinite(float(rep.get("dGbar"))):
                    n_ok[name] += 1
            except (TypeError, ValueError):
                pass
    status = "ok" if n_ok["water"] and n_ok["protein"] else "incomplete"
    return {"estimator_used": "+".join(sorted(used)) if used else None, "status": status, "reason": None}


def _solve_cycle_closure_sfc_fallback(
    edges: Sequence[Mapping[str, Any]],
    *,
    anchors: Optional[Mapping[str, float]] = None,
    active_nodes: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Fallback SFC cycle-closure solver matching ``solve_cycle_closure_mle`` schema before F2 merges."""
    from QligFEP.analysis_qc import solve_cycle_closure_mle

    sol = solve_cycle_closure_mle(
        list(edges),
        anchors=anchors,
        active_nodes=set(active_nodes) if active_nodes is not None else None,
    )
    sol = dict(sol)
    sol["method"] = "sfc"
    return sol


def _solve_cycle_closure_dispatch(
    edges: Sequence[Mapping[str, Any]],
    *,
    method: str = "mle",
    anchors: Optional[Mapping[str, float]] = None,
    active_nodes: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Dispatch cycle closure to ``MLE`` or ``SFC`` (``QligFEP.analysis_qc.solve_cycle_closure_sfc``)."""
    from QligFEP.analysis_qc import solve_cycle_closure_mle

    mode = str(method or "mle").strip().lower()
    if mode == "sfc":
        try:
            from QligFEP.analysis_qc import solve_cycle_closure_sfc  # type: ignore

            return solve_cycle_closure_sfc(
                list(edges),
                anchors=anchors,
                active_nodes=set(active_nodes) if active_nodes is not None else None,
            )
        except ImportError:
            return _solve_cycle_closure_sfc_fallback(
                edges,
                anchors=anchors,
                active_nodes=active_nodes,
            )
    sol = solve_cycle_closure_mle(
        list(edges),
        anchors=anchors,
        active_nodes=set(active_nodes) if active_nodes is not None else None,
    )
    if isinstance(sol, dict) and "method" not in sol:
        sol = {**sol, "method": "mle"}
    return sol


def _read_single_edge_bundle(
    root: Path,
    edge_spec: Mapping[str, Any],
    is_neq_hint: bool,
) -> Dict[str, Any]:
    """Read both water and protein legs for a single perturbation edge."""
    src = str(edge_spec.get("from") or "")
    dst = str(edge_spec.get("to") or "")
    fep_name = str(edge_spec.get("fep") or ("FEP_" + src + "_" + dst))
    water_dir = root / "1.water" / fep_name
    prot_dir = root / "2.protein" / fep_name

    water_leg = _read_leg_directory(water_dir, "1.water", is_neq_hint=is_neq_hint)
    prot_leg = _read_leg_directory(prot_dir, "2.protein", is_neq_hint=is_neq_hint)

    exp_raw = edge_spec.get("ddg_value")
    if exp_raw is None:
        exp_raw = edge_spec.get("ddGexpt")
    if exp_raw is None and isinstance(edge_spec.get("payload"), Mapping):
        exp_raw = edge_spec["payload"].get("ddGexpt", edge_spec["payload"].get("ddg_value"))
    try:
        ddg_exp = float(exp_raw) if exp_raw is not None and np.isfinite(float(exp_raw)) else None
    except (ValueError, TypeError):
        ddg_exp = None

    return {
        "edge_id": fep_name,
        "from": src,
        "to": dst,
        "same_charge": edge_spec.get("same_charge", True),
        "ddg_exp": ddg_exp,
        "1.water": water_leg,
        "2.protein": prot_leg,
        "protocol": "neq" if (water_leg.get("is_neq") or prot_leg.get("is_neq") or is_neq_hint) else "eq",
    }


_REASON_NUM_RE = re.compile(r"^([a-z_]+)\(([^)]+)\)$")


def status_reason(edge: Mapping[str, Any]) -> str:
    """Format existing ``grade_convergence`` criteria into a concise human-readable reason."""
    if edge.get("setup_not_run") and not edge.get("has_outputs"):
        return "Set up, not run"
    raw_reasons = list(edge.get("reasons") or ())
    if not raw_reasons:
        return ""
    parts = []  # type: List[str]
    for raw in raw_reasons:
        token = str(raw or "").strip()
        if not token:
            continue
        if token == "missing_outputs":
            parts.append("missing outputs")
            continue
        if token == "input_mismatch":
            parts.append("input mismatch between legs")
            continue
        m = _REASON_NUM_RE.match(token)
        if m:
            kind, detail = m.group(1), m.group(2)
            if kind in ("high_hysteresis", "moderate_hysteresis") and ">" in detail:
                val, lim = detail.split(">", 1)
                parts.append("hysteresis {0} kcal/mol (limit {1})".format(val, lim))
                continue
            if kind in ("high_sem", "elevated_sem") and ">" in detail:
                val, lim = detail.split(">", 1)
                parts.append("SEM {0} kcal/mol (limit {1})".format(val, lim))
                continue
            if kind in ("high_cycle_error", "moderate_cycle_error") and ">" in detail:
                val, lim = detail.split(">", 1)
                parts.append("cycle error {0} kcal/mol (limit {1})".format(val, lim))
                continue
            if kind.endswith("_insufficient_replicates") and "<" in detail:
                leg = kind.split("_", 1)[0]
                nv, lim = detail.split("<", 1)
                parts.append("{0} {1} replicate(s) (min {2})".format(leg, nv, lim))
                continue
            if kind.endswith("_partial_failures") and "/" in detail:
                leg = kind.split("_", 1)[0]
                nv_s, ne_s = detail.split("/", 1)
                try:
                    failed = max(0, int(ne_s) - int(nv_s))
                    parts.append("{0} failed replicate{1} ({2})".format(failed, "" if failed == 1 else "s", leg))
                except ValueError:
                    parts.append("{0} {1} replicates".format(leg, detail))
                continue
        parts.append(token.replace("_", " "))
    return ", ".join(parts)


def _recompute_summary(
    project_payload: Mapping[str, Any],
    *,
    excluded_edges: Optional[Iterable[str]] = None,
    excluded_nodes: Optional[Iterable[str]] = None,
    anchors: Optional[Mapping[str, float]] = None,
    thresholds: Optional[Any] = None,
    method: str = "ddGbar",
    estimator: str = "bar_qfep",
    auto_equil: bool = False,
    cycle_closure: str = "mle",
) -> Dict[str, Any]:
    """Compute QC grades, hysteresis, cycles, and MLE/SFC CCC ΔΔG/ΔG in memory."""
    from QligFEP.analysis_qc import (
        CONVERGENCE_STYLES,
        QCThresholds,
        check_fep_pair_consistency,
        compute_edge_hysteresis,
        grade_convergence,
        replicate_statistics,
        summarize_cycle_closure_qc,
    )

    est_mode = str(estimator or "bar_qfep").strip().lower()
    cc_mode = str(cycle_closure or "mle").strip().lower()
    if cc_mode not in ("mle", "sfc"):
        cc_mode = "mle"

    payload = deepcopy(dict(project_payload))
    excl_e = set(excluded_edges or ())
    excl_n = set(excluded_nodes or ())
    raw_edges = payload.get("raw_edges", {})  # type: Dict[str, Dict[str, Any]]
    nodes_meta = payload.get("nodes_meta", {})  # type: Dict[str, Dict[str, Any]]

    # Build FepReader-compatible dict for analysis_qc cycle & pair consistency helpers
    fep_reader_data = {
        "1.water": {},
        "2.protein": {},
        "result": {m: {} for m in ("ddG", "ddGf", "ddGr", "ddGos", "ddGbar")},
    }  # type: Dict[str, Any]

    edge_metrics = {}  # type: Dict[str, Dict[str, Any]]
    for edge_id, edge in raw_edges.items():
        water_leg = edge["1.water"]
        prot_leg = edge["2.protein"]
        src, dst = edge["from"], edge["to"]
        is_active = edge_id not in excl_e and src not in excl_n and dst not in excl_n

        fep_reader_data["1.water"][edge_id] = water_leg
        fep_reader_data["2.protein"][edge_id] = prot_leg

        pair_stats = {}
        est_info = _stored_estimator_info(water_leg, prot_leg)
        for m in ("dG", "dGf", "dGr", "dGos", "dGbar"):
            dm = "d" + m
            w_vals = water_leg["FEP_result"][m]["energies"]
            p_vals = prot_leg["FEP_result"][m]["energies"]
            if m == "dGbar" and (est_mode in ("mbar", "bar_python") or auto_equil):
                raw_w = _compute_raw_leg_estimator_energies(
                    water_leg, estimator=est_mode, auto_equil=bool(auto_equil)
                )
                raw_p = _compute_raw_leg_estimator_energies(
                    prot_leg, estimator=est_mode, auto_equil=bool(auto_equil)
                )
                est_info = _combine_leg_estimator_info(raw_w, raw_p)
                # Never fall back to the stored BAR values under another estimator's label.
                w_vals = raw_w["values"] if raw_w is not None else [float("nan")] * len(w_vals)
                p_vals = raw_p["values"] if raw_p is not None else [float("nan")] * len(p_vals)
                if est_info["status"] != "ok":
                    w_vals = [float("nan")] * len(w_vals)
                    p_vals = [float("nan")] * len(p_vals)
            st = _compute_pairwise_estimator_stats(w_vals, p_vals)
            pair_stats[dm] = st
            fep_reader_data["result"][dm][edge_id] = {
                "from": src,
                "to": dst,
                dm + "_avg": st["avg"] if is_active else None,
                dm + "_sem": st["sem"],
                dm + "_std": st["std"],
            }

        water_qc = replicate_statistics(water_leg["FEP_result"]["dGbar"]["energies"])
        prot_qc = replicate_statistics(prot_leg["FEP_result"]["dGbar"]["energies"])
        water_bar_sem = _leg_analytical_bar_sem(water_leg)
        prot_bar_sem = _leg_analytical_bar_sem(prot_leg)
        ddg_bar_analytical_sem = (
            float(math.sqrt(water_bar_sem ** 2 + prot_bar_sem ** 2))
            if (water_bar_sem is not None and prot_bar_sem is not None)
            else None
        )
        hyst = compute_edge_hysteresis(fep_reader_data, edge_id)

        if water_leg["exists"] and prot_leg["exists"]:
            cons = check_fep_pair_consistency(fep_reader_data, edge_id)
        else:
            cons = {
                "fep": edge_id,
                "fep_stage_match": None,
                "temperature_match": None,
                "lambda_sum_match": None,
                "protein_input_n_lambdas": prot_leg.get("input_n_lambdas"),
                "water_input_n_lambdas": water_leg.get("input_n_lambdas"),
                "consistent": None,
                "consistency_status": "missing_leg",
            }

        edge_metrics[edge_id] = {
            "edge_id": edge_id,
            "from": src,
            "to": dst,
            "active": is_active,
            "same_charge": edge.get("same_charge", True),
            "protocol": edge.get("protocol", "eq"),
            "ddg_bar": pair_stats["ddGbar"]["avg"],
            "ddg_bar_sem": pair_stats["ddGbar"]["sem"],
            "ddg_bar_analytical_sem": ddg_bar_analytical_sem,
            "water_bar_sem": water_bar_sem,
            "protein_bar_sem": prot_bar_sem,
            "ddg_os": pair_stats["ddGos"]["avg"],
            "ddg_zwanzig": pair_stats["ddG"]["avg"],
            "ddg_neq": pair_stats["ddGbar"]["avg"] if edge.get("protocol") == "neq" else None,
            "ddg_exp": edge.get("ddg_exp"),
            "estimator_used": est_info["estimator_used"],
            "estimator_status": est_info["status"],
            "estimator_reason": est_info["reason"],
            "water_n_valid": water_qc["n_valid"],
            "water_n_failed": water_qc["n_failed"],
            "water_n_expected": water_leg.get("n_expected", 0),
            "protein_n_valid": prot_qc["n_valid"],
            "protein_n_failed": prot_qc["n_failed"],
            "protein_n_expected": prot_leg.get("n_expected", 0),
            "water_hysteresis": hyst["water_hysteresis"],
            "protein_hysteresis": hyst["protein_hysteresis"],
            "max_hysteresis": hyst["max_hysteresis"],
            "consistent": cons["consistent"],
            "consistency_status": cons["consistency_status"],
            "has_outputs": bool(
                water_leg["exists"]
                and prot_leg["exists"]
                and (water_qc["n_replicates"] > 0 or prot_qc["n_replicates"] > 0)
            ),
            "setup_not_run": bool(
                not (
                    water_leg["exists"]
                    and prot_leg["exists"]
                    and (water_qc["n_replicates"] > 0 or prot_qc["n_replicates"] > 0)
                )
                and (water_leg.get("has_inputs") or prot_leg.get("has_inputs"))
                and not (water_leg.get("replicates") or prot_leg.get("replicates"))
                and not (water_leg.get("run_data") or prot_leg.get("run_data"))
            ),
        }

    # Cycles & per-edge worst cycle closure error on active graph
    active_fep_data = {
        "result": {
            method: {
                eid: dict(val)
                for eid, val in fep_reader_data["result"][method].items()
                if edge_metrics[eid]["active"]
            }
        }
    }
    raw_cycles = summarize_cycle_closure_qc(active_fep_data, method=method) if active_fep_data["result"][method] else []
    cycles = []  # type: List[Dict[str, Any]]
    worst_ccc_by_pair = {}  # type: Dict[Tuple[str, str], float]

    for cyc in raw_cycles:
        nodes_seq = cyc["cycle"]
        pairs = list(zip(nodes_seq[:-1], nodes_seq[1:]))
        abs_err = cyc["abs_closure_error"]
        if abs_err is not None:
            for a, b in pairs:
                for pair in ((a, b), (b, a)):
                    prev = worst_ccc_by_pair.get(pair)
                    if prev is None or abs_err > prev:
                        worst_ccc_by_pair[pair] = float(abs_err)
        cfg = thresholds or QCThresholds()
        if abs_err is None:
            c_grade = "MISSING"
        elif abs_err > cfg.bad_cycle_error_kcal:
            c_grade = "BAD"
        elif abs_err > cfg.fair_cycle_error_kcal:
            c_grade = "FAIR"
        else:
            c_grade = "GOOD"
        cycles.append(
            {
                **cyc,
                "cycle_label": " → ".join(nodes_seq),
                "pairs": [list(p) for p in pairs],
                "grade": c_grade,
                **CONVERGENCE_STYLES[c_grade],
            }
        )
    cycles.sort(key=lambda c: (c["abs_closure_error"] is None, -(c["abs_closure_error"] or 0.0)))

    # Experimental anchors for CCC MLE
    anchor_map = dict(anchors or {})
    if not anchor_map:
        for nid, meta in nodes_meta.items():
            if nid not in excl_n and meta.get("dg_exp") is not None:
                anchor_map[nid] = float(meta["dg_exp"])

    ccc_input = []
    for eid, row in edge_metrics.items():
        res_entry = fep_reader_data["result"][method][eid]
        ccc_input.append(
            {
                "edge_id": eid,
                "from": row["from"],
                "to": row["to"],
                "ddg": res_entry.get(method + "_avg"),
                "sem": res_entry.get(method + "_sem"),
                "active": row["active"],
            }
        )

    active_nodes_set = {nid for nid in nodes_meta if nid not in excl_n}
    ccc_solution = _solve_cycle_closure_dispatch(
        ccc_input,
        method=cc_mode,
        anchors=anchor_map or None,
        active_nodes=active_nodes_set if active_nodes_set else None,
    )
    ccc_by_id = {e["edge_id"]: e for e in ccc_solution["edges"]}

    edge_rows = []  # type: List[Dict[str, Any]]
    for eid, row in edge_metrics.items():
        worst_ccc = worst_ccc_by_pair.get((row["from"], row["to"]))
        ccc_edge = ccc_by_id.get(eid, {})
        grading = grade_convergence(
            has_outputs=row["has_outputs"],
            n_valid_water=row["water_n_valid"],
            n_expected_water=row["water_n_expected"] or None,
            n_valid_protein=row["protein_n_valid"],
            n_expected_protein=row["protein_n_expected"] or None,
            water_hysteresis=row["water_hysteresis"],
            protein_hysteresis=row["protein_hysteresis"],
            max_hysteresis=row["max_hysteresis"],
            sem=row["ddg_bar_sem"],
            abs_cycle_error=worst_ccc,
            consistent=row["consistent"],
            thresholds=thresholds,
        )
        edge_row = {
            **row,
            "ddg_ccc": ccc_edge.get("ddg_ccc"),
            "ddg_ccc_sem": ccc_edge.get("sem_ccc"),
            "ccc_residual": ccc_edge.get("residual"),
            "worst_ccc": worst_ccc,
            **grading,
        }
        edge_row["status_reason"] = status_reason(edge_row)
        edge_rows.append(edge_row)

    node_rows = []  # type: List[Dict[str, Any]]
    depictions = payload.get("depictions", {})
    for nid in sorted(nodes_meta):
        meta = nodes_meta[nid]
        sol = ccc_solution["nodes"].get(nid, {})
        node_rows.append(
            {
                "node_id": nid,
                "active": nid not in excl_n,
                "dg_ccc": sol.get("dg"),
                "dg_sem": sol.get("sem"),
                "dg_exp": meta.get("dg_exp"),
                "smiles": meta.get("smiles"),
                "formal_charge": meta.get("formal_charge"),
                "component": sol.get("component"),
                "anchored": sol.get("anchored", False),
                "depiction_uri": depictions.get(nid),
            }
        )

    payload["edges"] = edge_rows
    payload["nodes"] = node_rows
    payload["cycles"] = cycles
    used_all = sorted({str(r["estimator_used"]) for r in edge_rows if r.get("estimator_used")})
    status_counts = Counter(str(r.get("estimator_status") or "unknown") for r in edge_rows)
    est_used_str = "+".join(used_all) if used_all else None
    est_support = dict(payload.get("estimator_support") or {})
    payload["ccc_summary"] = {
        "total_chi2": ccc_solution["total_chi2"],
        "total_dof": ccc_solution["total_dof"],
        "n_components": len(ccc_solution["components"]),
        "n_active_edges": sum(1 for r in edge_rows if r["active"]),
        "n_excluded_edges": sum(1 for r in edge_rows if not r["active"]),
        "cycle_closure_method": cc_mode,
        "estimator": est_mode,
        "estimator_used": est_used_str,
        "estimator_status": dict(status_counts),
        "auto_equil": bool(auto_equil),
    }
    payload["estimator_used"] = est_used_str
    payload["estimator_status"] = dict(status_counts)
    payload["estimator_support"] = est_support
    payload["analysis_options"] = {
        "estimator": est_mode,
        "auto_equil": bool(auto_equil),
        "cycle_closure": cc_mode,
    }
    return payload


def load_qligfep_project(
    project_dir: Union[str, Path],
    *,
    mapping_json: Optional[Union[str, Path]] = None,
    use_cache: bool = True,
    force_refresh: bool = False,
    max_workers: int = 8,
    thresholds: Optional[Any] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Load and analyze a QligFEP Eq or NEQ project directory with mtime caching."""
    from QligFEP.project import discover_project

    raw_root = Path(project_dir)
    discovery = discover_project(raw_root)
    resolved_root = discovery.get("resolved_root")
    root = Path(resolved_root) if resolved_root else raw_root
    mapping = _load_mapping_payload(root, mapping_json=mapping_json)
    mapping_path = mapping.get("_mapping_path")

    edge_specs = mapping.get("edges", []) or []
    total_steps = max(3, len(edge_specs) + 3)
    _emit_progress(progress_cb, 1, total_steps, "Scanning {0} QligFEP edges...".format(len(edge_specs)))

    tracked_files = _collect_source_files(root, mapping_path)
    cache = ProjectCache(root, schema_version="qligfep-gui-v3") if use_cache and root.is_dir() else None

    def _compute_raw() -> Dict[str, Any]:
        is_neq_hint = discovery.get("protocol") == "neq"
        raw_edges = {}  # type: Dict[str, Dict[str, Any]]
        if edge_specs:
            workers = max(1, min(int(max_workers), len(edge_specs)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_idx = {
                    pool.submit(_read_single_edge_bundle, root, spec, is_neq_hint): idx
                    for idx, spec in enumerate(edge_specs)
                }
                ordered = [None] * len(edge_specs)  # type: List[Optional[Dict[str, Any]]]
                completed = 0
                for fut in as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    res = fut.result()
                    ordered[idx] = res
                    completed += 1
                    _emit_progress(
                        progress_cb,
                        1 + completed,
                        total_steps,
                        "Reading edge {0} ({1}/{2})".format(res["edge_id"], completed, len(edge_specs)),
                    )
            for res in ordered:
                if res is not None:
                    raw_edges[res["edge_id"]] = res

        nodes_meta = _extract_node_metadata(mapping)
        missing_smiles_nodes = [nid for nid, meta in nodes_meta.items() if not meta.get("smiles")]
        if missing_smiles_nodes:
            sdf_meta = _extract_sdf_smiles(root, missing_smiles_nodes)
            for nid, extra in sdf_meta.items():
                if nid in nodes_meta:
                    if not nodes_meta[nid].get("smiles") and extra.get("smiles"):
                        nodes_meta[nid]["smiles"] = extra["smiles"]
                    if nodes_meta[nid].get("formal_charge") is None and extra.get("formal_charge") is not None:
                        nodes_meta[nid]["formal_charge"] = extra["formal_charge"]

        mol_inputs = {
            nid: meta["smiles"] for nid, meta in nodes_meta.items() if meta.get("smiles")
        }
        _emit_progress(
            progress_cb,
            total_steps - 2,
            total_steps,
            "Generating 2D depictions ({0} ligands)...".format(len(mol_inputs)),
        )
        depictions = depict_ligands_svg_uris(mol_inputs)
        return {
            "project_root": str(root),
            "discovery": discovery,
            "mapping_path": mapping_path,
            "nodes_meta": nodes_meta,
            "depictions": depictions,
            "raw_edges": raw_edges,
            "estimator_support": probe_estimator_support(raw_edges),
        }

    if cache is not None:
        computed = [False]

        def _compute_and_mark() -> Dict[str, Any]:
            computed[0] = True
            return _compute_raw()

        base_payload = cache.get_or_compute("qligfep_raw", tracked_files, _compute_and_mark, force=bool(force_refresh))
        if not computed[0] and edge_specs:
            _emit_progress(progress_cb, total_steps - 2, total_steps, "Loaded cached edge energies")
    else:
        base_payload = _compute_raw()

    _emit_progress(progress_cb, total_steps - 1, total_steps, "Solving cycle closure & QC triage...")
    summary = _recompute_summary(base_payload, thresholds=thresholds)
    _emit_progress(progress_cb, total_steps, total_steps, "QligFEP project ready")
    return summary


def recompute_with_exclusions(
    project_payload: Mapping[str, Any],
    *,
    excluded_edges: Optional[Iterable[str]] = None,
    excluded_nodes: Optional[Iterable[str]] = None,
    anchors: Optional[Mapping[str, float]] = None,
    thresholds: Optional[Any] = None,
    method: str = "ddGbar",
    estimator: str = "bar_qfep",
    auto_equil: bool = False,
    cycle_closure: str = "mle",
) -> Dict[str, Any]:
    """Recompute CCC, cycle closures, and triage grades in memory with toggled exclusions."""
    return _recompute_summary(
        project_payload,
        excluded_edges=excluded_edges,
        excluded_nodes=excluded_nodes,
        anchors=anchors,
        thresholds=thresholds,
        method=method,
        estimator=estimator,
        auto_equil=auto_equil,
        cycle_closure=cycle_closure,
    )


def compute_replicate_allocation_advisor(
    project_payload: Mapping[str, Any],
    *,
    budget: int = 8,
    min_sigma: float = 0.05,
) -> Dict[str, Any]:
    """Rank active edges for additional replicates using ``QligFEP.pipeline.allocation`` (WP-08)."""
    from QligFEP.pipeline.allocation import allocate_replicates, score_next_replicate

    edges_raw = list(project_payload.get("edges") or [])
    nodes_raw = list(project_payload.get("nodes") or [])
    anchors = {
        str(n["node_id"]): float(n["dg_exp"])
        for n in nodes_raw
        if n.get("active", True) and n.get("dg_exp") is not None and math.isfinite(float(n["dg_exp"]))
    }
    alloc_edges: List[Dict[str, Any]] = []
    sigmas: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for e in edges_raw:
        if not e.get("active", True) or str(e.get("from")) == str(e.get("to")):
            continue
        eid = str(e.get("edge_id"))
        w_n = int(e.get("water_n_valid") or 0)
        p_n = int(e.get("protein_n_valid") or 0)
        n_rep = max(1, min(w_n, p_n) if (w_n > 0 and p_n > 0) else max(w_n, p_n, 1))
        sem = e.get("ddg_bar_sem")
        if sem is not None and math.isfinite(float(sem)) and float(sem) > 0.0:
            sigma = max(float(sem) * math.sqrt(float(n_rep)), float(min_sigma))
        else:
            sigma = 0.5
        alloc_edges.append({"edge_id": eid, "from": str(e["from"]), "to": str(e["to"]), "active": True})
        sigmas[eid] = float(sigma)
        counts[eid] = int(n_rep)

    if not alloc_edges:
        return {
            "ranked": [],
            "allocations": [],
            "initial_trace_cov": None,
            "final_trace_cov": None,
        }

    ranked = score_next_replicate(
        alloc_edges,
        sigmas,
        counts,
        anchors=anchors or None,
        min_sigma=min_sigma,
    )
    alloc = allocate_replicates(
        alloc_edges,
        sigmas,
        counts,
        budget=float(max(0, int(budget))),
        anchors=anchors or None,
        min_sigma=min_sigma,
    )
    return {
        "ranked": ranked,
        "allocations": alloc.get("allocations", []),
        "counts_after": alloc.get("counts", {}),
        "initial_trace_cov": alloc.get("initial_trace_cov"),
        "final_trace_cov": alloc.get("final_trace_cov"),
    }


def compute_edge_buried_water_qc(
    project_root: Optional[Union[str, Path]],
    edge_bundle: Optional[Mapping[str, Any]],
    *,
    cutoff: float = 4.5,
) -> Dict[str, Any]:
    """Load or scan WP-13 buried-water diagnostics for a single QligFEP edge."""
    if not edge_bundle:
        return {"available": False, "edge_id": None, "replicates": [], "summary": None, "note": "No edge selected."}

    edge_id = str(edge_bundle.get("edge_id") or "")
    root = Path(str(project_root)) if project_root else None

    # 1. Fast path: precomputed CSV in <root>/buried_water/
    if root is not None and (root / "buried_water" / "buried_water_replicates.csv").is_file():
        import csv as _csv

        rep_rows: List[Dict[str, Any]] = []
        with (root / "buried_water" / "buried_water_replicates.csv").open("r", encoding="utf-8") as fh:
            for row in _csv.DictReader(fh):
                if str(row.get("name", "")) in (edge_id, edge_id.removeprefix("FEP_")):
                    rep_rows.append(dict(row))
        if rep_rows:
            means = [float(r["mean_waters"]) for r in rep_rows if r.get("mean_waters")]
            exchs = [int(float(r["total_exchange_events"])) for r in rep_rows if r.get("total_exchange_events")]
            return {
                "available": True,
                "source": "csv",
                "edge_id": edge_id,
                "replicates": rep_rows,
                "summary": {
                    "n_replicates": len(rep_rows),
                    "mean_waters": float(sum(means) / len(means)) if means else None,
                    "max_waters": max((float(r["max_waters"]) for r in rep_rows if r.get("max_waters")), default=None),
                    "total_exchange_events": sum(exchs),
                },
                "note": f"Loaded {len(rep_rows)} replicate buried-water rows from CSV.",
            }

    # 2. On-demand scan via QligFEP.pipeline.buried_water if kept .dcd files exist
    if root is not None and root.is_dir():
        has_dcd = any((root / leg / edge_id).glob("**/md_*.dcd") for leg in ("1.water", "2.protein"))
        if has_dcd:
            try:
                from QligFEP.pipeline.buried_water import scan_buried_waters

                win_stats, rep_stats = scan_buried_waters(root, cutoff=cutoff, edge=[edge_id])
                if rep_stats:
                    rep_dicts = [r.to_dict() for r in rep_stats]
                    means = [float(r["mean_waters"]) for r in rep_dicts]
                    return {
                        "available": True,
                        "source": "dcd_scan",
                        "edge_id": edge_id,
                        "replicates": rep_dicts,
                        "summary": {
                            "n_replicates": len(rep_dicts),
                            "n_windows": len(win_stats),
                            "mean_waters": float(sum(means) / len(means)) if means else None,
                            "max_waters": max(float(r["max_waters"]) for r in rep_dicts),
                            "total_exchange_events": sum(int(r["total_exchange_events"]) for r in rep_dicts),
                        },
                        "note": f"Scanned {len(win_stats)} windows across {len(rep_dicts)} replicates (cutoff {cutoff:.1f} A).",
                    }
            except Exception as exc:
                return {
                    "available": False,
                    "edge_id": edge_id,
                    "replicates": [],
                    "summary": None,
                    "note": f"Buried-water scan skipped: {exc}",
                }

    return {
        "available": False,
        "edge_id": edge_id,
        "replicates": [],
        "summary": None,
        "note": "No kept md_*.dcd trajectories or buried_water CSV found for this edge.",
    }


def generate_qligfep_resubmit(
    project_payload: Mapping[str, Any],
    selected_edge_ids: Sequence[str],
    *,
    strategy: str = "failed",
    mode: str = "slurm",
    output_path: Optional[Union[str, Path]] = None,
    extra_replicates: int = 2,
    steps: Optional[int] = None,
    step_multiplier: Optional[float] = None,
    n_windows: Optional[int] = None,
    walltime: Optional[str] = None,
    rng_seed: Optional[int] = None,
    apply_changes: bool = True,
) -> Dict[str, Any]:
    """Build ``resubmit_selected.sh`` across both water & protein legs for chosen QligFEP edges."""
    from QligFEP.resubmit import ResubmitTarget, build_resubmit_script

    root = Path(project_payload["project_root"])
    target_set = list(selected_edge_ids)
    targets = []  # type: List[Any]
    for eid in target_set:
        for leg in ("1.water", "2.protein"):
            leg_dir = root / leg / eid
            if leg_dir.is_dir():
                targets.append(
                    ResubmitTarget(
                        workflow="qligfep",
                        directory=leg_dir,
                        label=eid + " (" + leg + ")",
                        leg=leg,
                    )
                )

    out_script = Path(output_path) if output_path is not None else (root / "resubmit_selected.sh")
    return build_resubmit_script(
        targets,
        strategy=strategy,
        mode=mode,
        output_path=out_script,
        extra_replicates=extra_replicates,
        steps=steps,
        step_multiplier=step_multiplier,
        n_windows=n_windows,
        walltime=walltime,
        rng_seed=rng_seed,
        apply_changes=apply_changes,
    )


# ---------------------------------------------------------------------------
# Mode A Helpers: Overview, Network Builder, 3D Restraints, Cluster Export
# ---------------------------------------------------------------------------


def affinity_to_dg_kcal(value: float, unit: str = "kcal/mol", temperature_k: float = DEFAULT_TEMPERATURE_K) -> float:
    """Convert ``kcal/mol``, ``nM``, ``uM``, ``mM``, or ``M`` affinity into ΔG (kcal/mol)."""
    u = unit.strip()
    if u == "kcal/mol":
        return float(value)
    scale = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}.get(u)
    if scale is None:
        raise ValueError("Unsupported affinity unit: " + repr(unit))
    if float(value) <= 0.0:
        raise ValueError("IC50/Ki concentration must be positive")
    return float(KB_KCAL * float(temperature_k) * math.log(float(value) * scale))


def compute_ligand_overview(
    ligands: Union[str, Path, Sequence[Mapping[str, Any]]],
    *,
    param_dir: Optional[Union[str, Path]] = None,
    exp_affinities: Optional[Mapping[str, Tuple[float, str]]] = None,
) -> List[Dict[str, Any]]:
    """Build FEP+-style Ligand Overview rows (2D depiction, charge, FF readiness, exp dG)."""
    records = []  # type: List[Dict[str, Any]]
    mol_by_name = {}  # type: Dict[str, Any]
    pdir = Path(param_dir) if param_dir is not None else None

    if isinstance(ligands, (str, Path)):
        sdf_path = Path(ligands)
        try:
            from rdkit import Chem

            suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
            for idx, mol in enumerate(suppl):
                if mol is None:
                    continue
                name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else "lig_{0}".format(idx + 1)
                if not name:
                    name = "lig_{0}".format(idx + 1)
                charge = int(Chem.GetFormalCharge(mol))
                smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
                mol_by_name[name] = mol
                records.append({"name": name, "formal_charge": charge, "smiles": smiles, "n_atoms": mol.GetNumAtoms()})
        except ImportError:
            pass
    else:
        for idx, item in enumerate(ligands):
            name = str(item.get("name") or item.get("id") or "lig_{0}".format(idx + 1))
            smiles = item.get("smiles")
            charge = item.get("formal_charge")
            n_atoms = item.get("n_atoms")
            if smiles and (charge is None or name not in mol_by_name):
                try:
                    from rdkit import Chem

                    mol = Chem.MolFromSmiles(str(smiles))
                    if mol is not None:
                        mol_by_name[name] = mol
                        if charge is None:
                            charge = int(Chem.GetFormalCharge(mol))
                        if n_atoms is None:
                            n_atoms = mol.GetNumAtoms()
                except ImportError:
                    pass
            records.append(
                {
                    "name": name,
                    "formal_charge": charge if charge is not None else 0,
                    "smiles": smiles or "",
                    "n_atoms": n_atoms,
                }
            )

    uris = depict_ligands_svg_uris(mol_by_name)
    exp_map = exp_affinities or {}

    overview = []  # type: List[Dict[str, Any]]
    for rec in records:
        name = rec["name"]
        has_lib = pdir is not None and (pdir / (name + ".lib")).is_file()
        has_prm = pdir is not None and (pdir / (name + ".prm")).is_file()
        ready = has_lib and has_prm
        dg_exp = None
        if name in exp_map:
            val, unit = exp_map[name]
            dg_exp = affinity_to_dg_kcal(val, unit)

        overview.append(
            {
                **rec,
                "has_lib": has_lib,
                "has_prm": has_prm,
                "param_ready": ready,
                "param_badge": "✓ Ready" if ready else "▲ Missing .lib/.prm",
                "dg_exp": dg_exp,
                "depiction_uri": uris.get(name),
            }
        )
    return overview

# ---------------------------------------------------------------------------
# FEP+-style pair similarity (RDKit MCS + LOMAP-style penalties)
# ---------------------------------------------------------------------------

SIMILARITY_GRADE_COLORS = {"GOOD": "#028E99", "FAIR": "#EA6302", "BAD": "#C13536", "UNSCORED": "#8C97A9"}
SIMILARITY_GOOD = 0.65
SIMILARITY_FAIR = 0.40
CHARGE_CHANGE_PENALTY = 0.6
_SMILES_ATOM_RE = re.compile(r"\[([^\]]+)\]|Br|Cl|[BCNOPSFI]|[bcnops]")
_BRACKET_ELEM_RE = re.compile(r"^\d*([A-Z][a-z]?|[a-z]{1,2})")
_BRACKET_CHARGE_RE = re.compile(r"([+-]+)(\d*)")


def similarity_grade(score: Optional[float]) -> str:
    """Map a 0-1 similarity score onto ``GOOD`` / ``FAIR`` / ``BAD`` FEP edge quality."""
    if score is None:
        return "UNSCORED"
    if float(score) >= SIMILARITY_GOOD:
        return "GOOD"
    if float(score) >= SIMILARITY_FAIR:
        return "FAIR"
    return "BAD"


def _approx_smiles_atoms(smiles: str) -> Tuple[List[str], int]:
    """RDKit-free heavy-atom tokens + net formal charge parsed directly from a SMILES string."""
    tokens = []  # type: List[str]
    charge = 0
    for match in _SMILES_ATOM_RE.finditer(smiles or ""):
        inner = match.group(1)
        if inner is None:
            tokens.append(match.group(0).capitalize())
            continue
        elem = _BRACKET_ELEM_RE.match(inner)
        sym = elem.group(1).capitalize() if elem else inner
        for sign, num in _BRACKET_CHARGE_RE.findall(inner):
            mag = int(num) if num else len(sign)
            charge += mag if sign[0] == "+" else -mag
        if sym != "H":
            tokens.append(sym)
    return tokens, charge


@lru_cache(maxsize=8192)
def _pair_similarity_cached(smiles_a: str, smiles_b: str) -> Tuple[float, int, int, bool, int, int, str]:
    """Return ``(score, mcs_atoms, n_unmatched, same_charge, n_a, n_b, method)`` for a SMILES pair."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFMCS
    except ImportError:
        Chem = None  # type: ignore

    if Chem is not None:
        mol_a = Chem.MolFromSmiles(smiles_a)
        mol_b = Chem.MolFromSmiles(smiles_b)
        if mol_a is None or mol_b is None:
            raise ValueError("Unparseable SMILES pair")
        n_a = int(mol_a.GetNumHeavyAtoms())
        n_b = int(mol_b.GetNumHeavyAtoms())
        same_charge = int(Chem.GetFormalCharge(mol_a)) == int(Chem.GetFormalCharge(mol_b))
        if Chem.MolToSmiles(mol_a) == Chem.MolToSmiles(mol_b):
            mcs_atoms = min(n_a, n_b)
        else:
            res = rdFMCS.FindMCS(
                [mol_a, mol_b],
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                timeout=2,
            )
            mcs_atoms = int(res.numAtoms) if res is not None else 0
        method = "rdkit_mcs"
    else:
        toks_a, q_a = _approx_smiles_atoms(smiles_a)
        toks_b, q_b = _approx_smiles_atoms(smiles_b)
        if not toks_a or not toks_b:
            raise ValueError("Unparseable SMILES pair")
        n_a, n_b = len(toks_a), len(toks_b)
        mcs_atoms = int(sum((Counter(toks_a) & Counter(toks_b)).values()))
        same_charge = q_a == q_b
        method = "approx_composition"

    n_unmatched = max(0, n_a + n_b - 2 * mcs_atoms)
    score = math.exp(-0.1 * float(n_unmatched))
    if not same_charge:
        score *= CHARGE_CHANGE_PENALTY
    return round(float(score), 4), int(mcs_atoms), int(n_unmatched), bool(same_charge), n_a, n_b, method


def compute_pair_similarity(smiles_a: str, smiles_b: str) -> Dict[str, Any]:
    """FEP+/LOMAP-style perturbation similarity between two ligands.

    ``score = exp(-0.1 * max(0, n_a + n_b - 2 * mcs_atoms))`` using an RDKit MCS with
    ``ringMatchesRingOnly`` + ``completeRingsOnly`` (2 s timeout), multiplied by ``0.6`` when the
    net formal charges differ.  Falls back to an element-composition estimate without RDKit.
    """
    empty = {
        "score": 0.0,
        "mcs_atoms": 0,
        "n_unmatched": 0,
        "same_charge": True,
        "grade": "BAD",
        "color": SIMILARITY_GRADE_COLORS["BAD"],
        "n_a": 0,
        "n_b": 0,
        "method": "none",
        "valid": False,
    }  # type: Dict[str, Any]
    if not smiles_a or not smiles_b:
        return empty
    key_a, key_b = sorted((str(smiles_a).strip(), str(smiles_b).strip()))
    try:
        score, mcs_atoms, n_unmatched, same_charge, n_a, n_b, method = _pair_similarity_cached(key_a, key_b)
    except Exception:
        return empty
    grade = similarity_grade(score)
    return {
        "score": score,
        "mcs_atoms": mcs_atoms,
        "n_unmatched": n_unmatched,
        "same_charge": same_charge,
        "grade": grade,
        "color": SIMILARITY_GRADE_COLORS[grade],
        "n_a": n_a,
        "n_b": n_b,
        "method": method,
        "valid": True,
    }


# ---------------------------------------------------------------------------
# Network annotation, metrics & cycle-closure suggestions
# ---------------------------------------------------------------------------


def _node_key(node: Mapping[str, Any]) -> str:
    return str(node.get("id") or node.get("node_id") or node.get("name"))


def _edge_pair(edge: Mapping[str, Any]) -> Tuple[str, str]:
    return str(edge.get("from")), str(edge.get("to"))


def _network_adjacency(network: Mapping[str, Any]) -> Tuple[List[str], Dict[str, set]]:
    ids = [_node_key(n) for n in network.get("nodes", [])]
    adj = {nid: set() for nid in ids}  # type: Dict[str, set]
    for edge in network.get("edges", []):
        a, b = _edge_pair(edge)
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)
    return ids, adj


def _component_labels(ids: Sequence[str], adj: Mapping[str, set]) -> Dict[str, int]:
    labels = {}  # type: Dict[str, int]
    comp = 0
    for start in ids:
        if start in labels:
            continue
        queue = deque([start])
        labels[start] = comp
        while queue:
            cur = queue.popleft()
            for nb in adj.get(cur, ()):
                if nb not in labels:
                    labels[nb] = comp
                    queue.append(nb)
        comp += 1
    return labels


def _bridge_edges(ids: Sequence[str], adj: Mapping[str, set]) -> set:
    """Return undirected bridge edges (``frozenset({a, b})``) of the network graph."""
    bridges = set()
    base = _component_labels(ids, adj)
    n_base = len(set(base.values()))
    seen = set()
    for a in ids:
        for b in adj.get(a, ()):
            key = frozenset((a, b))
            if key in seen:
                continue
            seen.add(key)
            trimmed = {k: set(v) for k, v in adj.items()}
            trimmed[a].discard(b)
            trimmed[b].discard(a)
            if len(set(_component_labels(ids, trimmed).values())) > n_base:
                bridges.add(key)
    return bridges


def _shortest_path(adj: Mapping[str, set], start: str, goal: str) -> List[str]:
    prev = {start: None}  # type: Dict[str, Optional[str]]
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break
        for nb in sorted(adj.get(cur, ())):
            if nb not in prev:
                prev[nb] = cur
                queue.append(nb)
    if goal not in prev:
        return []
    path = [goal]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])  # type: ignore[arg-type]
    return list(reversed(path))


def compute_network_metrics(network: Mapping[str, Any]) -> Dict[str, Any]:
    """Return ``n_nodes``, ``n_edges``, ``n_cycles`` (cyclomatic), ``n_components``, min/avg similarity."""
    ids, adj = _network_adjacency(network)
    labels = _component_labels(ids, adj)
    n_components = len(set(labels.values())) if ids else 0
    n_edges = sum(len(v) for v in adj.values()) // 2
    sims = [
        float(e["similarity"])
        for e in network.get("edges", [])
        if isinstance(e, Mapping) and e.get("similarity") is not None
    ]
    bridges = _bridge_edges(ids, adj) if ids else set()
    cycle_nodes = set()
    for a in ids:
        for b in adj[a]:
            if frozenset((a, b)) not in bridges:
                cycle_nodes.update((a, b))
    return {
        "n_nodes": len(ids),
        "n_edges": n_edges,
        "n_cycles": max(0, n_edges - len(ids) + n_components),
        "n_components": n_components,
        "min_similarity": round(min(sims), 3) if sims else None,
        "avg_similarity": round(sum(sims) / len(sims), 3) if sims else None,
        "n_nodes_in_cycles": len(cycle_nodes),
        "n_intermediates": sum(1 for n in network.get("nodes", []) if n.get("is_intermediate")),
        "n_bad_edges": sum(1 for e in network.get("edges", []) if e.get("sim_grade") == "BAD"),
        "n_charge_changes": sum(1 for e in network.get("edges", []) if e.get("same_charge") is False),
    }


def _annotate_edge(edge: Dict[str, Any], nodes_by_id: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    a, b = _edge_pair(edge)
    na, nb = nodes_by_id.get(a, {}), nodes_by_id.get(b, {})
    smi_a, smi_b = na.get("smiles"), nb.get("smiles")
    if smi_a and smi_b:
        sim = compute_pair_similarity(str(smi_a), str(smi_b))
        if sim["valid"]:
            edge["similarity"] = sim["score"]
            edge["score"] = sim["score"]
            edge["mcs_atoms"] = sim["mcs_atoms"]
            edge["n_unmatched"] = sim["n_unmatched"]
            edge["same_charge"] = sim["same_charge"]
            edge["sim_color"] = sim["color"]
            edge["sim_grade"] = sim["grade"]
            return edge
    edge["similarity"] = None
    edge.setdefault("score", 0.5)
    edge["mcs_atoms"] = None
    edge["n_unmatched"] = None
    edge["same_charge"] = int(na.get("formal_charge") or 0) == int(nb.get("formal_charge") or 0)
    edge["sim_color"] = SIMILARITY_GRADE_COLORS["UNSCORED"]
    edge["sim_grade"] = "UNSCORED"
    return edge


def refresh_network_annotations(network: Mapping[str, Any], *, depictions: bool = False) -> Dict[str, Any]:
    """Return a deep copy of ``network`` with live per-edge similarity + ``network_metrics``.

    With ``depictions=True`` every node with SMILES receives an MCS-aligned 2D SVG ``depiction_uri``.
    """
    updated = deepcopy(dict(network))
    nodes = [dict(n) for n in updated.get("nodes", [])]
    for node in nodes:
        node.setdefault("id", _node_key(node))
    nodes_by_id = {_node_key(n): n for n in nodes}
    if depictions:
        smi_map = {nid: n["smiles"] for nid, n in nodes_by_id.items() if n.get("smiles")}
        uris = depict_ligands_svg_uris(smi_map) if smi_map else {}
        for nid, uri in uris.items():
            nodes_by_id[nid]["depiction_uri"] = uri
    updated["nodes"] = nodes
    updated["edges"] = [_annotate_edge(dict(e), nodes_by_id) for e in updated.get("edges", [])]
    updated["network_metrics"] = compute_network_metrics(updated)
    return updated


def _resolve_focus_edge_pair(
    focus_edge: Optional[Union[str, Sequence[str]]],
    node_ids: Sequence[str],
) -> Optional[Tuple[str, str]]:
    """Parse ``"FEP_a_b"``, ``"a->b"``, or ``("a", "b")`` into a pair of node IDs."""
    if not focus_edge:
        return None
    if isinstance(focus_edge, (list, tuple)) and len(focus_edge) >= 2:
        return (str(focus_edge[0]), str(focus_edge[1]))
    raw = str(focus_edge).strip()
    if not raw:
        return None
    body = raw[4:] if raw.startswith("FEP_") else raw
    known = sorted({str(n) for n in node_ids if n}, key=len, reverse=True)
    for src in known:
        prefix = src + "_"
        if body.startswith(prefix):
            rest = body[len(prefix) :]
            if rest in known:
                return (src, rest)
    if "_" in body:
        left, right = body.split("_", 1)
        return (left, right)
    return None


def suggest_cycle_closure_edges(
    network: Mapping[str, Any],
    max_suggestions: int = 3,
    *,
    focus_edge: Optional[Union[str, Sequence[str]]] = None,
) -> List[Dict[str, Any]]:
    """Suggest high-similarity edges that connect components or close cycles through uncycled ligands.

    When ``focus_edge`` is given (e.g. from a Bad/Fair edge's Detail Drawer), suggestions that
    close or subdivide a cycle involving that edge are ranked first.
    """
    working = {"nodes": list(network.get("nodes", [])), "edges": [dict(e) for e in network.get("edges", [])]}
    smiles = {_node_key(n): n.get("smiles") for n in working["nodes"]}
    focus_pair = _resolve_focus_edge_pair(focus_edge, list(smiles.keys()))
    suggestions = []  # type: List[Dict[str, Any]]
    max_out = max(0, int(max_suggestions))

    for _ in range(max_out):
        ids, adj = _network_adjacency(working)
        if len(ids) < 2:
            break
        labels = _component_labels(ids, adj)
        bridges = _bridge_edges(ids, adj)
        cycle_nodes = set()
        for a in ids:
            for b in adj[a]:
                if frozenset((a, b)) not in bridges:
                    cycle_nodes.update((a, b))

        best = None  # type: Optional[Tuple[Tuple[float, ...], Dict[str, Any]]]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                if b in adj[a]:
                    continue
                if labels[a] != labels[b]:
                    connect, benefit, cycle_len = 1.0, 0, 0
                    reason = "connects separate map components"
                    closes_focus = bool(
                        focus_pair
                        and {labels[a], labels[b]} == {labels.get(focus_pair[0]), labels.get(focus_pair[1])}
                    )
                else:
                    path = _shortest_path(adj, a, b)
                    n_bridge = sum(1 for x, y in zip(path[:-1], path[1:]) if frozenset((x, y)) in bridges)
                    shares_focus_node = bool(focus_pair and (a in focus_pair or b in focus_pair))
                    path_pairs = {frozenset((x, y)) for x, y in zip(path[:-1], path[1:])}
                    closes_focus = bool(
                        focus_pair
                        and (
                            frozenset(focus_pair) in path_pairs
                            or (shares_focus_node and (focus_pair[0] in path or focus_pair[1] in path))
                        )
                    )
                    if n_bridge == 0 and not closes_focus:
                        continue
                    new_nodes = sum(1 for n in path if n not in cycle_nodes)
                    connect, benefit, cycle_len = 0.0, n_bridge + new_nodes, len(path)
                    if closes_focus and n_bridge == 0:
                        reason = "adds a {0}-membered cycle closure chord via {1}–{2}".format(
                            cycle_len, focus_pair[0], focus_pair[1]
                        )
                    else:
                        reason = "closes a {0}-membered cycle covering {1} uncycled ligand(s)".format(cycle_len, new_nodes)
                sim = compute_pair_similarity(str(smiles.get(a) or ""), str(smiles.get(b) or ""))
                score = float(sim["score"]) if sim["valid"] else 0.3
                utility = score * (1.0 + 0.5 * benefit) / (1.0 + 0.15 * max(0, cycle_len - 3))
                if focus_pair is not None:
                    key = (1.0 if closes_focus else 0.0, connect, round(utility, 6), score)
                else:
                    key = (connect, round(utility, 6), score)
                if best is None or key > best[0]:
                    item = {
                        "from": a,
                        "to": b,
                        "similarity": sim["score"] if sim["valid"] else None,
                        "mcs_atoms": sim["mcs_atoms"] if sim["valid"] else None,
                        "sim_grade": sim["grade"] if sim["valid"] else "UNSCORED",
                        "sim_color": sim["color"] if sim["valid"] else SIMILARITY_GRADE_COLORS["UNSCORED"],
                        "reason": reason,
                    }
                    if focus_pair is not None:
                        item["closes_focus"] = bool(closes_focus)
                    best = (key, item)
        if best is None:
            break
        suggestions.append(best[1])
        working["edges"].append({"from": best[1]["from"], "to": best[1]["to"]})
    return suggestions


# ---------------------------------------------------------------------------
# Perturbation network construction & live editing (Mode A)
# ---------------------------------------------------------------------------


def build_perturbation_network(
    ligands: Sequence[Mapping[str, Any]],
    *,
    method: str = "mcs",
    cycle_closure: bool = True,
) -> Dict[str, Any]:
    """Generate an RBFE perturbation map: maximum-similarity spanning tree + cycle-closure chords.

    Every edge carries live ``similarity`` / ``mcs_atoms`` / ``sim_grade`` annotations and the map
    carries ``network_metrics``.
    """
    names = [str(lig.get("name") or lig.get("id")) for lig in ligands]
    charges = {str(lig.get("name") or lig.get("id")): int(lig.get("formal_charge") or 0) for lig in ligands}
    smiles_map = {str(lig.get("name") or lig.get("id")): lig.get("smiles") for lig in ligands}
    depictions = {str(lig.get("name") or lig.get("id")): lig.get("depiction_uri") for lig in ligands}

    nodes = []  # type: List[Dict[str, Any]]
    for n in names:
        node = {"id": n, "formal_charge": charges[n], "smiles": smiles_map[n]}  # type: Dict[str, Any]
        if depictions.get(n):
            node["depiction_uri"] = depictions[n]
        nodes.append(node)

    if len(names) < 2:
        return refresh_network_annotations({"method": method, "nodes": nodes, "edges": []})

    pair_scores = {}  # type: Dict[Tuple[str, str], float]
    use_mcs = len(names) <= 40
    fps = {}  # type: Dict[str, Any]
    if not use_mcs:
        try:
            from rdkit import Chem, DataStructs
            from rdkit.Chem import AllChem

            for n in names:
                mol = Chem.MolFromSmiles(smiles_map[n]) if smiles_map.get(n) else None
                if mol is not None:
                    fps[n] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        except ImportError:
            fps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if use_mcs and smiles_map.get(a) and smiles_map.get(b):
                sim = compute_pair_similarity(str(smiles_map[a]), str(smiles_map[b]))
                pair_scores[(a, b)] = float(sim["score"]) if sim["valid"] else 0.5
            elif a in fps and b in fps:
                from rdkit import DataStructs

                pair_scores[(a, b)] = float(DataStructs.TanimotoSimilarity(fps[a], fps[b]))
            else:
                pair_scores[(a, b)] = 0.5

    candidates = sorted(pair_scores.items(), key=lambda kv: (-kv[1], kv[0]))
    parent = {n: n for n in names}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    chosen = []  # type: List[Tuple[str, str, float]]
    for (a, b), sc in candidates:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra
            chosen.append((a, b, sc))

    edges = [
        {"from": a, "to": b, "score": round(sc, 3), "same_charge": charges[a] == charges[b]}
        for a, b, sc in chosen
    ]
    net = {"method": method, "nodes": nodes, "edges": edges}  # type: Dict[str, Any]

    if cycle_closure and len(names) >= 3:
        extra = max(1, len(names) // 2)
        for sugg in suggest_cycle_closure_edges(net, max_suggestions=extra):
            edges.append(
                {
                    "from": sugg["from"],
                    "to": sugg["to"],
                    "score": sugg["similarity"] if sugg["similarity"] is not None else 0.5,
                    "same_charge": charges[sugg["from"]] == charges[sugg["to"]],
                }
            )
    return refresh_network_annotations(net)


def mutate_network_edge(
    network: Mapping[str, Any],
    action: str,
    source: str,
    target: str,
) -> Dict[str, Any]:
    """Return a copy of ``network`` with an edge added or removed and similarity/metrics refreshed."""
    updated = deepcopy(dict(network))
    edges = list(updated.get("edges", []))
    nodes_by_id = {_node_key(n): n for n in updated.get("nodes", [])}
    act = str(action or "").lower()

    if act in ("delete", "remove"):
        updated["edges"] = [e for e in edges if {str(e["from"]), str(e["to"])} != {str(source), str(target)}]
        return refresh_network_annotations(updated)

    if act == "add":
        if str(source) == str(target):
            raise ValueError("Cannot create self-loop edge")
        if nodes_by_id and (str(source) not in nodes_by_id or str(target) not in nodes_by_id):
            raise ValueError("Unknown ligand in edge: {0} -> {1}".format(source, target))
        exists = any({str(e["from"]), str(e["to"])} == {str(source), str(target)} for e in edges)
        if not exists:
            q_src = nodes_by_id.get(str(source), {}).get("formal_charge", 0)
            q_dst = nodes_by_id.get(str(target), {}).get("formal_charge", 0)
            edges.append({"from": str(source), "to": str(target), "score": 0.5, "same_charge": q_src == q_dst})
            updated["edges"] = edges
        return refresh_network_annotations(updated)

    raise ValueError("Unsupported edge mutation action: " + repr(action))


# ---------------------------------------------------------------------------
# MCS-guided intermediate compound designer
# ---------------------------------------------------------------------------


def _svg_uri_for_smiles(name: str, smiles: str, align_to: Optional[str] = None) -> Optional[str]:
    mols = {name: smiles}  # type: Dict[str, Any]
    if align_to:
        mols["__align_ref__"] = align_to
    return depict_ligands_svg_uris(mols).get(name)


def _non_core_components(mol: Any, core_atoms: Sequence[int]) -> List[Dict[str, Any]]:
    """Group non-MCS heavy atoms into connected substituents with their core attachment indices."""
    core_pos = {int(idx): k for k, idx in enumerate(core_atoms)}
    seen = set()  # type: set
    comps = []  # type: List[Dict[str, Any]]
    for atom in mol.GetAtoms():
        start = atom.GetIdx()
        if start in core_pos or start in seen:
            continue
        stack, atoms, attach = [start], set(), set()
        seen.add(start)
        while stack:
            cur = stack.pop()
            atoms.add(cur)
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                j = nb.GetIdx()
                if j in core_pos:
                    attach.add(core_pos[j])
                elif j not in seen:
                    seen.add(j)
                    stack.append(j)
        comps.append({"atoms": atoms, "attach": attach})
    return comps


def _trim_states(mol: Any, core_atoms: Sequence[int], comp: Mapping[str, Any]) -> List[set]:
    """Stepwise trimmed atom sets for one substituent (removing terminal acyclic atoms / whole rings)."""
    core = set(int(i) for i in core_atoms)
    atoms = set(comp["atoms"])
    ring_info = mol.GetRingInfo()
    units = []  # type: List[set]
    ring_atoms = set()
    for ring in ring_info.AtomRings():
        rset = set(ring) & atoms
        if not rset:
            continue
        merged = [u for u in units if u & rset]
        for u in merged:
            units.remove(u)
            rset |= u
        units.append(rset)
        ring_atoms |= rset
    units.extend({a} for a in atoms - ring_atoms)

    dist = {}  # type: Dict[int, int]
    queue = deque()
    for c in core:
        for nb in mol.GetAtomWithIdx(c).GetNeighbors():
            if nb.GetIdx() in atoms and nb.GetIdx() not in dist:
                dist[nb.GetIdx()] = 1
                queue.append(nb.GetIdx())
    while queue:
        cur = queue.popleft()
        for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
            j = nb.GetIdx()
            if j in atoms and j not in dist:
                dist[j] = dist[cur] + 1
                queue.append(j)
    order = sorted(units, key=lambda u: -min(dist.get(a, 0) for a in u))
    states = []  # type: List[set]
    removed = set()  # type: set
    for unit in order[:-1]:
        removed |= unit
        states.append(set(removed))
    return states


def _assemble_hybrid(
    base: Any,
    base_core: Sequence[int],
    other: Any,
    other_core: Sequence[int],
    keep_comps: Sequence[Mapping[str, Any]],
    graft_comps: Sequence[Mapping[str, Any]],
    drop_atoms: Optional[set] = None,
) -> Optional[Tuple[Any, str]]:
    """Assemble ``base`` MCS core + kept base substituents + grafted ``other`` substituents."""
    from rdkit import Chem

    keep = set(int(i) for i in base_core)
    for comp in keep_comps:
        keep |= set(comp["atoms"])
    if drop_atoms:
        keep -= set(drop_atoms)

    rw = Chem.RWMol()
    base_map = {}  # type: Dict[int, int]
    for idx in sorted(keep):
        atom = Chem.Atom(base.GetAtomWithIdx(idx))
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
        atom.SetNumRadicalElectrons(0)
        base_map[idx] = rw.AddAtom(atom)
    for bond in base.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in base_map and j in base_map:
            rw.AddBond(base_map[i], base_map[j], bond.GetBondType())

    other_to_base = {int(other_core[k]): int(base_core[k]) for k in range(len(base_core))}
    for comp in graft_comps:
        local = {}  # type: Dict[int, int]
        for idx in sorted(comp["atoms"]):
            atom = Chem.Atom(other.GetAtomWithIdx(idx))
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            atom.SetNumRadicalElectrons(0)
            local[idx] = rw.AddAtom(atom)
        for bond in other.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if i in local and j in local:
                rw.AddBond(local[i], local[j], bond.GetBondType())
            elif i in local and j in other_to_base and other_to_base[j] in base_map:
                rw.AddBond(local[i], base_map[other_to_base[j]], bond.GetBondType())
            elif j in local and i in other_to_base and other_to_base[i] in base_map:
                rw.AddBond(local[j], base_map[other_to_base[i]], bond.GetBondType())

    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol)
        check = Chem.MolFromSmiles(smi)
    except Exception:
        return None
    if check is None or "." in smi or check.GetNumHeavyAtoms() < 3:
        return None
    return check, Chem.MolToSmiles(check)


def _harmonic_mean_sim(sim_a: float, sim_b: float) -> float:
    denom = float(sim_a) + float(sim_b)
    if denom <= 0.0:
        return 0.0
    return round(2.0 * float(sim_a) * float(sim_b) / denom, 4)


def _check_chiral_preserved(mol_a: Any, mol_b: Any, mol_i: Any) -> bool:
    """Return True if all defined chiral centers present in A or B are retained when matched."""
    try:
        from rdkit import Chem

        chiral_a = len(Chem.FindMolChiralCenters(mol_a, includeUnassigned=False))
        chiral_b = len(Chem.FindMolChiralCenters(mol_b, includeUnassigned=False))
        if chiral_a == 0 and chiral_b == 0:
            return True
        chiral_i = len(Chem.FindMolChiralCenters(mol_i, includeUnassigned=False))
        return chiral_i >= min(chiral_a, chiral_b)
    except Exception:
        return True


def _try_imerge_intermediates(
    smiles_a: str,
    smiles_b: str,
    *,
    name_a: str,
    name_b: str,
    max_candidates: int,
) -> Optional[List[Dict[str, Any]]]:
    """Delegate intermediate design to ``QligFEP.restraints.intermediates.design_imerge_intermediates`` (Track F5)."""
    try:
        import importlib

        mod = importlib.import_module("QligFEP.restraints.intermediates")
    except ImportError:
        return None
    fn = getattr(mod, "design_imerge_intermediates", None)
    if fn is None:
        return None
    try:
        raw_cands = fn(smiles_a, smiles_b, name_a=name_a, name_b=name_b, max_candidates=max_candidates)
    except Exception:
        return None
    if not raw_cands:
        return []

    direct = compute_pair_similarity(smiles_a, smiles_b)
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_cands[: max(0, int(max_candidates))]):
        cand = dict(item)
        smi = str(cand.get("smiles") or "")
        sim_a = cand.get("sim_to_a")
        sim_b = cand.get("sim_to_b")
        if sim_a is None or sim_b is None:
            pa = compute_pair_similarity(smiles_a, smi)
            pb = compute_pair_similarity(smi, smiles_b)
            sim_a = pa["score"]
            sim_b = pb["score"]
            cand.setdefault("mcs_to_a", pa["mcs_atoms"])
            cand.setdefault("mcs_to_b", pb["mcs_atoms"])
        min_leg = cand.get("min_leg_sim")
        if min_leg is None:
            min_leg = round(min(float(sim_a), float(sim_b)), 4)
        cand["sim_to_a"] = float(sim_a)
        cand["sim_to_b"] = float(sim_b)
        cand["min_leg_sim"] = float(min_leg)
        cand["harmonic_score"] = float(
            cand.get("harmonic_score")
            if cand.get("harmonic_score") is not None
            else _harmonic_mean_sim(float(sim_a), float(sim_b))
        )
        cand.setdefault("direct_sim", direct["score"])
        cand.setdefault("sim_gain", round(float(min_leg) - float(direct["score"]), 4))
        cand.setdefault("chiral_preserved", bool(cand.get("chiral_preserved", True)))
        cand.setdefault("name", f"int_{name_a}_{name_b}_{idx + 1}")
        cand.setdefault("grade", similarity_grade(float(min_leg)))
        if not cand.get("depiction_uri") and smi:
            cand["depiction_uri"] = _svg_uri_for_smiles(cand["name"], smi, align_to=smiles_a)
        cand["source"] = "imerge_fep"
        out.append(cand)
    return out


def design_intermediate_compounds(
    smiles_a: str,
    smiles_b: str,
    *,
    name_a: str = "A",
    name_b: str = "B",
    max_candidates: int = 4,
) -> List[Dict[str, Any]]:
    """Propose sanitized bridge compounds between ``A`` and ``B`` via ``IMERGE-FEP`` (Track F5) or MCS fallback.

    Results are deduplicated by canonical SMILES, exclude ``A``/``B``, and report both
    ``min_leg_sim``, ``harmonic_score``, and ``chiral_preserved``.
    """
    upstream = _try_imerge_intermediates(
        str(smiles_a or ""),
        str(smiles_b or ""),
        name_a=name_a,
        name_b=name_b,
        max_candidates=max_candidates,
    )
    if upstream is not None:
        return upstream

    try:
        from rdkit import Chem
        from rdkit.Chem import rdFMCS
    except ImportError:
        return []

    mol_a = Chem.MolFromSmiles(str(smiles_a or ""))
    mol_b = Chem.MolFromSmiles(str(smiles_b or ""))
    if mol_a is None or mol_b is None:
        return []
    can_a, can_b = Chem.MolToSmiles(mol_a), Chem.MolToSmiles(mol_b)
    if can_a == can_b:
        return []

    res = rdFMCS.FindMCS([mol_a, mol_b], ringMatchesRingOnly=True, completeRingsOnly=True, timeout=2)
    core_q = Chem.MolFromSmarts(res.smartsString) if res is not None and res.smartsString else None
    if core_q is None or core_q.GetNumAtoms() < 2:
        return []
    match_a = mol_a.GetSubstructMatch(core_q)
    match_b = mol_b.GetSubstructMatch(core_q)
    if not match_a or not match_b:
        return []

    kek_a, kek_b = Chem.Mol(mol_a), Chem.Mol(mol_b)
    try:
        Chem.Kekulize(kek_a, clearAromaticFlags=True)
        Chem.Kekulize(kek_b, clearAromaticFlags=True)
    except Exception:
        return []
    comps_a = _non_core_components(kek_a, match_a)
    comps_b = _non_core_components(kek_b, match_b)
    n_core = len(match_a)

    raw = []  # type: List[Tuple[Optional[Tuple[Any, str]], str]]
    side = {"A": (kek_a, match_a, comps_a, kek_b, match_b, comps_b, name_a, name_b)}
    side["B"] = (kek_b, match_b, comps_b, kek_a, match_a, comps_a, name_b, name_a)
    raw.append((_assemble_hybrid(kek_a, match_a, kek_b, match_b, [], []), "Shared MCS scaffold ({0} heavy atoms) of {1} and {2}".format(n_core, name_a, name_b)))
    for key in ("A", "B"):
        base, bcore, bcomps, other, ocore, ocomps, bname, oname = side[key]
        for comp in ocomps:
            kept = [c for c in bcomps if not (c["attach"] & comp["attach"])]
            dropped = sum(len(c["atoms"]) for c in bcomps if c["attach"] & comp["attach"])
            raw.append(
                (
                    _assemble_hybrid(base, bcore, other, ocore, kept, [comp]),
                    "{0} core + {1} substituent ({2} heavy atoms) grafted at MCS atom(s) {3}{4}".format(
                        bname,
                        oname,
                        len(comp["atoms"]),
                        ",".join(str(k + 1) for k in sorted(comp["attach"])),
                        " replacing {0} atom(s)".format(dropped) if dropped else "",
                    ),
                )
            )
        for comp in bcomps:
            others = [c for c in bcomps if c is not comp]
            raw.append(
                (
                    _assemble_hybrid(base, bcore, other, ocore, others, []),
                    "{0} with one substituent removed (\u2212{1} heavy atoms) toward {2}".format(bname, len(comp["atoms"]), oname),
                )
            )
            for drop in _trim_states(base, bcore, comp):
                raw.append(
                    (
                        _assemble_hybrid(base, bcore, other, ocore, bcomps, [], drop_atoms=drop),
                        "{0} with substituent trimmed stepwise (\u2212{1} heavy atoms) toward {2}".format(bname, len(drop), oname),
                    )
                )

    direct = compute_pair_similarity(can_a, can_b)
    seen = {can_a, can_b}
    scored = []  # type: List[Dict[str, Any]]
    for built, rationale in raw:
        if built is None:
            continue
        mol, smi = built
        if smi in seen:
            continue
        seen.add(smi)
        sim_a = compute_pair_similarity(can_a, smi)
        sim_b = compute_pair_similarity(smi, can_b)
        if not (sim_a["valid"] and sim_b["valid"]):
            continue
        min_leg = min(sim_a["score"], sim_b["score"])
        harmonic = _harmonic_mean_sim(sim_a["score"], sim_b["score"])
        chiral_ok = _check_chiral_preserved(mol_a, mol_b, mol)
        scored.append(
            {
                "smiles": smi,
                "sim_to_a": sim_a["score"],
                "sim_to_b": sim_b["score"],
                "mcs_to_a": sim_a["mcs_atoms"],
                "mcs_to_b": sim_b["mcs_atoms"],
                "direct_sim": direct["score"],
                "min_leg_sim": round(min_leg, 4),
                "harmonic_score": harmonic,
                "chiral_preserved": chiral_ok,
                "sim_gain": round(min_leg - float(direct["score"]), 4),
                "formal_charge": int(Chem.GetFormalCharge(mol)),
                "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "rationale": rationale,
                "source": "mcs_fallback",
            }
        )

    scored.sort(key=lambda c: (-c["min_leg_sim"], abs(c["sim_to_a"] - c["sim_to_b"]), c["smiles"]))
    top = scored[: max(0, int(max_candidates))]
    for idx, cand in enumerate(top):
        cand["name"] = "int_{0}_{1}_{2}".format(name_a, name_b, idx + 1)
        cand["grade"] = similarity_grade(cand["min_leg_sim"])
        cand["depiction_uri"] = _svg_uri_for_smiles(cand["name"], cand["smiles"], align_to=can_a)
    return [dict([("name", c.pop("name"))] + list(c.items())) for c in top]


def validate_custom_intermediate(
    smiles: str,
    smiles_a: str,
    smiles_b: str,
    *,
    name: str = "int_custom",
) -> Dict[str, Any]:
    """Parse + sanitize a user-entered intermediate SMILES and score both legs against ``A``/``B``."""
    out = {
        "valid": False,
        "error": "",
        "name": name,
        "smiles": str(smiles or "").strip(),
        "canonical_smiles": "",
        "depiction_uri": None,
        "formal_charge": 0,
        "sim_to_a": None,
        "sim_to_b": None,
        "direct_sim": None,
        "min_leg_sim": None,
        "sim_gain": None,
    }  # type: Dict[str, Any]
    text = out["smiles"]
    if not text:
        out["error"] = "Enter a SMILES string."
        return out
    try:
        from rdkit import Chem
    except ImportError:
        out["error"] = "RDKit is not installed; custom intermediates cannot be validated."
        return out
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        out["error"] = "Invalid SMILES: could not parse or sanitize {0!r}.".format(text)
        return out
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        out["error"] = "Sanitization failed: {0}".format(exc)
        return out
    canonical = Chem.MolToSmiles(mol)
    if "." in canonical:
        out["error"] = "Multiple disconnected fragments are not allowed."
        return out
    out["canonical_smiles"] = canonical
    out["formal_charge"] = int(Chem.GetFormalCharge(mol))
    ref_a = Chem.MolFromSmiles(str(smiles_a or ""))
    ref_b = Chem.MolFromSmiles(str(smiles_b or ""))
    if ref_a is not None and ref_b is not None:
        sim_a = compute_pair_similarity(Chem.MolToSmiles(ref_a), canonical)
        sim_b = compute_pair_similarity(canonical, Chem.MolToSmiles(ref_b))
        direct = compute_pair_similarity(Chem.MolToSmiles(ref_a), Chem.MolToSmiles(ref_b))
        min_leg = min(sim_a["score"], sim_b["score"])
        out.update(
            {
                "sim_to_a": sim_a["score"],
                "sim_to_b": sim_b["score"],
                "direct_sim": direct["score"],
                "min_leg_sim": round(min_leg, 4),
                "sim_gain": round(min_leg - float(direct["score"]), 4),
                "grade": similarity_grade(min_leg),
            }
        )
    out["depiction_uri"] = _svg_uri_for_smiles(name, canonical, align_to=str(smiles_a or "") or None)
    out["valid"] = True
    return out


def insert_intermediate_into_network(
    network: Mapping[str, Any],
    *,
    name: str,
    smiles: str,
    source_a: str,
    target_b: str,
    keep_direct_edge: bool = True,
) -> Dict[str, Any]:
    """Insert a virtual intermediate between ``source_a`` and ``target_b`` with live similarity edges.

    Keeping the direct ``A — B`` edge closes a 3-membered thermodynamic cycle; dropping it replaces the
    hard perturbation by two easier legs.  All edge scores, ``network_metrics`` and depictions are refreshed.
    """
    node_ids = [_node_key(n) for n in network.get("nodes", [])]
    a, b, nm = str(source_a), str(target_b), str(name or "").strip()
    if a not in node_ids or b not in node_ids:
        raise ValueError("Both endpoints must exist in the map: {0}, {1}".format(a, b))
    if a == b:
        raise ValueError("Intermediate endpoints must differ")
    if not nm:
        raise ValueError("Intermediate name must not be empty")
    if nm in node_ids:
        raise ValueError("A ligand named {0!r} already exists in the map".format(nm))

    canonical = str(smiles or "").strip()
    charge = 0
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            raise ValueError("Invalid intermediate SMILES: {0!r}".format(smiles))
        canonical = Chem.MolToSmiles(mol)
        charge = int(Chem.GetFormalCharge(mol))
    except ImportError:
        charge = _approx_smiles_atoms(canonical)[1]
    if not canonical:
        raise ValueError("Intermediate SMILES must not be empty")

    updated = deepcopy(dict(network))
    updated.setdefault("nodes", [])
    updated["nodes"].append(
        {
            "id": nm,
            "smiles": canonical,
            "formal_charge": charge,
            "is_intermediate": True,
            "parents": [a, b],
        }
    )
    edges = [dict(e) for e in updated.get("edges", [])]
    if not keep_direct_edge:
        edges = [e for e in edges if {str(e.get("from")), str(e.get("to"))} != {a, b}]
    edges.append({"from": a, "to": nm, "score": 0.5, "is_intermediate_leg": True})
    edges.append({"from": nm, "to": b, "score": 0.5, "is_intermediate_leg": True})
    updated["edges"] = edges
    return refresh_network_annotations(updated, depictions=True)


def preview_restraint_mapping_3d(
    ligand1: Mapping[str, Any],
    ligand2: Mapping[str, Any],
    *,
    receptor_path: Optional[Union[str, Path]] = None,
    sphere_center: Optional[Sequence[float]] = None,
    sphere_radius: float = 25.0,
    theme: str = "light",
) -> Dict[str, Any]:
    """Compute atom restraint mapping preview + offline 3D MolSceneSpec for an edge."""
    restraint_pairs = []  # type: List[Tuple[int, int]]
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFMCS

        m1 = Chem.MolFromSmiles(ligand1["smiles"]) if ligand1.get("smiles") else None
        m2 = Chem.MolFromSmiles(ligand2["smiles"]) if ligand2.get("smiles") else None
        if m1 is not None and m2 is not None:
            mcs = rdFMCS.FindMCS([m1, m2], ringMatchesRingOnly=True, timeout=2)
            core = Chem.MolFromSmarts(mcs.smartsString) if mcs and mcs.smartsString else None
            if core is not None:
                match1 = m1.GetSubstructMatch(core)
                match2 = m2.GetSubstructMatch(core)
                restraint_pairs = [(int(a), int(b)) for a, b in zip(match1, match2)]
    except ImportError:
        pass

    spec = build_mol_viewer_spec(
        theme=theme,
        receptor_path=receptor_path,
        ligand_paths=[p for p in (ligand1.get("path"), ligand2.get("path")) if p],
        sphere_center=sphere_center,
        sphere_radius=sphere_radius,
        restraint_atoms=[pair[0] for pair in restraint_pairs],
    )
    return {
        "from": ligand1.get("name"),
        "to": ligand2.get("name"),
        "n_restrained_atoms": len(restraint_pairs),
        "restraint_pairs": restraint_pairs,
        "viewer_spec": spec,
    }


QLIGFEP_LEGS: Tuple[Tuple[str, str], ...] = (("2.protein", "protein"), ("1.water", "water"))
_QLIGFEP_TIMESTEPS = ("1fs", "2fs", "3fs", "4fs")
_QLIGFEP_SAMPLINGS = ("linear", "sigmoidal", "exponential", "reverse_exponential", "custom")
_QLIGFEP_SOFTCORE = ("standard", "beutler", "gapsys")
_QLIGFEP_CHARGE_METHODS = ("none", "ion_match", "coalchemical_water")
_QLIGFEP_DEFAULT_TEMPERATURE = 298.0  # CLI default (``-T 298``)


def _fmt_num(value: Any) -> str:
    return "{0:g}".format(float(value))


def _pdb_atom_coords(pdb_path: Path) -> np.ndarray:
    """Extract all ATOM/HETATM XYZ coordinates from a PDB file."""
    coords = []  # type: List[Tuple[float, float, float]]
    for line in pdb_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue
    return np.asarray(coords, dtype=float) if coords else np.empty((0, 3), dtype=float)


def build_qligfep_setup_plan(
    project_dir: Union[str, Path],
    network: Mapping[str, Any],
    *,
    force_field: str = QLIGFEP_FORCE_FIELD,
    protocol: str = "eq",
    cluster: str = "ILF",
    replicates: int = 5,
    windows: int = 11,
    sampling: str = "sigmoidal",
    start: str = "1",
    timestep: str = "2fs",
    softcore_method: str = "standard",
    charge_method: str = "ion_match",
    sphere_radius: float = 25.0,
    water_radius: Optional[float] = None,
    sphere_center: Optional[Sequence[float]] = None,
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Optional[bool] = None,
    nb_precision: str = "double",
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    parallel_chains: bool = False,
    lambda_file: Optional[str] = None,
    hrex: bool = False,
    include_intermediates: bool = False,
    intermediates_smi: Optional[str] = None,
    compact_outputs: Optional[bool] = None,
    scratch_dir: Optional[str] = None,
    minimize: bool = False,
    production: bool = False,
    temperature: Optional[Any] = None,
    cysbonds: Optional[str] = None,
    wath: Optional[float] = None,
) -> Dict[str, Any]:
    """Validate the GUI setup and build the ONE configuration used for preview, export and submission.

    Every edge yields two legs (``2.protein`` then ``1.water``) with a ``qligfep -s <system>``
    command that parses in :func:`QligFEP.CLI.parser_base.parse_arguments`. Requests the CLI
    cannot honour raise :class:`ValueError`.
    """
    from .run_config import LegLaunch, leg_launch_command, scheduler_resources

    if cluster not in CLUSTER_DICT:
        raise ValueError("Unknown cluster profile: " + repr(cluster))
    protocol = str(protocol or "eq").strip().lower()
    if protocol not in ("eq", "neq"):
        raise ValueError("Unknown QligFEP protocol: " + repr(protocol))
    if hrex:
        raise ValueError(
            "HREX is not available through the qligfep CLI (no --hrex option); "
            "disable HREX for exported QligFEP bundles."
        )

    ts_clean = str(timestep or "2fs").strip().lower()
    if ts_clean not in _QLIGFEP_TIMESTEPS:
        raise ValueError("Unsupported timestep {0!r}; choose one of {1}".format(timestep, ", ".join(_QLIGFEP_TIMESTEPS)))
    sampling = str(sampling or "sigmoidal")
    if sampling not in _QLIGFEP_SAMPLINGS:
        raise ValueError("Unsupported lambda sampling: " + repr(sampling))
    softcore_method = str(softcore_method or "standard")
    if softcore_method not in _QLIGFEP_SOFTCORE:
        raise ValueError("Unsupported soft-core method: " + repr(softcore_method))
    charge_method = str(charge_method or "ion_match")
    if charge_method not in _QLIGFEP_CHARGE_METHODS:
        raise ValueError("Unsupported charge method: " + repr(charge_method))
    start = str(start)
    if start not in ("1", "0.5"):
        raise ValueError("Start lambda must be '1' or '0.5', got " + repr(start))

    eff_hmr = float(hmr_mass or 0.0)
    hmr_qatoms_flag = bool(hmr_qatoms)
    eff_thermostat = str(thermostat).strip().lower() if thermostat else None
    eff_tau_t = float(tau_t) if tau_t not in (None, "") else None
    if ts_clean == "4fs":
        if not hmr_qatoms_flag:
            raise ValueError(
                "4fs timestep requires hmr_qatoms=True (--hmr-qatoms) so perturbed Q-atoms are repartitioned."
            )
        if eff_hmr <= 0.0:
            eff_hmr = 3.024
        if eff_thermostat is None:
            eff_thermostat = "csvr"
        if eff_thermostat == "csvr" and eff_tau_t is None:
            eff_tau_t = 100.0
    elif eff_thermostat == "csvr" and eff_tau_t is None:
        eff_tau_t = 100.0
    effective_hmr_qatoms = bool(hmr_qatoms_flag and eff_hmr > 0.0)
    if eff_thermostat is not None and eff_thermostat not in ("berendsen", "csvr"):
        raise ValueError("Unsupported thermostat: " + repr(thermostat))

    cleaned_scratch = str(scratch_dir).strip() if scratch_dir is not None and str(scratch_dir).strip() else None
    cleaned_lambda_file = str(lambda_file).strip() if lambda_file is not None and str(lambda_file).strip() else None
    cleaned_int_smi = (
        str(intermediates_smi).strip() if intermediates_smi is not None and str(intermediates_smi).strip() else None
    )
    if protocol == "eq" and sampling == "custom" and cleaned_lambda_file is None:
        raise ValueError("Custom lambda sampling requires a lambda file (--lambda-file).")
    water_rad_val = float(water_radius) if water_radius not in (None, "") else None
    compact_opt = None if compact_outputs is None else bool(compact_outputs)
    try:
        temp_val = float(temperature) if temperature not in (None, "") else _QLIGFEP_DEFAULT_TEMPERATURE
    except (TypeError, ValueError):
        raise ValueError("Temperature must be a number in K, got " + repr(temperature)) from None
    if not temp_val > 0.0:
        raise ValueError("Temperature must be positive, got " + repr(temperature))
    cysbond_clean = str(cysbonds).strip() if cysbonds not in (None, "") and str(cysbonds).strip() else None
    wath_val = float(wath) if wath not in (None, "") else None
    parsed_center = parse_sphere_center(sphere_center)

    resources = scheduler_resources(cluster)

    if parsed_center is not None:
        center_arr = np.asarray(parsed_center, dtype=float)
        proj_root = Path(project_dir)
        ligand_pdb_map = {}  # type: Dict[str, Path]
        for node in network.get("nodes") or []:
            nm = str(node.get("name") or node.get("id") or "")
            p_raw = node.get("path")
            if p_raw and Path(str(p_raw)).suffix.lower() == ".pdb" and Path(str(p_raw)).is_file():
                ligand_pdb_map[nm] = Path(str(p_raw))
            elif nm and (proj_root / (nm + ".pdb")).is_file():
                ligand_pdb_map[nm] = proj_root / (nm + ".pdb")
        for edge in network.get("edges") or []:
            for nm in (str(edge["from"]), str(edge["to"])):
                if nm not in ligand_pdb_map and (proj_root / (nm + ".pdb")).is_file():
                    ligand_pdb_map[nm] = proj_root / (nm + ".pdb")
        max_r = float(sphere_radius) - 3.0
        if water_rad_val is not None:
            max_r = min(max_r, float(water_rad_val) - 3.0)
        for nm, pdb_path in ligand_pdb_map.items():
            coords = _pdb_atom_coords(pdb_path)
            if coords.size > 0:
                max_dist = float(np.linalg.norm(coords - center_arr, axis=1).max())
                if max_dist > max_r + 1e-9:
                    raise ValueError(
                        f"Ligand {nm!r} atoms reach {max_dist:.2f} A from sphere_center {list(parsed_center)}, "
                        f"exceeding R - 3 A ({max_r:.2f} A)."
                    )

    schema_keys_base = [
        "lig1",
        "lig2",
        "force_field",
        "system",
        "cluster",
        "temperature",
        "sphere_radius",
        "replicates",
        "sphere_center",
    ]
    if protocol == "neq":
        schema_keys_base += ["windows", "timestep", "protocol", "softcore_method"]
    else:
        schema_keys_base += ["sampling", "start", "windows", "timestep", "softcore_method", "charge_method"]
    schema_keys_base += [
        "hmr_mass",
        "hmr_qatoms",
        "fast_nonbond",
        "nb_precision",
        "thermostat",
        "tau_t",
        "parallel_chains",
        "lambda_file",
        "minimize",
        "production",
        "compact_outputs",
        "scratch_dir",
        "wath",
        "water_radius",
        "cysbonds",
    ]

    launcher = "inputfiles/run{0}.sh".format(cluster)
    edges = list(network.get("edges", []))
    legs = []  # type: List[Dict[str, Any]]
    cli_commands = []  # type: List[str]
    for edge in edges:
        lig1, lig2 = str(edge["from"]), str(edge["to"])
        fep_dir = "FEP_{0}_{1}".format(lig1, lig2)
        for leg_dir, system in QLIGFEP_LEGS:
            leg_vals: Dict[str, Any] = {
                "lig1": lig1,
                "lig2": lig2,
                "force_field": str(force_field),
                "system": system,
                "cluster": str(cluster),
                "temperature": temp_val,
                "sphere_radius": float(sphere_radius),
                "replicates": int(replicates),
                "windows": int(windows),
                "timestep": ts_clean,
                "protocol": protocol,
                "hmr_mass": eff_hmr,
                "hmr_qatoms": effective_hmr_qatoms,
                "parallel_chains": bool(parallel_chains),
                "minimize": bool(minimize),
                "production": bool(production),
            }
            if parsed_center is not None:
                leg_vals["sphere_center"] = parsed_center
            if protocol == "neq":
                if softcore_method != "standard":
                    leg_vals["softcore_method"] = softcore_method
            else:
                leg_vals["sampling"] = sampling
                leg_vals["start"] = start
                leg_vals["softcore_method"] = softcore_method
                leg_vals["charge_method"] = charge_method
            if fast_nonbond is not None:
                leg_vals["fast_nonbond"] = "on" if fast_nonbond else "off"
                if fast_nonbond and nb_precision == "mixed":
                    leg_vals["nb_precision"] = "mixed"
            if eff_thermostat is not None:
                leg_vals["thermostat"] = eff_thermostat
            if eff_tau_t is not None:
                leg_vals["tau_t"] = eff_tau_t
            if cleaned_lambda_file is not None:
                leg_vals["lambda_file"] = cleaned_lambda_file
            if compact_opt is not None:
                leg_vals["compact_outputs"] = compact_opt
            if cleaned_scratch is not None:
                leg_vals["scratch_dir"] = cleaned_scratch
            if wath_val is not None:
                leg_vals["wath"] = wath_val
            if system == "water" and water_rad_val is not None:
                leg_vals["water_radius"] = water_rad_val
            if system == "protein" and cysbond_clean is not None:
                leg_vals["cysbonds"] = cysbond_clean

            schema_errs, _schema_warns = validate_schema_options("qligfep", leg_vals)
            if schema_errs:
                raise ValueError(schema_errs[0])
            argv = build_cli_tokens_from_schema("qligfep", leg_vals, keys=schema_keys_base)
            command = " ".join(shlex.quote(tok) for tok in argv)
            charge_from = None
            if system == "water" and edge.get("same_charge") is False and charge_method == "ion_match":
                charge_from = "2.protein/{0}/inputfiles/qprep.out".format(fep_dir)
            workdir = "{0}/{1}".format(leg_dir, fep_dir)
            leg_launch = LegLaunch(name=workdir, workdir=workdir, launcher=launcher)
            launch_argv = leg_launch_command(leg_launch, resources)
            legs.append(
                {
                    "edge": "{0}->{1}".format(lig1, lig2),
                    "from": lig1,
                    "to": lig2,
                    "leg": leg_dir,
                    "system": system,
                    "fep_dir": fep_dir,
                    "workdir": workdir,
                    "argv": argv,
                    "command": command,
                    "protein_charge_from": charge_from,
                    "launcher": launcher,
                    "launch_argv": launch_argv,
                    "launch_command": "cd {0} && {1}".format(
                        shlex.quote(workdir), " ".join(shlex.quote(t) for t in launch_argv)
                    ),
                }
            )
            cli_commands.append(command)

    return {
        "project_dir": str(project_dir),
        "force_field": force_field,
        "protocol": protocol,
        "cluster": cluster,
        "replicates": int(replicates),
        "windows": int(windows),
        "sampling": sampling,
        "start": str(start),
        "timestep": ts_clean,
        "softcore_method": softcore_method,
        "charge_method": charge_method,
        "temperature": temp_val,
        "sphere_radius": float(sphere_radius),
        "water_radius": water_rad_val,
        "sphere_center": [float(x) for x in parsed_center] if parsed_center is not None else None,
        "cysbonds": cysbond_clean,
        "wath": wath_val,
        "hmr_mass": eff_hmr,
        "hmr_qatoms": effective_hmr_qatoms,
        "fast_nonbond": None if fast_nonbond is None else bool(fast_nonbond),
        "nb_precision": nb_precision,
        "thermostat": eff_thermostat,
        "tau_t": eff_tau_t,
        "parallel_chains": bool(parallel_chains),
        "lambda_file": cleaned_lambda_file,
        "hrex": False,
        "include_intermediates": bool(include_intermediates),
        "intermediates_smi": cleaned_int_smi,
        "compact_outputs": compact_opt,
        "scratch_dir": cleaned_scratch,
        "minimize": bool(minimize),
        "production": bool(production),
        "scheduler": resources,
        "n_edges": len(edges),
        "legs": legs,
        "cli_commands": cli_commands,
    }


def _render_qligfep_setup_script(plan: Mapping[str, Any]) -> str:
    """Shell script running every leg's ``qligfep`` command and placing it in its leg directory."""
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "# Generated by Q-FEP GUI: per-leg qligfep setup commands (run from the project root,",
        "# which must hold protein.pdb, water.pdb and the ligand .pdb/.lib/.prm files).",
        'cd "$(dirname "${BASH_SOURCE[0]}")"',
        'mkdir -p 1.water 2.protein',
        "qfep_leg_free() {",
        '    if [ -e "$1" ]; then echo "ERROR: $1 already exists in the project root; remove it first" >&2; exit 1; fi',
        '    if [ -e "$2" ]; then echo "ERROR: $2 already exists; refusing to overwrite" >&2; exit 1; fi',
        "}",
        "qfep_place_leg() {",
        '    if [ ! -d "$1" ]; then echo "ERROR: qligfep did not create $1" >&2; exit 1; fi',
        '    mv "$1" "$2"',
        "}",
        "qfep_protein_charge() {",
        '    "${QFEP_PYTHON:-python}" -c \'import sys; from QligFEP.IO import parse_qprep_total_charge as p; '
        "print(p(sys.argv[1]))' \"$1\"",
        "}",
    ]
    if plan.get("include_intermediates") and plan.get("intermediates_smi"):
        lines.append(
            "# Virtual intermediates are listed in {0}; parametrize them before running this script.".format(
                Path(str(plan["intermediates_smi"])).name
            )
        )
    for leg in plan.get("legs") or []:
        dest = leg["workdir"]
        lines.append("# {0} ({1} leg)".format(leg["edge"], leg["system"]))
        lines.append("qfep_leg_free {0} {1}".format(shlex.quote(leg["fep_dir"]), shlex.quote(dest)))
        cmd = leg["command"]
        if leg.get("protein_charge_from"):
            cmd += ' -pq "$(qfep_protein_charge {0})"'.format(shlex.quote(leg["protein_charge_from"]))
        lines.append(cmd)
        lines.append("qfep_place_leg {0} {1}".format(shlex.quote(leg["fep_dir"]), shlex.quote(dest)))
    return "\n".join(lines) + "\n"


def _slim_network_for_export(network: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop heavy base64 depictions from nodes before writing ``mapping.json``."""
    slim = deepcopy(dict(network))
    slim["nodes"] = [{k: v for k, v in dict(n).items() if k != "depiction_uri"} for n in slim.get("nodes", [])]
    return slim


# Setup parameters recorded in the manifest but not consumed by :func:`build_qligfep_setup_plan`.
_QLIGFEP_MANIFEST_ONLY_KEYS = ("receptor_pdb", "water_pdb", "ligand_files", "param_dir", "map_method")


def export_qligfep_bundle(
    project_dir: Union[str, Path],
    network: Mapping[str, Any],
    setup_params: Mapping[str, Any],
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Write ``1.water/``, ``2.protein/``, ``mapping.json``, ``setup_qligfep.sh``, ``submit_all.sh``, ``qfep_project.json``.

    Preview, per-leg setup commands, the submission wrapper and the manifest are all generated
    from one validated :func:`build_qligfep_setup_plan`. ``submit_all.sh`` fails (exit 1) when
    any leg launcher is missing or fails and records per-leg status / job IDs.

    Virtual intermediates (``is_intermediate`` nodes) are additionally listed in ``intermediates.smi``
    so they can be parametrized before running ``setup_qligfep.sh``.
    """
    from QligFEP import __version__ as _qfep_version
    from QligFEP.project import save_project_manifest
    from .run_config import LegLaunch, render_submit_wrapper

    root = Path(project_dir)
    intermediates = [n for n in network.get("nodes", []) if n.get("is_intermediate") and n.get("smiles")]
    intermediates_path = root / "intermediates.smi" if intermediates else None

    plan_params = {k: v for k, v in dict(setup_params).items() if k not in _QLIGFEP_MANIFEST_ONLY_KEYS}
    if plan_params.get("include_intermediates") and intermediates_path is not None:
        plan_params.setdefault("intermediates_smi", str(intermediates_path))
    # Validate everything before touching the filesystem.
    plan = build_qligfep_setup_plan(root, network, **plan_params)

    root.mkdir(parents=True, exist_ok=True)
    (root / "1.water").mkdir(exist_ok=True)
    (root / "2.protein").mkdir(exist_ok=True)
    if intermediates_path is not None:
        intermediates_path.write_text(
            "".join("{0} {1}\n".format(n["smiles"], _node_key(n)) for n in intermediates),
            encoding="utf-8",
        )

    mapping_path = root / "mapping.json"
    mapping_path.write_text(json.dumps(_slim_network_for_export(network), indent=2) + "\n", encoding="utf-8")

    setup_path = root / "setup_qligfep.sh"
    setup_path.write_text(_render_qligfep_setup_script(plan), encoding="utf-8")
    os.chmod(setup_path, os.stat(setup_path).st_mode | stat.S_IEXEC)

    legs = [LegLaunch(name=leg["workdir"], workdir=leg["workdir"], launcher=leg["launcher"]) for leg in plan["legs"]]
    submit_path = root / "submit_all.sh"
    submit_path.write_text(
        render_submit_wrapper(legs, plan["scheduler"], title="QligFEP legs ({0} edges)".format(plan["n_edges"])),
        encoding="utf-8",
    )
    os.chmod(submit_path, os.stat(submit_path).st_mode | stat.S_IEXEC)

    full_params = dict(plan)
    for extra_k in _QLIGFEP_MANIFEST_ONLY_KEYS:
        if extra_k in setup_params and setup_params.get(extra_k) not in (None, ""):
            full_params[extra_k] = setup_params.get(extra_k)

    manifest_path = save_project_manifest(
        root,
        {
            "workflow": "qligfep",
            "protocol": plan["protocol"],
            "name": root.name,
            "mapping_json": str(mapping_path),
            "qfep_version": _qfep_version,
            "temperature": plan["temperature"],
            "cli_commands": list(plan.get("cli_commands") or []),
            "legs": list(plan.get("legs") or []),
            "scheduler": plan["scheduler"],
            "submit_wrapper": submit_path.name,
            "setup_plan": plan,
            "setup_params": full_params,
            "dry_run": bool(dry_run),
        },
    )

    return {
        "project_dir": str(root),
        "mapping_json": str(mapping_path),
        "submit_all": str(submit_path),
        "setup_script": str(setup_path),
        "intermediates_smi": str(intermediates_path) if intermediates_path else None,
        "qfep_project_json": str(manifest_path),
        "plan": plan,
    }


def _edge_pair_from_item(
    item: Union[str, Sequence[str], Mapping[str, Any]],
    known_edges: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[str, str, str]:
    """Normalize an edge spec or ID into ``(src, dst, fep_dir_name)``."""
    if isinstance(item, Mapping):
        src = str(item.get("from") or item.get("source") or "").strip()
        dst = str(item.get("to") or item.get("target") or "").strip()
        eid = str(item.get("edge_id") or item.get("fep") or ("FEP_{0}_{1}".format(src, dst) if src and dst else ""))
        return src, dst, eid
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        src, dst = str(item[0]).strip(), str(item[1]).strip()
        return src, dst, "FEP_{0}_{1}".format(src, dst)
    raw = str(item or "").strip()
    if known_edges and raw in known_edges:
        ref = known_edges[raw]
        return str(ref.get("from") or ""), str(ref.get("to") or ""), raw
    body = raw[4:] if raw.startswith("FEP_") else raw
    if "_" in body:
        src, dst = body.split("_", 1)
        eid = raw if raw.startswith("FEP_") else "FEP_{0}_{1}".format(src, dst)
        return src, dst, eid
    return "", "", raw


def _leg_dir_has_inputs(leg_dir: Path) -> bool:
    inp = leg_dir / "inputfiles"
    if not inp.is_dir():
        return False
    return bool(
        any(inp.glob("md*.inp"))
        or (inp / "FEP_submit.sh").exists()
        or (inp / "run_neq.sh").exists()
        or (inp / "fep_config.json").exists()
        or (leg_dir / "FEP_submit.sh").exists()
        or any(inp.glob("run*.sh"))
    )


def _leg_dir_has_runs(leg_dir: Path, leg_parsed: Optional[Mapping[str, Any]] = None) -> bool:
    if leg_parsed:
        if leg_parsed.get("replicates") or leg_parsed.get("run_data"):
            return True
    if any(leg_dir.glob("slurm*.out")):
        return True
    for stage_dir in leg_dir.glob("FEP[0-9]*"):
        if stage_dir.is_dir():
            for child in stage_dir.rglob("*"):
                if child.is_file() and (
                    child.name in ("qfep.out", "foreign_bar.json", "energies.npz")
                    or child.suffix in (".en", ".log", ".out", ".fhe")
                    or child.name.startswith("neq_")
                ):
                    return True
    for child in leg_dir.iterdir():
        if child.is_dir() and child.name.isdigit():
            for sub in child.rglob("*"):
                if sub.is_file():
                    return True
    return False


def _classify_single_leg(
    leg_dir: Path,
    leg_name: str,
    leg_parsed: Optional[Mapping[str, Any]],
    *,
    is_session_new: bool,
) -> str:
    if not leg_dir.is_dir():
        return "new" if is_session_new else "missing"
    has_inputs = _leg_dir_has_inputs(leg_dir)
    has_runs = _leg_dir_has_runs(leg_dir, leg_parsed)
    if not has_inputs and not has_runs:
        return "new" if is_session_new else "missing"
    if has_inputs and not has_runs:
        return "setup_not_run"

    info = dict(leg_parsed) if isinstance(leg_parsed, Mapping) else _read_leg_directory(leg_dir, leg_name)
    reps = list(info.get("replicates") or [])
    n_expected = int(info.get("n_expected") or 0)
    if not reps:
        return "failed_partial"
    n_failed = sum(1 for r in reps if r.get("failed") or str(r.get("status") or "").upper() in ("FAILED", "TIMEOUT", "MISSING"))
    n_valid = sum(1 for r in reps if not r.get("failed") and str(r.get("status") or "").upper() not in ("FAILED", "TIMEOUT", "MISSING"))
    if n_failed > 0 or n_valid == 0 or (n_expected > 0 and n_valid < n_expected):
        return "failed_partial"
    return "done"


def classify_qligfep_edge_states(
    project_root: Union[str, Path],
    edges: Sequence[Mapping[str, Any]],
    *,
    session_new_edges: Sequence[Union[str, Sequence[str], Mapping[str, Any]]] = (),
    parsed_edges_by_id: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Classify each perturbation edge as ``done``, ``failed_partial``, ``setup_not_run``, ``missing``, or ``new``.

    Reads ``project_root/1.water/FEP_*`` and ``project_root/2.protein/FEP_*`` strictly read-only.
    """
    root = Path(project_root) if project_root else None
    new_pairs = set()  # type: Set[Tuple[str, str]]
    new_ids = set()  # type: Set[str]
    for item in session_new_edges or ():
        s, d, eid = _edge_pair_from_item(item)
        if s and d:
            new_pairs.add((s, d))
            new_pairs.add((d, s))
        if eid:
            new_ids.add(eid)

    results = {}  # type: Dict[str, Dict[str, Any]]
    for edge in edges or ():
        src, dst, eid = _edge_pair_from_item(edge)
        if not eid:
            continue
        is_new = eid in new_ids or (src, dst) in new_pairs
        parsed = (parsed_edges_by_id or {}).get(eid)
        legs = {}  # type: Dict[str, str]
        for leg in ("1.water", "2.protein"):
            if root is None:
                legs[leg] = "new" if is_new else "missing"
            else:
                leg_parsed = (parsed or {}).get(leg) if isinstance(parsed, Mapping) else None
                legs[leg] = _classify_single_leg(root / leg / eid, leg, leg_parsed, is_session_new=is_new)

        states_set = set(legs.values())
        if "failed_partial" in states_set:
            overall = "failed_partial"
        elif states_set == {"done"}:
            overall = "done"
        elif states_set <= {"new"}:
            overall = "new"
        elif "new" in states_set or "missing" in states_set:
            overall = "new" if is_new and "done" not in states_set and "setup_not_run" not in states_set else "missing"
        elif "setup_not_run" in states_set:
            overall = "setup_not_run"
        else:
            overall = "missing"

        setup_legs = [leg for leg in ("1.water", "2.protein") if legs[leg] in ("new", "missing")]
        submit_legs = [leg for leg in ("1.water", "2.protein") if legs[leg] in ("new", "missing", "setup_not_run")]
        results[eid] = {
            "edge_id": eid,
            "from": src,
            "to": dst,
            "state": overall,
            "legs": legs,
            "setup_legs": setup_legs,
            "submit_legs": submit_legs,
            "setup_needed": bool(setup_legs),
            "submit_needed": bool(submit_legs),
            "locked": overall in ("done", "failed_partial"),
        }
    return results


def export_qligfep_extension(
    project_dir: Union[str, Path],
    network: Mapping[str, Any],
    new_edge_keys: Sequence[Union[str, Sequence[str], Mapping[str, Any]]],
    setup_params: Mapping[str, Any],
    *,
    new_ligands: Optional[Sequence[Union[str, Mapping[str, Any]]]] = None,
    dry_run: bool = True,
) -> Dict[str, Any]:
    """Safely export only newly added / missing / not-yet-run edges of an existing QligFEP project.

    Guarantees:
    - Refuses with ``ValueError`` before writing if any edge in ``new_edge_keys`` is already
      ``done`` or ``failed_partial``.
    - Never touches existing ``done``/``failed_partial`` edge folders, ``setup_qligfep.sh``,
      or ``submit_all.sh``.
    - Backs up existing ``mapping.json`` to ``mapping.<timestamp>.json`` before updating it.
    - Writes timestamped ``setup_extend_<timestamp>.sh`` (setup for New/Missing edges) and
      ``submit_extend_<timestamp>.sh`` (submission for New, Missing, and Setup-not-run edges).
    - Appends an extension entry to ``qfep_project.json["extensions"]`` without overwriting the
      original ``setup_plan`` or parameters.
    """
    from QligFEP import __version__ as _qfep_version
    from QligFEP.project import save_project_manifest

    root = Path(project_dir)
    if not root.is_dir():
        raise ValueError("Project directory does not exist: {0}".format(root))

    edges_list = [dict(e) for e in (network.get("edges") or [])]
    edges_by_id = {}  # type: Dict[str, Dict[str, Any]]
    for edge in edges_list:
        src, dst, eid = _edge_pair_from_item(edge)
        if eid:
            edges_by_id[eid] = {**edge, "edge_id": eid, "from": src, "to": dst}

    requested_ids = []  # type: List[str]
    seen_req = set()  # type: Set[str]
    for item in new_edge_keys or ():
        src, dst, eid = _edge_pair_from_item(item, known_edges=edges_by_id)
        if eid not in edges_by_id and src and dst:
            rev = "FEP_{0}_{1}".format(dst, src)
            if rev in edges_by_id:
                eid = rev
        if not eid or eid not in edges_by_id:
            raise ValueError("Requested extension edge is not present in network: {0}".format(item))
        if eid not in seen_req:
            seen_req.add(eid)
            requested_ids.append(eid)

    classifications = classify_qligfep_edge_states(root, edges_list)
    protected = [eid for eid in requested_ids if classifications.get(eid, {}).get("state") in ("done", "failed_partial")]
    if protected:
        raise ValueError(
            "Refusing to overwrite completed or partial edge folder(s): {0}".format(", ".join(protected))
        )

    setup_edges = [
        edges_by_id[eid]
        for eid in requested_ids
        if classifications.get(eid, {}).get("setup_needed", True)
    ]
    submit_targets = []  # type: List[Tuple[str, str]]
    submit_only_edges = []  # type: List[str]
    added_edges = []  # type: List[str]
    for eid in requested_ids:
        cls = classifications.get(eid, {})
        if cls.get("setup_needed", True):
            added_edges.append(eid)
        else:
            submit_only_edges.append(eid)
        for leg in cls.get("submit_legs") or ("1.water", "2.protein"):
            submit_targets.append((leg, eid))
    # Also include existing setup_not_run edges in submit script if not already listed
    for eid, cls in classifications.items():
        if cls.get("state") == "setup_not_run" and eid not in seen_req:
            submit_only_edges.append(eid)
            for leg in cls.get("submit_legs") or ():
                if (leg, eid) not in submit_targets:
                    submit_targets.append((leg, eid))

    plan_kwargs = {
        k: v for k, v in dict(setup_params).items() if k not in _QLIGFEP_MANIFEST_ONLY_KEYS and v is not None
    }
    ext_network = {"nodes": list(network.get("nodes") or []), "edges": setup_edges}
    plan = build_qligfep_setup_plan(root, ext_network, **plan_kwargs)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    mapping_path = root / "mapping.json"
    existing_map_source = next(
        (root / cand for cand in ("mapping.json", "lomap.json", "qmap.json") if (root / cand).is_file()),
        None,
    )
    mapping_backup_path = None  # type: Optional[Path]
    if existing_map_source is not None:
        mapping_backup_path = root / "{0}.{1}.json".format(existing_map_source.stem, stamp)
        shutil.copy2(existing_map_source, mapping_backup_path)
    mapping_path.write_text(json.dumps(_slim_network_for_export(network), indent=2) + "\n", encoding="utf-8")

    # Create ONLY missing/new leg/inputfiles folders — never touch done/failed_partial/setup_not_run
    for edge in setup_edges:
        eid = edge["edge_id"]
        cls = classifications.get(eid, {})
        for leg in cls.get("setup_legs") or ("1.water", "2.protein"):
            leg_root = root / leg
            leg_root.mkdir(exist_ok=True)
            (leg_root / eid / "inputfiles").mkdir(parents=True, exist_ok=True)

    setup_extend_path = root / "setup_extend_{0}.sh".format(stamp)
    setup_extend_path.write_text(_render_qligfep_setup_script(plan), encoding="utf-8")
    os.chmod(setup_extend_path, os.stat(setup_extend_path).st_mode | stat.S_IEXEC)

    from .run_config import LegLaunch, render_submit_wrapper

    launcher = "inputfiles/run{0}.sh".format(plan["cluster"])
    ext_legs = [
        LegLaunch(name="{0}/{1}".format(leg, eid), workdir="{0}/{1}".format(leg, eid), launcher=launcher)
        for leg, eid in submit_targets
    ]
    submit_extend_path = root / "submit_extend_{0}.sh".format(stamp)
    submit_extend_path.write_text(
        render_submit_wrapper(
            ext_legs,
            plan["scheduler"],
            title="QligFEP extension submit ({0} legs)".format(len(ext_legs)),
            status_file="submit_extend_{0}_status.tsv".format(stamp),
        ),
        encoding="utf-8",
    )
    os.chmod(submit_extend_path, os.stat(submit_extend_path).st_mode | stat.S_IEXEC)

    involved_nodes = {e["from"] for e in setup_edges} | {e["to"] for e in setup_edges}
    intermediates = [
        n
        for n in network.get("nodes", [])
        if n.get("smiles")
        and (n.get("is_intermediate") or n.get("param_ready") is False)
        and (_node_key(n) in involved_nodes or not setup_edges)
    ]
    intermediates_path = None  # type: Optional[Path]
    if intermediates:
        intermediates_path = root / "intermediates_extend_{0}.smi".format(stamp)
        intermediates_path.write_text(
            "".join("{0} {1}\n".format(n["smiles"], _node_key(n)) for n in intermediates),
            encoding="utf-8",
        )

    manifest_file = root / "qfep_project.json"
    existing_manifest = {}  # type: Dict[str, Any]
    if manifest_file.is_file():
        try:
            loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_manifest = loaded
        except (OSError, ValueError):
            existing_manifest = {}

    if not existing_manifest:
        existing_manifest = {
            "workflow": "qligfep",
            "protocol": plan["protocol"],
            "name": root.name,
            "mapping_json": str(mapping_path),
            "qfep_version": _qfep_version,
            "dry_run": bool(dry_run),
        }
    else:
        existing_manifest["mapping_json"] = str(mapping_path)

    ext_list = list(existing_manifest.get("extensions") or [])
    added_lig_names = []  # type: List[str]
    for lig in new_ligands or ():
        if isinstance(lig, Mapping):
            nm = str(lig.get("name") or lig.get("node_id") or lig.get("id") or "").strip()
        else:
            nm = str(lig or "").strip()
        if nm:
            added_lig_names.append(nm)
    ext_list.append(
        {
            "timestamp": stamp,
            "added_edges": added_edges,
            "submit_only_edges": submit_only_edges,
            "added_ligands": added_lig_names,
            "cli_commands": list(plan.get("cli_commands") or []),
            "setup_script": str(setup_extend_path),
            "submit_script": str(submit_extend_path),
            "mapping_backup": str(mapping_backup_path) if mapping_backup_path else None,
            "intermediates_smi": str(intermediates_path) if intermediates_path else None,
            "qfep_version": _qfep_version,
            "dry_run": bool(dry_run),
        }
    )
    existing_manifest["extensions"] = ext_list
    manifest_path = save_project_manifest(root, existing_manifest)

    return {
        "project_dir": str(root),
        "timestamp": stamp,
        "mapping_json": str(mapping_path),
        "mapping_backup": str(mapping_backup_path) if mapping_backup_path else None,
        "setup_script": str(setup_extend_path),
        "submit_script": str(submit_extend_path),
        "intermediates_smi": str(intermediates_path) if intermediates_path else None,
        "qfep_project_json": str(manifest_path),
        "added_edges": added_edges,
        "submit_only_edges": submit_only_edges,
        "plan": plan,
    }
