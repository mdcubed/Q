"""Pure-Python service & Plotly visualization backend for QresFEP GUI (Phase 4).

Provides Mode A (PDB parsing, Alanine Scan generator, shared `-cog` vs per-mutation
sphere boundary validation, setup plan & offline cluster bundle export) and Mode B
(mutation triage, 3D protein ΔΔG diverging heatmap mapping, 4-panel stage-split
forward/reverse ΔG(λ) curves honoring `_stage_direction`, ΔΔG ± SEM bar chart,
experimental correlation scatter, and targeted stage resubmission via `resubmit.py`).

Never imports `dash` at module scope so tests and CLI callers run without [gui] extras.
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _import_plotly():
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    return go, pio, make_subplots

from QligFEP.forcefields.registry import default_forcefield, get_forcefield, list_forcefields
from QligFEP.gui.cache import ProjectCache
from QligFEP.gui.components.mol_viewer import build_mol_viewer_spec
from QligFEP.gui.services.option_schema import build_cli_tokens_from_schema, validate_schema_options
from QligFEP.gui.tabs.cluster_tab import get_all_profiles
from QligFEP.resfep_protocols import DEFAULT_PRODUCTION_STEPS

QRESFEP_FORCE_FIELDS = list_forcefields("qresfep")
QRESFEP_FORCE_FIELD = default_forcefield("qresfep")


def qresfep_forcefield_options() -> List[Dict[str, str]]:
    """Return dropdown options for QresFEP force fields, including registry status."""
    options = []  # type: List[Dict[str, str]]
    for ff_id in list_forcefields("qresfep"):
        spec = get_forcefield(ff_id)
        options.append({"label": f"{ff_id} ({spec.status})", "value": ff_id})
    return options
QRESFEP_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "qresfep2": {
        "windows": 50,
        "sampling": "sigmoidal",
        "tripeptide_flanks": "Z",
        "production_steps": DEFAULT_PRODUCTION_STEPS,
        "label": "QresFEP-2 (-w 50 -s sigmoidal -t Z)",
    },
    "manuscript": {
        "windows": 50,
        "sampling": "exponential",
        "tripeptide_flanks": "A",
        "production_steps": DEFAULT_PRODUCTION_STEPS,
        "label": "Manuscript (-w 50 -s exponential -t A)",
    },
    "custom": {
        "label": "Custom",
    },
}
_CHARGED_RESIDUES = frozenset({"ARG", "ASP", "GLU", "LYS", "HIP"})


def get_qresfep_protocol_defaults(protocol: str) -> Dict[str, Any]:
    """Return default parameters for a named QresFEP protocol preset."""
    key = str(protocol or "custom").strip().lower()
    return dict(QRESFEP_PROTOCOLS.get(key, {}))
CENTRE_ATOMS = ("CB", "HA3")
SOLVENT_RESIDUES = frozenset({"HOH", "SOL", "WAT", "TIP3", "T3P"})
PYMOL_RESIDUES = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)
SUPPORTED_SIDE_CHAINS = frozenset(
    {
        "ALA", "ARG", "ARN", "ASH", "ASN", "ASP", "CYS", "GLH", "GLN", "GLU",
        "GLY", "HID", "HIE", "HIP", "ILE", "LEU", "LYN", "LYS", "MET", "PHE",
        "SER", "THR", "TRP", "TYR", "VAL",
    }
)
_AA_1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIE", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

# Canonical amino acid residue names (including Q protonation variants)
_CANONICAL_AA = SUPPORTED_SIDE_CHAINS | frozenset({"PRO", "CYX", "HIS", "GLX"})
_ION_RESIDUES = frozenset({"NA", "CL", "SOD", "CLA", "CHL", "K", "MG", "CA", "ZN"})


@dataclass(frozen=True)
class _ParsedMutation:
    wild_type: str
    position: int
    mutant: str
    chain: str

    @property
    def name(self) -> str:
        return f"{self.wild_type}{self.position}{self.mutant}"

    @property
    def mutant_pdb_name(self) -> str:
        return f"{self.mutant}{self.position}.pdb"

    @classmethod
    def from_string(cls, mutation: str, chain: str) -> "_ParsedMutation":
        parts = re.split(r"(\d+)", mutation.strip())
        if len(parts) != 3 or not parts[1].isdigit():
            raise ValueError(
                f"Could not read {mutation!r}; expected <wild-type><position><mutant>, e.g. LEU39ALA"
            )
        codes = []  # type: List[str]
        for raw in (parts[0], parts[2]):
            c = raw.upper()
            if len(c) == 1:
                if c not in _AA_1_TO_3:
                    raise ValueError(f"Unknown 1-letter amino acid code {raw!r} in {mutation!r}")
                c = _AA_1_TO_3[c]
            elif len(c) != 3 or not c.isalpha():
                raise ValueError(f"Unknown amino acid code {raw!r} in {mutation!r}")
            codes.append(c)
        return cls(wild_type=codes[0], position=int(parts[1]), mutant=codes[1], chain=chain)

# MD³ Colorblind-safe working tokens & Light/Dark figure styles (zero gold in light)
QRESFEP_GRADE_COLORS = {
    "GOOD": "#028E99",
    "FAIR": "#EA6302",
    "BAD": "#C13536",
    "FAILED": "#C13536",
    "MISSING": "#8C97A9",
}

DIVERGING_SCALE = (
    (0.0, "#028E99"),  # Stabilizing (ΔΔG < 0): MD³ Teal
    (0.5, "#FBF9F3"),  # Neutral (ΔΔG = 0): MD³ Cream
    (1.0, "#C13536"),  # Destabilizing (ΔΔG > 0): MD³ Crimson
)

_PLOT_THEMES = {
    "light": {
        "paper_bg": "#FFFFFF",
        "plot_bg": "#FFFFFF",
        "ink": "#0B1A33",
        "sub_ink": "#4D5B78",
        "grid": "#E5E9F0",
        "zero_line": "rgba(11, 26, 51, 0.45)",
        "accent": "#2A5A99",
        "fwd_color": "#0167A8",
        "rev_color": "#EA6302",
        "bar_color": "#028E99",
        "exp_marker": "#0B1A33",
        "band_fill": "rgba(140, 151, 169, 0.22)",
        "band2_fill": "rgba(140, 151, 169, 0.12)",
    },
    "dark": {
        "paper_bg": "#112A52",
        "plot_bg": "#0B1A33",
        "ink": "#F3EEDF",
        "sub_ink": "#B9C4D8",
        "grid": "rgba(159, 180, 220, 0.18)",
        "zero_line": "rgba(243, 238, 223, 0.55)",
        "accent": "#D4AF5A",
        "fwd_color": "#D4AF5A",
        "rev_color": "#EA6302",
        "bar_color": "#028E99",
        "exp_marker": "#F3EEDF",
        "band_fill": "rgba(140, 151, 169, 0.22)",
        "band2_fill": "rgba(140, 151, 169, 0.12)",
    },
}


def _qfep_template_arg() -> Optional[str]:
    _, pio, _ = _import_plotly()
    if "qfep" not in pio.templates:
        from QligFEP.gui.components.graph_view import register_qfep_template

        register_qfep_template(set_default=True)
    return "qfep" if "qfep" in pio.templates else None


def format_qresfep_status_reason(row: Mapping[str, Any], *, short: bool = False) -> str:
    """Format existing QresFEP QC ``reasons`` into a concise human-readable reason (read-only)."""
    raw_reasons = [str(r) for r in (row.get("reasons") or []) if str(r).strip()]
    if not raw_reasons:
        st = str(row.get("status") or "MISSING").upper()
        return "" if short else ("All QC checks passed" if st == "GOOD" else "No outputs")

    formatted = []  # type: List[str]
    for tok in raw_reasons:
        if tok == "missing_outputs":
            formatted.append("missing outputs")
        elif tok == "input_mismatch":
            formatted.append("input mismatch")
        elif tok.startswith(("high_hysteresis(", "moderate_hysteresis(")):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"hysteresis {inner.replace('>', ' > ')} kcal/mol")
        elif tok.startswith(("high_sem(", "elevated_sem(")):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"SEM {inner.replace('>', ' > ')} kcal/mol")
        elif tok.startswith("protein_partial_failures("):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"protein reps {inner}")
        elif tok.startswith("tripeptide_partial_failures("):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"tripeptide reps {inner}")
        elif tok.startswith("protein_insufficient_replicates("):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"protein reps {inner.replace('<', ' < ')}")
        elif tok.startswith("tripeptide_insufficient_replicates("):
            inner = tok.split("(", 1)[1].rstrip(")")
            formatted.append(f"tripeptide reps {inner.replace('<', ' < ')}")
        else:
            formatted.append(tok.replace("_", " "))
    return formatted[0] if short else " \u00b7 ".join(formatted)


def qresfep_row_flags(row: Mapping[str, Any], *, is_excluded: bool = False) -> List[str]:
    """Return applicable triage flag keys for a QresFEP mutation row (read-only)."""
    flags = []  # type: List[str]
    raw_reasons = " ".join(str(r) for r in (row.get("reasons") or []))
    rep_pairs = (
        ("protein_fep1_ok", "protein_fep1_total"),
        ("protein_fep2_ok", "protein_fep2_total"),
        ("tripeptide_fep1_ok", "tripeptide_fep1_total"),
        ("tripeptide_fep2_ok", "tripeptide_fep2_total"),
    )
    has_rep_gap = any(
        int(row.get(ok_k) or 0) < int(row.get(tot_k) or 0)
        for ok_k, tot_k in rep_pairs
        if int(row.get(tot_k) or 0) > 0
    )
    if (
        has_rep_gap
        or str(row.get("status") or "").upper() in ("FAILED", "MISSING")
        or "partial_failures" in raw_reasons
        or "insufficient_replicates" in raw_reasons
        or "missing_outputs" in raw_reasons
    ):
        flags.append("failed_reps")
    hyst = row.get("max_hysteresis")
    if (hyst is not None and float(hyst) > 0.5) or "hysteresis" in raw_reasons:
        flags.append("high_hyst")
    sem = row.get("ddg_sem")
    if (sem is not None and float(sem) > 0.5) or "sem(" in raw_reasons:
        flags.append("high_sem")
    if row.get("needs_resubmit"):
        flags.append("needs_resubmit")
    if is_excluded:
        flags.append("excluded")
    return flags


def compute_qresfep_summary_stats(
    triage_rows: Sequence[Mapping[str, Any]],
    excluded_mutations: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute counts and experimental correlation stats over non-excluded QresFEP rows (read-only)."""
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    active_rows = [r for r in triage_rows if str(r.get("mutation")) not in excl_set]
    n_good = sum(1 for r in active_rows if r.get("status") == "GOOD")
    n_fair = sum(1 for r in active_rows if r.get("status") == "FAIR")
    n_bad = sum(1 for r in active_rows if r.get("status") in {"BAD", "FAILED"})
    n_missing = sum(1 for r in active_rows if r.get("status") == "MISSING")

    scored = [
        r for r in active_rows if r.get("ddg") is not None and r.get("exp_ddg") is not None
    ]
    metrics = {
        "n_exp": len(scored),
        "rmse": None,
        "mue": None,
        "pearson_r": None,
        "r2": None,
        "spearman_rho": None,
        "kendall_tau": None,
    }  # type: Dict[str, Any]
    if scored:
        calc_arr = np.asarray([float(r["ddg"]) for r in scored], dtype=float)
        exp_arr = np.asarray([float(r["exp_ddg"]) for r in scored], dtype=float)
        diff = calc_arr - exp_arr
        metrics["rmse"] = float(np.sqrt(np.mean(diff**2)))
        metrics["mue"] = float(np.mean(np.abs(diff)))
        if len(scored) >= 2 and np.std(calc_arr) > 1e-12 and np.std(exp_arr) > 1e-12:
            pr, _ = pearsonr(exp_arr, calc_arr)
            sr, _ = spearmanr(exp_arr, calc_arr)
            kt, _ = kendalltau(exp_arr, calc_arr)
            metrics["pearson_r"] = float(pr)
            metrics["r2"] = float(pr * pr)
            metrics["spearman_rho"] = float(sr)
            metrics["kendall_tau"] = float(kt)

    return {
        "total": len(triage_rows),
        "active": len(active_rows),
        "excluded_count": len([r for r in triage_rows if str(r.get("mutation")) in excl_set]),
        "good": n_good,
        "fair": n_fair,
        "bad": n_bad,
        "missing": n_missing,
        "metrics": metrics,
    }


def get_plot_theme(theme: str = "light") -> Dict[str, str]:
    """Return MD³ plot palette for ``light`` or ``dark`` mode."""
    return dict(_PLOT_THEMES["dark" if theme == "dark" else "light"])


def _fmt_minus(value: float, fmt: str = ".2f") -> str:
    """Format a signed float using Unicode minus ``−`` (U+2212) per MD³ typography."""
    if value is None or not math.isfinite(value):
        return "—"
    formatted = f"{abs(value):{fmt}}"
    return f"\u2212{formatted}" if value < 0 else f"+{formatted}" if value > 0 else formatted


def _lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = round(r1 + (r2 - r1) * t)
    g = round(g1 + (g2 - g1) * t)
    b = round(b1 + (b2 - b1) * t)
    return f"#{r:02X}{g:02X}{b:02X}"


def ddg_to_diverging_color(value: Optional[float], vmax: float = 3.0) -> str:
    """Map ΔΔG (kcal/mol) onto colorblind-safe diverging Teal (#028E99)–Cream (#FBF9F3)–Crimson (#C13536)."""
    if value is None or not math.isfinite(float(value)):
        return QRESFEP_GRADE_COLORS["MISSING"]
    cap = max(0.25, float(vmax))
    norm = max(-1.0, min(1.0, float(value) / cap))
    if norm < 0.0:
        return _lerp_hex("#FBF9F3", "#028E99", abs(norm))
    return _lerp_hex("#FBF9F3", "#C13536", norm)


# ---------------------------------------------------------------------------
# Mode A: PDB Residue / Ligand Parsing, Alanine Scan & Setup Plan
# ---------------------------------------------------------------------------


def parse_pdb_residues(pdb_path: Union[str, Path]) -> Dict[str, Any]:
    """Parse protein residues and non-protein ligands/heteroatoms from a PDB file cleanly."""
    path = Path(pdb_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDB structure not found: {path}")

    grouped = {}  # type: Dict[Tuple[str, int, str], List[Dict[str, Any]]]
    atom_count = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")) or len(line) < 54:
            continue
        atom_count += 1
        atom_name = line[12:16].strip()
        resname = line[17:21].strip()
        chain = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26].strip())
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        if resname in SOLVENT_RESIDUES or resname in _ION_RESIDUES:
            continue
        key = (chain, resseq, resname)
        grouped.setdefault(key, []).append(
            {
                "atom_name": atom_name,
                "record": line[:6].strip(),
                "xyz": xyz,
                "serial": int(line[6:11].strip()) if line[6:11].strip().isdigit() else atom_count,
            }
        )

    residues = []  # type: List[Dict[str, Any]]
    ligands = []  # type: List[Dict[str, Any]]
    chains_set = set()  # type: Set[str]

    for (chain, resseq, resname), atoms in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        coords = np.asarray([a["xyz"] for a in atoms], dtype=float)
        centroid = coords.mean(axis=0).tolist()
        center_atom = None
        center_xyz = None
        for cname in CENTRE_ATOMS:
            for a in atoms:
                if a["atom_name"] == cname:
                    center_atom = cname
                    center_xyz = list(a["xyz"])
                    break
            if center_xyz is not None:
                break
        if center_xyz is None:
            for a in atoms:
                if a["atom_name"] == "CA":
                    center_atom = "CA"
                    center_xyz = list(a["xyz"])
                    break
        if center_xyz is None:
            center_atom = atoms[0]["atom_name"]
            center_xyz = list(centroid)

        is_protein = resname in _CANONICAL_AA and all(a["record"] == "ATOM" for a in atoms)
        entry = {
            "chain": chain,
            "position": int(resseq),
            "resname": resname,
            "label": f"{resname}{resseq} ({chain})",
            "center_atom": center_atom,
            "center_xyz": [round(float(x), 3) for x in center_xyz],
            "centroid_xyz": [round(float(x), 3) for x in centroid],
            "n_atoms": len(atoms),
            "coords": coords.tolist(),
            "is_protein": is_protein,
        }
        if is_protein:
            chains_set.add(chain)
            residues.append(entry)
        else:
            ligands.append(entry)

    return {
        "path": str(path),
        "raw_atom_count": atom_count,
        "chains": sorted(chains_set) or ["A"],
        "residues": residues,
        "ligands": ligands,
    }


def _resolve_scan_anchor_coords(
    parsed: Mapping[str, Any],
    *,
    chain: str,
    anchor_mode: str = "ligand",
    anchor_resname: Optional[str] = None,
    anchor_xyz: Optional[Sequence[float]] = None,
    anchor_position: Optional[int] = None,
) -> Tuple[np.ndarray, str]:
    """Resolve N×3 coordinates of the ligand, coordinate point, or anchor residue for Alanine Scan."""
    if anchor_mode == "coords" or anchor_xyz is not None:
        if anchor_xyz is None or len(anchor_xyz) != 3:
            raise ValueError("Shared coordinate anchor requires 3 values (x, y, z)")
        pts = np.asarray([[float(anchor_xyz[0]), float(anchor_xyz[1]), float(anchor_xyz[2])]], dtype=float)
        return pts, f"({pts[0, 0]:.2f}, {pts[0, 1]:.2f}, {pts[0, 2]:.2f})"

    if anchor_mode == "residue" and anchor_position is not None:
        for r in parsed["residues"]:
            if r["chain"] == chain and int(r["position"]) == int(anchor_position):
                return np.asarray(r["coords"], dtype=float), f"{r['resname']}{r['position']} ({chain})"
        raise ValueError(f"Anchor residue {anchor_position} in chain {chain} not found")

    # Ligand / HETATM anchor search
    ligands = list(parsed.get("ligands") or [])
    if anchor_resname:
        target = anchor_resname.strip().upper()
        matched = [lig for lig in ligands if lig["resname"].upper() == target]
        if matched:
            pts = np.vstack([np.asarray(m["coords"], dtype=float) for m in matched])
            return pts, f"Ligand {target}"
        # Also allow residue match by name in case ligand residue is ATOM without HETATM
        matched_res = [r for r in parsed["residues"] if r["resname"].upper() == target]
        if matched_res:
            pts = np.vstack([np.asarray(m["coords"], dtype=float) for m in matched_res])
            return pts, f"Residue {target}"
        raise ValueError(f"Anchor residue/ligand {target!r} not found in PDB")

    if ligands:
        chosen = ligands[0]
        return np.asarray(chosen["coords"], dtype=float), f"Ligand {chosen['resname']}{chosen['position']} ({chosen['chain']})"

    # Fallback: centroid of chain residues
    chain_res = [r for r in parsed["residues"] if r["chain"] == chain]
    if not chain_res:
        raise ValueError(f"No residues found on chain {chain}")
    all_pts = np.vstack([np.asarray(r["coords"], dtype=float) for r in chain_res])
    ctr = all_pts.mean(axis=0, keepdims=True)
    return ctr, f"Chain {chain} centroid"


def _try_upstream_plan_alanine_scan(
    pdb_path: Union[str, Path],
    *,
    chain: str,
    distance_cutoff: float,
    anchor_mode: str,
    anchor_resname: Optional[str],
    anchor_xyz: Optional[Sequence[float]],
    anchor_position: Optional[int],
    include_gly: bool,
    include_pro: bool,
    skip_ala: bool,
) -> Optional[Dict[str, Any]]:
    """Delegate to ``QligFEP.CLI.alascan_cli.plan_alanine_scan`` (Track F3) when available."""
    if anchor_mode not in ("ligand", "coords", "residue"):
        return None
    try:
        import importlib
        import inspect

        mod = importlib.import_module("QligFEP.CLI.alascan_cli")
    except ImportError:
        return None
    fn = getattr(mod, "plan_alanine_scan", None)
    if fn is None:
        return None
    try:
        sig = inspect.signature(fn)
        skip_res = ["ALA", "CYX"]
        if not include_gly:
            skip_res.append("GLY")
        if not include_pro:
            skip_res.append("PRO")
        candidate_kwargs: Dict[str, Any] = {
            "pdb_path": str(pdb_path),
            "pdb": str(pdb_path),
            "chain": chain,
            "chains": [chain],
            "cutoff": float(distance_cutoff),
            "distance_cutoff": float(distance_cutoff),
            "ligand_resname": anchor_resname,
            "selection_center": list(anchor_xyz) if anchor_xyz is not None else None,
            "selection_positions": [int(anchor_position)] if anchor_position is not None else None,
            "skip_residues": tuple(skip_res),
            "include_gly": bool(include_gly),
            "include_pro": bool(include_pro),
            "skip_ala": bool(skip_ala),
        }
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            res = fn(**candidate_kwargs)
        else:
            filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters and v is not None}
            if "pdb_path" not in filtered and "pdb" not in filtered and sig.parameters:
                first_param = next(iter(sig.parameters))
                filtered[first_param] = str(pdb_path)
            res = fn(**filtered)
    except Exception:
        return None

    if isinstance(res, Mapping) and "mutations" in res:
        cands = list(res.get("candidates") or [])
        muts = [str(m) for m in (res.get("mutations") or [])]
        if not cands and muts:
            for m in muts:
                try:
                    pm = _ParsedMutation.from_string(m, chain)
                    cands.append(
                        {
                            "mutation": pm.name,
                            "wild_type": pm.wild_type,
                            "position": pm.position,
                            "mutant": pm.mutant,
                            "chain": pm.chain,
                            "min_distance_A": None,
                            "max_reach_A": None,
                            "center_xyz": None,
                        }
                    )
                except Exception:
                    continue
        return {
            "chain": str(res.get("chain") or chain),
            "distance_cutoff_A": float(res.get("distance_cutoff_A") or distance_cutoff),
            "anchor_label": str(res.get("anchor_label") or f"{anchor_mode} ({anchor_resname or 'auto'})"),
            "anchor_centroid": list(res.get("anchor_centroid") or [0.0, 0.0, 0.0]),
            "candidates": cands,
            "mutations": muts,
            "warnings": list(res.get("warnings") or []),
            "source": "alascan_cli",
        }
    return None


def generate_alanine_scan(
    pdb_path: Union[str, Path],
    *,
    chain: str = "A",
    distance_cutoff: float = 5.0,
    anchor_mode: str = "ligand",
    anchor_resname: Optional[str] = None,
    anchor_xyz: Optional[Sequence[float]] = None,
    anchor_position: Optional[int] = None,
    include_gly: bool = False,
    include_pro: bool = False,
    skip_ala: bool = True,
) -> Dict[str, Any]:
    """Identify mutatable protein residues within ``distance_cutoff`` Å of ligand/site for Alanine Scan."""
    if anchor_mode == "ligand" and not include_gly and not include_pro and skip_ala:
        upstream = _try_upstream_plan_alanine_scan(
            pdb_path,
            chain=chain,
            distance_cutoff=distance_cutoff,
            anchor_mode=anchor_mode,
            anchor_resname=anchor_resname,
            anchor_xyz=anchor_xyz,
            anchor_position=anchor_position,
            include_gly=include_gly,
            include_pro=include_pro,
            skip_ala=skip_ala,
        )
        if upstream is not None:
            return upstream

    parsed = parse_pdb_residues(pdb_path)
    anchor_pts, anchor_label = _resolve_scan_anchor_coords(
        parsed,
        chain=chain,
        anchor_mode=anchor_mode,
        anchor_resname=anchor_resname,
        anchor_xyz=anchor_xyz,
        anchor_position=anchor_position,
    )
    anchor_centroid = anchor_pts.mean(axis=0)

    candidates = []  # type: List[Dict[str, Any]]
    warnings = []  # type: List[str]
    cutoff = float(distance_cutoff)

    for res in parsed["residues"]:
        if res["chain"] != chain:
            continue
        rname = str(res["resname"]).strip().upper()
        if skip_ala and rname == "ALA":
            continue
        if not include_gly and rname == "GLY":
            continue
        if not include_pro and rname == "PRO":
            continue
        if rname not in SUPPORTED_SIDE_CHAINS:
            # Q protonation names (HID/HIE/HIP/CYX/ASH/GLH/LYN) cannot be passed directly if unmapped
            warnings.append(f"Skipped non-canonical WT name {rname}{res['position']}")
            continue

        coords = np.asarray(res["coords"], dtype=float)
        # Pairwise Euclidean distance between residue atoms and anchor atoms
        dists = np.linalg.norm(coords[:, None, :] - anchor_pts[None, :, :], axis=-1)
        min_dist = float(dists.min())
        if min_dist <= cutoff:
            max_reach = float(np.linalg.norm(coords - anchor_centroid[None, :], axis=1).max())
            mut_name = f"{rname}{res['position']}ALA"
            candidates.append(
                {
                    "mutation": mut_name,
                    "wild_type": rname,
                    "position": int(res["position"]),
                    "mutant": "ALA",
                    "chain": chain,
                    "min_distance_A": round(min_dist, 2),
                    "max_reach_A": round(max_reach, 2),
                    "center_xyz": list(res["center_xyz"]),
                }
            )

    candidates.sort(key=lambda r: int(r["position"]))
    return {
        "chain": chain,
        "distance_cutoff_A": cutoff,
        "anchor_label": anchor_label,
        "anchor_centroid": [round(float(x), 3) for x in anchor_centroid],
        "candidates": candidates,
        "mutations": [c["mutation"] for c in candidates],
        "warnings": warnings,
    }


def _parse_mutation_text(mutations_input: Union[Sequence[str], str]) -> List[str]:
    if isinstance(mutations_input, str):
        raw_lines = [ln.split("#")[0].strip() for ln in mutations_input.replace(",", "\n").splitlines()]
        return [tok for ln in raw_lines for tok in ln.split() if tok]
    return [str(m).strip() for m in mutations_input if str(m).strip()]


def validate_qresfep_setup_plan(
    *,
    structure_path: Union[str, Path],
    mutations: Union[Sequence[str], str],
    chain: str = "A",
    force_field: str = QRESFEP_FORCE_FIELD,
    cluster: str = "ILF",
    sphere_mode: str = "per_mutation",
    radius: float = 25.0,
    center: Optional[Sequence[float]] = None,
    neutralization_offset: float = 3.0,
    protocol_preset: str = "custom",
    tripeptide_flanks: str = "A",
    windows: int = 25,
    sampling: str = "exponential",
    start: str = "1",
    timestep: str = "2fs",
    hmr_mass: float = 0.0,
    hmr_qatoms: bool = False,
    fast_nonbond: Optional[str] = None,
    nb_precision: Optional[str] = None,
    thermostat: Optional[str] = None,
    tau_t: Optional[float] = None,
    temperature: str = "298",
    replicates: int = 10,
    eq5_steps: Optional[int] = None,
    production_steps: int = DEFAULT_PRODUCTION_STEPS,
    softcore_method: str = "standard",
    mutant_pdb_dir: Optional[Union[str, Path]] = None,
    cofactors: Sequence[str] = (),
    workdir: Union[str, Path] = "./qresfep_run",
    compact_outputs: Optional[bool] = None,
    scratch_dir: Optional[str] = None,
    theme: str = "light",
    user_clusters_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Validate QresFEP Mode A inputs, `-cog` boundary reach, protocol options, and build CLI plan."""
    preset = str(protocol_preset or "custom").strip().lower()
    if preset in ("qresfep2", "manuscript"):
        defaults = get_qresfep_protocol_defaults(preset)
        windows = int(defaults.get("windows", windows))
        sampling = str(defaults.get("sampling", sampling))
        tripeptide_flanks = str(defaults.get("tripeptide_flanks", tripeptide_flanks))
        production_steps = int(defaults.get("production_steps", production_steps))
    else:
        preset = "custom"

    if timestep == "4fs" and thermostat is None:
        thermostat = "csvr"
        if tau_t is None:
            tau_t = 100.0
    elif thermostat == "csvr" and tau_t is None:
        tau_t = 100.0

    errors = []  # type: List[str]
    warnings = []  # type: List[str]
    hmr_qatoms_flag = bool(hmr_qatoms)
    if str(timestep) == "4fs" and not hmr_qatoms_flag:
        errors.append(
            "4fs timestep requires hmr_qatoms=True (--hmr-qatoms) so perturbed Q-atoms are repartitioned."
        )
    mut_tokens = _parse_mutation_text(mutations)
    if not mut_tokens:
        errors.append("Specify at least one mutation (e.g. LEU39ALA or use Alanine Scan).")

    supported_ffs = list_forcefields("qresfep")
    try:
        ff_spec = get_forcefield(force_field)
    except FileNotFoundError:
        ff_spec = None
    if ff_spec is None or "qresfep" not in ff_spec.supports:
        errors.append(f"Unsupported force field {force_field!r}; expected one of {supported_ffs}.")

    all_clusters = get_all_profiles(user_path=user_clusters_path)
    if cluster not in all_clusters:
        errors.append(f"Unknown cluster profile {cluster!r}.")
    elif str(cluster) in {"LOCAL", "LOCALP"}:
        errors.append(
            f"Cluster profile {cluster!r} is local: QresFEP chains its two FEP stages through the "
            "cluster run script, so setup_resFEP writes no local launcher. Pick a Slurm profile."
        )

    if tripeptide_flanks not in {"A", "G", "X", "Z"}:
        errors.append(f"Invalid tripeptide flanks {tripeptide_flanks!r}; expected A, G, X, or Z.")

    if timestep not in {"1fs", "2fs", "3fs", "4fs"}:
        errors.append(f"Unsupported timestep {timestep!r}.")
    if float(hmr_mass) < 0.0:
        errors.append("hmr_mass must be >= 0.0.")
    if timestep == "4fs" and float(hmr_mass) <= 0.0:
        errors.append("4fs timestep requires --hmr-mass > 0.0 (qualified default: 2fs).")
    if timestep == "3fs" and float(hmr_mass) <= 0.0:
        warnings.append("3fs timestep typically pairs with --hmr-mass 2.5 (matching Q6 3fs HMR protocol).")

    radius_val = float(radius)
    nbo_val = float(neutralization_offset)
    boundary = radius_val - nbo_val
    if boundary <= 0.0:
        errors.append(f"Sphere radius ({radius_val} Å) must exceed neutralization offset ({nbo_val} Å).")

    shared_center = None  # type: Optional[List[float]]
    if sphere_mode == "shared_cog":
        if center is None or len(center) != 3 or any(c is None for c in center):
            errors.append("Shared -cog mode requires X, Y, Z sphere coordinates.")
        else:
            shared_center = [float(center[0]), float(center[1]), float(center[2])]

    parsed_struct = None
    res_lookup = {}  # type: Dict[Tuple[str, int], Dict[str, Any]]
    if structure_path and Path(structure_path).is_file():
        parsed_struct = parse_pdb_residues(structure_path)
        for r in parsed_struct["residues"]:
            res_lookup[(r["chain"], int(r["position"]))] = r
    else:
        errors.append(f"Input PDB file not found: {structure_path}")

    parsed_mutations = []  # type: List[_ParsedMutation]
    seen_names = set()  # type: Set[str]
    per_mutation_checks = []  # type: List[Dict[str, Any]]

    mp_dir = Path(mutant_pdb_dir) if mutant_pdb_dir else None

    for tok in mut_tokens:
        try:
            mut = _ParsedMutation.from_string(tok, chain)
        except Exception as exc:
            errors.append(f"Invalid mutation {tok!r}: {exc}")
            per_mutation_checks.append({"mutation": tok, "status": "error", "reason": str(exc)})
            continue

        if mut.name in seen_names:
            errors.append(f"Duplicate mutation {mut.name}.")
            continue
        seen_names.add(mut.name)
        parsed_mutations.append(mut)

        check_row = {  # type: Dict[str, Any]
            "mutation": mut.name,
            "wild_type": mut.wild_type,
            "position": mut.position,
            "mutant": mut.mutant,
            "chain": mut.chain,
            "status": "ok",
            "reason": "Ready",
            "sphere_center": None,
            "reach_A": None,
        }

        if mut.mutant not in SUPPORTED_SIDE_CHAINS:
            msg = f"{mut.mutant} is not supported for hybrid dual-topology building"
            errors.append(f"{mut.name}: {msg}")
            check_row["status"] = "error"
            check_row["reason"] = msg
        elif mp_dir is not None:
            if not (mp_dir / mut.mutant_pdb_name).is_file():
                msg = f"Missing {mut.mutant_pdb_name} in {mp_dir}"
                errors.append(f"{mut.name}: {msg}")
                check_row["status"] = "error"
                check_row["reason"] = msg
        elif mut.mutant not in PYMOL_RESIDUES:
            msg = f"PyMOL mutagenesis requires ready-made {mut.mutant_pdb_name} via --mutant-pdbs"
            errors.append(f"{mut.name}: {msg}")
            check_row["status"] = "error"
            check_row["reason"] = msg

        if softcore_method in ("beutler", "gapsys") and (
            (mut.wild_type in _CHARGED_RESIDUES) != (mut.mutant in _CHARGED_RESIDUES)
        ):
            warnings.append(
                f"{mut.name}: P1.1 charge-changing nonlinear softcore ({softcore_method}) enabled with perstate_born_correction."
            )

        if parsed_struct is not None:
            rinfo = res_lookup.get((mut.chain, int(mut.position)))
            if rinfo is None:
                msg = f"Residue {mut.position} in chain {mut.chain} not found in PDB"
                errors.append(f"{mut.name}: {msg}")
                check_row["status"] = "error"
                check_row["reason"] = msg
            else:
                pdb_wt = str(rinfo["resname"]).strip().upper()
                if pdb_wt != mut.wild_type:
                    msg = f"PDB has {pdb_wt} at {mut.chain}:{mut.position}, not {mut.wild_type}"
                    errors.append(f"{mut.name}: {msg}")
                    check_row["status"] = "error"
                    check_row["reason"] = msg

                coords = np.asarray(rinfo["coords"], dtype=float)
                ctr = shared_center if shared_center is not None else list(rinfo["center_xyz"])
                check_row["sphere_center"] = [round(float(x), 3) for x in ctr]
                reach = float(np.linalg.norm(coords - np.asarray(ctr, dtype=float), axis=1).max())
                check_row["reach_A"] = round(reach, 2)

                if shared_center is not None:
                    if reach > radius_val:
                        msg = f"Reaches {reach:.1f} Å (> {radius_val:.1f} Å sphere radius)"
                        errors.append(f"{mut.name}: {msg}")
                        check_row["status"] = "outside_sphere"
                        check_row["reason"] = msg
                    elif reach > boundary:
                        msg = (
                            f"Reaches {reach:.1f} Å into {nbo_val:.1f} Å restrained/neutralized shell "
                            f"(boundary {boundary:.1f} Å)"
                        )
                        errors.append(f"{mut.name}: {msg}")
                        check_row["status"] = "in_restrained_shell"
                        check_row["reason"] = msg
                elif reach > boundary:
                    warnings.append(
                        f"{mut.name}: side-chain reach {reach:.1f} Å exceeds inner boundary {boundary:.1f} Å."
                    )

        per_mutation_checks.append(check_row)

    # Assemble setup_resFEP CLI command via shared option_schema
    out_dir = Path(workdir)
    effective_hmr_qatoms = bool(hmr_qatoms_flag and float(hmr_mass) > 0.0)
    cleaned_scratch = (
        str(scratch_dir).strip()
        if scratch_dir is not None and str(scratch_dir).strip()
        else None
    )
    compact_opt = None if compact_outputs is None else bool(compact_outputs)
    qres_schema_vals: Dict[str, Any] = {
        "structure": str(structure_path),
        "mutations": [m.name for m in parsed_mutations],
        "chain": str(chain),
        "cluster": str(cluster),
        "force_field": str(force_field),
        "sphere_radius": radius_val,
        "neutralization_offset": nbo_val,
        "tripeptide_flanks": str(tripeptide_flanks),
        "windows": int(windows),
        "sampling": str(sampling),
        "start": str(start),
        "timestep": str(timestep),
        "temperature": str(temperature),
        "replicates": int(replicates),
        "production_steps": int(production_steps),
        "softcore_method": str(softcore_method),
        "workdir": str(out_dir),
        "hmr_mass": float(hmr_mass),
        "hmr_qatoms": effective_hmr_qatoms,
        "protocol_preset": preset,
    }
    if shared_center is not None:
        qres_schema_vals["center"] = [round(float(v), 3) for v in shared_center]
    if eq5_steps is not None and int(eq5_steps) > 0:
        qres_schema_vals["eq5_steps"] = int(eq5_steps)
    if fast_nonbond in {"on", "off"}:
        qres_schema_vals["fast_nonbond"] = fast_nonbond
    if nb_precision in {"double", "mixed"}:
        qres_schema_vals["nb_precision"] = nb_precision
    if thermostat in {"berendsen", "csvr"}:
        qres_schema_vals["thermostat"] = thermostat
    if tau_t is not None:
        qres_schema_vals["tau_t"] = float(tau_t)
    if mp_dir is not None:
        qres_schema_vals["mp_dir"] = str(mp_dir)
    if cofactors:
        qres_schema_vals["cofactors"] = [str(c) for c in cofactors]
    if compact_opt is not None:
        qres_schema_vals["compact_outputs"] = compact_opt
    if cleaned_scratch is not None:
        qres_schema_vals["scratch_dir"] = cleaned_scratch
    schema_errs, _schema_warns = validate_schema_options("qresfep", qres_schema_vals)
    if schema_errs:
        errors.extend(err for err in schema_errs if err not in errors)
    cli_tokens = build_cli_tokens_from_schema("qresfep", qres_schema_vals)

    # Build qresfep_options list matching setup_resfep_cli._qresfep_options
    qresfep_options = [
        "-t", str(tripeptide_flanks),
        "-w", str(int(windows)),
        "-s", str(sampling),
        "-l", str(start),
        "-ts", str(timestep),
        "-T", str(temperature),
        "-r", str(int(replicates)),
        "-ps", str(int(production_steps)),
    ]
    if eq5_steps is not None and int(eq5_steps) > 0:
        qresfep_options += ["-eqs", str(int(eq5_steps))]
    if softcore_method != "standard":
        qresfep_options += ["-sc", str(softcore_method)]
    if float(hmr_mass) > 0.0:
        qresfep_options += ["--hmr-mass", f"{float(hmr_mass):g}"]
        if effective_hmr_qatoms:
            qresfep_options.append("--hmr-qatoms")
    if fast_nonbond in {"on", "off"}:
        qresfep_options += ["--fast-nonbond", fast_nonbond]
    if nb_precision in {"double", "mixed"}:
        qresfep_options += ["--nb-precision", nb_precision]
    if thermostat in {"berendsen", "csvr"}:
        qresfep_options += ["--thermostat", thermostat]
    if tau_t is not None:
        qresfep_options += ["--tau-t", f"{float(tau_t):g}"]
    if compact_opt is True:
        qresfep_options.append("--compact-outputs")
    elif compact_opt is False:
        qresfep_options.append("--no-compact-outputs")
    if cleaned_scratch is not None:
        qresfep_options += ["--scratch-dir", cleaned_scratch]

    preview_center = shared_center
    if preview_center is None and per_mutation_checks:
        first_ctr = next((r["sphere_center"] for r in per_mutation_checks if r.get("sphere_center")), None)
        preview_center = first_ctr

    restraint_positions = [int(r["position"]) for r in per_mutation_checks if r.get("position") is not None]
    mol_spec = build_mol_viewer_spec(
        theme=theme,
        receptor_path=structure_path if structure_path else None,
        sphere_center=preview_center,
        sphere_radius=radius_val,
        restraint_atoms=restraint_positions,
    )

    series_kwargs = {
        "structure": str(structure_path),
        "mutations": [m.name for m in parsed_mutations],
        "chain": chain,
        "force_field": force_field,
        "cluster": cluster,
        "protocol_preset": preset,
        "radius": radius_val,
        "center": shared_center,
        "neutralization_offset": nbo_val,
        "cofactors": list(cofactors),
        "mutant_pdb_dir": str(mp_dir) if mp_dir is not None else None,
        "workdir": str(out_dir),
        "compact_outputs": compact_opt,
        "scratch_dir": cleaned_scratch,
        "qresfep_options": qresfep_options,
    }

    setup_params = {
        "structure": str(structure_path),
        "mutations": [m.name for m in parsed_mutations],
        "chain": chain,
        "force_field": force_field,
        "cluster": cluster,
        "protocol_preset": preset,
        "sphere_mode": sphere_mode,
        "radius_A": radius_val,
        "center": shared_center,
        "neutralization_offset": nbo_val,
        "tripeptide_flanks": tripeptide_flanks,
        "windows": int(windows),
        "sampling": str(sampling),
        "start": str(start),
        "timestep": str(timestep),
        "thermostat": thermostat,
        "tau_t": float(tau_t) if tau_t is not None else None,
        "hmr_mass": float(hmr_mass) if float(hmr_mass) > 0.0 else None,
        "hmr_qatoms": effective_hmr_qatoms,
        "fast_nonbond": fast_nonbond,
        "nb_precision": nb_precision,
        "temperature": str(temperature),
        "replicates": int(replicates),
        "production_steps": int(production_steps),
        "softcore_method": str(softcore_method),
        "compact_outputs": compact_opt,
        "scratch_dir": cleaned_scratch,
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "protocol_preset": preset,
        "sphere_mode": sphere_mode,
        "radius_A": radius_val,
        "boundary_A": round(boundary, 2),
        "shared_center": shared_center,
        "mutations": [m.name for m in parsed_mutations],
        "per_mutation_checks": per_mutation_checks,
        "compact_outputs": compact_opt,
        "scratch_dir": cleaned_scratch,
        "setup_params": setup_params,
        "cli_command": " ".join(shlex.quote(tok) for tok in cli_tokens),
        "cli_tokens": cli_tokens,
        "temperature": str(temperature),
        "series_kwargs": series_kwargs,
        "mol_viewer_spec": mol_spec,
    }


QRESFEP_LEGS = ("protein", "tripeptide")


def qresfep_leg_launches(mutations: Sequence[str], cluster: str) -> List[Any]:
    """One :class:`LegLaunch` per mutation and leg, as laid out by ``setup_resFEP``.

    ``setup_resFEP`` writes ``<leg>/FEP_<MUTATION>/inputfiles/run<CLUSTER>.sh``; the script is
    submitted from the FEP directory so ``SLURM_SUBMIT_DIR`` resolves the leg workdir.
    """
    from .run_config import LegLaunch

    return [
        LegLaunch(
            name=f"{leg}/{mut}",
            workdir=f"{leg}/FEP_{mut}",
            launcher=f"inputfiles/run{cluster}.sh",
        )
        for leg in QRESFEP_LEGS
        for mut in mutations
    ]


def qresfep_submit_all_text() -> str:
    """``submit_all.sh``: build every leg, then submit them; any failure exits non-zero."""
    return (
        "#!/bin/bash\n"
        "# Generated by Q-FEP GUI: build every QresFEP mutation leg, then submit them all.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1\n'
        "bash setup_resfep.sh\n"
        "bash submit_all_qresfep.sh\n"
    )


def _bundle_setup_tokens(tokens: Sequence[str]) -> List[str]:
    """Setup command run from the bundle root: ``-o .`` and absolute input paths."""
    out = [str(t) for t in tokens]
    for flag, absolute in (("-o", False), ("-i", True), ("-mp", True)):
        if flag in out:
            idx = out.index(flag) + 1
            if idx < len(out):
                if not absolute:
                    out[idx] = "."
                elif Path(out[idx]).exists():
                    out[idx] = str(Path(out[idx]).resolve())
    return out


def export_or_run_qresfep_setup(
    plan: Mapping[str, Any],
    *,
    action: str = "export",
    workdir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Export an offline cluster bundle (`mutations.txt`, `setup_resfep.sh`, `qfep_project.json`) or run setup."""
    from QligFEP import __version__ as _qfep_version
    from QligFEP.project import save_project_manifest

    from .run_config import render_submit_wrapper, scheduler_resources

    if not plan.get("ok"):
        raise ValueError("Cannot export/run invalid QresFEP setup plan: " + "; ".join(plan.get("errors", [])))

    series_kwargs = dict(plan["series_kwargs"])
    target_dir = Path(workdir) if workdir is not None else Path(series_kwargs["workdir"])
    target_dir.mkdir(parents=True, exist_ok=True)
    cluster_name = str(series_kwargs["cluster"])
    resources = scheduler_resources(cluster_name)

    muts_file = target_dir / "mutations.txt"
    muts_file.write_text("\n".join(plan["mutations"]) + "\n", encoding="utf-8")

    setup_tokens = _bundle_setup_tokens(plan.get("cli_tokens") or shlex.split(str(plan["cli_command"])))
    setup_command = " ".join(shlex.quote(str(tok)) for tok in setup_tokens)
    setup_sh = target_dir / "setup_resfep.sh"
    setup_sh.write_text(
        "#!/bin/bash\n"
        "# Generated by QligFEP GUI: build every QresFEP mutation leg into this bundle.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1\n' + setup_command + "\n",
        encoding="utf-8",
    )
    os.chmod(setup_sh, os.stat(setup_sh).st_mode | stat.S_IEXEC)

    legs = qresfep_leg_launches(plan["mutations"], cluster_name)
    submit_sh = target_dir / "submit_all_qresfep.sh"
    submit_sh.write_text(
        render_submit_wrapper(legs, resources, title="QresFEP mutation legs"),
        encoding="utf-8",
    )
    os.chmod(submit_sh, os.stat(submit_sh).st_mode | stat.S_IEXEC)
    submit_all = target_dir / "submit_all.sh"
    submit_all.write_text(qresfep_submit_all_text(), encoding="utf-8")
    os.chmod(submit_all, os.stat(submit_all).st_mode | stat.S_IEXEC)
    leg_rows = [{"name": leg.name, "workdir": leg.workdir, "launcher": leg.launcher} for leg in legs]

    manifest_path = save_project_manifest(
        target_dir,
        {
            "workflow": "qresfep",
            "protocol": "eq",
            "qfep_version": _qfep_version,
            "structure": series_kwargs.get("structure"),
            "chain": series_kwargs.get("chain"),
            "force_field": series_kwargs.get("force_field"),
            "cluster": series_kwargs.get("cluster"),
            "sphere_mode": plan.get("sphere_mode"),
            "radius_A": plan.get("radius_A"),
            "center": plan.get("shared_center"),
            "mutations": list(plan.get("mutations") or []),
            "compact_outputs": plan.get("compact_outputs"),
            "scratch_dir": plan.get("scratch_dir"),
            "setup_params": dict(plan.get("setup_params") or {}),
            "cli_command": plan.get("cli_command"),
            "setup_command": setup_command,
            "temperature": (plan.get("setup_params") or {}).get("temperature"),
            "scheduler_resources": dict(resources),
            "legs": leg_rows,
            "submit_script": submit_sh.name,
            "action": action,
        },
    )

    outcomes_summary = []  # type: List[Dict[str, Any]]
    if action == "run":
        from QligFEP.resfep_setup import Mutation, MutationSeries

        mut_objs = [
            Mutation.from_string(m, series_kwargs["chain"])
            for m in series_kwargs["mutations"]
        ]
        series = MutationSeries(
            structure=Path(series_kwargs["structure"]),
            mutations=mut_objs,
            force_field=series_kwargs["force_field"],
            cluster=series_kwargs["cluster"],
            radius=float(series_kwargs["radius"]),
            center=series_kwargs.get("center"),
            neutralization_offset=float(series_kwargs.get("neutralization_offset", 3.0)),
            cofactors=series_kwargs.get("cofactors") or None,
            mutant_pdb_dir=Path(series_kwargs["mutant_pdb_dir"])
            if series_kwargs.get("mutant_pdb_dir")
            else None,
            workdir=target_dir,
            qresfep_options=list(series_kwargs.get("qresfep_options") or []),
        )
        for out in series.run():
            outcomes_summary.append(
                {
                    "mutation": out.mutation.name,
                    "ok": out.ok,
                    "legs": list(out.legs),
                    "center": list(out.center),
                    "error": out.error,
                }
            )

    return {
        "workdir": str(target_dir),
        "action": action,
        "mutations_file": str(muts_file),
        "setup_script": str(setup_sh),
        "submit_script": str(submit_sh),
        "manifest_path": str(manifest_path),
        "outcomes": outcomes_summary,
    }


# ---------------------------------------------------------------------------
# Mode B: Project Loader, Stage Profiles, Triage, 3D Heatmap & Figures
# ---------------------------------------------------------------------------


def _infer_expected_replicates(fep_dir: Optional[Path], temperature: str) -> int:
    if fep_dir is None or not fep_dir.is_dir():
        return 0
    from QligFEP.resubmit import _find_run_script, _parse_run_script_metadata

    rs = _find_run_script("qresfep", fep_dir)
    if rs is not None:
        meta = _parse_run_script_metadata(rs)
        seeds = meta.get("seeds") or []
        if seeds:
            return len(seeds)
    max_rep = 0
    for sname in ("FEP1", "FEP2"):
        tdir = fep_dir / sname / str(temperature)
        if tdir.is_dir():
            for child in tdir.iterdir():
                if child.is_dir() and child.name.isdigit():
                    max_rep = max(max_rep, int(child.name))
    return max_rep


def discover_qresfep_temperatures(project_dir: Union[str, Path]) -> List[str]:
    """Return sorted numeric temperature directory names found under ``protein/`` or ``tripeptide/``."""
    root = Path(project_dir)
    if not root.is_dir():
        return ["298"]
    temps = set()
    for leg in ("protein", "tripeptide", "holo", "apo"):
        ldir = root / leg
        if not ldir.is_dir():
            continue
        for fdir in ldir.glob("FEP_*"):
            for sname in ("FEP1", "FEP2"):
                sdir = fdir / sname
                if sdir.is_dir():
                    for tdir in sdir.iterdir():
                        if tdir.is_dir() and tdir.name.isdigit():
                            temps.add(tdir.name)
    return sorted(temps, key=lambda t: int(t)) if temps else ["298"]


def _detect_temperature(root: Path, requested: str) -> str:
    req = str(requested or "298").strip()
    candidates = []  # type: List[str]
    for leg in ("protein", "tripeptide"):
        ldir = root / leg
        if not ldir.is_dir():
            continue
        for fdir in sorted(ldir.glob("FEP_*")):
            for sname in ("FEP1", "FEP2"):
                sdir = fdir / sname
                if sdir.is_dir():
                    for tdir in sorted(p.name for p in sdir.iterdir() if p.is_dir()):
                        if tdir == req:
                            return req
                        candidates.append(tdir)
    return candidates[0] if candidates else req


def _count_stage_ok(stage_payload: Optional[Mapping[str, Any]], expected_total: int) -> Tuple[int, int]:
    if not stage_payload:
        return 0, expected_total
    reps = stage_payload.get("replicates") or {}
    ok_count = 0
    for rep in reps.values():
        prof = rep.get("profile")
        val = rep.get("dG_bar")
        if val is None or not math.isfinite(float(val)):
            val = rep.get("dG")
        if prof is not None and val is not None and math.isfinite(float(val)):
            ok_count += 1
    total = max(expected_total, len(reps) + len(stage_payload.get("missing_replicates") or []))
    return ok_count, total


def _serialize_stage_payload(stage_payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert stage profile DataFrames into lightweight JSON-friendly structures for caching."""
    summary_df = stage_payload.get("summary_df")
    summary_records = summary_df.to_dict(orient="list") if summary_df is not None else None
    reps_serialized = {}  # type: Dict[str, Any]
    for rep_id, rep in (stage_payload.get("replicates") or {}).items():
        prof = rep.get("profile")
        reps_serialized[str(rep_id)] = {
            "dG": None if math.isnan(rep.get("dG", math.nan)) else float(rep["dG"]),
            "dG_forward": None if math.isnan(rep.get("dG_forward", math.nan)) else float(rep["dG_forward"]),
            "dG_reverse": None if math.isnan(rep.get("dG_reverse", math.nan)) else float(rep["dG_reverse"]),
            "dG_bar": None if math.isnan(rep.get("dG_bar", math.nan)) else float(rep["dG_bar"]),
            "hysteresis": None if math.isnan(rep.get("hysteresis", math.nan)) else float(rep["hysteresis"]),
            "error": rep.get("error"),
            "profile": prof.to_dict(orient="list") if prof is not None else None,
        }
    return {
        "stage": int(stage_payload.get("stage", 1)),
        "reverse_direction": bool(stage_payload.get("reverse_direction", False)),
        "n_valid": int(stage_payload.get("n_valid", 0)),
        "mean_hysteresis": None
        if math.isnan(stage_payload.get("mean_hysteresis", math.nan))
        else float(stage_payload["mean_hysteresis"]),
        "max_hysteresis": None
        if math.isnan(stage_payload.get("max_hysteresis", math.nan))
        else float(stage_payload["max_hysteresis"]),
        "missing_replicates": list(stage_payload.get("missing_replicates") or []),
        "summary": summary_records,
        "replicates": reps_serialized,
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


def _compute_resfep_leg_mbar(fep_dir: Path, temperature: str) -> Optional[Tuple[float, float]]:
    """Compute MBAR (mean, SEM) across complete replicates (both FEP1 and FEP2) via the CLI helper."""
    try:
        from QligFEP.analyze_resfep import count_complete_mutation_replicates
    except ImportError:
        return None

    n_complete, leg_res = count_complete_mutation_replicates(
        fep_dir, temperature, estimator="mbar"
    )
    if n_complete <= 0:
        return None
    mean = float(leg_res.mean("dG_bar"))
    if not math.isfinite(mean):
        return None
    sem = float(leg_res.sem("dG_bar"))
    return mean, sem


def _compute_qresfep_project_uncached(
    root: Path,
    *,
    temperature: str,
    estimator: str,
    exp_path: Optional[Path],
    thresholds: Any,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    import inspect

    from QligFEP.analysis_qc import grade_convergence
    from QligFEP.analyze_resfep import collect as collect_resfep, read_resfep_stage_profiles

    _emit_progress(progress_cb, 1, 4, "Scanning QresFEP mutations...")
    prot_dir = root / "protein"
    trip_dir = root / "tripeptide"
    effective_temp = _detect_temperature(root, temperature)

    est_clean = str(estimator or "dG_bar").strip()
    est_alias = "dG_bar" if est_clean.lower() == "bar" else est_clean

    if prot_dir.is_dir() or trip_dir.is_dir():
        try:
            sig = inspect.signature(collect_resfep)
            if "estimator" in sig.parameters:
                results = collect_resfep(prot_dir, trip_dir, effective_temp, estimator=est_alias.lower())
            else:
                results = collect_resfep(prot_dir, trip_dir, effective_temp)
        except Exception:
            results = collect_resfep(prot_dir, trip_dir, effective_temp)
    else:
        results = []
    total_steps = max(3, len(results) + 2)
    _emit_progress(progress_cb, 1, total_steps, f"Found {len(results)} mutations...")

    exp_map = {}  # type: Dict[str, float]
    exp_metrics = {"n_exp": 0, "rmse": None, "mue": None, "r": None}  # type: Dict[str, Any]
    if exp_path is not None and exp_path.is_file():
        try:
            exp_df = pd.read_csv(exp_path)
            if {"mutation", "ddG_exp"}.issubset(exp_df.columns):
                for _, erow in exp_df.dropna(subset=["mutation", "ddG_exp"]).iterrows():
                    exp_map[str(erow["mutation"]).strip()] = float(erow["ddG_exp"])
        except Exception:
            exp_map = {}

    triage_rows = []  # type: List[Dict[str, Any]]
    mutation_records = {}  # type: Dict[str, Dict[str, Any]]

    for idx, rec in enumerate(results, start=1):
        mut = rec.mutation
        _emit_progress(progress_cb, idx, total_steps, f"Reading mutation {mut} ({idx}/{len(results)})")
        p_fep = prot_dir / f"FEP_{mut}"
        t_fep = trip_dir / f"FEP_{mut}"
        p_exists = p_fep.is_dir()
        t_exists = t_fep.is_dir()

        p_prof = read_resfep_stage_profiles(p_fep, leg="protein", temperature=effective_temp) if p_exists else None
        t_prof = read_resfep_stage_profiles(t_fep, leg="tripeptide", temperature=effective_temp) if t_exists else None

        p_exp_n = _infer_expected_replicates(p_fep if p_exists else None, effective_temp)
        t_exp_n = _infer_expected_replicates(t_fep if t_exists else None, effective_temp)

        p1_ok, p1_tot = _count_stage_ok((p_prof or {}).get("stages", {}).get("FEP1"), p_exp_n)
        p2_ok, p2_tot = _count_stage_ok((p_prof or {}).get("stages", {}).get("FEP2"), p_exp_n)
        t1_ok, t1_tot = _count_stage_ok((t_prof or {}).get("stages", {}).get("FEP1"), t_exp_n)
        t2_ok, t2_tot = _count_stage_ok((t_prof or {}).get("stages", {}).get("FEP2"), t_exp_n)

        p_leg = rec.legs.get("protein")
        t_leg = rec.legs.get("tripeptide")
        n_prot_valid = p_leg.n_replicates if p_leg else 0
        n_trip_valid = t_leg.n_replicates if t_leg else 0

        eff_est = est_alias
        if est_clean.lower() == "mbar":
            from QligFEP.analyze_resfep import count_complete_mutation_replicates

            n_p_mbar, p_mbar_leg = (
                count_complete_mutation_replicates(p_fep, effective_temp, estimator="mbar", leg="protein")
                if p_exists
                else (0, None)
            )
            n_t_mbar, t_mbar_leg = (
                count_complete_mutation_replicates(t_fep, effective_temp, estimator="mbar", leg="tripeptide")
                if t_exists
                else (0, None)
            )
            n_prot_valid = n_p_mbar
            n_trip_valid = n_t_mbar
            dg_prot = float(p_mbar_leg.mean("dG_bar")) if (n_p_mbar > 0 and p_mbar_leg is not None) else math.nan
            dg_prot_sem = float(p_mbar_leg.sem("dG_bar")) if (n_p_mbar > 0 and p_mbar_leg is not None) else math.nan
            dg_trip = float(t_mbar_leg.mean("dG_bar")) if (n_t_mbar > 0 and t_mbar_leg is not None) else math.nan
            dg_trip_sem = float(t_mbar_leg.sem("dG_bar")) if (n_t_mbar > 0 and t_mbar_leg is not None) else math.nan
            if n_p_mbar > 0 and n_t_mbar > 0 and math.isfinite(dg_prot) and math.isfinite(dg_trip):
                ddg_val = dg_prot - dg_trip
                ddg_sem = (
                    math.sqrt(dg_prot_sem**2 + dg_trip_sem**2)
                    if math.isfinite(dg_prot_sem) and math.isfinite(dg_trip_sem)
                    else math.nan
                )
            else:
                ddg_val = math.nan
                ddg_sem = math.nan
        else:
            dg_prot = p_leg.mean(eff_est) if (p_leg and n_prot_valid > 0) else math.nan
            dg_prot_sem = p_leg.sem(eff_est) if (p_leg and n_prot_valid > 0) else math.nan
            dg_trip = t_leg.mean(eff_est) if (t_leg and n_trip_valid > 0) else math.nan
            dg_trip_sem = t_leg.sem(eff_est) if (t_leg and n_trip_valid > 0) else math.nan
            if n_prot_valid > 0 and n_trip_valid > 0:
                ddg_val = rec.ddG(eff_est)
                ddg_sem = rec.ddG_sem(eff_est)
            else:
                ddg_val = math.nan
                ddg_sem = math.nan

        # Hysteresis across all 4 (leg, stage) curves
        stage_hyst_vals = []  # type: List[float]
        p_hyst_vals = []  # type: List[float]
        t_hyst_vals = []  # type: List[float]
        for sname in ("FEP1", "FEP2"):
            if p_prof and sname in p_prof["stages"]:
                hv = p_prof["stages"][sname].get("max_hysteresis", math.nan)
                if hv is not None and math.isfinite(float(hv)):
                    p_hyst_vals.append(float(hv))
                    stage_hyst_vals.append(float(hv))
            if t_prof and sname in t_prof["stages"]:
                hv = t_prof["stages"][sname].get("max_hysteresis", math.nan)
                if hv is not None and math.isfinite(float(hv)):
                    t_hyst_vals.append(float(hv))
                    stage_hyst_vals.append(float(hv))

        p_hyst = max(p_hyst_vals) if p_hyst_vals else None
        t_hyst = max(t_hyst_vals) if t_hyst_vals else None
        max_hyst = max(stage_hyst_vals) if stage_hyst_vals else None

        has_outputs = (p1_ok + p2_ok + t1_ok + t2_ok) > 0 or bool(
            (p_leg and p_leg.crashed) or (t_leg and t_leg.crashed)
        )
        n_expected_p = max(p_exp_n, p1_tot, p2_tot) if p_exists else 0
        n_expected_t = max(t_exp_n, t1_tot, t2_tot) if t_exists else 0

        grading = grade_convergence(
            has_outputs=has_outputs,
            n_valid_water=n_trip_valid if t_exists else 0,
            n_expected_water=n_expected_t if n_expected_t > 0 else 1,
            n_valid_protein=n_prot_valid if p_exists else 0,
            n_expected_protein=n_expected_p if n_expected_p > 0 else 1,
            water_hysteresis=t_hyst,
            protein_hysteresis=p_hyst,
            max_hysteresis=max_hyst,
            sem=ddg_sem if math.isfinite(ddg_sem) else None,
            consistent=True,
            thresholds=thresholds,
        )

        reasons = [r.replace("water_", "tripeptide_") for r in grading["reasons"]]

        exp_ddg = exp_map.get(mut)
        err_val = (float(ddg_val) - float(exp_ddg)) if (exp_ddg is not None and math.isfinite(ddg_val)) else None

        row = {
            "mutation": mut,
            "wild_type": rec.wild_type,
            "position": int(rec.position),
            "mutant": rec.mutant,
            "ddg": float(ddg_val) if math.isfinite(ddg_val) else None,
            "ddg_sem": float(ddg_sem) if math.isfinite(ddg_sem) else None,
            "exp_ddg": float(exp_ddg) if exp_ddg is not None else None,
            "error": float(err_val) if err_val is not None else None,
            "dg_protein": float(dg_prot) if math.isfinite(dg_prot) else None,
            "dg_protein_sem": float(dg_prot_sem) if math.isfinite(dg_prot_sem) else None,
            "dg_tripeptide": float(dg_trip) if math.isfinite(dg_trip) else None,
            "dg_tripeptide_sem": float(dg_trip_sem) if math.isfinite(dg_trip_sem) else None,
            "protein_fep1_ok": p1_ok,
            "protein_fep1_total": p1_tot,
            "protein_fep2_ok": p2_ok,
            "protein_fep2_total": p2_tot,
            "tripeptide_fep1_ok": t1_ok,
            "tripeptide_fep1_total": t1_tot,
            "tripeptide_fep2_ok": t2_ok,
            "tripeptide_fep2_total": t2_tot,
            "protein_fep1_str": f"{p1_ok}/{p1_tot}",
            "protein_fep2_str": f"{p2_ok}/{p2_tot}",
            "tripeptide_fep1_str": f"{t1_ok}/{t1_tot}",
            "tripeptide_fep2_str": f"{t2_ok}/{t2_tot}",
            "protein_hysteresis": p_hyst,
            "tripeptide_hysteresis": t_hyst,
            "max_hysteresis": max_hyst,
            "status": grading["grade"],
            "symbol": grading["symbol"],
            "color": grading["color"],
            "border_style": grading.get("line_style", "solid"),
            "badge": grading.get("badge", grading["grade"]),
            "needs_resubmit": bool(grading["needs_resubmit"]),
            "reasons": reasons,
            "status_reason": format_qresfep_status_reason(
                {"reasons": reasons, "status": grading["grade"]}
            ),
            "protein_dir": str(p_fep) if p_exists else None,
            "tripeptide_dir": str(t_fep) if t_exists else None,
        }
        triage_rows.append(row)

        serialized_panels = {
            "protein": {
                sname: _serialize_stage_payload(p_prof["stages"][sname])
                for sname in ("FEP1", "FEP2")
                if p_prof and sname in p_prof["stages"]
            },
            "tripeptide": {
                sname: _serialize_stage_payload(t_prof["stages"][sname])
                for sname in ("FEP1", "FEP2")
                if t_prof and sname in t_prof["stages"]
            },
        }
        mutation_records[mut] = {
            "mutation": mut,
            "wild_type": rec.wild_type,
            "position": int(rec.position),
            "mutant": rec.mutant,
            "start": (p_prof or t_prof or {}).get("start", "1"),
            "temperature": effective_temp,
            "row": row,
            "panels": serialized_panels,
        }

    # Experimental summary metrics + 1,000-bootstrap 95% CIs
    scored = [r for r in triage_rows if r["ddg"] is not None and r["exp_ddg"] is not None]
    if scored:
        from QligFEP.gui.reports import compute_benchmark_metrics_summary

        calc_arr = np.asarray([r["ddg"] for r in scored], dtype=float)
        exp_arr = np.asarray([r["exp_ddg"] for r in scored], dtype=float)
        diff = calc_arr - exp_arr
        r_val = float(np.corrcoef(calc_arr, exp_arr)[0, 1]) if len(scored) >= 2 and np.std(calc_arr) > 0 and np.std(exp_arr) > 0 else None
        bench = compute_benchmark_metrics_summary(exp_arr, calc_arr) if len(scored) >= 2 else {}
        exp_metrics = {
            "n_exp": len(scored),
            "rmse": float(np.sqrt(np.mean(diff**2))),
            "mue": float(np.mean(np.abs(diff))),
            "r": r_val,
            "bootstrap": bench,
        }

    # Find candidate PDB in project root for optional 3D heatmap viewer
    pdb_candidates = sorted(root.glob("*.pdb"))
    if not pdb_candidates and (root / "work").is_dir():
        pdb_candidates = sorted((root / "work").glob("*/protein.pdb"))

    _emit_progress(progress_cb, total_steps, total_steps, "QresFEP project ready")
    return {
        "project_dir": str(root),
        "temperature": effective_temp,
        "estimator": estimator,
        "pdb_path": str(pdb_candidates[0]) if pdb_candidates else None,
        "triage_rows": triage_rows,
        "mutations": mutation_records,
        "experimental_metrics": exp_metrics,
        "n_mutations": len(triage_rows),
        "n_good": sum(1 for r in triage_rows if r["status"] == "GOOD"),
        "n_fair": sum(1 for r in triage_rows if r["status"] == "FAIR"),
        "n_bad_or_failed": sum(1 for r in triage_rows if r["status"] in {"BAD", "FAILED"}),
        "n_missing": sum(1 for r in triage_rows if r["status"] == "MISSING"),
    }


def _resolve_experimental_csv(root: Path, experimental_csv: Optional[Union[str, Path]]) -> Optional[Path]:
    if experimental_csv:
        p = Path(experimental_csv)
        return p if p.is_file() else None
    for candidate in ("experimental.csv", "exp_ddg.csv", "experiment.csv"):
        p = root / candidate
        if p.is_file():
            return p
    return None


def load_qresfep_project(
    project_dir: Union[str, Path],
    *,
    temperature: str = "298",
    estimator: str = "dG_bar",
    experimental_csv: Optional[Union[str, Path]] = None,
    thresholds: Optional[Any] = None,
    use_cache: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Load and summarize a QresFEP project tree cleanly (with mtime caching when enabled)."""
    raw_dir = str(project_dir or "").strip()
    root = Path(raw_dir) if raw_dir else None
    if root is None or not root.exists():
        return {
            "project_dir": str(root) if root is not None else raw_dir,
            "temperature": str(temperature),
            "estimator": estimator,
            "pdb_path": None,
            "triage_rows": [],
            "mutations": {},
            "experimental_metrics": {"n_exp": 0, "rmse": None, "mue": None, "r": None},
            "n_mutations": 0,
            "n_good": 0,
            "n_fair": 0,
            "n_bad_or_failed": 0,
            "n_missing": 0,
        }

    from QligFEP.analysis_qc import QCThresholds
    from QligFEP.project import discover_project

    discovery = discover_project(root)
    resolved_root = discovery.get("resolved_root")
    if resolved_root:
        root = Path(resolved_root)

    exp_path = _resolve_experimental_csv(root, experimental_csv)
    cfg_thresholds = thresholds or QCThresholds()

    if not use_cache:
        return _compute_qresfep_project_uncached(
            root,
            temperature=temperature,
            estimator=estimator,
            exp_path=exp_path,
            thresholds=cfg_thresholds,
            progress_cb=progress_cb,
        )

    source_paths = []  # type: List[Path]
    for leg in ("protein", "tripeptide"):
        ldir = root / leg
        if ldir.is_dir():
            source_paths.extend(sorted(ldir.rglob("qfep.out")))
            source_paths.extend(sorted(ldir.rglob("foreign_bar.json")))
            source_paths.extend(sorted(ldir.rglob("energies.npz")))
            source_paths.extend(sorted(ldir.rglob("resfep_config.json")))
            source_paths.extend(sorted(ldir.rglob("FAILED.log")))
            source_paths.extend(sorted(ldir.rglob("qfep.inp")))
            source_paths.extend(sorted(ldir.rglob("*.en")))
            source_paths.extend(sorted(ldir.rglob("*.fhe")))
    if exp_path is not None:
        source_paths.append(exp_path)

    cache = ProjectCache(root, schema_version="qresfep_v2")
    cache_key = f"qresfep_{temperature}_{estimator}_{exp_path.name if exp_path else 'noexp'}"
    computed = [False]

    def _run_uncached() -> Dict[str, Any]:
        computed[0] = True
        return _compute_qresfep_project_uncached(
            root,
            temperature=temperature,
            estimator=estimator,
            exp_path=exp_path,
            thresholds=cfg_thresholds,
            progress_cb=progress_cb,
        )

    result = cache.get_or_compute(cache_key, source_paths, _run_uncached)
    if not computed[0]:
        _emit_progress(progress_cb, 1, 1, "Loaded cached QresFEP project")
    return result


def compute_3d_heatmap_colors(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    pdb_path: Optional[Union[str, Path]] = None,
    vmax: Optional[float] = None,
    theme: str = "light",
) -> Dict[str, Any]:
    """Compute per-residue ΔΔG diverging colors (`#028E99`–`#FBF9F3`–`#C13536`) & 3D scene spec."""
    finite_abs = [abs(float(r["ddg"])) for r in triage_rows if r.get("ddg") is not None and math.isfinite(float(r["ddg"]))]
    resolved_vmax = float(vmax) if (vmax is not None and float(vmax) > 0) else max(2.0, max(finite_abs) if finite_abs else 3.0)

    residue_colors = {}  # type: Dict[int, Dict[str, Any]]
    strip_records = []  # type: List[Dict[str, Any]]

    for row in sorted(triage_rows, key=lambda r: (int(r.get("position", 0)), str(r.get("mutation", "")))):
        pos = int(row["position"])
        ddg = row.get("ddg")
        color = ddg_to_diverging_color(ddg, vmax=resolved_vmax)
        entry = {
            "position": pos,
            "mutation": row["mutation"],
            "ddg": ddg,
            "ddg_sem": row.get("ddg_sem"),
            "status": row.get("status", "MISSING"),
            "color": color,
            "label": f"{row['mutation']}: {_fmt_minus(ddg)} kcal/mol" if ddg is not None else f"{row['mutation']}: pending",
        }
        # If multiple mutations exist at the same position, retain the larger |ΔΔG| magnitude for 3D coloring
        prev = residue_colors.get(pos)
        if prev is None or (
            ddg is not None and (prev.get("ddg") is None or abs(float(ddg)) >= abs(float(prev["ddg"])))
        ):
            residue_colors[pos] = entry
        strip_records.append(entry)

    mol_spec = build_mol_viewer_spec(
        theme=theme,
        receptor_path=pdb_path,
        restraint_atoms=sorted(residue_colors.keys()),
    )
    mol_spec["residue_heatmap"] = {str(pos): info for pos, info in residue_colors.items()}
    mol_spec["heatmap_vmax"] = resolved_vmax
    mol_spec["colorscale"] = [list(pt) for pt in DIVERGING_SCALE]

    return {
        "vmax": resolved_vmax,
        "residue_colors": residue_colors,
        "strip_records": strip_records,
        "colorscale": [list(pt) for pt in DIVERGING_SCALE],
        "mol_viewer_spec": mol_spec,
    }


def build_stage_convergence_figure(
    mutation_record: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
    show_replicates: bool = True,
    show_title: bool = True,
) -> go.Figure:
    """Build 4-panel (`Protein FEP1/FEP2`, `Tripeptide FEP1/FEP2`) stage-split ΔG(λ) Plotly figure."""
    go, _, make_subplots = _import_plotly()
    pal = get_plot_theme(theme)
    tpl = _qfep_template_arg()
    panel_specs = [
        ("protein", "FEP1", 1, 1, "Protein FEP1"),
        ("protein", "FEP2", 1, 2, "Protein FEP2"),
        ("tripeptide", "FEP1", 2, 1, "Tripeptide FEP1"),
        ("tripeptide", "FEP2", 2, 2, "Tripeptide FEP2"),
    ]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[spec[4] for spec in panel_specs],
        horizontal_spacing=0.14,
        vertical_spacing=0.22,
    )

    if not mutation_record:
        fig.add_annotation(
            text="Select a mutation to inspect Protein & Tripeptide FEP1/FEP2 stage curves",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="Arial, sans-serif", size=14, color=pal["sub_ink"]),
        )
        fig.update_layout(
            template=tpl if theme == "light" else None,
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            font=dict(family="Arial, sans-serif", color=pal["ink"]),
            height=480,
            margin=dict(l=55, r=20, t=42, b=48),
        )
        return fig

    panels = mutation_record.get("panels") or {}
    mut_name = mutation_record.get("mutation", "Mutation")
    legend_added = {"fwd": False, "rev": False, "bar": False}

    for idx, (leg, sname, row_i, col_i, title) in enumerate(panel_specs, start=1):
        st = (panels.get(leg) or {}).get(sname)
        axis_suffix = "" if idx == 1 else str(idx)
        xref_ax = f"x{axis_suffix}" if idx > 1 else "x"
        yref_ax = f"y{axis_suffix}" if idx > 1 else "y"

        if not st or not st.get("summary"):
            fig.add_annotation(
                text=f"No {title} data",
                xref=f"{xref_ax} domain",
                yref=f"{yref_ax} domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(family="Arial, sans-serif", size=12, color=QRESFEP_GRADE_COLORS["MISSING"]),
            )
            continue

        if show_replicates:
            for rep_id, rep in sorted((st.get("replicates") or {}).items()):
                rprof = rep.get("profile")
                if not rprof:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=rprof["progress"],
                        y=rprof["fwd_dG"],
                        mode="lines",
                        line=dict(color=pal["fwd_color"], width=1, dash="solid"),
                        opacity=0.22,
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row_i,
                    col=col_i,
                )
                fig.add_trace(
                    go.Scatter(
                        x=rprof["progress"],
                        y=rprof["rev_dG"],
                        mode="lines",
                        line=dict(color=pal["rev_color"], width=1, dash="dot"),
                        opacity=0.22,
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row_i,
                    col=col_i,
                )

        summary = st["summary"]
        prog = summary["progress"]
        fig.add_trace(
            go.Scatter(
                x=prog,
                y=summary["fwd_dG_mean"],
                mode="lines+markers",
                name="Forward (mean)",
                line=dict(color=pal["fwd_color"], width=2.4),
                marker=dict(symbol="circle", size=5),
                showlegend=not legend_added["fwd"],
                legendgroup="fwd",
            ),
            row=row_i,
            col=col_i,
        )
        legend_added["fwd"] = True

        fig.add_trace(
            go.Scatter(
                x=prog,
                y=summary["rev_dG_mean"],
                mode="lines+markers",
                name="Reverse (mean)",
                line=dict(color=pal["rev_color"], width=2.4, dash="dash"),
                marker=dict(symbol="diamond", size=5),
                showlegend=not legend_added["rev"],
                legendgroup="rev",
            ),
            row=row_i,
            col=col_i,
        )
        legend_added["rev"] = True

        fig.add_trace(
            go.Scatter(
                x=prog,
                y=summary["bar_dG_mean"],
                mode="lines",
                name="BAR (mean)",
                line=dict(color=pal["bar_color"], width=3.0),
                showlegend=not legend_added["bar"],
                legendgroup="bar",
            ),
            row=row_i,
            col=col_i,
        )
        legend_added["bar"] = True

        dir_label = "0 \u2192 1 (rev)" if st.get("reverse_direction") else "1 \u2192 0 (fwd)"
        hyst = st.get("max_hysteresis")
        hyst_str = f" | max hyst={hyst:.2f}" if hyst is not None else ""
        fig.add_annotation(
            text=f"{dir_label} | n={st.get('n_valid', 0)}{hyst_str}",
            xref=f"{xref_ax} domain",
            yref=f"{yref_ax} domain",
            x=0.02,
            y=0.96,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            bgcolor=pal["paper_bg"],
            borderpad=2,
            font=dict(family="Arial, sans-serif", size=11, color=pal["sub_ink"]),
        )

    fig.update_xaxes(title_text="\u03bb (progress)", range=[-0.02, 1.02], gridcolor=pal["grid"], row=2, col=1)
    fig.update_xaxes(title_text="\u03bb (progress)", range=[-0.02, 1.02], gridcolor=pal["grid"], row=2, col=2)
    fig.update_xaxes(range=[-0.02, 1.02], gridcolor=pal["grid"], row=1, col=1)
    fig.update_xaxes(range=[-0.02, 1.02], gridcolor=pal["grid"], row=1, col=2)
    fig.update_yaxes(title_text="\u0394G (kcal/mol)", gridcolor=pal["grid"], col=1)
    fig.update_yaxes(gridcolor=pal["grid"], col=2)

    layout_kw = {
        "template": tpl if theme == "light" else None,
        "paper_bgcolor": pal["paper_bg"],
        "plot_bgcolor": pal["plot_bg"],
        "font": dict(family="Arial, Helvetica, sans-serif", size=12, color=pal["ink"]),
        "height": 520,
        "margin": dict(l=56, r=20, t=88 if show_title else 76, b=48),
        "legend": dict(orientation="h", yanchor="bottom", y=1.09, xanchor="left", x=0.0),
    }
    if show_title:
        layout_kw["title"] = dict(
            text=f"{mut_name} \u2014 Stage-Split Forward/Reverse \u0394G(\u03bb)",
            font=dict(family="Arial, Helvetica, sans-serif", size=15, color=pal["ink"]),
        )
    fig.update_layout(**layout_kw)
    return fig


def build_ddg_bar_figure(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    theme: str = "light",
    selected_mutation: Optional[str] = None,
    excluded_mutations: Optional[Sequence[str]] = None,
    show_title: bool = True,
) -> go.Figure:
    """Build residue-ordered ΔΔG ± SEM bar chart colored by MD³ convergence grade."""
    go, _, _ = _import_plotly()
    pal = get_plot_theme(theme)
    tpl = _qfep_template_arg()
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    rows = sorted(triage_rows, key=lambda r: (int(r.get("position", 0)), str(r.get("mutation", ""))))
    fig = go.Figure()

    if not rows:
        fig.add_annotation(
            text="No QresFEP mutations loaded yet",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="Arial, sans-serif", size=13, color=pal["sub_ink"]),
        )
        fig.update_layout(
            template=tpl if theme == "light" else None,
            paper_bgcolor=pal["paper_bg"],
            plot_bgcolor=pal["plot_bg"],
            height=440,
        )
        return fig

    muts = [str(r["mutation"]) for r in rows]
    y_vals = [float(r["ddg"]) if r.get("ddg") is not None else 0.0 for r in rows]
    sem_vals = [float(r["ddg_sem"]) if r.get("ddg_sem") is not None else 0.0 for r in rows]
    colors = []  # type: List[str]
    opacities = []  # type: List[float]
    line_widths = []  # type: List[float]
    line_colors = []  # type: List[str]
    hover = []  # type: List[str]
    for r in rows:
        m = str(r["mutation"])
        is_excl = m in excl_set
        is_sel = selected_mutation is not None and m == selected_mutation
        if is_excl:
            colors.append(QRESFEP_GRADE_COLORS["MISSING"])
            opacities.append(0.38)
        elif r.get("ddg") is None:
            colors.append(QRESFEP_GRADE_COLORS["MISSING"])
            opacities.append(0.95)
        else:
            colors.append(QRESFEP_GRADE_COLORS.get(str(r.get("status", "GOOD")), "#028E99"))
            opacities.append(0.95)
        line_widths.append(2.8 if is_sel else 0.8)
        line_colors.append(pal["ink"] if is_sel else pal["paper_bg"])

        exp_part = f" \u00b7 Exp {_fmt_minus(r['exp_ddg'])}" if r.get("exp_ddg") is not None else ""
        reps_part = (
            f" \u00b7 P {r.get('protein_fep1_str', '0/0')} | T {r.get('tripeptide_fep1_str', '0/0')}"
        )
        excl_tag = " [EXCLUDED]" if is_excl else ""
        if r.get("ddg") is not None and r.get("ddg_sem") is not None:
            hover.append(
                f"{m} \u00b7 \u0394\u0394G {_fmt_minus(r['ddg'])} \u00b1 {r['ddg_sem']:.2f}"
                f"{exp_part}{reps_part} [{r['status']}{excl_tag}]"
            )
        else:
            hover.append(f"{m} \u00b7 pending{reps_part} [{r['status']}{excl_tag}]")

    fig.add_trace(
        go.Bar(
            x=muts,
            y=y_vals,
            error_y=dict(type="data", array=sem_vals, visible=True, color=pal["ink"]),
            marker=dict(
                color=colors,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            customdata=muts,
            name="Calculated \u0394\u0394G",
            hovertext=hover,
            hoverinfo="text",
        )
    )

    exp_pts = [
        (str(r["mutation"]), float(r["exp_ddg"]))
        for r in rows
        if r.get("exp_ddg") is not None
    ]
    if exp_pts:
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in exp_pts],
                y=[p[1] for p in exp_pts],
                customdata=[p[0] for p in exp_pts],
                mode="markers",
                name="Experimental \u0394\u0394G",
                marker=dict(symbol="diamond-open", size=10, color=pal["exp_marker"], line=dict(width=2)),
                hovertext=[f"{p[0]} \u00b7 Exp \u0394\u0394G {_fmt_minus(p[1])} kcal/mol" for p in exp_pts],
                hoverinfo="text",
            )
        )

    fig.add_shape(
        type="line",
        xref="paper",
        yref="y",
        x0=0.0,
        x1=1.0,
        y0=0.0,
        y1=0.0,
        line=dict(color=pal["zero_line"], width=1.2, dash="dash"),
    )
    layout_kw = {
        "template": tpl if theme == "light" else None,
        "xaxis": dict(title="Mutation (ordered by residue position)", gridcolor=pal["grid"]),
        "yaxis": dict(title="\u0394\u0394G<sub>fold</sub> (kcal/mol)", gridcolor=pal["grid"]),
        "paper_bgcolor": pal["paper_bg"],
        "plot_bgcolor": pal["plot_bg"],
        "font": dict(family="Arial, Helvetica, sans-serif", size=12, color=pal["ink"]),
        "height": 470,
        "margin": dict(l=58, r=18, t=56 if show_title else 8, b=72),
        "legend": (
            dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0)
            if show_title
            else dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0.0)
        ),
        "clickmode": "event+select",
    }
    if show_title:
        layout_kw["title"] = dict(
            text="Residue-Ordered \u0394\u0394G \u00b1 SEM (kcal/mol)",
            font=dict(family="Arial, Helvetica, sans-serif", size=15, color=pal["ink"]),
        )
    fig.update_layout(**layout_kw)
    return fig


def build_exp_scatter_figure(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    theme: str = "light",
    selected_mutation: Optional[str] = None,
    excluded_mutations: Optional[Sequence[str]] = None,
    show_ols: bool = False,
    show_quadrants: bool = False,
    hover_only_labels: bool = False,
    show_title: bool = True,
    show_stats_annotation: bool = True,
) -> go.Figure:
    """Build Experimental vs Calculated ΔΔG correlation plot with ±1.0 kcal/mol band."""
    go, _, _ = _import_plotly()
    pal = get_plot_theme(theme)
    tpl = _qfep_template_arg()
    excl_set = set(str(m) for m in (excluded_mutations or ()))
    all_scored = [
        r for r in triage_rows if r.get("ddg") is not None and r.get("exp_ddg") is not None
    ]
    scored = [r for r in all_scored if str(r["mutation"]) not in excl_set]
    fig = go.Figure()

    if not scored:
        fig.add_annotation(
            text="Provide an experimental CSV (columns: mutation, ddG_exp) to view correlation",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="Arial, sans-serif", size=13, color=pal["sub_ink"]),
        )
        layout_empty = {
            "template": tpl if theme == "light" else None,
            "xaxis": dict(title="\u0394\u0394G exp (kcal/mol)", gridcolor=pal["grid"]),
            "yaxis": dict(title="\u0394\u0394G calc (kcal/mol)", gridcolor=pal["grid"]),
            "paper_bgcolor": pal["paper_bg"],
            "plot_bgcolor": pal["plot_bg"],
            "font": dict(family="Arial, Helvetica, sans-serif", size=12, color=pal["ink"]),
            "height": 370,
            "margin": dict(l=58, r=20, t=48 if show_title else 24, b=52),
        }
        if show_title:
            layout_empty["title"] = dict(
                text="Experimental vs Calculated \u0394\u0394G (kcal/mol)",
                font=dict(family="Arial, Helvetica, sans-serif", size=15, color=pal["ink"]),
            )
        fig.update_layout(**layout_empty)
        return fig

    exp_vals = np.asarray([float(r["exp_ddg"]) for r in scored], dtype=float)
    calc_vals = np.asarray([float(r["ddg"]) for r in scored], dtype=float)
    err_arr = calc_vals - exp_vals
    rmse = float(np.sqrt(np.mean(err_arr**2)))
    mue = float(np.mean(np.abs(err_arr)))
    r_val = (
        float(np.corrcoef(calc_vals, exp_vals)[0, 1])
        if len(scored) >= 2 and np.std(calc_vals) > 0 and np.std(exp_vals) > 0
        else math.nan
    )

    lo = float(min(exp_vals.min(), calc_vals.min())) - 0.8
    hi = float(max(exp_vals.max(), calc_vals.max())) + 0.8

    # ±2.0 and ±1.0 kcal/mol neutral grey corridors matching qfep template
    fig.add_trace(
        go.Scatter(
            x=[lo, hi, hi, lo],
            y=[lo - 2.0, hi - 2.0, hi + 2.0, lo + 2.0],
            fill="toself",
            fillcolor=pal.get("band2_fill", "rgba(140, 151, 169, 0.12)"),
            line=dict(color="rgba(0,0,0,0)"),
            name="\u00b12.0 kcal/mol",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi, hi, lo],
            y=[lo - 1.0, hi - 1.0, hi + 1.0, lo + 1.0],
            fill="toself",
            fillcolor=pal["band_fill"],
            line=dict(color="rgba(0,0,0,0)"),
            name="\u00b11.0 kcal/mol",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_shape(
        type="line",
        x0=lo,
        y0=lo,
        x1=hi,
        y1=hi,
        line=dict(color=pal["zero_line"], width=1.5, dash="dash"),
    )

    if show_quadrants:
        fig.add_shape(
            type="line",
            x0=0.0,
            y0=lo,
            x1=0.0,
            y1=hi,
            line=dict(color=QRESFEP_GRADE_COLORS["MISSING"], width=1.1, dash="dot"),
        )
        fig.add_shape(
            type="line",
            x0=lo,
            y0=0.0,
            x1=hi,
            y1=0.0,
            line=dict(color=QRESFEP_GRADE_COLORS["MISSING"], width=1.1, dash="dot"),
        )

    if show_ols and len(scored) >= 2 and np.std(exp_vals) > 1e-12:
        slope, intercept = np.polyfit(exp_vals, calc_vals, 1)
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[float(slope * lo + intercept), float(slope * hi + intercept)],
                mode="lines",
                name=f"OLS fit (slope {slope:.2f})",
                line=dict(color=pal["accent"], width=2.0),
            )
        )

    symbol_map = {"GOOD": "circle", "FAIR": "diamond", "BAD": "x", "FAILED": "x", "MISSING": "square"}
    muts = [str(r["mutation"]) for r in scored]
    point_labels = (
        [m if m == selected_mutation else "" for m in muts]
        if hover_only_labels
        else muts
    )
    hover_texts = [
        f"{r['mutation']} \u00b7 Calc {_fmt_minus(r['ddg'])} \u00b1 {r['ddg_sem']:.2f} "
        f"\u00b7 Exp {_fmt_minus(r['exp_ddg'])} [{r['status']}]"
        if r.get("ddg_sem") is not None
        else f"{r['mutation']} \u00b7 Calc {_fmt_minus(r['ddg'])} \u00b7 Exp {_fmt_minus(r['exp_ddg'])} [{r['status']}]"
        for r in scored
    ]
    fig.add_trace(
        go.Scatter(
            x=exp_vals.tolist(),
            y=calc_vals.tolist(),
            customdata=muts,
            error_y=dict(
                type="data",
                array=[float(r["ddg_sem"]) if r.get("ddg_sem") is not None else 0.0 for r in scored],
                visible=True,
                color=pal["ink"],
            ),
            mode="markers+text",
            text=point_labels,
            textposition="top center",
            hovertext=hover_texts,
            hoverinfo="text",
            name="Mutations",
            marker=dict(
                size=10,
                color=[QRESFEP_GRADE_COLORS.get(str(r["status"]), "#028E99") for r in scored],
                symbol=[symbol_map.get(str(r["status"]), "circle") for r in scored],
                line=dict(width=1.2, color=pal["paper_bg"]),
            ),
        )
    )

    if selected_mutation:
        sel_rows = [r for r in scored if str(r["mutation"]) == selected_mutation]
        if sel_rows:
            sr = sel_rows[0]
            fig.add_trace(
                go.Scatter(
                    x=[float(sr["exp_ddg"])],
                    y=[float(sr["ddg"])],
                    customdata=[selected_mutation],
                    mode="markers",
                    name="Selected",
                    showlegend=False,
                    hoverinfo="skip",
                    marker=dict(
                        size=18,
                        color="rgba(0,0,0,0)",
                        symbol="circle-open",
                        line=dict(width=2.5, color=pal["accent"]),
                    ),
                )
            )

    if show_stats_annotation:
        r_str = f"{r_val:.2f}" if math.isfinite(r_val) else "n/a"
        stats_text = f"n={len(scored)} | RMSE={rmse:.2f} | MUE={mue:.2f} | R={r_str}"
        fig.add_annotation(
            text=stats_text,
            xref="paper",
            yref="paper",
            x=0.03,
            y=0.97,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            bgcolor=pal["paper_bg"],
            borderpad=4,
            font=dict(family="Arial, sans-serif", size=11, color=pal["ink"]),
        )

    layout_kw = {
        "template": tpl if theme == "light" else None,
        "xaxis": dict(title="\u0394\u0394G<sub>exp</sub> (kcal/mol)", range=[lo, hi], constrain="domain", gridcolor=pal["grid"]),
        "yaxis": dict(
            title="\u0394\u0394G<sub>calc</sub> (kcal/mol)",
            range=[lo, hi],
            scaleanchor="x",
            scaleratio=1,
            constrain="domain",
            gridcolor=pal["grid"],
        ),
        "paper_bgcolor": pal["paper_bg"],
        "plot_bgcolor": pal["plot_bg"],
        "font": dict(family="Arial, Helvetica, sans-serif", size=12, color=pal["ink"]),
        "height": 380,
        "margin": dict(l=58, r=20, t=56 if show_title else 8, b=72),
        "legend": (
            dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0)
            if show_title
            else dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0.0)
        ),
        "clickmode": "event+select",
    }
    if show_title:
        layout_kw["title"] = dict(
            text="Experimental vs Calculated \u0394\u0394G (kcal/mol)",
            font=dict(family="Arial, Helvetica, sans-serif", size=15, color=pal["ink"]),
        )
    fig.update_layout(**layout_kw)
    return fig


def build_heatmap_strip_figure(
    heatmap_data: Mapping[str, Any],
    *,
    theme: str = "light",
) -> go.Figure:
    """Build sequence-strip visualization of the diverging ΔΔG protein heatmap."""
    go, _, _ = _import_plotly()
    pal = get_plot_theme(theme)
    records = list(heatmap_data.get("strip_records") or [])
    vmax = float(heatmap_data.get("vmax") or 3.0)
    fig = go.Figure()

    if not records:
        fig.add_annotation(
            text="No residue ΔΔG heatmap values available yet",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(family="Arial, sans-serif", size=12, color=pal["sub_ink"]),
        )
        fig.update_layout(paper_bgcolor=pal["paper_bg"], plot_bgcolor=pal["plot_bg"], height=190)
        return fig

    x_labels = [f"{r['mutation']}" for r in records]
    z_vals = [float(r["ddg"]) if r.get("ddg") is not None else None for r in records]
    text_vals = [
        f"{_fmt_minus(r['ddg'])}" if r.get("ddg") is not None else "pending" for r in records
    ]

    fig.add_trace(
        go.Heatmap(
            x=x_labels,
            y=["\u0394\u0394G<sub>fold</sub>"],
            z=[z_vals],
            zmin=-vmax,
            zmax=vmax,
            colorscale=[[0.0, "#028E99"], [0.5, "#FBF9F3"], [1.0, "#C13536"]],
            text=[text_vals],
            hoverinfo="x+text",
            colorbar=dict(title="\u0394\u0394G (kcal/mol)"),
        )
    )
    tpl = _qfep_template_arg()
    fig.update_layout(
        template=tpl if theme == "light" else None,
        title=dict(
            text="3D Protein Residue \u0394\u0394G Heatmap Scale (Teal: Stabilizing \u2212 | Crimson: Destabilizing +)",
            font=dict(family="Arial, Helvetica, sans-serif", size=14, color=pal["ink"]),
        ),
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        font=dict(family="Arial, Helvetica, sans-serif", size=12, color=pal["ink"]),
        height=200,
        margin=dict(l=90, r=30, t=48, b=55),
    )
    return fig


def build_qresfep_resubmit_plan(
    triage_rows: Sequence[Mapping[str, Any]],
    *,
    selected_mutations: Optional[Sequence[str]] = None,
    legs: Sequence[str] = ("protein", "tripeptide"),
    strategy: str = "failed",
    mode: str = "slurm",
    extra_replicates: int = 2,
    steps: Optional[int] = None,
    step_multiplier: Optional[float] = None,
    walltime: Optional[str] = None,
    extra_sbatch_args: str = "",
    output_path: Optional[Union[str, Path]] = None,
    apply_changes: bool = False,
) -> Dict[str, Any]:
    """Build a targeted ``resubmit_selected.sh`` plan across selected QresFEP mutation legs."""
    from QligFEP.resubmit import ResubmitTarget, build_resubmit_script

    sel_set = set(selected_mutations) if selected_mutations is not None else None
    leg_set = [lg for lg in legs if lg in {"protein", "tripeptide"}]
    targets = []  # type: List[ResubmitTarget]

    for row in triage_rows:
        mut = str(row["mutation"])
        if sel_set is not None:
            if mut not in sel_set:
                continue
        elif not row.get("needs_resubmit"):
            continue

        for leg in leg_set:
            dpath = row.get(f"{leg}_dir")
            if dpath and Path(dpath).is_dir():
                targets.append(
                    ResubmitTarget(
                        workflow="qresfep",
                        directory=Path(dpath),
                        label=f"{mut} ({leg})",
                        leg=leg,
                    )
                )

    if not targets:
        return {
            "strategy": strategy,
            "mode": mode,
            "output_path": str(output_path) if output_path else None,
            "script_text": "#!/bin/bash\n# No matching QresFEP mutation legs selected for resubmission.\n",
            "commands": [],
            "plans": [],
            "n_targets": 0,
        }

    res = build_resubmit_script(
        targets,
        strategy=strategy,
        mode=mode,
        output_path=output_path,
        extra_replicates=int(extra_replicates),
        steps=int(steps) if steps else None,
        step_multiplier=float(step_multiplier) if step_multiplier else None,
        walltime=walltime or None,
        extra_sbatch_args=extra_sbatch_args,
        apply_changes=bool(apply_changes),
    )
    res["n_targets"] = len(targets)
    return res


__all__ = [
    "DIVERGING_SCALE",
    "QRESFEP_FORCE_FIELD",
    "QRESFEP_FORCE_FIELDS",
    "qresfep_forcefield_options",
    "QRESFEP_GRADE_COLORS",
    "QRESFEP_PROTOCOLS",
    "build_ddg_bar_figure",
    "build_exp_scatter_figure",
    "build_heatmap_strip_figure",
    "build_qresfep_resubmit_plan",
    "build_stage_convergence_figure",
    "compute_3d_heatmap_colors",
    "compute_qresfep_summary_stats",
    "ddg_to_diverging_color",
    "export_or_run_qresfep_setup",
    "format_qresfep_status_reason",
    "generate_alanine_scan",
    "get_plot_theme",
    "get_qresfep_protocol_defaults",
    "load_qresfep_project",
    "parse_pdb_residues",
    "qresfep_row_flags",
    "validate_qresfep_setup_plan",
]
