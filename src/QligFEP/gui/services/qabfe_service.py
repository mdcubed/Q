"""QABFE GUI service layer — Mode A (setup & 3D Boresch preview) and Mode B (analysis & plots).

Pure-Python service module with zero ``dash`` dependency so all setup wrappers,
loaders, batch aggregators, Plotly figure builders, and targeted resubmission
planners execute cleanly under both base Python and full ``[gui]`` environments.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import tempfile
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import gaussian_kde, kendalltau, pearsonr, spearmanr

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _import_plotly():
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    return go, pio, make_subplots

from QligFEP.forcefields.registry import default_forcefield, get_forcefield, list_forcefields
from QligFEP.settings.settings import CLUSTER_DICT

from ..cache import ProjectCache
from ..components.convergence_plots import (
    build_eq_windowed_convergence_figure,
    build_neq_switching_work_figure,
)
from ..components.mol_viewer import build_mol_viewer_spec
from ..tabs.cluster_tab import get_all_profiles
from .option_schema import build_cli_tokens_from_schema, validate_schema_options

LOW_OVERLAP_THRESHOLD = 0.03
COLLINEAR_MIN_ANGLE_DEG = 20.0
_DEFAULT_APBS_BIN = "/projects/ilfgrid/apps/pymol/bin/apbs"
QABFE_FORCE_FIELDS: Tuple[str, ...] = list_forcefields("qabfe")
QABFE_FORCE_FIELD: str = default_forcefield("qabfe")


def get_qabfe_forcefield_options() -> List[Dict[str, str]]:
    """Return QABFE force-field dropdown options sourced from the registry with status labels."""
    options: List[Dict[str, str]] = []
    for ff_id in list_forcefields("qabfe"):
        spec = get_forcefield(ff_id)
        options.append({"label": f"{spec.id} ({spec.status})", "value": spec.id})
    return options


def _default_windows(n: int) -> List[float]:
    if n < 2:
        raise ValueError(f"Window count must be >= 2, got {n}")
    return [round(float(x), 3) for x in np.linspace(0.0, 1.0, n)]


def _ensure_logger_fallback() -> None:
    """Provide stdlib/stub fallbacks when optional CLI deps (``loguru``, ``MDAnalysis``) are absent."""
    if "QligFEP.logger" not in sys.modules:
        try:
            import QligFEP.logger  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "loguru":
                raise
            mod = types.ModuleType("QligFEP.logger")
            stdlib_logger = logging.getLogger("QligFEP")
            mod.logger = stdlib_logger  # type: ignore[attr-defined]
            mod.setup_logger = lambda level="INFO": stdlib_logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))  # type: ignore[attr-defined]
            sys.modules["QligFEP.logger"] = mod
    if "MDAnalysis" not in sys.modules:
        try:
            import MDAnalysis  # noqa: F401
        except ModuleNotFoundError:
            # pdb_utils imports MDAnalysis at module scope even for pure-Python pdb_parse_in/out
            sys.modules["MDAnalysis"] = types.ModuleType("MDAnalysis")

GRADE_COLORS: Dict[str, str] = {
    "good": "#028E99",
    "fair": "#EA6302",
    "bad": "#C13536",
    "missing": "#8C97A9",
}
GRADE_SYMBOLS: Dict[str, str] = {
    "good": "\u25cf",
    "fair": "\u25b2",
    "bad": "\u25c6",
    "missing": "\u25cb",
}

_PLOTLY_THEME: Dict[str, Dict[str, Any]] = {
    "light": {
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font_color": "#4D5B78",
        "heading_color": "#0B1A33",
        "grid_color": "#E5E9F0",
        "line_color": "#2A5A99",
        "accent_color": "#1F4478",
        "accent_alt": "#028E99",
        "warn_color": "#EA6302",
        "danger_color": "#C13536",
        "muted_color": "#8C97A9",
        "heatmap_scale": [
            [0.0, "#DCE6F5"],
            [0.35, "#8395B1"],
            [0.7, "#2A5A99"],
            [1.0, "#13305C"],
        ],
    },
    "dark": {
        "paper_bgcolor": "#112A52",
        "plot_bgcolor": "#0B1A33",
        "font_color": "#B9C4D8",
        "heading_color": "#F3EEDF",
        "grid_color": "rgba(159, 180, 220, 0.16)",
        "line_color": "#E9CF8A",
        "accent_color": "#D4AF5A",
        "accent_alt": "#028E99",
        "warn_color": "#EA6302",
        "danger_color": "#C13536",
        "muted_color": "#8C97A9",
        "heatmap_scale": [
            [0.0, "#071226"],
            [0.35, "#1B3B6E"],
            [0.7, "#D9B665"],
            [1.0, "#F3EEDF"],
        ],
    },
}

_QABFE_EQ_STAGE_KEYS: Tuple[Tuple[str, str], ...] = (
    ("water", "1.elec"),
    ("water", "2.vdw"),
    ("complex", "1.restr"),
    ("complex", "2.elec"),
    ("complex", "3.vdw"),
)
_QABFE_HYD_STAGE_KEYS: Tuple[Tuple[str, str], ...] = (
    ("water", "1.elec"),
    ("water", "2.vdw"),
)
_CACHE_PATTERNS: Tuple[str, ...] = (
    "run_manifest.json",
    "abfe_results.json",
    "neq_abfe_results.json",
    "boresch_params.json",
    "qfep_project.json",
    "foreign_bar.json",
    "energies.npz",
    "FAILED.log",
    "qfep.inp",
    "*.en",
    "*.fhe",
    "*.boresch",
    "*.work",
)


def _theme_tokens(theme: str) -> Dict[str, Any]:
    return _PLOTLY_THEME["dark"] if theme == "dark" else _PLOTLY_THEME["light"]


def _apply_md3_layout(
    fig: go.Figure,
    *,
    title: Optional[str] = "",
    theme: str = "light",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 400,
    margin_r: int = 24,
) -> go.Figure:
    """Apply consistent offline MD³ typography and color tokens to a Plotly figure."""
    _, pio, _ = _import_plotly()
    tok = _theme_tokens(theme)
    if theme != "dark" and "qfep" not in pio.templates:
        from ..components.graph_view import register_qfep_template

        register_qfep_template(set_default=True)
    tpl = "qfep" if (theme != "dark" and "qfep" in pio.templates) else None
    has_title = bool(title)
    has_subplot_titles = any(
        getattr(ann, "yref", "") == "paper"
        and isinstance(getattr(ann, "y", None), (int, float))
        and float(ann.y) >= 0.98
        for ann in (getattr(fig.layout, "annotations", None) or ())
    )
    top_margin = (88 if has_title else 82) if has_subplot_titles else (58 if has_title else 8)
    legend_y = 1.13 if has_subplot_titles else (1.02 if has_title else -0.22)
    legend_yanchor = "bottom" if (has_title or has_subplot_titles) else "top"
    bottom_margin = 52 if (has_title or has_subplot_titles) else 72
    layout_kw: Dict[str, Any] = {
        "template": tpl,
        "font": {
            "family": "Arial, Helvetica, sans-serif",
            "size": 12,
            "color": tok["font_color"],
        },
        "paper_bgcolor": tok["paper_bgcolor"],
        "plot_bgcolor": tok["plot_bgcolor"],
        "height": height,
        "margin": {"l": 60, "r": int(margin_r), "t": top_margin, "b": bottom_margin},
        "legend": {
            "orientation": "h",
            "yanchor": legend_yanchor,
            "y": legend_y,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "font": {"size": 11, "color": tok["font_color"]},
        },
    }
    if has_title:
        layout_kw["title"] = {
            "text": str(title),
            "font": {
                "family": "Arial, Helvetica, sans-serif",
                "size": 15,
                "color": tok["heading_color"],
            },
            "x": 0.02,
            "xanchor": "left",
        }
    fig.update_layout(**layout_kw)
    if xaxis_title:
        fig.update_xaxes(title_text=xaxis_title)
    if yaxis_title:
        fig.update_yaxes(title_text=yaxis_title)
    fig.update_xaxes(
        gridcolor=tok["grid_color"],
        zerolinecolor=tok["grid_color"],
        linecolor=tok["grid_color"],
    )
    fig.update_yaxes(
        gridcolor=tok["grid_color"],
        zerolinecolor=tok["grid_color"],
        linecolor=tok["grid_color"],
    )
    return fig


def _fmt_minus_kcal(val: Optional[float], decimals: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "\u2014"
    v = float(val)
    fmt = "{0:." + str(decimals) + "f}"
    if v < 0:
        return "\u2212" + fmt.format(abs(v))
    if v > 0:
        return "+" + fmt.format(v)
    return fmt.format(0.0)


def format_qabfe_status_reason(target_or_run: Mapping[str, Any], *, short: bool = False) -> str:
    """Format existing Q-ABFE ``qc_flags`` into a concise human-readable status reason (read-only)."""
    flags = [str(f) for f in (target_or_run.get("qc_flags") or []) if str(f).strip()]
    present = target_or_run.get("n_stages_present")
    expected = target_or_run.get("n_stages_expected")
    flag_labels = {
        "COLLINEAR_RISK": "Boresch collinearity risk (< 20\u00b0)",
        "LOW_OVERLAP": "low MBAR overlap (< 0.03)",
        "HIGH_HYSTERESIS": "high hysteresis",
        "EXTEND_SWITCHING_TIME": "extend NEQ switching time",
        "CROOKS_SLOPE_DEVIATION": "Crooks slope deviation",
        "MISSING_STAGES": (
            f"missing stages ({present}/{expected})"
            if present is not None and expected is not None
            else "missing stages"
        ),
        "MISSING_REPLICATES": "missing replicates",
        "INCOMPLETE_REPLICATES": "incomplete replicates",
        "INCOMPLETE_WINDOWS": "incomplete windows",
        "FAILED_SWITCHES": "failed NEQ switches",
        "IMPLAUSIBLE_DG_BIND": "implausible |\u0394G_bind| > 20 kcal/mol",
        "NEEDS_COMPUTE": "large raw energy tables — click Recompute",
        "MISSING_PROJECT": "missing directory",
    }
    if not flags:
        grade = str(target_or_run.get("grade") or "missing").lower()
        return "" if short else ("All QC checks passed" if grade == "good" else "No outputs")
    parts = [flag_labels.get(f, f.lower().replace("_", " ")) for f in flags]
    return parts[0] if short else " \u00b7 ".join(parts)


def compute_run_min_overlap(run_data: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Return the minimum adjacent MBAR overlap (EQ) or NEQ overlap O across stages/legs (read-only)."""
    if not run_data:
        return None
    vals: List[float] = []
    for st in (run_data.get("stages") or {}).values():
        if isinstance(st, Mapping):
            ov = st.get("min_adjacent_overlap")
            if ov is not None and math.isfinite(float(ov)):
                vals.append(float(ov))
    for leg in (run_data.get("legs") or {}).values():
        if isinstance(leg, Mapping):
            ov = (leg.get("pooled") or {}).get("overlap", {}).get("overlap_O")
            if ov is not None and math.isfinite(float(ov)):
                vals.append(float(ov))
    return min(vals) if vals else None


def qabfe_target_flags(row: Mapping[str, Any], *, is_excluded: bool = False) -> List[str]:
    """Return applicable triage flag keys for a Q-ABFE batch target row (read-only)."""
    raw = set(str(f) for f in (row.get("qc_flags") or []))
    out: List[str] = []
    if "MISSING_STAGES" in raw or int(row.get("n_stages_present") or 0) < int(row.get("n_stages_expected") or 0):
        out.append("missing_stages")
    if "LOW_OVERLAP" in raw:
        out.append("low_overlap")
    if "COLLINEAR_RISK" in raw:
        out.append("collinear_risk")
    if "HIGH_HYSTERESIS" in raw:
        out.append("high_hyst")
    if "EXTEND_SWITCHING_TIME" in raw or "CROOKS_SLOPE_DEVIATION" in raw:
        out.append("extend_switch")
    if raw & {"MISSING_REPLICATES", "INCOMPLETE_REPLICATES", "INCOMPLETE_WINDOWS", "FAILED_SWITCHES"}:
        out.append("incomplete_reps")
    if "IMPLAUSIBLE_DG_BIND" in raw or (
        str(row.get("mode") or "abfe").strip().lower() != "hydration"
        and row.get("dg_calc_kcal") is not None
        and abs(float(row["dg_calc_kcal"])) > 20.0
    ):
        out.append("implausible_dg")
    if is_excluded:
        out.append("excluded")
    return out


def _is_hydration_row(row: Mapping[str, Any]) -> bool:
    return str(row.get("mode") or "abfe").strip().lower() == "hydration"


def _compute_mode_metrics(
    paired: Sequence[Mapping[str, Any]],
    *,
    include_bootstrap: bool = False,
) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "n_with_exp": len(paired),
        "rmse_kcal": None,
        "mue_kcal": None,
        "r2": None,
        "pearson_r": None,
        "kendall_tau": None,
        "spearman_rho": None,
    }
    if not paired:
        return metrics
    calc_arr = np.asarray([float(r["dg_calc_kcal"]) for r in paired], dtype=float)
    exp_arr = np.asarray([float(r["dg_exp_kcal"]) for r in paired], dtype=float)
    diff = calc_arr - exp_arr
    metrics["rmse_kcal"] = float(np.sqrt(np.mean(diff**2)))
    metrics["mue_kcal"] = float(np.mean(np.abs(diff)))
    if len(paired) >= 2 and np.std(calc_arr) > 1e-12 and np.std(exp_arr) > 1e-12:
        pr, _ = pearsonr(exp_arr, calc_arr)
        kt, _ = kendalltau(exp_arr, calc_arr)
        sr, _ = spearmanr(exp_arr, calc_arr)
        metrics["pearson_r"] = float(pr)
        metrics["r2"] = float(pr * pr)
        metrics["kendall_tau"] = float(kt)
        metrics["spearman_rho"] = float(sr)
    if include_bootstrap and len(paired) >= 2:
        from QligFEP.gui.reports import compute_benchmark_metrics_summary

        metrics["bootstrap"] = compute_benchmark_metrics_summary(exp_arr, calc_arr)
    return metrics


def compute_qabfe_batch_summary_stats(
    batch_data: Mapping[str, Any],
    excluded_targets: Sequence[str] = (),
) -> Dict[str, Any]:
    """Compute counts and per-mode experimental metrics over non-excluded Q-ABFE targets (never mixing dG_bind and dG_hyd)."""
    excl_set = set(str(t) for t in (excluded_targets or ()))
    targets = list(batch_data.get("targets") or [])
    active = [r for r in targets if str(r.get("name")) not in excl_set]
    n_good = sum(1 for r in active if str(r.get("grade") or "").lower() == "good")
    n_fair = sum(1 for r in active if str(r.get("grade") or "").lower() == "fair")
    n_bad = sum(1 for r in active if str(r.get("grade") or "").lower() == "bad")
    n_missing = sum(1 for r in active if str(r.get("grade") or "").lower() == "missing")

    paired_bind = [
        r
        for r in active
        if not _is_hydration_row(r)
        and r.get("status", "complete") == "complete"
        and r.get("dg_calc_kcal") is not None
        and r.get("dg_exp_kcal") is not None
    ]
    paired_hyd = [
        r
        for r in active
        if _is_hydration_row(r)
        and r.get("status", "complete") == "complete"
        and r.get("dg_calc_kcal") is not None
        and r.get("dg_exp_kcal") is not None
    ]
    bind_metrics = _compute_mode_metrics(paired_bind)
    hyd_metrics = _compute_mode_metrics(paired_hyd)
    if paired_bind:
        metrics = dict(bind_metrics)
        stats_mode = "binding"
    elif paired_hyd:
        metrics = dict(hyd_metrics)
        stats_mode = "hydration"
    else:
        metrics = dict(bind_metrics)
        stats_mode = "none"

    return {
        "total": len(targets),
        "active": len(active),
        "excluded_count": len([r for r in targets if str(r.get("name")) in excl_set]),
        "good": n_good,
        "fair": n_fair,
        "bad": n_bad,
        "missing": n_missing,
        "stats_mode": stats_mode,
        "metrics": metrics,
        "by_mode": {"binding": bind_metrics, "hydration": hyd_metrics},
        "mode_counts": {
            "binding": sum(1 for r in active if not _is_hydration_row(r)),
            "hydration": sum(1 for r in active if _is_hydration_row(r)),
        },
    }


def _grade_from_flags(qc_flags: Sequence[str], *, present: bool = True) -> str:
    if not present:
        return "missing"
    flags = set(qc_flags)
    if flags & {
        "MISSING_STAGES",
        "MISSING_REPLICATES",
        "INCOMPLETE_WINDOWS",
        "FAILED_SWITCHES",
        "COLLINEAR_RISK",
        "IMPLAUSIBLE_DG_BIND",
    }:
        return "bad"
    if flags & {"LOW_OVERLAP", "HIGH_HYSTERESIS", "EXTEND_SWITCHING_TIME", "CROOKS_SLOPE_DEVIATION", "INCOMPLETE_REPLICATES"}:
        return "fair"
    return "good"


def _resolve_ligand_sources(
    ligand_path: Optional[Union[Path, str]],
    *,
    ligand_pdb: Optional[Union[Path, str]] = None,
    ligand_lib: Optional[Union[Path, str]] = None,
    ligand_prm: Optional[Union[Path, str]] = None,
) -> Tuple[Optional[Path], Optional[Path], Optional[Path], Optional[Path]]:
    lig_p = Path(ligand_path) if ligand_path else None
    lig_sdf: Optional[Path] = None
    resolved_pdb: Optional[Path] = Path(ligand_pdb) if ligand_pdb else None
    if lig_p is not None:
        suf = lig_p.suffix.lower()
        if suf in {".sdf", ".mol"}:
            lig_sdf = lig_p
            if resolved_pdb is None:
                cand_pdb = lig_p.with_suffix(".pdb")
                if cand_pdb.exists():
                    resolved_pdb = cand_pdb
        elif suf == ".pdb":
            if resolved_pdb is None:
                resolved_pdb = lig_p
        else:
            lig_sdf = lig_p
    resolved_lib = Path(ligand_lib) if ligand_lib else None
    resolved_prm = Path(ligand_prm) if ligand_prm else None
    return lig_sdf, resolved_pdb, resolved_lib, resolved_prm


def _normalize_hrex_stages(raw: Any, *, enabled: bool) -> Tuple[str, ...]:
    """Parse stage key list/CSV into a deduplicated tuple when HREX is enabled."""
    if not raw:
        return ("complex/3.vdw",) if enabled else ()
    if isinstance(raw, str):
        items = [tok.strip() for tok in raw.replace(",", " ").split() if tok.strip()]
    elif isinstance(raw, (list, tuple, set)):
        items = [tok.strip() for item in raw for tok in str(item).replace(",", " ").split() if tok.strip()]
    else:
        items = []
    if not items and enabled:
        return ("complex/3.vdw",)
    return tuple(dict.fromkeys(items))


def _resolve_optional_physics_params(params: Mapping[str, Any]) -> Dict[str, Any]:
    """Normalize WP-3/WP-4/WP-5 membrane, neutralization, HREX, and GCMC options."""
    raw_mem = params.get("membrane_preset") if params.get("membrane_preset") not in (None, "") else params.get("membrane")
    if isinstance(raw_mem, bool):
        membrane_preset = "on" if raw_mem else "off"
    elif raw_mem in (None, ""):
        membrane_preset = "off"
    else:
        mem_s = str(raw_mem).strip().lower()
        if mem_s in ("on", "true", "1", "yes"):
            membrane_preset = "on"
        elif mem_s in ("off", "false", "0", "no"):
            membrane_preset = "off"
        elif mem_s == "auto":
            membrane_preset = "auto"
        else:
            raise ValueError(f"Unsupported membrane_preset {raw_mem!r}; expected auto, on, or off")

    coion_k_raw = params.get("coion_env_restraint_k")
    coion_k = float(coion_k_raw) if coion_k_raw not in (None, "") else 0.0
    vdw_ns_raw = params.get("vdw_complex_ns")
    vdw_complex_ns = float(vdw_ns_raw) if vdw_ns_raw not in (None, "") else None
    hrex = bool(params.get("hrex", False))
    hrex_stages = _normalize_hrex_stages(params.get("hrex_stages"), enabled=hrex)
    if hrex_stages and not params.get("hrex") and params.get("hrex") is not False:
        hrex = True

    gcmc = bool(params.get("gcmc", False))
    gcmc_rad_raw = params.get("gcmc_radius_A") if params.get("gcmc_radius_A") not in (None, "") else params.get("gcmc_radius")
    gcmc_radius_A = float(gcmc_rad_raw) if gcmc_rad_raw not in (None, "") else (6.0 if gcmc else None)
    gcmc_ghost_raw = params.get("gcmc_ghost_waters")
    gcmc_ghost_waters = int(gcmc_ghost_raw) if gcmc_ghost_raw not in (None, "") else (64 if gcmc else None)

    neut_raw = params.get("neutralize_sphere")
    neutralize_sphere = str(neut_raw).strip().lower() if neut_raw not in (None, "") else None

    return {
        "membrane_preset": membrane_preset,
        "coion_env_restraint_k": coion_k,
        "vdw_complex_ns": vdw_complex_ns,
        "hrex": hrex,
        "hrex_stages": hrex_stages,
        "gcmc": gcmc,
        "gcmc_radius_A": gcmc_radius_A,
        "gcmc_ghost_waters": gcmc_ghost_waters,
        "neutralize_sphere": neutralize_sphere,
    }


def build_qabfe_config(
    params: Mapping[str, Any],
    *,
    user_clusters_path: Optional[Union[Path, str]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Build a validated ``QABFEConfig`` or ``QNEQABFEConfig`` from GUI Mode A inputs."""
    _ensure_logger_fallback()
    from QligFEP.qabfe.neq import QNEQABFEConfig
    from QligFEP.qabfe.setup import QABFEConfig

    protocol = str(params.get("protocol", "eq")).strip().lower()
    if protocol not in {"eq", "neq"}:
        raise ValueError(f"Unsupported protocol {protocol!r}; expected 'eq' or 'neq'")

    mode = str(params.get("mode", "abfe")).strip().lower()
    lig_sdf, lig_pdb, lig_lib, lig_prm = _resolve_ligand_sources(
        params.get("ligand_path") or params.get("ligand_sdf"),
        ligand_pdb=params.get("ligand_pdb"),
        ligand_lib=params.get("ligand_lib"),
        ligand_prm=params.get("ligand_prm"),
    )

    protein_raw = params.get("protein_pdb")
    water_raw = params.get("water_pdb")
    traj_raw = params.get("trajectory_path")
    out_dir = Path(params.get("out_dir") or "qabfe_run")

    center_val = params.get("center")
    center: Optional[Tuple[float, float, float]] = None
    if isinstance(center_val, (list, tuple)) and len(center_val) == 3:
        center = (float(center_val[0]), float(center_val[1]), float(center_val[2]))
    elif isinstance(center_val, str) and center_val.strip():
        parts = [float(tok) for tok in center_val.replace(",", " ").split()]
        if len(parts) != 3:
            raise ValueError(f"center must have 3 coordinates (X Y Z), got {center_val!r}")
        center = (parts[0], parts[1], parts[2])

    cluster_name = str(params.get("cluster") or "ILF")
    all_profiles = get_all_profiles(user_path=user_clusters_path)
    if cluster_name not in CLUSTER_DICT and cluster_name in all_profiles:
        # Temporarily expose custom user profile while keeping built-in presets intact
        CLUSTER_DICT[cluster_name] = dict(all_profiles[cluster_name])

    timestep = str(params.get("timestep") or "2fs")
    hmr_mass = float(params.get("hmr_mass", 0.0) or 0.0)
    hmr_qatoms = bool(params.get("hmr_qatoms", False))
    fast_nonbond = params.get("fast_nonbond") or None
    nb_precision = params.get("nb_precision") or None
    thermostat = params.get("thermostat") or None
    tau_t_raw = params.get("tau_t")
    tau_t = float(tau_t_raw) if tau_t_raw not in (None, "") else None
    if timestep == "4fs":
        if not hmr_qatoms:
            raise ValueError(
                "4fs timestep requires hmr_qatoms=True (--hmr-qatoms) so perturbed Q-atoms are repartitioned."
            )
        if hmr_mass <= 0.0:
            hmr_mass = 3.024
        if thermostat is None:
            thermostat = "csvr"
        if thermostat == "csvr" and tau_t is None:
            tau_t = 100.0
    elif thermostat == "csvr" and tau_t is None:
        tau_t = 100.0
    interval_non_bond_raw = params.get("interval_non_bond")
    interval_non_bond = int(interval_non_bond_raw) if interval_non_bond_raw not in (None, "") else None
    q_bin_raw = params.get("q_bin")
    apbs_raw = params.get("apbs_bin")
    smoke = bool(params.get("smoke", False))
    dry_run = bool(params.get("dry_run", False))
    run_pb = bool(params.get("run_pb", True))
    raw_compact = params.get("compact_outputs")
    compact_outputs: Optional[bool] = None if raw_compact is None else bool(raw_compact)
    raw_scratch = params.get("scratch_dir")
    scratch_dir: Optional[str] = (
        str(raw_scratch).strip()
        if raw_scratch is not None and str(raw_scratch).strip()
        else None
    )

    raw_radius = params.get("sphere_radius")
    phys = _resolve_optional_physics_params(params)
    schema_errors, _schema_warnings = validate_schema_options(
        "qabfe",
        {
            "out_dir": str(out_dir),
            "mode": mode,
            "protocol": protocol,
            "force_field": str(params.get("forcefield") or QABFE_FORCE_FIELD),
            "charge_mode": str(params.get("charge_mode") or "auto"),
            "softcore_method": str(params.get("softcore_method") or "beutler"),
            "timestep": timestep,
            "hmr_mass": hmr_mass,
            "hmr_qatoms": hmr_qatoms,
            "fast_nonbond": fast_nonbond,
            "nb_precision": nb_precision,
            "thermostat": thermostat,
            "tau_t": tau_t,
            "gcmc": phys["gcmc"],
        },
    )
    if schema_errors:
        raise ValueError(schema_errors[0])

    common: Dict[str, Any] = {
        "ligand_sdf": lig_sdf,
        "ligand_pdb": lig_pdb,
        "ligand_lib": lig_lib,
        "ligand_prm": lig_prm,
        "protein_pdb": Path(protein_raw) if protein_raw else None,
        "water_pdb": Path(water_raw) if water_raw else None,
        "trajectory_path": Path(traj_raw) if traj_raw else None,
        "out_dir": out_dir,
        "mode": mode,
        "forcefield": str(params.get("forcefield") or QABFE_FORCE_FIELD),
        "charge_mode": str(params.get("charge_mode") or "auto"),
        "softcore_method": str(params.get("softcore_method") or "beutler"),
        "sphere_radius": float(raw_radius) if raw_radius not in (None, "") else (None if protocol == "eq" else 25.0),
        "center": center,
        "cluster": cluster_name,
        "q_bin": Path(q_bin_raw) if q_bin_raw else None,
        "apbs_bin": Path(apbs_raw) if apbs_raw else Path(_DEFAULT_APBS_BIN),
        "replicates": int(params.get("replicates", 5) or 5),
        "temperature": float(params.get("temperature", 298.15) or 298.15),
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": hmr_qatoms,
        "fast_nonbond": fast_nonbond,
        "nb_precision": nb_precision,
        "thermostat": thermostat,
        "tau_t": tau_t,
        "interval_non_bond": interval_non_bond,
        "kr": float(params.get("kr", 10.0) or 10.0),
        "kangle": float(params.get("kangle", 10.0) or 10.0),
        "kdihedral": float(params.get("kdihedral", 10.0) or 10.0),
        "lig_resname": str(params.get("lig_resname") or "LIG"),
        "cysbond": str(params.get("cysbond") or "auto"),
        "smoke": smoke,
        "dry_run": dry_run,
        "run_pb": run_pb,
    }
    if params.get("born_dielectric") not in (None, ""):
        common["born_dielectric"] = float(params["born_dielectric"])

    if protocol == "neq":
        common["n_switches"] = int(params.get("n_switches", 100) or 100)
        common["switch_steps"] = int(params.get("switch_steps", 250000) or 250000)
        common["work_interval"] = int(params.get("work_interval", 100) or 100)
        neq_fields = getattr(QNEQABFEConfig, "__dataclass_fields__", {})
        if "compact_outputs" in neq_fields:
            common["compact_outputs"] = compact_outputs
        if "scratch_dir" in neq_fields:
            common["scratch_dir"] = scratch_dir
        if common.get("sphere_radius") is None:
            common["sphere_radius"] = 25.0
        cfg: Any = QNEQABFEConfig(**common)
        if params.get("eq_prod_steps") not in (None, ""):
            cfg.eq_prod_steps = int(params["eq_prod_steps"])
    else:
        eq_fields = getattr(QABFEConfig, "__dataclass_fields__", {})
        if "compact_outputs" in eq_fields:
            common["compact_outputs"] = compact_outputs
        if "scratch_dir" in eq_fields:
            common["scratch_dir"] = scratch_dir
        if "neutralize_sphere" in eq_fields and phys["neutralize_sphere"] is not None:
            common["neutralize_sphere"] = phys["neutralize_sphere"]
        if "membrane_preset" in eq_fields:
            common["membrane_preset"] = phys["membrane_preset"]
        if "coion_env_restraint_k" in eq_fields:
            common["coion_env_restraint_k"] = phys["coion_env_restraint_k"]
        if "vdw_complex_ns" in eq_fields and phys["vdw_complex_ns"] is not None:
            common["vdw_complex_ns"] = phys["vdw_complex_ns"]
        if "hrex_stages" in eq_fields and (phys["hrex"] or phys["hrex_stages"]):
            common["hrex_stages"] = phys["hrex_stages"]
        if "gcmc" in eq_fields:
            common["gcmc"] = phys["gcmc"]
        if "gcmc_radius_A" in eq_fields and phys["gcmc_radius_A"] is not None:
            common["gcmc_radius_A"] = phys["gcmc_radius_A"]
        if "gcmc_ghost_waters" in eq_fields and phys["gcmc_ghost_waters"] is not None:
            common["gcmc_ghost_waters"] = phys["gcmc_ghost_waters"]
        cfg = QABFEConfig(**common)
        if params.get("prod_steps") not in (None, ""):
            cfg.prod_steps = int(params["prod_steps"])
        if not smoke:
            if params.get("n_restr_windows") not in (None, ""):
                cfg.restr_lambdas = _default_windows(int(params["n_restr_windows"]))
            if params.get("n_elec_windows") not in (None, ""):
                cfg.elec_lambdas = _default_windows(int(params["n_elec_windows"]))
            if params.get("n_vdw_windows") not in (None, ""):
                cfg.vdw_lambdas = _default_windows(int(params["n_vdw_windows"]))

    if not hasattr(cfg, "compact_outputs"):
        cfg.compact_outputs = compact_outputs
    if not hasattr(cfg, "scratch_dir"):
        cfg.scratch_dir = scratch_dir

    if params.get("eq_steps") not in (None, ""):
        cfg.eq_steps = int(params["eq_steps"])
    if params.get("eq_final_steps") not in (None, ""):
        cfg.eq_final_steps = int(params["eq_final_steps"])

    effective_hmr_qatoms = bool(hmr_qatoms and cfg.hmr_mass > 0.0)
    from .run_config import scheduler_resources

    resources = scheduler_resources(cluster_name)
    extra = {
        "protocol": protocol,
        "hmr_qatoms": effective_hmr_qatoms,
        "hmr_qatoms_requested": hmr_qatoms,
        "interval_non_bond": cfg.interval_non_bond,
        "nb_precision": cfg.nb_precision,
        "compact_outputs": getattr(cfg, "compact_outputs", compact_outputs),
        "scratch_dir": getattr(cfg, "scratch_dir", scratch_dir),
        "neutralize_sphere": getattr(cfg, "neutralize_sphere", phys["neutralize_sphere"] or "off"),
        "membrane_preset": getattr(cfg, "membrane_preset", phys["membrane_preset"]),
        "coion_env_restraint_k": getattr(cfg, "coion_env_restraint_k", phys["coion_env_restraint_k"]),
        "vdw_complex_ns": getattr(cfg, "vdw_complex_ns", phys["vdw_complex_ns"]),
        "hrex": bool(getattr(cfg, "hrex_stages", phys["hrex_stages"])),
        "hrex_stages": list(getattr(cfg, "hrex_stages", phys["hrex_stages"]) or ()),
        "gcmc": getattr(cfg, "gcmc", phys["gcmc"]),
        "gcmc_radius_A": getattr(cfg, "gcmc_radius_A", phys["gcmc_radius_A"]),
        "gcmc_ghost_waters": getattr(cfg, "gcmc_ghost_waters", phys["gcmc_ghost_waters"]),
        "scheduler_resources": resources,
    }
    return cfg, extra


def _build_combined_complex_pdb(
    protein_pdb: Path,
    *,
    ligand_pdb: Optional[Path] = None,
    ligand_sdf: Optional[Path] = None,
    lig_resname: str = "LIG",
) -> Tuple[Path, bool]:
    """Return a PDB path containing both protein and ligand atoms for anchor preview."""
    prot_lines = [
        line
        for line in protein_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    ]
    has_lig = any(len(line) >= 20 and line[17:20].strip() == lig_resname for line in prot_lines)
    if has_lig:
        return protein_pdb, False

    lig_lines: List[str] = []
    serial = len(prot_lines)
    if ligand_pdb is not None and ligand_pdb.is_file():
        for line in ligand_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
                serial += 1
                lig_lines.append(f"HETATM{serial:5d}{line[11:17]}{lig_resname:<3s} L   1    {line[30:]}")
    elif ligand_sdf is not None and ligand_sdf.is_file():
        from rdkit import Chem

        mol = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)[0]
        if mol is None:
            raise ValueError(f"Could not parse ligand SDF for anchor preview: {ligand_sdf}")
        pdb_block = Chem.MolToPDBBlock(mol)
        for line in pdb_block.splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
                serial += 1
                lig_lines.append(f"HETATM{serial:5d}{line[11:17]}{lig_resname:<3s} L   1    {line[30:]}")
    else:
        raise FileNotFoundError(
            f"Protein PDB {protein_pdb} has no {lig_resname!r} residue and no ligand PDB/SDF was supplied."
        )

    tmp_fh = tempfile.NamedTemporaryFile(
        prefix="qabfe_preview_",
        suffix=".pdb",
        mode="w",
        encoding="utf-8",
        delete=False,
    )
    try:
        for line in prot_lines:
            tmp_fh.write(line + "\n")
        for line in lig_lines:
            tmp_fh.write(line + "\n")
        tmp_fh.write("END\n")
    finally:
        tmp_fh.close()
    return Path(tmp_fh.name), True


def preview_boresch_anchors(
    protein_pdb: Union[Path, str],
    *,
    ligand_pdb: Optional[Union[Path, str]] = None,
    ligand_sdf: Optional[Union[Path, str]] = None,
    trajectory_path: Optional[Union[Path, str]] = None,
    lig_resname: str = "LIG",
    sphere_radius: float = 25.0,
    center: Optional[Sequence[float]] = None,
    kr: float = 10.0,
    kangle: float = 10.0,
    kdihedral: float = 10.0,
    temperature: float = 298.15,
    theme: str = "light",
) -> Dict[str, Any]:
    """Select Boresch anchors (p1-p3, l1-l3), verify collinearity, and build 3D viewer spec."""
    from QligFEP.qabfe.anchors import select_boresch_anchors
    from QligFEP.qabfe.restraint_math import numerical_dg_restr

    prot_p = Path(protein_pdb)
    if not prot_p.is_file():
        raise FileNotFoundError(f"Protein PDB not found: {prot_p}")

    lig_p = Path(ligand_pdb) if ligand_pdb else None
    sdf_p = Path(ligand_sdf) if ligand_sdf else None
    merged_pdb, cleanup_tmp = _build_combined_complex_pdb(
        prot_p,
        ligand_pdb=lig_p,
        ligand_sdf=sdf_p,
        lig_resname=lig_resname,
    )
    try:
        params, diag = select_boresch_anchors(
            merged_pdb,
            trajectory_path=trajectory_path,
            lig_resname=lig_resname,
            default_kr=kr,
            default_kangle=kangle,
            default_kdihedral=kdihedral,
            temperature=temperature,
        )
    finally:
        if cleanup_tmp and merged_pdb.exists():
            merged_pdb.unlink()

    dg_num, dg_ana, abs_diff, num_warning = numerical_dg_restr(params, temperature=temperature)
    thA = float(params.thA0_deg)
    thB = float(params.thB0_deg)
    min_margin_deg = min(thA, 180.0 - thA, thB, 180.0 - thB)
    in_danger_zone = min_margin_deg < COLLINEAR_MIN_ANGLE_DEG
    collinearity_ok = not in_danger_zone and not bool(num_warning)

    anchors_raw = diag.get("anchor_atoms", {})
    protein_anchors = [
        {"role": "p1 (A)", "key": "A", **anchors_raw["A"]},
        {"role": "p2 (B)", "key": "B", **anchors_raw["B"]},
        {"role": "p3 (C)", "key": "C", **anchors_raw["C"]},
    ]
    ligand_anchors = [
        {"role": "l1 (a)", "key": "a", **anchors_raw["a"]},
        {"role": "l2 (b)", "key": "b", **anchors_raw["b"]},
        {"role": "l3 (c)", "key": "c", **anchors_raw["c"]},
    ]

    anchor_payload = {
        "p1": params.iA,
        "p2": params.iB,
        "p3": params.iC,
        "l1": params.ia,
        "l2": params.ib,
        "l3": params.ic,
        "protein_anchors": protein_anchors,
        "ligand_anchors": ligand_anchors,
        "equilibrium": {
            "r0_A": params.r0,
            "thA0_deg": params.thA0_deg,
            "thB0_deg": params.thB0_deg,
            "phA0_deg": params.phA0_deg,
            "phB0_deg": params.phB0_deg,
            "phC0_deg": params.phC0_deg,
        },
        "collinearity_ok": collinearity_ok,
    }
    viewer_spec = build_mol_viewer_spec(
        theme=theme,
        receptor_path=prot_p,
        ligand_paths=[p for p in (lig_p, sdf_p) if p is not None],
        sphere_center=list(center) if center is not None else None,
        sphere_radius=sphere_radius,
        restraint_atoms=[params.iA, params.iB, params.iC, params.ia, params.ib, params.ic],
        boresch_anchors=anchor_payload,
    )

    return {
        "boresch_params": params.to_dict(),
        "diagnostics": diag,
        "protein_anchors": protein_anchors,
        "ligand_anchors": ligand_anchors,
        "dg_restr_on_bulk_kcal": float(dg_ana),
        "dg_restr_numerical_kcal": float(dg_num),
        "numerical_abs_diff_kcal": float(abs_diff),
        "collinearity_check": {
            "ok": collinearity_ok,
            "in_danger_zone": in_danger_zone,
            "min_angle_margin_deg": float(min_margin_deg),
            "danger_threshold_deg": COLLINEAR_MIN_ANGLE_DEG,
            "margin_sigma_A": diag.get("collinear_margin_sigma_A"),
            "margin_sigma_B": diag.get("collinear_margin_sigma_B"),
            "warning": num_warning,
        },
        "viewer_spec": viewer_spec,
        "q_line": params.to_q_line(ipsi=0, lambda_restr=1.0),
    }


def export_qabfe_cluster_bundle(
    params: Mapping[str, Any],
    *,
    hpc_backend: Any = None,
    remote_dir: Optional[str] = None,
    user_clusters_path: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Run ``QABFESetup`` or ``QNEQABFESetup`` and export a cluster-ready bundle."""
    _ensure_logger_fallback()
    from QligFEP.qabfe.neq import QNEQABFESetup
    from QligFEP.qabfe.setup import QABFESetup

    cfg, extra = build_qabfe_config(params, user_clusters_path=user_clusters_path)
    if extra["protocol"] == "neq":
        manifest = QNEQABFESetup(cfg).run()  # type: ignore[arg-type]
    else:
        manifest = QABFESetup(cfg).run()  # type: ignore[arg-type]

    import os
    import stat

    from QligFEP import __version__ as _qfep_version
    from QligFEP.project import save_project_manifest

    from .run_config import render_submit_wrapper

    out_dir = Path(cfg.out_dir)
    resources = extra["scheduler_resources"]
    legs = qabfe_stage_legs(extra["protocol"], cfg.mode, cfg.cluster, local=resources["scheduler"] == "local")
    submit_path: Optional[Path] = None
    if legs:
        # Replaces the setup's own chain: same dependencies, per-stage status and job IDs,
        # and a non-zero exit when any stage launcher is missing or fails.
        submit_path = out_dir / "submit_all.sh"
        submit_path.write_text(
            render_submit_wrapper(legs, resources, title=f"Q-ABFE {cfg.mode} {extra['protocol']} stages"),
            encoding="utf-8",
        )
        os.chmod(submit_path, os.stat(submit_path).st_mode | stat.S_IEXEC)
    leg_rows = [
        {"name": leg.name, "workdir": leg.workdir, "launcher": leg.launcher, "after": leg.after} for leg in legs
    ]
    qabfe_setup_params = {
        "mode": cfg.mode,
        "protocol": extra["protocol"],
        "forcefield": cfg.forcefield,
        "cluster": cfg.cluster,
        "replicates": cfg.replicates,
        "temperature": cfg.temperature,
        "sphere_radius": cfg.sphere_radius,
        "center": list(cfg.center) if cfg.center is not None else None,
        "charge_mode": cfg.charge_mode,
        "softcore_method": cfg.softcore_method,
        "lig_resname": cfg.lig_resname,
        "cysbond": cfg.cysbond,
        "ligand_path": params.get("ligand_path"),
        "protein_pdb": params.get("protein_pdb"),
        "timestep": cfg.timestep,
        "hmr_mass": cfg.hmr_mass,
        "hmr_qatoms": extra["hmr_qatoms"],
        "fast_nonbond": cfg.fast_nonbond,
        "nb_precision": cfg.nb_precision,
        "interval_non_bond": cfg.interval_non_bond,
        "n_restr_windows": params.get("n_restr_windows"),
        "n_elec_windows": params.get("n_elec_windows"),
        "n_vdw_windows": params.get("n_vdw_windows"),
        "prod_steps": getattr(cfg, "prod_steps", None),
        "n_switches": getattr(cfg, "n_switches", None),
        "switch_steps": getattr(cfg, "switch_steps", None),
        "compact_outputs": extra.get("compact_outputs"),
        "scratch_dir": extra.get("scratch_dir"),
        "neutralize_sphere": extra.get("neutralize_sphere"),
        "membrane_preset": extra.get("membrane_preset"),
        "coion_env_restraint_k": extra.get("coion_env_restraint_k"),
        "vdw_complex_ns": extra.get("vdw_complex_ns"),
        "hrex": extra.get("hrex"),
        "hrex_stages": extra.get("hrex_stages"),
        "gcmc": extra.get("gcmc"),
        "gcmc_radius_A": extra.get("gcmc_radius_A"),
        "gcmc_ghost_waters": extra.get("gcmc_ghost_waters"),
        "scheduler_resources": dict(resources),
    }
    project_manifest_path = save_project_manifest(
        out_dir,
        {
            "workflow": "qabfe",
            "protocol": extra["protocol"],
            "qfep_version": _qfep_version,
            "mode": cfg.mode,
            "cluster": cfg.cluster,
            "temperature": cfg.temperature,
            "timestep": cfg.timestep,
            "hmr_mass": cfg.hmr_mass,
            "hmr_qatoms": extra["hmr_qatoms"],
            "fast_nonbond": cfg.fast_nonbond,
            "nb_precision": cfg.nb_precision,
            "thermostat": cfg.thermostat,
            "tau_t": cfg.tau_t,
            "interval_non_bond": cfg.interval_non_bond,
            "compact_outputs": extra.get("compact_outputs"),
            "scratch_dir": extra.get("scratch_dir"),
            "neutralize_sphere": extra.get("neutralize_sphere"),
            "membrane_preset": extra.get("membrane_preset"),
            "coion_env_restraint_k": extra.get("coion_env_restraint_k"),
            "vdw_complex_ns": extra.get("vdw_complex_ns"),
            "hrex": extra.get("hrex"),
            "hrex_stages": extra.get("hrex_stages"),
            "gcmc": extra.get("gcmc"),
            "gcmc_radius_A": extra.get("gcmc_radius_A"),
            "gcmc_ghost_waters": extra.get("gcmc_ghost_waters"),
            "cli_command": params.get("cli_command"),
            "setup_params": qabfe_setup_params,
            "scheduler_resources": dict(resources),
            "legs": leg_rows,
            "submit_script": submit_path.name if submit_path is not None else None,
            "partial": False,
        },
    )

    transfer_info: Optional[Dict[str, Any]] = None
    submit_info: Optional[Dict[str, Any]] = None
    if hpc_backend is not None:
        tr = hpc_backend.push_bundle(out_dir, remote_dir=remote_dir)
        transfer_info = {"ok": tr.ok, "stdout": tr.stdout, "stderr": tr.stderr}
        if (out_dir / "submit_all.sh").is_file():
            sr = hpc_backend.submit(out_dir, script_name="submit_all.sh")
            submit_info = {
                "ok": sr.ok,
                "stdout": sr.stdout,
                "stderr": sr.stderr,
                "command": sr.command,
                "metadata": sr.metadata,
            }

    return {
        "out_dir": str(out_dir),
        "protocol": extra["protocol"],
        "mode": cfg.mode,
        "charge_mode": manifest.get("charge_mode", cfg.charge_mode),
        "timestep": cfg.timestep,
        "hmr_mass": cfg.hmr_mass,
        "hmr_qatoms": extra["hmr_qatoms"],
        "compact_outputs": extra.get("compact_outputs"),
        "scratch_dir": extra.get("scratch_dir"),
        "interval_non_bond": cfg.interval_non_bond,
        "nb_precision": cfg.nb_precision,
        "manifest": manifest,
        "project_manifest_path": str(project_manifest_path),
        "temperature": cfg.temperature,
        "scheduler_resources": dict(resources),
        "legs": leg_rows,
        "submit_script": str(submit_path) if submit_path is not None else None,
        "transfer": transfer_info,
        "submit": submit_info,
    }


def qabfe_stage_legs(
    protocol: str,
    mode: str,
    cluster: str,
    *,
    prefix: str = "",
    local: bool = False,
) -> List[Any]:
    """Stage launchers of one QABFE project (``prefix`` = ligand subdirectory in a batch).

    Mirrors the dependency chain the setup writes: EQ ``water/1.elec -> 2.vdw`` and
    ``complex/1.restr -> 2.elec -> 3.vdw`` (each stage restarts from the previous one).
    NEQ: four end-state equilibria -> snapshot extraction -> forward/reverse switches; the
    extraction launcher exists only for Slurm profiles, so local NEQ returns no legs.
    """
    from .run_config import LegLaunch

    pre = prefix.strip("/") + "/" if prefix and prefix.strip("/") else ""
    run_sh = f"run{cluster}.sh"

    def leg(stage: str, after: Optional[Sequence[str]] = None) -> Any:
        return LegLaunch(
            name=pre + stage,
            workdir=pre + stage,
            launcher=run_sh,
            after=",".join(pre + a for a in after) if after else None,
        )

    if str(protocol).lower() == "neq":
        if local:
            return []
        eq = ["water/water_coupled_eq", "water/water_decoupled_eq"]
        if mode == "abfe":
            eq += ["complex/holo_eq", "complex/decoupled_eq"]
        legs = [leg(s) for s in eq]
        extract = LegLaunch(
            name=pre + "extract_snapshots",
            workdir=pre.rstrip("/") or ".",
            launcher="run_extract_snapshots.sh",
            after=",".join(pre + s for s in eq),
        )
        legs.append(extract)
        switches = ["water/forward", "water/reverse"]
        if mode == "abfe":
            switches += ["complex/forward", "complex/reverse"]
        legs += [
            LegLaunch(name=pre + s, workdir=pre + s, launcher=run_sh, after=extract.name) for s in switches
        ]
        return legs
    legs = [leg("water/1.elec"), leg("water/2.vdw", ["water/1.elec"])]
    if mode == "abfe":
        legs += [
            leg("complex/1.restr"),
            leg("complex/2.elec", ["complex/1.restr"]),
            leg("complex/3.vdw", ["complex/2.elec"]),
        ]
    return legs


def _collect_cache_sources(root: Path) -> List[Path]:
    paths: List[Path] = []
    for pat in _CACHE_PATTERNS:
        if "*" in pat:
            paths.extend(sorted(root.rglob(pat)))
        else:
            p = root / pat
            if p.exists():
                paths.append(p)
    return sorted(set(paths))


def _load_boresch_logs_for_run(root: Path, max_logs: int = 8) -> Dict[str, Any]:
    """Read raw `.boresch` coordinate traces under ``complex/1.restr`` if available."""
    logs: List[Dict[str, Any]] = []
    cpx_restr = root / "complex" / "1.restr"
    candidates = sorted(cpx_restr.rglob("*.boresch")) if cpx_restr.is_dir() else sorted(root.rglob("*.boresch"))
    if candidates:
        from QligFEP.qabfe.analysis import read_boresch_log
    for bp in candidates[:max_logs]:
        try:
            parsed = read_boresch_log(bp)
        except (OSError, ValueError):
            continue
        logs.append(
            {
                "path": str(bp),
                "name": bp.name,
                "step": parsed["step"].tolist(),
                "r": parsed["r"].tolist(),
                "thA_deg": parsed["thA_deg"].tolist(),
                "thB_deg": parsed["thB_deg"].tolist(),
                "phA_deg": parsed["phA_deg"].tolist(),
                "phB_deg": parsed["phB_deg"].tolist(),
                "phC_deg": parsed["phC_deg"].tolist(),
                "summary": parsed["summary"],
            }
        )
    collinear_any = any(item["summary"].get("collinear_risk") for item in logs)
    return {
        "n_files": len(candidates),
        "n_loaded": len(logs),
        "collinear_risk": collinear_any,
        "logs": logs,
    }


def _load_neq_work_traces(root: Path) -> Dict[str, Dict[str, List[float]]]:
    """Collect raw forward and reverse `.work` arrays per leg for NEQ work plots."""
    _ensure_logger_fallback()
    from QligFEP.qabfe.neq import _collect_work_values_by_rep

    traces: Dict[str, Dict[str, List[float]]] = {}
    for leg in ("water", "complex"):
        leg_dir = root / leg
        if not leg_dir.is_dir():
            continue
        fwd_by_rep, _ = _collect_work_values_by_rep(leg_dir / "forward")
        rev_by_rep, _ = _collect_work_values_by_rep(leg_dir / "reverse")
        w_fwd = [float(w) for ws in fwd_by_rep.values() for w in ws]
        w_rev = [float(w) for ws in rev_by_rep.values() for w in ws]
        if w_fwd or w_rev:
            traces[leg] = {"w_fwd": w_fwd, "w_rev": w_rev}
    return traces


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _analyze_partial_eq_stages(
    root: Path,
    manifest: Mapping[str, Any],
    mode: str,
    temperature: float,
    skip: int,
    stride: int,
) -> Dict[str, Any]:
    """Analyze whichever eq stages have `.fhe`/`.boresch` outputs without failing on partial runs."""
    from QligFEP.qabfe.analysis import analyze_stage

    expected_keys = _QABFE_HYD_STAGE_KEYS if mode == "hydration" else _QABFE_EQ_STAGE_KEYS
    stages_meta = manifest.get("stages", {}) if isinstance(manifest.get("stages"), dict) else {}
    raw_reps = manifest.get("config", {}).get("replicates") if isinstance(manifest.get("config"), dict) else None
    expected_reps = int(raw_reps) if raw_reps is not None else None

    stage_results: Dict[str, Dict[str, Any]] = {}
    missing_stages: List[str] = []
    all_flags: set[str] = set()

    for leg_kind, sname in expected_keys:
        key = f"{leg_kind}/{sname}"
        sdir = root / leg_kind / sname
        if not sdir.is_dir():
            alt = ("1.water" if leg_kind == "water" else "2.complex")
            sdir = root / alt / sname
        st_meta = stages_meta.get(key, {}) if isinstance(stages_meta.get(key), dict) else {}
        exp_win = st_meta.get("lambdas")
        if sdir.is_dir():
            try:
                st = analyze_stage(
                    sdir,
                    temperature=temperature,
                    skip=skip,
                    stride=stride,
                    expected_windows=exp_win,
                    expected_replicates=expected_reps,
                )
            except (FileNotFoundError, ValueError):
                missing_stages.append(key)
                all_flags.add("MISSING_STAGES")
            else:
                stage_results[key] = st
                all_flags.update(st.get("qc_flags", []))
        else:
            missing_stages.append(key)
            all_flags.add("MISSING_STAGES")

    return {
        "stages": stage_results,
        "missing_stages": missing_stages,
        "qc_flags": sorted(all_flags),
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


AUTO_COMPUTE_MAX_RAW_FHE_MB: float = 25.0


def _inspect_raw_energy_tables(root: Path) -> Tuple[int, int, int]:
    """Return ``(total_bytes, n_rep_dirs, n_rep_with_foreign_bar)`` across stage replicate trees."""
    total_bytes = 0
    rep_dirs_with_raw: set[Path] = set()
    rep_dirs_with_fb: set[Path] = set()
    for leg in ("water", "complex", "1.water", "2.complex"):
        ldir = root / leg
        if not ldir.is_dir():
            continue
        for pat in ("*.fhe", "energy_table.csv"):
            for raw_path in ldir.rglob(pat):
                if not raw_path.is_file():
                    continue
                try:
                    total_bytes += int(raw_path.stat().st_size)
                except OSError:
                    continue
                rep_dirs_with_raw.add(raw_path.parent)
                if (raw_path.parent / "foreign_bar.json").is_file():
                    rep_dirs_with_fb.add(raw_path.parent)
    return total_bytes, len(rep_dirs_with_raw), len(rep_dirs_with_fb)


def _parse_ns_per_day_from_dir(stage_dir: Path) -> Optional[float]:
    import re as _re

    pattern = _re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*ns\s*/\s*day", _re.IGNORECASE)
    for log_name in ("qdyn.log", "md.log"):
        for cand in sorted(stage_dir.glob(f"**/{log_name}"))[:6]:
            try:
                text = cand.read_text(encoding="utf-8", errors="ignore")[-8192:]
            except OSError:
                continue
            matches = pattern.findall(text)
            if matches:
                try:
                    return float(matches[-1])
                except ValueError:
                    pass
    return None


def _load_qabfe_sampling_diagnostics(root: Path, stages_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Collect HREX (acceptance & round trips) and GCMC water occupancy diagnostics."""
    hrex_rows: List[Dict[str, Any]] = []
    gcmc_windows: List[Dict[str, Any]] = []
    ins_trials = 0
    ins_accepts = 0
    del_trials = 0
    del_accepts = 0
    active_means: List[float] = []

    for hpath in sorted(root.glob("**/hrex_summary.json")):
        payload = _safe_read_json(hpath)
        if not isinstance(payload, Mapping):
            continue
        rel = hpath.parent.relative_to(root).as_posix()
        pairs = payload.get("pair_acceptance") or payload.get("acceptance_rates") or []
        mean_acc = payload.get("mean_acceptance")
        if mean_acc is None and isinstance(pairs, list) and pairs:
            mean_acc = float(sum(float(x) for x in pairs) / len(pairs))
        hrex_rows.append(
            {
                "label": rel,
                "stage": rel.split("/")[0] if "/" in rel else rel,
                "mean_acceptance": float(mean_acc) if mean_acc is not None else None,
                "round_trips": int(payload.get("round_trips") or payload.get("total_round_trips") or 0),
                "path": str(hpath),
            }
        )
        gblk = payload.get("gcmc_diagnostics")
        if isinstance(gblk, Mapping):
            ins_trials += int(gblk.get("insertion_trials") or 0)
            ins_accepts += int(gblk.get("insertion_accepts") or 0)
            del_trials += int(gblk.get("deletion_trials") or 0)
            del_accepts += int(gblk.get("deletion_accepts") or 0)
            if gblk.get("mean_active_waters") is not None:
                active_means.append(float(gblk["mean_active_waters"]))
            for win in gblk.get("windows") or []:
                if isinstance(win, Mapping):
                    gcmc_windows.append(dict(win))

    for sname, sdata in (stages_dict or {}).items():
        if not isinstance(sdata, Mapping):
            continue
        gblk = sdata.get("gcmc_diagnostics")
        if isinstance(gblk, Mapping) and not gcmc_windows:
            ins_trials += int(gblk.get("insertion_trials") or 0)
            ins_accepts += int(gblk.get("insertion_accepts") or 0)
            del_trials += int(gblk.get("deletion_trials") or 0)
            del_accepts += int(gblk.get("deletion_accepts") or 0)
            if gblk.get("mean_active_waters") is not None:
                active_means.append(float(gblk["mean_active_waters"]))
            for win in gblk.get("windows") or []:
                if isinstance(win, Mapping):
                    wcopy = dict(win)
                    wcopy.setdefault("stage", str(sname))
                    gcmc_windows.append(wcopy)

    acc_vals = [r["mean_acceptance"] for r in hrex_rows if r.get("mean_acceptance") is not None]
    rt_vals = [r["round_trips"] for r in hrex_rows if r.get("round_trips") is not None]
    gcmc_summary: Dict[str, Any] = {
        "insertion_trials": ins_trials,
        "insertion_accepts": ins_accepts,
        "insertion_acceptance_rate": (float(ins_accepts) / float(ins_trials)) if ins_trials > 0 else None,
        "deletion_trials": del_trials,
        "deletion_accepts": del_accepts,
        "deletion_acceptance_rate": (float(del_accepts) / float(del_trials)) if del_trials > 0 else None,
        "mean_active_waters": (float(sum(active_means) / len(active_means)) if active_means else None),
    }
    return {
        "hrex_stages": hrex_rows,
        "hrex_mean_acceptance": (float(sum(acc_vals) / len(acc_vals)) if acc_vals else None),
        "hrex_min_round_trips": (int(min(rt_vals)) if rt_vals else None),
        "gcmc": gcmc_summary,
        "gcmc_windows": gcmc_windows,
    }


def _load_qabfe_buried_water(root: Path) -> Dict[str, Any]:
    """Load all ``buried_water_diagnostics.json`` reports for a Q-ABFE project."""
    entries: List[Dict[str, Any]] = []
    for bw_path in sorted(root.glob("**/buried_water_diagnostics.json")):
        payload = _safe_read_json(bw_path)
        if not isinstance(payload, Mapping) or ("lambda_0" not in payload or "lambda_1" not in payload):
            continue
        item = dict(payload)
        if not item.get("stage"):
            rel = bw_path.parent.relative_to(root).as_posix()
            item["stage"] = rel if rel != "." else root.name
        item["json_path"] = str(bw_path)
        entries.append(item)
    return {
        "entries": entries,
        "cavitation_warning": any(bool(e.get("cavitation_warning")) for e in entries),
    }


def _summarize_qabfe_run_status(
    root: Path,
    mode: str,
    protocol: str,
    stages_dict: Mapping[str, Any],
    legs_dict: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Summarize per-stage or per-leg replicate status, throughput (ns/day), and failure notes."""
    rows: List[Dict[str, Any]] = []
    if protocol == "neq":
        expected = ["water"] if mode == "hydration" else ["water", "complex"]
        for leg in expected:
            ldata = legs_dict.get(leg, {}) if isinstance(legs_dict, Mapping) else {}
            reps = list(ldata.get("replicates") or [])
            ok = sum(1 for r in reps if str(r.get("status") or "complete").lower() in ("complete", "ok", "success"))
            tot = len(reps)
            sdir = root / leg
            ns_day = _parse_ns_per_day_from_dir(sdir) if sdir.is_dir() else None
            st = "Complete" if (tot > 0 and ok == tot) else ("Partial" if ok > 0 else ("Set up" if sdir.is_dir() else "Missing"))
            rows.append(
                {
                    "stage": leg,
                    "reps": f"{ok}/{tot}",
                    "status": st,
                    "ns_per_day": ns_day,
                    "failures": ", ".join(str(r.get("error") or "") for r in reps if r.get("error")) or "—",
                }
            )
        return rows

    expected_stages = list(_QABFE_HYD_STAGE_KEYS if mode == "hydration" else _QABFE_EQ_STAGE_KEYS)
    for leg_dir, stage_sub in expected_stages:
        skey = f"{leg_dir}/{stage_sub}"
        sdata = stages_dict.get(skey, {}) if isinstance(stages_dict, Mapping) else {}
        reps = list(sdata.get("replicates") or [])
        ok = sum(1 for r in reps if r.get("dg_kcal") is not None)
        tot = len(reps)
        sdir = root / leg_dir / stage_sub
        ns_day = _parse_ns_per_day_from_dir(sdir) if sdir.is_dir() else None
        if tot > 0 and ok == tot:
            st = "Complete"
        elif ok > 0:
            st = "Partial"
        elif sdir.is_dir():
            st = "Set up"
        else:
            st = "Missing"
        rows.append(
            {
                "stage": skey,
                "reps": f"{ok}/{tot}",
                "status": st,
                "ns_per_day": ns_day,
                "failures": ", ".join(str(f) for f in (sdata.get("qc_flags") or [])) or "—",
            }
        )
    return rows


def load_qabfe_run(
    project_dir: Union[Path, str],
    *,
    cache: bool = True,
    recompute: bool = False,
    temperature: Optional[float] = None,
    skip: int = 0,
    stride: int = 1,
    auto_compute_max_mb: float = AUTO_COMPUTE_MAX_RAW_FHE_MB,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Safely load a single QABFE run (Eq or NEQ, complete, partial, or setup-only)."""
    root = Path(project_dir)
    if not root.exists():
        return {
            "exists": False,
            "name": root.name,
            "project_dir": str(root),
            "protocol": "eq",
            "mode": "abfe",
            "status": "missing",
            "dg_total_kcal": None,
            "sem_kcal": None,
            "result_label": "dG_bind_kcal",
            "qc_flags": ["MISSING_PROJECT"],
            "stages": {},
            "missing_stages": [],
            "warnings": [f"Directory does not exist: {root}"],
            "boresch_logs": {"n_files": 0, "n_loaded": 0, "collinear_risk": False, "logs": []},
            "neq_work_traces": {},
            "sampling": {},
            "buried_water": {"entries": [], "cavitation_warning": False},
            "run_status": [],
        }

    _emit_progress(progress_cb, 1, 4, f"Scanning Q-ABFE directory ({root.name})")
    sources = _collect_cache_sources(root)
    cache_key = f"qabfe_run_v4_{int(recompute)}_{temperature}_{skip}_{stride}_{float(auto_compute_max_mb):g}"
    if cache and not recompute and sources:
        pcache = ProjectCache(root)
        cached = pcache.get(cache_key, sources)
        if isinstance(cached, dict):
            _emit_progress(progress_cb, 4, 4, f"Loaded cached Q-ABFE run ({root.name})")
            return cached

    from QligFEP.project import discover_project
    from QligFEP.qabfe.analysis import (
        QABFEAnalysisContextError,
        enforce_neq_cycle_completeness,
        resolve_qabfe_analysis_context,
        result_is_publishable,
    )

    discovered = discover_project(root)
    manifest = _safe_read_json(root / "run_manifest.json") or {}
    boresch_params = _safe_read_json(root / "boresch_params.json")
    manifest_cfg = manifest.get("config") if isinstance(manifest.get("config"), Mapping) else {}
    warnings = list(discovered.get("warnings", []))

    ctx: Optional[Dict[str, Any]] = None
    context_error: Optional[str] = None
    try:
        ctx = resolve_qabfe_analysis_context(root, temperature=temperature)
    except QABFEAnalysisContextError as exc:
        context_error = str(exc)
        warnings.append(context_error)
    except (FileNotFoundError, ValueError):
        ctx = None

    if ctx is not None:
        protocol = str(ctx["protocol"])
        mode = str(ctx["mode"])
        temp_val = float(ctx["temperature_K"])
    else:
        fallback_temp = (
            temperature
            if temperature is not None
            else (
                manifest.get("temperature_K")
                or manifest.get("temperature")
                or manifest_cfg.get("temperature")
                or 298.15
            )
        )
        temp_val = float(fallback_temp)
        protocol = str(manifest.get("protocol") or discovered.get("protocol") or "eq")
        if (root / "neq_abfe_results.json").is_file() or manifest.get("protocol") == "neq":
            protocol = "neq"
        mode = str(manifest.get("mode") or manifest_cfg.get("mode") or discovered.get("mode") or "abfe")

    expected_keys = _QABFE_HYD_STAGE_KEYS if mode == "hydration" else _QABFE_EQ_STAGE_KEYS

    _emit_progress(progress_cb, 2, 4, f"Analyzing {protocol.upper()} Q-ABFE energies")
    results: Dict[str, Any] = {}
    if context_error is not None:
        # Do not silently fall back to 298.15 K or partial stages on a context conflict / ambiguity.
        results = {"status": "incomplete", "complete": False, "qc_flags": ["CONTEXT_CONFLICT"]}
    elif protocol == "neq":
        res_json = _safe_read_json(root / "neq_abfe_results.json")
        if recompute or res_json is None:
            try:
                _ensure_logger_fallback()
                from QligFEP.qabfe.neq import analyze_neq_abfe

                results = analyze_neq_abfe(root, temperature=temp_val)
            except (FileNotFoundError, ValueError) as exc:
                if res_json is not None:
                    results = dict(res_json)
                else:
                    warnings.append(str(exc))
        else:
            results = dict(res_json)
        if results and ctx is not None:
            # Gate NEQ results against resolved manifest mode & leg completeness without touching disk.
            results = enforce_neq_cycle_completeness(dict(results), ctx, output_dir=None)
    else:
        res_json = _safe_read_json(root / "abfe_results.json")
        if res_json is not None and not recompute:
            results = dict(res_json)
        elif not recompute:
            raw_bytes, n_raw, n_fb = _inspect_raw_energy_tables(root)
            all_have_foreign_bar = n_raw > 0 and n_fb == n_raw
            limit_bytes = int(float(auto_compute_max_mb) * 1024 * 1024)
            if not all_have_foreign_bar and raw_bytes > limit_bytes:
                raw_mb = round(raw_bytes / (1024 * 1024), 1)
                warnings.append(
                    f"Found {raw_mb:.1f} MB across {n_raw} raw .fhe/energy directory(s) without pre-computed "
                    "abfe_results.json or foreign_bar.json; click 'Recompute estimators' or run "
                    "`qabfe_analyze` on the cluster."
                )
                results = {
                    "status": "needs_compute",
                    "complete": False,
                    "needs_recompute": True,
                    "raw_energy_table_mb": raw_mb,
                    "qc_flags": ["NEEDS_COMPUTE"],
                    "stages": {},
                }
            else:
                try:
                    from QligFEP.qabfe.analysis import analyze_abfe

                    results = analyze_abfe(
                        root,
                        temperature=temperature,
                        skip=skip,
                        stride=stride,
                        prefer_precomputed=all_have_foreign_bar,
                    )
                except QABFEAnalysisContextError as exc:
                    context_error = str(exc)
                    warnings.append(context_error)
                    results = {"status": "incomplete", "complete": False, "qc_flags": ["CONTEXT_CONFLICT"]}
                except (FileNotFoundError, ValueError):
                    results = _analyze_partial_eq_stages(root, manifest, mode, temp_val, skip, stride)
        else:
            try:
                from QligFEP.qabfe.analysis import analyze_abfe

                results = analyze_abfe(
                    root,
                    temperature=temperature,
                    skip=skip,
                    stride=stride,
                    prefer_precomputed=False,
                )
            except QABFEAnalysisContextError as exc:
                context_error = str(exc)
                warnings.append(context_error)
                results = {"status": "incomplete", "complete": False, "qc_flags": ["CONTEXT_CONFLICT"]}
            except (FileNotFoundError, ValueError):
                results = _analyze_partial_eq_stages(root, manifest, mode, temp_val, skip, stride)

    if ctx is None and results.get("mode"):
        mode = str(results["mode"])
        expected_keys = _QABFE_HYD_STAGE_KEYS if mode == "hydration" else _QABFE_EQ_STAGE_KEYS
    if ctx is None and results.get("temperature_K") is not None:
        try:
            temp_val = float(results["temperature_K"])
        except (TypeError, ValueError):
            pass

    dg_restr_bulk = float(
        results.get("dg_restr_on_bulk_kcal", manifest.get("dg_restr_on_bulk_kcal", 0.0)) or 0.0
    )
    if dg_restr_bulk == 0.0 and boresch_params:
        try:
            from QligFEP.qabfe.restraint_math import BoreschParams, analytical_dg_restr

            dg_restr_bulk = analytical_dg_restr(BoreschParams.from_dict(boresch_params), temperature=temp_val)
        except (ImportError, KeyError, ValueError, TypeError):
            pass

    dg_sym = float(results.get("dg_sym_kcal", manifest.get("dg_sym_kcal", 0.0)) or 0.0)
    dg_charge_water = float(results.get("dg_charge_water_kcal", manifest.get("dg_charge_water_kcal", 0.0)) or 0.0)
    dg_charge_complex = float(results.get("dg_charge_complex_kcal", manifest.get("dg_charge_complex_kcal", 0.0)) or 0.0)
    dg_charge = float(
        results.get("dg_charge_kcal", manifest.get("dg_charge_kcal", dg_charge_complex - dg_charge_water)) or 0.0
    )

    result_label = "dG_hyd_kcal" if mode == "hydration" else "dG_bind_kcal"
    dg_total = results.get(result_label)
    sem_total = results.get("sem_kcal")
    stages_dict = results.get("stages", {}) if isinstance(results.get("stages"), dict) else {}
    legs_dict = results.get("legs", {}) if isinstance(results.get("legs"), dict) else {}
    missing_stages = list(results.get("missing_stages", []))
    incomplete_stages = list(results.get("incomplete_stages", []))
    incomplete_legs = list(results.get("incomplete_legs", []))
    qc_flags = sorted(set(results.get("qc_flags", [])))

    _emit_progress(progress_cb, 3, 4, "Reading Boresch restraint logs...")
    boresch_logs = _load_boresch_logs_for_run(root)
    if boresch_logs["collinear_risk"] and "COLLINEAR_RISK" not in qc_flags:
        qc_flags.append("COLLINEAR_RISK")

    neq_work_traces = _load_neq_work_traces(root) if protocol == "neq" else {}

    if protocol == "neq":
        expected_legs = ["water"] if mode == "hydration" else ["water", "complex"]
        present_count = len(legs_dict)
        expected_count = len(expected_legs)
        has_result = (
            dg_total is not None
            and len(legs_dict) == len(expected_legs)
            and not incomplete_legs
            and result_is_publishable({**results, "mode": mode})
        )
    else:
        expected_count = len(expected_keys)
        present_count = len(stages_dict)
        has_result = (
            dg_total is not None
            and not missing_stages
            and not incomplete_stages
            and present_count == expected_count
            and result_is_publishable({**results, "mode": mode})
        )

    if results.get("status") == "needs_compute":
        status = "needs_compute"
    elif has_result:
        status = "complete"
    elif present_count > 0 or bool(stages_dict or legs_dict):
        status = "partial"
    elif discovered.get("stages_present") or manifest:
        status = "setup_only"
    else:
        status = "empty"

    # Never display a final QABFE total that the analysis marks incomplete.
    if status != "complete":
        dg_total = None
        sem_total = None
        if (
            protocol == "eq"
            and status != "needs_compute"
            and context_error is None
            and "MISSING_STAGES" not in qc_flags
            and not incomplete_stages
        ):
            qc_flags.append("MISSING_STAGES")
    elif mode != "hydration" and dg_total is not None and abs(float(dg_total)) > 20.0:
        if "IMPLAUSIBLE_DG_BIND" not in qc_flags:
            qc_flags.append("IMPLAUSIBLE_DG_BIND")

    payload: Dict[str, Any] = {
        "exists": True,
        "name": root.name,
        "project_dir": str(root),
        "protocol": protocol,
        "mode": mode,
        "status": status,
        "complete": status == "complete",
        "needs_recompute": bool(results.get("needs_recompute", False)),
        "raw_energy_table_mb": results.get("raw_energy_table_mb"),
        "temperature_K": temp_val,
        "result_label": result_label,
        "dg_total_kcal": float(dg_total) if dg_total is not None else None,
        "sem_kcal": float(sem_total) if sem_total is not None else None,
        "uncertainty_status": results.get("uncertainty_status"),
        "incomplete_stages": incomplete_stages,
        "incomplete_legs": incomplete_legs,
        "dg_water_decouple_kcal": results.get("dg_water_decouple_kcal"),
        "dg_complex_restr_kcal": results.get("dg_complex_restr_kcal", 0.0),
        "dg_complex_decouple_kcal": results.get("dg_complex_decouple_kcal"),
        "dg_restr_on_bulk_kcal": float(dg_restr_bulk),
        "dg_sym_kcal": float(dg_sym),
        "dg_charge_kcal": float(dg_charge),
        "dg_charge_water_kcal": float(dg_charge_water),
        "dg_charge_complex_kcal": float(dg_charge_complex),
        "qc_flags": sorted(set(qc_flags)),
        "grade": _grade_from_flags(qc_flags, present=(status == "complete" or present_count > 0)),
        "stages": stages_dict,
        "legs": legs_dict,
        "missing_stages": missing_stages,
        "n_stages_present": present_count if protocol == "neq" else present_count,
        "n_stages_expected": expected_count,
        "manifest": manifest,
        "boresch_params": boresch_params,
        "boresch_logs": boresch_logs,
        "neq_work_traces": neq_work_traces,
        "sampling": _load_qabfe_sampling_diagnostics(root, stages_dict),
        "buried_water": _load_qabfe_buried_water(root),
        "run_status": _summarize_qabfe_run_status(root, mode, protocol, stages_dict, legs_dict),
        "recommendations": list(results.get("recommendations", [])),
        "formatted_summary": results.get("formatted_summary", ""),
        "discovered": discovered,
        "warnings": warnings,
    }

    if cache and sources:
        try:
            ProjectCache(root).set(cache_key, sources, payload)
        except OSError:
            pass
    _emit_progress(progress_cb, 4, 4, f"Q-ABFE run ready ({root.name})")
    return payload


def _read_experimental_map(
    batch_root: Path,
    exp_data: Optional[Union[Mapping[str, Any], Path, str]] = None,
) -> Dict[str, Tuple[float, Optional[float]]]:
    """Parse experimental ``ΔG_exp`` mappings from a dict, CSV, or JSON file."""
    raw_map: Dict[str, Tuple[float, Optional[float]]] = {}
    if isinstance(exp_data, Mapping):
        for k, v in exp_data.items():
            if isinstance(v, Mapping):
                dg = v.get("dg_exp_kcal", v.get("dG_exp_kcal", v.get("dg")))
                err = v.get("err_exp_kcal", v.get("err"))
                if dg is not None:
                    raw_map[str(k)] = (float(dg), float(err) if err is not None else None)
            elif v is not None:
                raw_map[str(k)] = (float(v), None)
        return raw_map

    cand_paths: List[Path] = []
    if exp_data is not None:
        cand_paths.append(Path(exp_data))
    else:
        for fname in ("experimental.json", "exp_dg.json", "experimental.csv", "exp_dg.csv"):
            p = batch_root / fname
            if p.is_file():
                cand_paths.append(p)

    for p in cand_paths:
        if not p.is_file():
            continue
        if p.suffix.lower() == ".json":
            data = _safe_read_json(p)
            if data:
                return _read_experimental_map(batch_root, data)
        else:
            with p.open(encoding="utf-8", errors="ignore") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    name = (row.get("ligand") or row.get("name") or row.get("id") or "").strip()
                    dg_str = (row.get("dg_exp_kcal") or row.get("dG_exp") or row.get("exp") or "").strip()
                    err_str = (row.get("err_exp_kcal") or row.get("err") or "").strip()
                    if name and dg_str:
                        raw_map[name] = (float(dg_str), float(err_str) if err_str else None)
            if raw_map:
                return raw_map
    return raw_map


def load_qabfe_batch(
    batch_dir: Union[Path, str],
    *,
    exp_data: Optional[Union[Mapping[str, Any], Path, str]] = None,
    cache: bool = True,
    temperature: Optional[float] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Load a multi-ligand batch QABFE parent directory safely, including partial runs."""
    root = Path(batch_dir)
    if not root.is_dir():
        return {
            "exists": False,
            "batch_dir": str(root),
            "targets": [],
            "metrics": {"n_total": 0, "n_complete": 0, "n_with_exp": 0},
            "warnings": [f"Batch directory does not exist: {root}"],
        }

    from QligFEP.project import discover_project

    discovered = discover_project(root)
    exp_map = _read_experimental_map(root, exp_data=exp_data)

    if discovered.get("workflow") == "qabfe":
        resolved = Path(discovered["resolved_root"]) if discovered.get("resolved_root") else root
        candidate_dirs = [resolved]
    else:
        seen = set()
        candidate_dirs = []
        for t in discovered.get("targets", []):
            tp = Path(t["root"])
            seen.add(tp)
            candidate_dirs.append(tp)
        for child in sorted(root.iterdir()):
            if child in seen or not child.is_dir() or child.name.startswith("."):
                continue
            if (
                (child / "run_manifest.json").is_file()
                or (child / "abfe_results.json").is_file()
                or (child / "neq_abfe_results.json").is_file()
                or (child / "water").is_dir()
                or (child / "complex").is_dir()
            ):
                candidate_dirs.append(child)

    total_steps = max(2, len(candidate_dirs) + 1)
    _emit_progress(progress_cb, 1, total_steps, f"Found {len(candidate_dirs)} Q-ABFE targets")

    rows: List[Dict[str, Any]] = []
    runs: Dict[str, Dict[str, Any]] = {}
    for idx, cdir in enumerate(candidate_dirs, start=1):
        _emit_progress(progress_cb, idx, total_steps, f"Loading {cdir.name} ({idx}/{len(candidate_dirs)})")
        run_info = load_qabfe_run(cdir, cache=cache, temperature=temperature)
        name = cdir.name
        runs[name] = run_info
        exp_entry = exp_map.get(name)
        dg_exp = exp_entry[0] if exp_entry else None
        err_exp = exp_entry[1] if exp_entry else None
        dg_calc = run_info.get("dg_total_kcal") if run_info.get("status") == "complete" else None
        sem_val = run_info.get("sem_kcal") if run_info.get("status") == "complete" else None
        residual = (float(dg_calc) - float(dg_exp)) if (dg_calc is not None and dg_exp is not None) else None
        is_hyd = str(run_info.get("mode") or "abfe").strip().lower() == "hydration"
        implausible = bool(not is_hyd and dg_calc is not None and abs(float(dg_calc)) > 20.0)
        rows.append(
            {
                "name": name,
                "project_dir": str(cdir),
                "protocol": run_info["protocol"],
                "mode": run_info["mode"],
                "status": run_info["status"],
                "dg_calc_kcal": dg_calc,
                "dg_bind_kcal": None if is_hyd else dg_calc,
                "dg_hyd_kcal": dg_calc if is_hyd else None,
                "implausible_dg_bind": implausible,
                "sem_kcal": sem_val,
                "dg_exp_kcal": dg_exp,
                "err_exp_kcal": err_exp,
                "residual_kcal": residual,
                "n_stages_present": run_info["n_stages_present"],
                "n_stages_expected": run_info["n_stages_expected"],
                "qc_flags": run_info["qc_flags"],
                "grade": run_info["grade"],
            }
        )

    paired_bind = [
        r
        for r in rows
        if not _is_hydration_row(r)
        and r["status"] == "complete"
        and r["dg_calc_kcal"] is not None
        and r["dg_exp_kcal"] is not None
    ]
    paired_hyd = [
        r
        for r in rows
        if _is_hydration_row(r)
        and r["status"] == "complete"
        and r["dg_calc_kcal"] is not None
        and r["dg_exp_kcal"] is not None
    ]
    bind_metrics = _compute_mode_metrics(paired_bind, include_bootstrap=True)
    hyd_metrics = _compute_mode_metrics(paired_hyd, include_bootstrap=True)
    primary_metrics = bind_metrics if paired_bind else hyd_metrics
    metrics: Dict[str, Any] = {
        "n_total": len(rows),
        "n_complete": sum(1 for r in rows if r["status"] == "complete"),
        "n_partial": sum(1 for r in rows if r["status"] in {"partial", "setup_only"}),
        "n_binding": sum(1 for r in rows if not _is_hydration_row(r)),
        "n_hydration": sum(1 for r in rows if _is_hydration_row(r)),
        **primary_metrics,
        "by_mode": {"binding": bind_metrics, "hydration": hyd_metrics},
    }

    _emit_progress(progress_cb, total_steps, total_steps, "Q-ABFE batch ready")
    return {
        "exists": True,
        "batch_dir": str(root),
        "targets": rows,
        "runs": runs,
        "metrics": metrics,
        "warnings": list(discovered.get("warnings", [])),
    }


def _cycle_steps_for_run(run_data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Build ordered signed cycle contributions matching QABFE thermodynamic sign conventions."""
    mode = str(run_data.get("mode", "abfe"))
    protocol = str(run_data.get("protocol", "eq"))
    stages = run_data.get("stages", {}) or {}
    legs = run_data.get("legs", {}) or {}

    steps: List[Dict[str, Any]] = []
    if protocol == "neq":
        if mode == "hydration":
            if "water" in legs:
                w_leg = legs["water"]
                flags = list(w_leg.get("qc_flags", []))
                steps.append(
                    {
                        "key": "water",
                        "label": "\u2212\u0394G(water decoup.)",
                        "signed_kcal": -float(w_leg["dg_kcal"]),
                        "raw_kcal": float(w_leg["dg_kcal"]),
                        "sem_kcal": float(w_leg.get("sem_kcal", 0.0)),
                        "n_replicates": w_leg.get("n_replicates", 0),
                        "min_adjacent_overlap": w_leg.get("pooled", {}).get("overlap", {}).get("overlap_O"),
                        "qc_flags": flags,
                        "grade": _grade_from_flags(flags),
                    }
                )
            else:
                steps.append(
                    {
                        "key": "water",
                        "label": "\u2212\u0394G(water decoup.)",
                        "signed_kcal": 0.0,
                        "raw_kcal": None,
                        "sem_kcal": 0.0,
                        "n_replicates": 0,
                        "min_adjacent_overlap": None,
                        "qc_flags": ["MISSING_STAGES"],
                        "grade": "missing",
                    }
                )
            dg_cw = float(run_data.get("dg_charge_water_kcal", 0.0) or 0.0)
            steps.append(
                {
                    "key": "dg_charge",
                    "label": "+\u0394G_charge(water)",
                    "signed_kcal": dg_cw,
                    "raw_kcal": dg_cw,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["ANALYTICAL"],
                    "grade": "good",
                }
            )
            return steps

        # NEQ ABFE
        if "water" in legs:
            w_leg = legs["water"]
            flags = list(w_leg.get("qc_flags", []))
            steps.append(
                {
                    "key": "water",
                    "label": "+\u0394G(water decoup.)",
                    "signed_kcal": float(w_leg["dg_kcal"]),
                    "raw_kcal": float(w_leg["dg_kcal"]),
                    "sem_kcal": float(w_leg.get("sem_kcal", 0.0)),
                    "n_replicates": w_leg.get("n_replicates", 0),
                    "min_adjacent_overlap": w_leg.get("pooled", {}).get("overlap", {}).get("overlap_O"),
                    "qc_flags": flags,
                    "grade": _grade_from_flags(flags),
                }
            )
        else:
            steps.append(
                {
                    "key": "water",
                    "label": "+\u0394G(water decoup.)",
                    "signed_kcal": 0.0,
                    "raw_kcal": None,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["MISSING_STAGES"],
                    "grade": "missing",
                }
            )
        if "complex" in legs:
            c_leg = legs["complex"]
            flags = list(c_leg.get("qc_flags", []))
            steps.append(
                {
                    "key": "complex",
                    "label": "\u2212\u0394G(complex decoup.)",
                    "signed_kcal": -float(c_leg["dg_kcal"]),
                    "raw_kcal": float(c_leg["dg_kcal"]),
                    "sem_kcal": float(c_leg.get("sem_kcal", 0.0)),
                    "n_replicates": c_leg.get("n_replicates", 0),
                    "min_adjacent_overlap": c_leg.get("pooled", {}).get("overlap", {}).get("overlap_O"),
                    "qc_flags": flags,
                    "grade": _grade_from_flags(flags),
                }
            )
        else:
            steps.append(
                {
                    "key": "complex",
                    "label": "\u2212\u0394G(complex decoup.)",
                    "signed_kcal": 0.0,
                    "raw_kcal": None,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["MISSING_STAGES"],
                    "grade": "missing",
                }
            )
        dg_c_restr = float(run_data.get("dg_complex_restr_kcal", 0.0) or 0.0)
        if abs(dg_c_restr) > 1e-12:
            steps.append(
                {
                    "key": "dg_complex_restr",
                    "label": "\u2212\u0394G(complex restr)",
                    "signed_kcal": -dg_c_restr,
                    "raw_kcal": dg_c_restr,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["RESTR"],
                    "grade": "good",
                }
            )
    else:
        stage_defs = (
            [("water/1.elec", "\u2212water/1.elec", -1.0), ("water/2.vdw", "\u2212water/2.vdw", -1.0)]
            if mode == "hydration"
            else [
                ("water/1.elec", "+water/1.elec", 1.0),
                ("water/2.vdw", "+water/2.vdw", 1.0),
                ("complex/1.restr", "\u2212complex/1.restr", -1.0),
                ("complex/2.elec", "\u2212complex/2.elec", -1.0),
                ("complex/3.vdw", "\u2212complex/3.vdw", -1.0),
            ]
        )
        for key, label, sign in stage_defs:
            st = stages.get(key)
            if isinstance(st, Mapping):
                flags = list(st.get("qc_flags", []))
                raw_dg = float(st.get("mean_dg_kcal", 0.0))
                steps.append(
                    {
                        "key": key,
                        "label": label,
                        "signed_kcal": sign * raw_dg,
                        "raw_kcal": raw_dg,
                        "sem_kcal": float(st.get("sem_dg_kcal", 0.0)),
                        "n_replicates": int(st.get("n_replicates", 0)),
                        "min_adjacent_overlap": st.get("min_adjacent_overlap"),
                        "qc_flags": flags,
                        "grade": _grade_from_flags(flags),
                    }
                )
            else:
                steps.append(
                    {
                        "key": key,
                        "label": label,
                        "signed_kcal": 0.0,
                        "raw_kcal": None,
                        "sem_kcal": 0.0,
                        "n_replicates": 0,
                        "min_adjacent_overlap": None,
                        "qc_flags": ["MISSING_STAGES"],
                        "grade": "missing",
                    }
                )

    if mode == "hydration":
        if protocol == "eq":
            dg_cw = float(run_data.get("dg_charge_water_kcal", 0.0) or 0.0)
            steps.append(
                {
                    "key": "dg_charge",
                    "label": "+\u0394G_charge",
                    "signed_kcal": dg_cw,
                    "raw_kcal": dg_cw,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["ANALYTICAL"],
                    "grade": "good",
                }
            )
    else:
        for key, label, field_name in (
            ("dg_restr_bulk", "+\u0394G_restr_bulk", "dg_restr_on_bulk_kcal"),
            ("dg_sym", "+\u0394G_sym", "dg_sym_kcal"),
            ("dg_charge", "+\u0394G_charge", "dg_charge_kcal"),
        ):
            val = float(run_data.get(field_name, 0.0) or 0.0)
            steps.append(
                {
                    "key": key,
                    "label": label,
                    "signed_kcal": val,
                    "raw_kcal": val,
                    "sem_kcal": 0.0,
                    "n_replicates": 0,
                    "min_adjacent_overlap": None,
                    "qc_flags": ["ANALYTICAL"],
                    "grade": "good",
                }
            )
    return steps


def build_cycle_component_table(run_data: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Return normalized component table rows with colorblind-safe grades and QC flags."""
    rows: List[Dict[str, Any]] = []
    for item in _cycle_steps_for_run(run_data):
        grade = item["grade"]
        ov = item["min_adjacent_overlap"]
        flags = item["qc_flags"]
        rows.append(
            {
                "component": item["key"],
                "cycle_label": item["label"],
                "raw_dg_kcal": item["raw_kcal"],
                "signed_dg_kcal": item["signed_kcal"],
                "sem_kcal": item["sem_kcal"],
                "n_replicates": item["n_replicates"],
                "min_adjacent_overlap": round(float(ov), 4) if ov is not None else None,
                "qc_flags": flags,
                "qc_badge": "PASS" if (not flags or flags == ["ANALYTICAL"] or flags == ["RESTR"]) else ", ".join(flags),
                "grade": grade,
                "grade_color": GRADE_COLORS[grade],
                "grade_symbol": GRADE_SYMBOLS[grade],
            }
        )

    mode = str(run_data.get("mode", "abfe"))
    total_label = "\u0394G_hyd" if mode == "hydration" else "\u0394G_bind\u00b0"
    is_complete = run_data.get("status") == "complete" and run_data.get("dg_total_kcal") is not None
    total_val = float(run_data["dg_total_kcal"]) if is_complete else None
    total_sem_val = (
        float(run_data["sem_kcal"])
        if (is_complete and run_data.get("sem_kcal") is not None)
        else None
    )
    total_flags = list(run_data.get("qc_flags", []))
    total_grade = _grade_from_flags(total_flags, present=is_complete)
    rows.append(
        {
            "component": total_label,
            "cycle_label": f"Total {total_label}",
            "raw_dg_kcal": total_val,
            "signed_dg_kcal": total_val,
            "sem_kcal": total_sem_val,
            "n_replicates": None,
            "min_adjacent_overlap": None,
            "qc_flags": total_flags,
            "qc_badge": ", ".join(total_flags) if total_flags else ("PASS" if is_complete else "INCOMPLETE"),
            "grade": total_grade,
            "grade_color": GRADE_COLORS[total_grade],
            "grade_symbol": GRADE_SYMBOLS[total_grade],
        }
    )
    return rows


def build_cycle_waterfall_figure(
    run_data: Mapping[str, Any],
    *,
    theme: str = "light",
    show_title: bool = True,
) -> go.Figure:
    """Build Figure 1: Thermodynamic Cycle Waterfall for ABFE or Hydration free energy."""
    go, _, _ = _import_plotly()
    tok = _theme_tokens(theme)
    steps = _cycle_steps_for_run(run_data)
    mode = str(run_data.get("mode", "abfe"))
    total_label = "\u0394G_hyd" if mode == "hydration" else "\u0394G_bind\u00b0"

    is_complete = run_data.get("status") == "complete" and run_data.get("dg_total_kcal") is not None
    x_labels = [s["label"] for s in steps]
    y_vals = [float(s["signed_kcal"]) for s in steps]
    measures = ["relative"] * len(steps)
    texts = [
        ("missing" if s["raw_kcal"] is None else _fmt_minus_kcal(s["signed_kcal"]))
        for s in steps
    ]
    hover_texts = [
        (
            f"{s['key']}<br>Signed contribution: {_fmt_minus_kcal(s['signed_kcal'], 3)} \u00b1 {s['sem_kcal']:.3f} kcal/mol"
            f"<br>Flags: {', '.join(s['qc_flags']) or 'PASS'}"
        )
        for s in steps
    ]

    if is_complete:
        computed_total = float(run_data["dg_total_kcal"])
        raw_sem = run_data.get("sem_kcal")
        sem_resolved = raw_sem is not None and math.isfinite(float(raw_sem))
        x_labels.append(total_label)
        y_vals.append(0.0)
        measures.append("total")
        if sem_resolved:
            total_sem = float(raw_sem)
            texts.append(f"{_fmt_minus_kcal(computed_total)} \u00b1 {total_sem:.2f}")
            hover_texts.append(
                f"{total_label}: {_fmt_minus_kcal(computed_total, 3)} \u00b1 {total_sem:.3f} kcal/mol"
            )
        else:
            texts.append(f"{_fmt_minus_kcal(computed_total)} \u00b1 unresolved")
            hover_texts.append(
                f"{total_label}: {_fmt_minus_kcal(computed_total, 3)} \u00b1 unresolved kcal/mol"
            )

    fig = go.Figure(
        go.Waterfall(
            name="Thermodynamic Cycle",
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=texts,
            textposition="outside",
            hovertext=hover_texts,
            hoverinfo="text",
            connector={"line": {"color": tok["muted_color"], "width": 1.2, "dash": "dot"}},
            increasing={"marker": {"color": GRADE_COLORS["fair"]}},
            decreasing={"marker": {"color": GRADE_COLORS["good"]}},
            totals={"marker": {"color": tok["accent_color"]}},
        )
    )
    status_tag = str(run_data.get("status", "complete")).upper()
    title_str = (
        f"Thermodynamic Cycle Waterfall ({total_label} = {float(computed_total):+.2f} kcal/mol, {status_tag})"
        if is_complete
        else f"Thermodynamic Cycle Waterfall ({total_label}: N/A, {status_tag})"
    )
    return _apply_md3_layout(
        fig,
        title=title_str if show_title else "",
        theme=theme,
        xaxis_title="Cycle Component",
        yaxis_title="\u0394G (kcal/mol)",
        height=410,
    )


def find_low_adjacent_overlaps(
    overlap_matrix: Union[Sequence[Sequence[float]], np.ndarray],
    *,
    threshold: float = LOW_OVERLAP_THRESHOLD,
) -> List[Dict[str, Any]]:
    """Return adjacent state pairs ``(i, i+1)`` where ``min(O_ij, O_ji) < threshold``."""
    mat = np.asarray(overlap_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        return []
    low_pairs: List[Dict[str, Any]] = []
    for i in range(mat.shape[0] - 1):
        ov_val = float(min(mat[i, i + 1], mat[i + 1, i]))
        if ov_val < float(threshold):
            low_pairs.append({"i": i, "j": i + 1, "overlap": ov_val})
    return low_pairs


def _extract_overlap_source(
    run_or_stage: Mapping[str, Any],
    stage_key: Optional[str] = None,
    replicate_idx: int = 0,
) -> Tuple[str, List[float], Optional[np.ndarray]]:
    if "overlap_matrix" in run_or_stage:
        windows = [float(w) for w in run_or_stage.get("windows", [])]
        return str(run_or_stage.get("stage", stage_key or "stage")), windows, np.asarray(
            run_or_stage["overlap_matrix"], dtype=float
        )

    stages = run_or_stage.get("stages", {}) or {}
    if isinstance(run_or_stage.get("replicates"), list) and "stage" in run_or_stage:
        st = run_or_stage
        chosen_key = str(st.get("stage", stage_key or "stage"))
    else:
        chosen_key = stage_key or (next(iter(stages)) if stages else "stage")
        st = stages.get(chosen_key, {}) if isinstance(stages, Mapping) else {}

    reps = st.get("replicates", []) if isinstance(st, Mapping) else []
    if reps:
        idx = min(max(0, int(replicate_idx)), len(reps) - 1)
        rep = reps[idx]
        if "overlap_matrix" in rep:
            windows = [float(w) for w in rep.get("windows", [])]
            return chosen_key, windows, np.asarray(rep["overlap_matrix"], dtype=float)
    return chosen_key, [], None


def build_mbar_overlap_figure(
    run_or_stage: Mapping[str, Any],
    *,
    stage_key: Optional[str] = None,
    replicate_idx: int = 0,
    threshold: float = LOW_OVERLAP_THRESHOLD,
    theme: str = "light",
    show_title: bool = True,
) -> go.Figure:
    """Build Figure 2: MBAR overlap matrix heatmap highlighting adjacent pairs ``< 0.03``."""
    go, _, _ = _import_plotly()
    tok = _theme_tokens(theme)
    resolved_key, windows, mat = _extract_overlap_source(
        run_or_stage, stage_key=stage_key, replicate_idx=replicate_idx
    )
    if mat is None or mat.size == 0:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No MBAR overlap matrix available for {resolved_key}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["muted_color"]},
        )
        return _apply_md3_layout(
            fig,
            title=f"MBAR Overlap Matrix \u2014 {resolved_key}" if show_title else "",
            theme=theme,
            height=400,
        )

    k = mat.shape[0]
    labels = [f"\u03bb={w:.2f}" for w in windows] if len(windows) == k else [f"W{i}" for i in range(k)]
    text_grid = [[f"{mat[r, c]:.2f}" for c in range(k)] for r in range(k)]
    low_pairs = find_low_adjacent_overlaps(mat, threshold=threshold)

    fig = go.Figure(
        go.Heatmap(
            z=mat,
            x=labels,
            y=labels,
            zmin=0.0,
            zmax=max(1.0, float(np.max(mat))),
            colorscale=tok["heatmap_scale"],
            text=text_grid,
            colorbar={"title": "O_ij", "len": 0.85, "y": 0.5, "yanchor": "middle", "x": 1.02},
            hovertemplate="State %{y} vs %{x}<br>Overlap O_ij = %{z:.4f}<extra></extra>",
        )
    )
    if k <= 15:
        for r_idx in range(k):
            for c_idx in range(k):
                val = float(mat[r_idx, c_idx])
                txt_col = tok["paper_bgcolor"] if val >= 0.45 else tok["heading_color"]
                fig.add_annotation(
                    x=labels[c_idx],
                    y=labels[r_idx],
                    text=text_grid[r_idx][c_idx],
                    showarrow=False,
                    font={"size": 10, "color": txt_col},
                )

    if low_pairs:
        xs: List[str] = []
        ys: List[str] = []
        custom: List[str] = []
        for pair in low_pairs:
            i, j = pair["i"], pair["j"]
            xs.extend([labels[j], labels[i]])
            ys.extend([labels[i], labels[j]])
            custom.extend([f"{pair['overlap']:.4f}", f"{pair['overlap']:.4f}"])
            # Draw crimson border box on both symmetric adjacent off-diagonals
            for rx, ry in ((j, i), (i, j)):
                fig.add_shape(
                    type="rect",
                    x0=rx - 0.5,
                    x1=rx + 0.5,
                    y0=ry - 0.5,
                    y1=ry + 0.5,
                    line={"color": GRADE_COLORS["bad"], "width": 2.5},
                    fillcolor="rgba(193, 53, 54, 0.12)",
                )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=f"LOW_OVERLAP (< {threshold:.2f})",
                marker={"symbol": "diamond-open", "size": 15, "color": GRADE_COLORS["bad"], "line": {"width": 2}},
                text=custom,
                hovertemplate="LOW ADJACENT OVERLAP: %{y} \u2194 %{x} (O=%{text})<extra></extra>",
            )
        )

    fig.update_yaxes(autorange="reversed")
    badge = (
        f"LOW_OVERLAP ({len(low_pairs)} pair(s) < {threshold:.2f})"
        if low_pairs
        else f"PASS (min adj \u2265 {threshold:.2f})"
    )
    return _apply_md3_layout(
        fig,
        title=f"MBAR Overlap Matrix \u2014 {resolved_key} [{badge}]" if show_title else "",
        theme=theme,
        xaxis_title="Target Window (\u03bb)",
        yaxis_title="Sampled Window (\u03bb)",
        height=430,
        margin_r=76,
    )


def build_stage_convergence_figure(
    run_data: Mapping[str, Any],
    *,
    stage_key: Optional[str] = None,
    leg: str = "water",
    theme: str = "light",
    show_title: bool = True,
) -> go.Figure:
    """Build Figure 3: Eq cumulative ``ΔG(λ)`` convergence OR NEQ switching work distributions."""
    protocol = str(run_data.get("protocol", "eq"))

    if protocol == "neq":
        legs = run_data.get("legs", {}) or {}
        chosen_leg = leg if leg in legs else (next(iter(legs), leg))
        leg_res = legs.get(chosen_leg, {})
        work_traces = (run_data.get("neq_work_traces", {}) or {}).get(chosen_leg, {})
        ov = leg_res.get("pooled", {}).get("overlap", {})
        ov_txt = f"O={ov.get('overlap_O', 0.0):.3f}, A={ov.get('hahn_then_A', 0.0):.3f}" if ov else chosen_leg
        return build_neq_switching_work_figure(
            work_traces.get("w_fwd", []),
            work_traces.get("w_rev", []),
            label=chosen_leg,
            dg_bar=leg_res.get("dg_kcal"),
            overlap_text=ov_txt,
            empty_text=f"No NEQ switching work distributions available for leg '{chosen_leg}'",
            shade_overlap=False,
            theme=theme,
            show_title=show_title,
        )

    stages = run_data.get("stages", {}) or {}
    chosen_key = stage_key if stage_key in stages else (next(iter(stages), stage_key or "stage"))
    st = stages.get(chosen_key, {}) if isinstance(stages, Mapping) else {}
    reps = st.get("replicates", []) if isinstance(st, Mapping) else []
    windows = reps[0]["windows"] if reps and reps[0].get("windows") else []
    rep_profiles = [
        rep["f_k_kcal"]
        for rep in reps
        if isinstance(rep.get("f_k_kcal"), list) and len(rep.get("f_k_kcal", [])) == len(windows)
    ]
    rep_df_k = reps[0].get("df_k_kcal") if reps else None
    return build_eq_windowed_convergence_figure(
        windows,
        rep_profiles,
        stage_label=chosen_key,
        rep_df_k=rep_df_k,
        theme=theme,
        show_title=show_title,
    )


def build_boresch_diagnostics_figure(
    boresch_input: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    boresch_params: Optional[Mapping[str, Any]] = None,
    danger_angle_deg: float = COLLINEAR_MIN_ANGLE_DEG,
    theme: str = "light",
    show_title: bool = True,
) -> go.Figure:
    """Build Figure 4: Boresch restraint coordinate time-series + histograms with ``<20°``/``>160°`` zones."""
    go, _, make_subplots = _import_plotly()
    tok = _theme_tokens(theme)
    if isinstance(boresch_input, Mapping) and "logs" in boresch_input:
        logs = list(boresch_input["logs"])
    elif isinstance(boresch_input, Mapping) and "r" in boresch_input:
        logs = [dict(boresch_input)]
    else:
        logs = [dict(item) for item in boresch_input] if isinstance(boresch_input, Sequence) else []

    if not logs:
        fig = go.Figure()
        fig.add_annotation(
            text="No .boresch coordinate traces found (available on complex/1.restr runs)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["muted_color"]},
        )
        return _apply_md3_layout(
            fig,
            title="Boresch Restraint Coordinate & Collinearity Diagnostics" if show_title else "",
            theme=theme,
            height=420,
        )

    first = logs[0]
    steps = np.asarray(first.get("step", np.arange(len(first.get("r", [])))), dtype=float)
    r_vals = np.asarray(first["r"], dtype=float)
    thA_vals = np.asarray(first["thA_deg"], dtype=float)
    thB_vals = np.asarray(first["thB_deg"], dtype=float)
    phA_vals = np.asarray(first["phA_deg"], dtype=float)
    phB_vals = np.asarray(first["phB_deg"], dtype=float)
    phC_vals = np.asarray(first["phC_deg"], dtype=float)

    fig = make_subplots(
        rows=3,
        cols=2,
        column_widths=[0.66, 0.34],
        horizontal_spacing=0.14,
        vertical_spacing=0.14,
        subplot_titles=(
            "Distance r (\u00c5)",
            "r Hist",
            "Polar Angles \u03b8_A, \u03b8_B (\u00b0)",
            "\u03b8_A, \u03b8_B Hist",
            "Dihedrals \u03c6_A, \u03c6_B, \u03c6_C (\u00b0)",
            "\u03c6 Hist",
        ),
    )

    # Row 1: r(t) + hist
    fig.add_trace(
        go.Scatter(x=steps, y=r_vals, mode="lines", name="r (\u00c5)", line={"color": tok["accent_color"], "width": 1.8}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(y=r_vals, name="r hist", marker_color=tok["accent_color"], opacity=0.75, showlegend=False),
        row=1,
        col=2,
    )
    if boresch_params and "r0" in boresch_params:
        r0_val = float(boresch_params["r0"])
        dom1 = fig.layout.xaxis.domain or (0.0, 0.6)
        fig.add_shape(
            type="line",
            xref="paper",
            yref="y",
            x0=float(dom1[0]),
            x1=float(dom1[1]),
            y0=r0_val,
            y1=r0_val,
            line={"color": GRADE_COLORS["good"], "dash": "dot", "width": 1.5},
        )

    # Row 2: theta_A, theta_B + shaded collinear danger zones (<20 deg and >160 deg)
    lo_cut = float(danger_angle_deg)
    hi_cut = 180.0 - float(danger_angle_deg)
    fig.add_trace(
        go.Scatter(x=steps, y=thA_vals, mode="lines", name="\u03b8_A (\u00b0)", line={"color": GRADE_COLORS["good"], "width": 1.8}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=steps, y=thB_vals, mode="lines", name="\u03b8_B (\u00b0)", line={"color": GRADE_COLORS["fair"], "width": 1.8}),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Histogram(y=thA_vals, name="\u03b8_A hist", marker_color=GRADE_COLORS["good"], opacity=0.55, showlegend=False),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Histogram(y=thB_vals, name="\u03b8_B hist", marker_color=GRADE_COLORS["fair"], opacity=0.55, showlegend=False),
        row=2,
        col=2,
    )
    for ax_suffix in ("3", "4"):
        dom = getattr(fig.layout, f"xaxis{ax_suffix}").domain or (0.0, 1.0)
        x0_d, x1_d = float(dom[0]), float(dom[1])
        for y0_v, y1_v in ((0.0, lo_cut), (hi_cut, 180.0)):
            fig.add_shape(
                type="rect",
                xref="paper",
                yref=f"y{ax_suffix}",
                x0=x0_d,
                x1=x1_d,
                y0=y0_v,
                y1=y1_v,
                fillcolor="rgba(193, 53, 54, 0.16)",
                line={"width": 0},
            )
        for cut_v in (lo_cut, hi_cut):
            fig.add_shape(
                type="line",
                xref="paper",
                yref=f"y{ax_suffix}",
                x0=x0_d,
                x1=x1_d,
                y0=cut_v,
                y1=cut_v,
                line={"color": GRADE_COLORS["bad"], "width": 1.2, "dash": "dash"},
            )

    # Row 3: dihedrals
    for label, arr, color in (
        ("\u03c6_A (\u00b0)", phA_vals, tok["accent_color"]),
        ("\u03c6_B (\u00b0)", phB_vals, GRADE_COLORS["good"]),
        ("\u03c6_C (\u00b0)", phC_vals, GRADE_COLORS["fair"]),
    ):
        fig.add_trace(
            go.Scatter(x=steps, y=arr, mode="lines", name=label, line={"color": color, "width": 1.4}),
            row=3,
            col=1,
        )
        fig.add_trace(
            go.Histogram(y=arr, name=f"{label} hist", marker_color=color, opacity=0.45, showlegend=False),
            row=3,
            col=2,
        )

    fig.update_yaxes(range=[0.0, 180.0], title_text="Angle (\u00b0)", row=2, col=1)
    fig.update_yaxes(range=[0.0, 180.0], row=2, col=2)
    fig.update_yaxes(title_text="r (\u00c5)", row=1, col=1)
    fig.update_yaxes(title_text="Dihedral (\u00b0)", row=3, col=1)
    fig.update_xaxes(title_text="MD Step", row=3, col=1)
    fig.update_xaxes(title_text="Count", row=3, col=2)
    fig.update_layout(barmode="overlay")

    collinear_flag = any(item.get("summary", {}).get("collinear_risk") for item in logs)
    status_str = "COLLINEAR_RISK" if collinear_flag else "PASS"
    return _apply_md3_layout(
        fig,
        title=f"Boresch Restraint Coordinate & Collinearity Diagnostics [{status_str}]" if show_title else "",
        theme=theme,
        height=680,
    )


def build_batch_dg_bar_figure(
    batch_data: Mapping[str, Any],
    *,
    theme: str = "light",
    selected_target: Optional[str] = None,
    excluded_targets: Optional[Sequence[str]] = None,
    show_title: bool = True,
) -> go.Figure:
    """Build value-sorted horizontal dot-and-whisker ``ΔG ± SEM`` chart, splitting binding vs hydration."""
    go, _, make_subplots = _import_plotly()
    tok = _theme_tokens(theme)
    excl_set = set(str(t) for t in (excluded_targets or ()))
    raw_rows = list(batch_data.get("targets") or [])
    if not raw_rows:
        fig = go.Figure()
        fig.add_annotation(
            text="No Q-ABFE targets loaded",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["muted_color"]},
        )
        return _apply_md3_layout(
            fig,
            title="Batch \u0394G<sub>bind</sub> by Target" if show_title else "",
            theme=theme,
            height=460,
        )

    def _sort_rows(subset: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
        return sorted(
            subset,
            key=lambda r: (
                r.get("dg_calc_kcal") is None,
                float(r["dg_calc_kcal"]) if r.get("dg_calc_kcal") is not None else 0.0,
            ),
            reverse=True,
        )

    bind_rows = _sort_rows([r for r in raw_rows if not _is_hydration_row(r)])
    hyd_rows = _sort_rows([r for r in raw_rows if _is_hydration_row(r)])

    def _add_mode_traces(
        fig_obj: Any,
        rows: Sequence[Mapping[str, Any]],
        *,
        is_hyd: bool,
        row_idx: Optional[int] = None,
        show_legend: bool = True,
    ) -> None:
        names = [str(r["name"]) for r in rows]
        x_vals = [float(r["dg_calc_kcal"]) if r.get("dg_calc_kcal") is not None else 0.0 for r in rows]
        sem_vals = [float(r["sem_kcal"] or 0.0) for r in rows]
        colors: List[str] = []
        sizes: List[int] = []
        line_widths: List[float] = []
        line_colors: List[str] = []
        hover_texts: List[str] = []
        for r in rows:
            nm = str(r["name"])
            grade = str(r.get("grade") or "missing").lower()
            is_excl = nm in excl_set
            is_sel = selected_target is not None and nm == selected_target
            is_implaus = (not is_hyd) and r.get("dg_calc_kcal") is not None and abs(float(r["dg_calc_kcal"])) > 20.0
            if is_excl or r.get("dg_calc_kcal") is None:
                colors.append(GRADE_COLORS["missing"])
            elif is_implaus:
                colors.append(GRADE_COLORS["bad"])
            else:
                colors.append(GRADE_COLORS.get(grade, GRADE_COLORS["missing"]))
            sizes.append(13 if is_sel else 10)
            line_widths.append(2.5 if is_sel else 1.0)
            line_colors.append(tok["heading_color"] if is_sel else tok["paper_bgcolor"])
            dg_txt = (
                f"{_fmt_minus_kcal(r['dg_calc_kcal'])} \u00b1 {float(r.get('sem_kcal') or 0.0):.2f} kcal/mol"
                if r.get("dg_calc_kcal") is not None
                else "pending"
            )
            exp_txt = (
                f" \u00b7 Exp {_fmt_minus_kcal(r['dg_exp_kcal'])}"
                if r.get("dg_exp_kcal") is not None
                else ""
            )
            stages_txt = f"{r.get('n_stages_present', 0)}/{r.get('n_stages_expected', 0)} stages"
            excl_tag = " [EXCLUDED]" if is_excl else ""
            impl_tag = " [IMPLAUSIBLE |\u0394G_bind| > 20]" if is_implaus else ""
            lbl = "\u0394G_hyd" if is_hyd else "\u0394G_bind"
            hover_texts.append(f"{nm} \u00b7 {lbl} {dg_txt}{exp_txt} \u00b7 {stages_txt}{excl_tag}{impl_tag}")

        sub = "\u0394G<sub>hyd</sub>" if is_hyd else "\u0394G<sub>bind</sub>"
        trace_kw: Dict[str, Any] = {"row": row_idx, "col": 1} if row_idx is not None else {}
        fig_obj.add_trace(
            go.Scatter(
                x=x_vals,
                y=names,
                customdata=names,
                mode="markers",
                error_x={"type": "data", "array": sem_vals, "visible": True, "color": tok["heading_color"], "thickness": 1.6},
                marker={"color": colors, "size": sizes, "line": {"color": line_colors, "width": line_widths}},
                name=f"Calculated {sub}",
                showlegend=show_legend,
                hovertext=hover_texts,
                hoverinfo="text",
            ),
            **trace_kw,
        )
        exp_pts = [(str(r["name"]), float(r["dg_exp_kcal"])) for r in rows if r.get("dg_exp_kcal") is not None]
        if exp_pts:
            fig_obj.add_trace(
                go.Scatter(
                    x=[p[1] for p in exp_pts],
                    y=[p[0] for p in exp_pts],
                    customdata=[p[0] for p in exp_pts],
                    mode="markers",
                    name=f"Experimental {sub}",
                    showlegend=show_legend,
                    marker={"symbol": "diamond-open", "size": 10, "color": tok["heading_color"], "line": {"width": 2}},
                    hovertext=[f"{p[0]} \u00b7 Exp {sub} {_fmt_minus_kcal(p[1])} kcal/mol" for p in exp_pts],
                    hoverinfo="text",
                ),
                **trace_kw,
            )

    if bind_rows and hyd_rows:
        tot = max(2, len(bind_rows) + len(hyd_rows))
        h_bind = max(0.28, len(bind_rows) / tot)
        h_hyd = max(0.28, len(hyd_rows) / tot)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=False,
            vertical_spacing=0.20,
            row_heights=[h_bind, h_hyd],
            subplot_titles=("\u0394G<sub>bind</sub> by Target", "\u0394G<sub>hyd</sub> by Target"),
        )
        _add_mode_traces(fig, bind_rows, is_hyd=False, row_idx=1, show_legend=True)
        _add_mode_traces(fig, hyd_rows, is_hyd=True, row_idx=2, show_legend=True)
        fig.add_vline(x=0.0, line_color=tok["muted_color"], line_width=1.1, line_dash="dash")
        fig.update_xaxes(title_text="\u0394G<sub>bind</sub> (kcal/mol)", row=1, col=1)
        fig.update_xaxes(title_text="\u0394G<sub>hyd</sub> (kcal/mol)", row=2, col=1)
        fig.update_layout(clickmode="event+select")
        fig = _apply_md3_layout(
            fig,
            title="Batch \u0394G<sub>bind</sub> & \u0394G<sub>hyd</sub> by Target" if show_title else "",
            theme=theme,
            height=520,
        )
        fig.update_yaxes(automargin=True)
        return fig

    only_hyd = bool(hyd_rows and not bind_rows)
    active_rows = hyd_rows if only_hyd else bind_rows
    fig = go.Figure()
    _add_mode_traces(fig, active_rows, is_hyd=only_hyd, row_idx=None, show_legend=True)
    fig.add_shape(
        type="line",
        xref="x",
        yref="paper",
        x0=0.0,
        x1=0.0,
        y0=0.0,
        y1=1.0,
        line={"color": tok["muted_color"], "width": 1.1, "dash": "dash"},
    )
    xaxis_lbl = "\u0394G<sub>hyd</sub> (kcal/mol)" if only_hyd else "\u0394G<sub>bind</sub> (kcal/mol)"
    title_lbl = "Batch \u0394G<sub>hyd</sub> by Target" if only_hyd else "Batch \u0394G<sub>bind</sub> by Target"
    fig.update_layout(clickmode="event+select")
    fig = _apply_md3_layout(
        fig,
        title=title_lbl if show_title else "",
        theme=theme,
        xaxis_title=xaxis_lbl,
        yaxis_title="",
        height=470,
    )
    fig.update_yaxes(automargin=True)
    return fig


def build_batch_correlation_figure(
    batch_data: Mapping[str, Any],
    *,
    theme: str = "light",
    selected_target: Optional[str] = None,
    excluded_targets: Optional[Sequence[str]] = None,
    show_ols: bool = True,
    show_quadrants: bool = False,
    hover_only_labels: bool = False,
    show_title: bool = True,
    show_stats_annotation: bool = True,
) -> go.Figure:
    """Build Figure 5: Multi-ligand batch ``ΔG_calc`` vs ``ΔG_exp`` correlation scatter plot."""
    go, _, _ = _import_plotly()
    tok = _theme_tokens(theme)
    excl_set = set(str(t) for t in (excluded_targets or ()))
    rows = batch_data.get("targets", []) or []
    paired_bind = [
        r
        for r in rows
        if not _is_hydration_row(r)
        and r.get("status", "complete") == "complete"
        and r.get("dg_calc_kcal") is not None
        and r.get("dg_exp_kcal") is not None
        and str(r.get("name")) not in excl_set
    ]
    paired_hyd = [
        r
        for r in rows
        if _is_hydration_row(r)
        and r.get("status", "complete") == "complete"
        and r.get("dg_calc_kcal") is not None
        and r.get("dg_exp_kcal") is not None
        and str(r.get("name")) not in excl_set
    ]
    # Never mix binding dG_bind and hydration dG_hyd in one regression/correlation plot.
    if paired_bind and paired_hyd:
        go, _, make_subplots = _import_plotly()
        fig = make_subplots(
            rows=1,
            cols=2,
            horizontal_spacing=0.14,
            subplot_titles=("Binding \u0394G<sub>bind</sub>", "Hydration \u0394G<sub>hyd</sub>"),
        )
        for col_idx, subset in ((1, paired_bind), (2, paired_hyd)):
            ev = np.asarray([float(r["dg_exp_kcal"]) for r in subset], dtype=float)
            cv = np.asarray([float(r["dg_calc_kcal"]) for r in subset], dtype=float)
            lo_s = float(min(ev.min(), cv.min())) - 1.5
            hi_s = float(max(ev.max(), cv.max())) + 1.5
            g_s = np.array([lo_s, hi_s], dtype=float)
            fig.add_trace(
                go.Scatter(
                    x=g_s.tolist(),
                    y=g_s.tolist(),
                    mode="lines",
                    name="y = x",
                    showlegend=(col_idx == 1),
                    line={"color": tok["heading_color"], "width": 1.4, "dash": "dash"},
                ),
                row=1,
                col=col_idx,
            )
            if show_ols and len(subset) >= 2 and np.std(ev) > 1e-12:
                sl, ic = np.polyfit(ev, cv, 1)
                fig.add_trace(
                    go.Scatter(
                        x=g_s.tolist(),
                        y=(sl * g_s + ic).tolist(),
                        mode="lines",
                        name=f"OLS (slope={sl:.2f})",
                        line={"color": tok["accent_color"], "width": 1.8},
                    ),
                    row=1,
                    col=col_idx,
                )
            fig.add_trace(
                go.Scatter(
                    x=ev.tolist(),
                    y=cv.tolist(),
                    customdata=[str(r["name"]) for r in subset],
                    mode="markers+text",
                    text=[str(r["name"]) if (not hover_only_labels or str(r["name"]) == selected_target) else "" for r in subset],
                    textposition="top center",
                    name="Binding" if col_idx == 1 else "Hydration",
                    marker={"size": 10, "color": tok["accent_color"] if col_idx == 1 else GRADE_COLORS["good"]},
                ),
                row=1,
                col=col_idx,
            )
        fig.update_xaxes(title_text="\u0394G<sub>bind,exp</sub> (kcal/mol)", row=1, col=1)
        fig.update_yaxes(title_text="\u0394G<sub>bind,calc</sub> (kcal/mol)", row=1, col=1)
        fig.update_xaxes(title_text="\u0394G<sub>hyd,exp</sub> (kcal/mol)", row=1, col=2)
        fig.update_yaxes(title_text="\u0394G<sub>hyd,calc</sub> (kcal/mol)", row=1, col=2)
        fig.update_layout(clickmode="event+select")
        return _apply_md3_layout(
            fig,
            title="Batch \u0394G<sub>calc</sub> vs \u0394G<sub>exp</sub> Correlation" if show_title else "",
            theme=theme,
            height=420,
        )

    paired = paired_bind if paired_bind else paired_hyd

    if not paired:
        fig = go.Figure()
        msg = (
            f"Batch loaded {len(rows)} target(s); provide experimental \u0394G_exp CSV/JSON for correlation plot"
            if rows
            else "No batch ABFE targets loaded"
        )
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": tok["muted_color"]},
        )
        return _apply_md3_layout(
            fig,
            title="Batch ABFE Correlation (\u0394G_calc vs \u0394G_exp)" if show_title else "",
            theme=theme,
            height=420,
        )

    exp_vals = np.asarray([float(r["dg_exp_kcal"]) for r in paired], dtype=float)
    calc_vals = np.asarray([float(r["dg_calc_kcal"]) for r in paired], dtype=float)
    sems = [float(r.get("sem_kcal") or 0.0) for r in paired]
    lo = float(min(exp_vals.min(), calc_vals.min())) - 1.5
    hi = float(max(exp_vals.max(), calc_vals.max())) + 1.5
    grid = np.array([lo, hi], dtype=float)

    fig = go.Figure()
    # +-2 kcal/mol and +-1 kcal/mol neutral grey bands (matching qfep template)
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid, grid[::-1]]).tolist(),
            y=np.concatenate([grid + 2.0, (grid - 2.0)[::-1]]).tolist(),
            fill="toself",
            fillcolor="rgba(140, 151, 169, 0.12)",
            line={"width": 0},
            name="\u00b12 kcal/mol band",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([grid, grid[::-1]]).tolist(),
            y=np.concatenate([grid + 1.0, (grid - 1.0)[::-1]]).tolist(),
            fill="toself",
            fillcolor="rgba(140, 151, 169, 0.22)",
            line={"width": 0},
            name="\u00b11 kcal/mol band",
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grid.tolist(),
            y=grid.tolist(),
            mode="lines",
            name="Identity (y = x)",
            line={"color": tok["heading_color"], "width": 1.6, "dash": "dash"},
        )
    )

    if show_quadrants:
        fig.add_shape(
            type="line",
            x0=0.0,
            y0=lo,
            x1=0.0,
            y1=hi,
            line={"color": tok["muted_color"], "width": 1.1, "dash": "dot"},
        )
        fig.add_shape(
            type="line",
            x0=lo,
            y0=0.0,
            x1=hi,
            y1=0.0,
            line={"color": tok["muted_color"], "width": 1.1, "dash": "dot"},
        )

    if show_ols and len(paired) >= 2 and np.std(exp_vals) > 1e-12:
        slope, intercept = np.polyfit(exp_vals, calc_vals, 1)
        fig.add_trace(
            go.Scatter(
                x=grid.tolist(),
                y=(slope * grid + intercept).tolist(),
                mode="lines",
                name=f"OLS (slope={slope:.2f})",
                line={"color": tok["accent_color"], "width": 2.0},
            )
        )

    buckets: Dict[str, List[int]] = {"\u2264 1 kcal/mol": [], "1\u20132 kcal/mol": [], "> 2 kcal/mol": []}
    for i, r in enumerate(paired):
        abs_res = abs(float(r["residual_kcal"]))
        if abs_res <= 1.0:
            buckets["\u2264 1 kcal/mol"].append(i)
        elif abs_res <= 2.0:
            buckets["1\u20132 kcal/mol"].append(i)
        else:
            buckets["> 2 kcal/mol"].append(i)

    bucket_style = {
        "\u2264 1 kcal/mol": (GRADE_COLORS["good"], "circle"),
        "1\u20132 kcal/mol": (GRADE_COLORS["fair"], "triangle-up"),
        "> 2 kcal/mol": (GRADE_COLORS["bad"], "diamond"),
    }
    for b_label, idxs in buckets.items():
        if not idxs:
            continue
        color, symbol = bucket_style[b_label]
        names_b = [str(paired[i]["name"]) for i in idxs]
        labels_b = [nm if nm == selected_target else "" for nm in names_b] if hover_only_labels else names_b
        hovers_b = [
            f"{paired[i]['name']} \u00b7 Calc {_fmt_minus_kcal(calc_vals[i])} \u00b1 {sems[i]:.2f} \u00b7 Exp {_fmt_minus_kcal(exp_vals[i])}"
            for i in idxs
        ]
        fig.add_trace(
            go.Scatter(
                x=[exp_vals[i] for i in idxs],
                y=[calc_vals[i] for i in idxs],
                customdata=names_b,
                error_y={"type": "data", "array": [sems[i] for i in idxs], "visible": True},
                mode="markers+text",
                name=f"|residual| {b_label}",
                text=labels_b,
                textposition="top center",
                hovertext=hovers_b,
                hoverinfo="text",
                marker={"size": 10, "color": color, "symbol": symbol},
            )
        )

    if selected_target:
        sel_idx = [i for i, r in enumerate(paired) if str(r["name"]) == selected_target]
        if sel_idx:
            si = sel_idx[0]
            fig.add_trace(
                go.Scatter(
                    x=[exp_vals[si]],
                    y=[calc_vals[si]],
                    customdata=[selected_target],
                    mode="markers",
                    name="Selected",
                    showlegend=False,
                    hoverinfo="skip",
                    marker={
                        "size": 18,
                        "color": "rgba(0,0,0,0)",
                        "symbol": "circle-open",
                        "line": {"width": 2.5, "color": tok["line_color"]},
                    },
                )
            )

    if show_stats_annotation:
        metrics = batch_data.get("metrics", {})
        rmse = metrics.get("rmse_kcal")
        mue = metrics.get("mue_kcal")
        tau = metrics.get("kendall_tau")
        r_val = metrics.get("pearson_r")
        stat_parts = [f"n={len(paired)}"]
        if rmse is not None and math.isfinite(float(rmse)):
            stat_parts.append(f"RMSE={float(rmse):.2f}")
        if mue is not None and math.isfinite(float(mue)):
            stat_parts.append(f"MUE={float(mue):.2f}")
        if tau is not None and math.isfinite(float(tau)):
            stat_parts.append(f"\u03c4={float(tau):.2f}")
        if r_val is not None and math.isfinite(float(r_val)):
            stat_parts.append(f"r={float(r_val):.2f}")

        fig.add_annotation(
            text=" | ".join(stat_parts),
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            bgcolor=tok["paper_bgcolor"],
            bordercolor=tok["grid_color"],
            borderwidth=1,
            font={"size": 11, "color": tok["heading_color"]},
        )
    fig.update_layout(clickmode="event+select")
    fig = _apply_md3_layout(
        fig,
        title="Batch ABFE \u0394G<sub>calc</sub> vs \u0394G<sub>exp</sub> Correlation" if show_title else "",
        theme=theme,
        xaxis_title="\u0394G<sub>exp</sub> (kcal/mol)",
        yaxis_title="\u0394G<sub>calc</sub> (kcal/mol)",
        height=380,
    )
    fig.update_xaxes(range=[lo, hi], constrain="domain")
    fig.update_yaxes(range=[lo, hi], scaleanchor="x", scaleratio=1, constrain="domain")
    return fig


def build_qabfe_resubmit_plan(
    project_dir: Union[Path, str],
    selected_stages: Sequence[str],
    *,
    strategy: str = "failed",
    mode: str = "slurm",
    extra_replicates: int = 2,
    steps: Optional[int] = None,
    step_multiplier: Optional[float] = None,
    n_windows: Optional[int] = None,
    walltime: Optional[str] = None,
    apply_changes: bool = True,
) -> Dict[str, Any]:
    """Generate ``resubmit_selected.sh`` for selected QABFE stage/leg directories."""
    from QligFEP.resubmit import ResubmitTarget, build_resubmit_script

    root = Path(project_dir)
    if not selected_stages:
        raise ValueError("Select at least one Q-ABFE stage (e.g. 'water/1.elec', 'complex/3.vdw') to resubmit")

    targets: List[Any] = []
    for stage_rel in selected_stages:
        rel_clean = str(stage_rel).strip("/")
        sdir = root / rel_clean
        leg_name = rel_clean.split("/", 1)[0] if "/" in rel_clean else ""
        targets.append(
            ResubmitTarget(
                workflow="qabfe",
                directory=sdir,
                label=rel_clean,
                leg=leg_name,
            )
        )

    out_path = root / "resubmit_selected.sh" if apply_changes else None
    return build_resubmit_script(
        targets,
        strategy=strategy,
        mode=mode,
        output_path=out_path,
        extra_replicates=extra_replicates,
        steps=steps,
        step_multiplier=step_multiplier,
        n_windows=n_windows,
        walltime=walltime,
        apply_changes=apply_changes,
    )


load_qabfe_project = load_qabfe_run


def _parse_batch_sdf_ligands(sdf_path: Path, exp_key: str = "r_exp_dg") -> List[Dict[str, Any]]:
    """Extract ligand names and optional experimental dG values from a multi-ligand SDF."""
    if not sdf_path.is_file():
        return []
    ligs: List[Dict[str, Any]] = []
    try:
        from rdkit import Chem

        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        for idx, mol in enumerate(suppl, start=1):
            if mol is None:
                continue
            name = (mol.GetProp("_Name") if mol.HasProp("_Name") else "").strip() or f"lig_{idx}"
            exp_val = None
            if exp_key and mol.HasProp(exp_key):
                try:
                    exp_val = float(mol.GetProp(exp_key))
                except (TypeError, ValueError):
                    exp_val = None
            ligs.append({"name": name, "dg_exp_kcal": exp_val})
        if ligs:
            return ligs
    except Exception:
        pass

    # Lightweight SDF block parser fallback
    raw_blocks = sdf_path.read_text(encoding="utf-8", errors="ignore").split("$$$$")
    for idx, blk in enumerate(raw_blocks, start=1):
        lines = blk.lstrip("\r\n").splitlines()
        if not lines:
            continue
        name = lines[0].strip() or f"lig_{idx}"
        exp_val = None
        if exp_key:
            tag = f"> <{exp_key}>"
            for i, ln in enumerate(lines):
                if ln.strip() == tag and i + 1 < len(lines):
                    try:
                        exp_val = float(lines[i + 1].strip())
                    except (TypeError, ValueError):
                        exp_val = None
                    break
        ligs.append({"name": name, "dg_exp_kcal": exp_val})
    return ligs


def export_qabfe_batch_bundle(
    params: Mapping[str, Any],
    *,
    user_clusters_path: Optional[Union[Path, str]] = None,
) -> Dict[str, Any]:
    """Export or execute a multi-ligand QABFE batch campaign via ``qabfe_batch`` (Track F4) or fallback."""
    import importlib
    import inspect
    import os
    import shlex
    import stat

    out_dir = Path(str(params.get("out_dir") or "qabfe_batch_run"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf_raw = str(params.get("batch_sdf") or params.get("ligand_path") or "").strip()
    if not sdf_raw:
        raise ValueError("Specify a multi-ligand SDF path for Batch ABFE setup.")
    sdf_path = Path(sdf_raw)
    prot_raw = str(params.get("protein_pdb") or "").strip()
    water_raw = str(params.get("water_pdb") or params.get("water") or "").strip()
    center_raw = params.get("sphere_center") if params.get("sphere_center") not in (None, "") else params.get("center")
    batch_center: Optional[Tuple[float, float, float]] = None
    if isinstance(center_raw, (list, tuple)) and len(center_raw) == 3:
        batch_center = (float(center_raw[0]), float(center_raw[1]), float(center_raw[2]))
    elif isinstance(center_raw, str) and center_raw.strip():
        c_parts = [float(tok) for tok in center_raw.replace(",", " ").split() if tok.strip()]
        if len(c_parts) != 3:
            raise ValueError(f"sphere_center must have 3 coordinates (X Y Z), got {center_raw!r}")
        batch_center = (c_parts[0], c_parts[1], c_parts[2])
    prod_steps_raw = params.get("prod_steps")
    prod_steps_val: Optional[int] = int(prod_steps_raw) if prod_steps_raw not in (None, "") else None
    exp_key = str(params.get("exp_key") or "r_exp_dg").strip() or "r_exp_dg"
    workers = max(1, int(params.get("workers") or 4))
    forcefield = str(params.get("forcefield") or QABFE_FORCE_FIELD)
    protocol = str(params.get("protocol") or "eq").strip().lower()
    mode = str(params.get("mode") or "abfe").strip().lower()
    cluster = str(params.get("cluster") or "ILF")
    all_profiles = get_all_profiles(user_path=user_clusters_path)
    if cluster not in CLUSTER_DICT and cluster in all_profiles:
        CLUSTER_DICT[cluster] = dict(all_profiles[cluster])
    replicates = int(params.get("replicates") or 5)
    temperature = float(params.get("temperature") or 298.15)
    sphere_radius = float(params.get("sphere_radius") or 25.0)
    charge_mode = str(params.get("charge_mode") or "auto")
    softcore_method = params.get("softcore_method") or None
    timestep = str(params.get("timestep") or "2fs")
    hmr_mass = float(params.get("hmr_mass") or (3.024 if timestep == "4fs" else (2.5 if timestep == "3fs" else 0.0)))
    hmr_qatoms = bool(params.get("hmr_qatoms", False))
    if timestep == "4fs" and not hmr_qatoms:
        raise ValueError(
            "4fs timestep requires hmr_qatoms=True (--hmr-qatoms) so perturbed Q-atoms are repartitioned."
        )
    effective_hmr_qatoms = bool(hmr_qatoms and hmr_mass > 0.0)
    thermostat = params.get("thermostat") or ("csvr" if timestep == "4fs" else None)
    tau_t = params.get("tau_t")
    if tau_t in (None, "") and thermostat == "csvr":
        tau_t = 100.0
    dry_run = bool(params.get("dry_run", True))

    from .run_config import render_submit_wrapper, scheduler_resources

    phys = _resolve_optional_physics_params(params)
    resources = scheduler_resources(cluster)

    batch_schema_values: Dict[str, Any] = {
        "batch_sdf": str(sdf_path),
        "out_dir": str(out_dir),
        "exp_key": exp_key,
        "workers": workers,
        "force_field": forcefield,
        "protocol": protocol,
        "mode": mode,
        "cluster": cluster,
        "replicates": replicates,
        "temperature": temperature,
        "sphere_radius": sphere_radius,
        "charge_mode": charge_mode,
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": effective_hmr_qatoms,
        "dry_run": dry_run,
    }
    if softcore_method in ("beutler", "gapsys"):
        batch_schema_values["softcore_method"] = str(softcore_method)
    if prot_raw:
        batch_schema_values["protein_pdb"] = prot_raw
    if water_raw:
        batch_schema_values["water_pdb"] = water_raw
    if batch_center is not None:
        batch_schema_values["sphere_center"] = batch_center
    if prod_steps_val is not None:
        batch_schema_values["prod_steps"] = prod_steps_val
    if thermostat:
        batch_schema_values["thermostat"] = str(thermostat)
    if tau_t not in (None, ""):
        batch_schema_values["tau_t"] = float(tau_t)
    if phys["neutralize_sphere"]:
        batch_schema_values["neutralize_sphere"] = phys["neutralize_sphere"]
    if phys["membrane_preset"] != "off":
        batch_schema_values["membrane"] = phys["membrane_preset"]
    if phys["coion_env_restraint_k"] > 0.0:
        batch_schema_values["coion_env_restraint_k"] = phys["coion_env_restraint_k"]
    if phys["vdw_complex_ns"] is not None:
        batch_schema_values["vdw_complex_ns"] = phys["vdw_complex_ns"]
    if phys["hrex"]:
        batch_schema_values["hrex"] = True
        if phys["hrex_stages"]:
            batch_schema_values["hrex_stages"] = phys["hrex_stages"]
    if phys["gcmc"]:
        batch_schema_values["gcmc"] = True
        if phys["gcmc_radius_A"] is not None:
            batch_schema_values["gcmc_radius"] = phys["gcmc_radius_A"]
        if phys["gcmc_ghost_waters"] is not None:
            batch_schema_values["gcmc_ghost_waters"] = phys["gcmc_ghost_waters"]

    schema_errors, _schema_warnings = validate_schema_options("qabfe_batch", batch_schema_values)
    if schema_errors:
        raise ValueError(schema_errors[0])

    cli_tokens = build_cli_tokens_from_schema("qabfe_batch", batch_schema_values)

    cli_cmd = " ".join(shlex.quote(tok) for tok in cli_tokens)

    # Attempt Track F4 delegation when not strictly dry-run-only or when qabfe_batch is installed
    batch_mod = None
    try:
        batch_mod = importlib.import_module("QligFEP.pipeline.qabfe_batch")
    except ImportError:
        batch_mod = None

    if batch_mod is not None and not dry_run:
        fn = getattr(batch_mod, "run_qabfe_batch", None)
        if fn is not None:
            sig = inspect.signature(fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            candidate_kwargs: Dict[str, Any] = {
                "ligands": sdf_path,
                "protein_pdb": Path(prot_raw) if prot_raw else None,
                "water_pdb": Path(water_raw) if water_raw else None,
                "center": batch_center,
                "sdf_path": sdf_path,
                "ligands_sdf": sdf_path,
                "out_dir": out_dir,
                "exp_key": exp_key,
                "workers": workers,
                "forcefield": forcefield,
                "protocol": protocol,
                "mode": mode,
                "cluster": cluster,
                "replicates": replicates,
                "temperature": temperature,
                "sphere_radius": sphere_radius,
                "charge_mode": charge_mode,
                "softcore_method": softcore_method,
                "timestep": timestep,
                "hmr_mass": hmr_mass,
                "hmr_qatoms": effective_hmr_qatoms,
                "prod_steps": prod_steps_val,
                "thermostat": thermostat,
                "tau_t": float(tau_t) if tau_t not in (None, "") else None,
                "neutralize_sphere": phys["neutralize_sphere"],
                "membrane_preset": phys["membrane_preset"],
                "coion_env_restraint_k": phys["coion_env_restraint_k"] if phys["coion_env_restraint_k"] > 0.0 else None,
                "vdw_complex_ns": phys["vdw_complex_ns"],
                "hrex_stages": phys["hrex_stages"] if phys["hrex"] else None,
                "gcmc": phys["gcmc"] if phys["gcmc"] else None,
                "gcmc_radius_A": phys["gcmc_radius_A"],
                "gcmc_ghost_waters": phys["gcmc_ghost_waters"],
                "dry_run": dry_run,
            }
            filtered = {
                k: v
                for k, v in candidate_kwargs.items()
                if v is not None and (has_var_kw or k in sig.parameters)
            }
            res = fn(**filtered)
            if isinstance(res, Mapping):
                target_names = [
                    str(t["name"])
                    for t in (res.get("targets") or [])
                    if isinstance(t, Mapping) and t.get("name") and t.get("status") in (None, "prepared", "resumed")
                ]
                legs = [
                    leg
                    for name in target_names
                    for leg in qabfe_stage_legs(
                        protocol, mode, cluster, prefix=name, local=resources["scheduler"] == "local"
                    )
                ]
                if legs:
                    submit_batch_path = out_dir / "submit_batch.sh"
                    submit_batch_path.write_text(
                        render_submit_wrapper(
                            legs, resources, title=f"Q-ABFE batch {mode} {protocol} stages"
                        ),
                        encoding="utf-8",
                    )
                    os.chmod(submit_batch_path, os.stat(submit_batch_path).st_mode | stat.S_IEXEC)
                return {
                    **dict(res),
                    "out_dir": str(out_dir),
                    "cli_command": cli_cmd,
                    "temperature": temperature,
                    "hmr_qatoms": effective_hmr_qatoms,
                    "scheduler_resources": dict(resources),
                    "source": "qabfe_batch",
                }

    ligands = _parse_batch_sdf_ligands(sdf_path, exp_key=exp_key)
    for lig in ligands:
        (out_dir / lig["name"]).mkdir(parents=True, exist_ok=True)

    legs = [
        leg
        for lig in ligands
        for leg in qabfe_stage_legs(
            protocol, mode, cluster, prefix=lig["name"], local=resources["scheduler"] == "local"
        )
    ]
    leg_rows = [
        {"name": leg.name, "workdir": leg.workdir, "launcher": leg.launcher, "after": leg.after} for leg in legs
    ]

    setup_batch = out_dir / "setup_batch.sh"
    setup_batch.write_text(
        "#!/bin/bash\n"
        "# Generated by Q-FEP GUI (Q-ABFE multi-ligand batch setup)\n"
        "set -euo pipefail\n"
        'cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1\n'
        + cli_cmd
        + "\n",
        encoding="utf-8",
    )
    os.chmod(setup_batch, os.stat(setup_batch).st_mode | stat.S_IEXEC)

    manifest_path = out_dir / "batch_manifest.json"
    manifest_payload = {
        "workflow": "qabfe_batch",
        "batch_dir": str(out_dir),
        "sdf_path": str(sdf_path),
        "protein_pdb": prot_raw or None,
        "water_pdb": water_raw or None,
        "center": list(batch_center) if batch_center is not None else None,
        "exp_key": exp_key,
        "workers": workers,
        "forcefield": forcefield,
        "protocol": protocol,
        "mode": mode,
        "cluster": cluster,
        "temperature": temperature,
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": effective_hmr_qatoms,
        "prod_steps": prod_steps_val,
        "thermostat": thermostat,
        "tau_t": float(tau_t) if tau_t not in (None, "") else None,
        "scheduler_resources": dict(resources),
        "legs": leg_rows,
        "cli_command": cli_cmd,
        "targets": [
            {
                "name": lig["name"],
                "project_dir": str(out_dir / lig["name"]),
                "dg_exp_kcal": lig.get("dg_exp_kcal"),
            }
            for lig in ligands
        ],
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    submit_batch = out_dir / "submit_batch.sh"
    submit_batch.write_text(
        render_submit_wrapper(
            legs,
            resources,
            title=f"Q-ABFE multi-ligand batch ({mode} {protocol})",
        ),
        encoding="utf-8",
    )
    os.chmod(submit_batch, os.stat(submit_batch).st_mode | stat.S_IEXEC)

    from QligFEP.project import save_project_manifest

    proj_manifest = save_project_manifest(
        out_dir,
        {
            "workflow": "qabfe_batch",
            "protocol": protocol,
            "mode": mode,
            "cluster": cluster,
            "temperature": temperature,
            "timestep": timestep,
            "hmr_mass": hmr_mass,
            "hmr_qatoms": effective_hmr_qatoms,
            "thermostat": thermostat,
            "tau_t": float(tau_t) if tau_t not in (None, "") else None,
            "scheduler_resources": dict(resources),
            "legs": leg_rows,
            "cli_command": cli_cmd,
            "setup_script": setup_batch.name,
            "submit_script": submit_batch.name,
            "batch_manifest": str(manifest_path),
        },
    )

    return {
        "out_dir": str(out_dir),
        "batch_manifest": str(manifest_path),
        "setup_batch": str(setup_batch),
        "submit_batch": str(submit_batch),
        "project_manifest_path": str(proj_manifest),
        "cli_command": cli_cmd,
        "n_ligands": len(ligands),
        "ligands": ligands,
        "temperature": temperature,
        "timestep": timestep,
        "hmr_mass": hmr_mass,
        "hmr_qatoms": effective_hmr_qatoms,
        "thermostat": thermostat,
        "tau_t": float(tau_t) if tau_t not in (None, "") else None,
        "scheduler_resources": dict(resources),
        "legs": leg_rows,
        "source": "qabfe_batch_cli" if batch_mod is not None else "fallback",
    }


def compare_qabfe_vs_qligfep(
    abfe_batch: Mapping[str, Any],
    qligfep_source: Union[Mapping[str, Any], Path, str],
) -> Dict[str, Any]:
    """Compare implied ``ddG_ABFE(A->B) = dG_B - dG_A`` against companion QligFEP RBFE edges."""
    import importlib

    if isinstance(qligfep_source, (str, Path)):
        from QligFEP.gui.services.qligfep_service import load_qligfep_project

        rbfe_payload = load_qligfep_project(qligfep_source)
    else:
        rbfe_payload = dict(qligfep_source)

    abfe_map: Dict[str, float] = {}
    abfe_sem_map: Dict[str, float] = {}
    for t in abfe_batch.get("targets") or []:
        if _is_hydration_row(t):
            continue
        name = str(t.get("name") or "")
        dg = t.get("dg_calc_kcal")
        if name and dg is not None and math.isfinite(float(dg)):
            abfe_map[name] = float(dg)
            if t.get("sem_kcal") is not None and math.isfinite(float(t["sem_kcal"])):
                abfe_sem_map[name] = float(t["sem_kcal"])

    # Try Track F2 compare_abfe_vs_rbfe if importable
    upstream_res = None
    try:
        import pandas as pd

        bm = importlib.import_module("QligFEP.benchmark_metrics")
        cmp_fn = getattr(bm, "compare_abfe_vs_rbfe", None)
        if cmp_fn is not None and abfe_map and rbfe_payload.get("edges"):
            abfe_df = pd.DataFrame(
                [{"ligand": k, "dg_calc": v, "dg_sem": abfe_sem_map.get(k, 0.0)} for k, v in abfe_map.items()]
            )
            rbfe_df = pd.DataFrame(
                [
                    {
                        "from": e.get("from"),
                        "to": e.get("to"),
                        "ddg_rbfe": e.get("ddg_ccc") if e.get("ddg_ccc") is not None else e.get("ddg_bar"),
                    }
                    for e in (rbfe_payload.get("edges") or [])
                    if e.get("active", True)
                ]
            )
            upstream_res = cmp_fn(abfe_df, rbfe_df)
    except Exception:
        upstream_res = None

    pairs: List[Dict[str, Any]] = []
    for e in rbfe_payload.get("edges") or []:
        if e.get("active") is False:
            continue
        src = str(e.get("from") or "")
        dst = str(e.get("to") or "")
        rbfe_val = e.get("ddg_ccc") if e.get("ddg_ccc") is not None else e.get("ddg_bar")
        if src in abfe_map and dst in abfe_map and rbfe_val is not None and math.isfinite(float(rbfe_val)):
            abfe_ddg = abfe_map[dst] - abfe_map[src]
            sem_a = abfe_sem_map.get(src, 0.0)
            sem_b = abfe_sem_map.get(dst, 0.0)
            pairs.append(
                {
                    "edge": f"{src} \u2192 {dst}",
                    "from": src,
                    "to": dst,
                    "ddg_rbfe_kcal": float(rbfe_val),
                    "ddg_abfe_implied_kcal": float(abfe_ddg),
                    "abfe_sem_kcal": float(math.sqrt(sem_a**2 + sem_b**2)),
                    "residual_kcal": float(abfe_ddg - float(rbfe_val)),
                }
            )

    from QligFEP.gui.reports import compute_benchmark_metrics_summary

    rbfe_arr = [p["ddg_rbfe_kcal"] for p in pairs]
    abfe_arr = [p["ddg_abfe_implied_kcal"] for p in pairs]
    kpis = compute_benchmark_metrics_summary(rbfe_arr, abfe_arr)
    return {
        "n_edges": len(pairs),
        "pairs": pairs,
        "kpis": kpis,
        "source": "benchmark_metrics" if upstream_res is not None else "fallback",
    }


def build_abfe_vs_rbfe_figure(
    comparison: Optional[Mapping[str, Any]],
    *,
    theme: str = "light",
) -> go.Figure:
    """Build Plotly scatter comparing implied ``ddG_ABFE`` vs companion QligFEP RBFE ``ddG``."""
    go, _, _ = _import_plotly()
    tok = _theme_tokens(theme)
    pairs = list((comparison or {}).get("pairs") or [])
    fig = go.Figure()
    if not pairs:
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Load a batch + companion QligFEP project and click Compare vs QligFEP.",
            showarrow=False,
            font={"color": tok["muted_color"], "size": 12},
        )
        return _apply_md3_layout(
            fig,
            theme=theme,
            title="Implied \u0394\u0394G (Q-ABFE) vs RBFE (QligFEP)",
            xaxis_title="QligFEP RBFE \u0394\u0394G (kcal/mol)",
            yaxis_title="Implied Q-ABFE \u0394\u0394G (kcal/mol)",
            height=360,
        )

    xs = [float(p["ddg_rbfe_kcal"]) for p in pairs]
    ys = [float(p["ddg_abfe_implied_kcal"]) for p in pairs]
    errs = [float(p.get("abfe_sem_kcal") or 0.0) for p in pairs]
    lo = min(xs + ys) - 0.8
    hi = max(xs + ys) + 0.8

    fig.add_trace(
        go.Scatter(
            x=[lo, hi, hi, lo, lo],
            y=[lo - 1.0, hi - 1.0, hi + 1.0, lo + 1.0, lo - 1.0],
            fill="toself",
            fillcolor="rgba(140, 151, 169, 0.16)",
            line={"width": 0},
            name="\u00b11 kcal/mol",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line={"color": tok["muted_color"], "dash": "dash", "width": 1.2},
            name="y = x",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            name="Edges",
            error_y={"type": "data", "array": errs, "visible": True, "thickness": 1},
            marker={"size": 10, "color": tok["accent_color"]},
            text=[p["edge"] for p in pairs],
            hovertemplate="%{text}<br>RBFE: %{x:+.2f}<br>ABFE implied: %{y:+.2f} kcal/mol<extra></extra>",
        )
    )
    return _apply_md3_layout(
        fig,
        theme=theme,
        title="Implied \u0394\u0394G (Q-ABFE) vs RBFE (QligFEP)",
        xaxis_title="QligFEP RBFE \u0394\u0394G (kcal/mol)",
        yaxis_title="Implied Q-ABFE \u0394\u0394G (kcal/mol)",
        height=360,
    )


__all__ = [
    "GRADE_COLORS",
    "GRADE_SYMBOLS",
    "QABFE_FORCE_FIELD",
    "QABFE_FORCE_FIELDS",
    "build_abfe_vs_rbfe_figure",
    "build_batch_correlation_figure",
    "build_batch_dg_bar_figure",
    "build_boresch_diagnostics_figure",
    "build_cycle_component_table",
    "build_cycle_waterfall_figure",
    "build_mbar_overlap_figure",
    "build_qabfe_config",
    "build_qabfe_resubmit_plan",
    "build_stage_convergence_figure",
    "compare_qabfe_vs_qligfep",
    "compute_qabfe_batch_summary_stats",
    "compute_run_min_overlap",
    "export_qabfe_batch_bundle",
    "export_qabfe_cluster_bundle",
    "find_low_adjacent_overlaps",
    "format_qabfe_status_reason",
    "get_qabfe_forcefield_options",
    "load_qabfe_batch",
    "load_qabfe_project",
    "load_qabfe_run",
    "preview_boresch_anchors",
    "qabfe_target_flags",
]
