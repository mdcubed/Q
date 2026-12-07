"""Q-ABFE Dash tab — Setup (Mode A) and Results on shared v3 template (Batch & Single Run).

Results view uses the shared method-agnostic ``results_layout.py`` builders:
- Batch (``targets > 1``): summary strip + 55%/45% split ΔG_bind bar chart & AG Grid table +
  experimental correlation card + slide-over Detail Drawer (lazy Cycle, Overlap, Convergence,
  Boresch tabs) + Resubmission dialog. Auto-selects first valid target on load so zero empty axes render.
- Single Run (``targets <= 1``): summary strip + main-area ``Cycle | Overlap | Convergence | Boresch``
  tabs directly under the strip with zero empty axes.
"""

import json
import math
import shlex
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .. import get_dash_modules
from ..components.convergence_plots import (
    evaluate_prepare_checklist,
    render_prepare_checklist,
)
from ..components.corr_plot import format_kpi_cards
from ..components.graph_view import QFEP_GRAPH_CONFIG
from ..services.option_schema import get_protocol_preset_options
from ..components.home_views import (
    EXPORT_FIG_OPEN_TYPE,
    build_membrane_prep_button,
    build_setting_row,
    build_toggle_switch,
    dispatch_submission,
    get_execution_environment,
    manual_submit_commands,
    normalize_mode,
    render_dispatch_result,
    status_pill,
    toggle_is_on,
)
from ..components.hints import with_hint
from ..components.icons import icon_button
from ..help_text import hint_text
from ..components.mol_viewer import build_mol_viewer_component, build_mol_viewer_spec
from ..components.results_layout import (
    build_correlation_card,
    build_detail_drawer,
    build_empty_state,
    build_resubmission_dialog,
    build_split_primary_table,
    build_status_filter_options,
    build_summary_count_children,
    build_summary_stat_nodes,
    build_summary_strip,
)
from ..components.setup_layout import (
    build_asrun_header,
    build_folded_group,
    build_provenance_row,
    build_review_write_card,
    build_run_record_card,
    build_setup_shell,
    build_setup_step,
    build_viewer_placeholder,
)
from ..reports import export_benchmark_csv, generate_qabfe_report
from ..services.provenance import has_existing_run_or_manifest, load_setup_provenance
from ..services.qabfe_service import (
    GRADE_COLORS,
    GRADE_SYMBOLS,
    QABFE_FORCE_FIELD,
    QABFE_FORCE_FIELDS,
    build_abfe_vs_rbfe_figure,
    build_batch_correlation_figure,
    build_batch_dg_bar_figure,
    build_boresch_diagnostics_figure,
    build_cycle_component_table,
    build_cycle_waterfall_figure,
    build_mbar_overlap_figure,
    build_qabfe_resubmit_plan,
    build_stage_convergence_figure,
    compare_qabfe_vs_qligfep,
    compute_qabfe_batch_summary_stats,
    compute_run_min_overlap,
    export_qabfe_batch_bundle,
    export_qabfe_cluster_bundle,
    format_qabfe_status_reason,
    get_qabfe_forcefield_options,
    load_qabfe_batch,
    load_qabfe_run,
    preview_boresch_anchors,
    qabfe_target_flags,
)
from ..tabs.cluster_tab import get_all_profiles

try:
    import dash_ag_grid as dag
except ImportError:
    dag = None

SELECTED_TARGET_STORE = "md3-selected-target-store"

QABFE_FLAG_DEFS = (
    ("missing_stages", "Missing stages"),
    ("low_overlap", "Low overlap"),
    ("collinear_risk", "Collinear risk"),
    ("high_hyst", "High hysteresis"),
    ("extend_switch", "Extend switching"),
    ("incomplete_reps", "Incomplete reps"),
    ("implausible_dg", "Implausible |dG_bind| > 20"),
    ("excluded", "Excluded"),
)


def _fmt_num(val: Optional[float], *, signed: bool = False, decimals: int = 2) -> str:
    if val is None:
        return "\u2014"
    v = float(val)
    if not math.isfinite(v):
        return "\u2014"
    fmt = "{0:." + str(decimals) + "f}"
    if signed:
        if v < 0:
            return "\u2212" + fmt.format(abs(v))
        if v > 0:
            return "+" + fmt.format(v)
        return fmt.format(0.0)
    return fmt.format(v)




def _render_boresch_preview_summary(html: Any, preview: Mapping[str, Any]) -> Any:
    eq = preview["boresch_params"]
    col = preview["collinearity_check"]
    grade = "good" if col["ok"] else "bad"
    badge_txt = (
        f"PASS (min margin {col['min_angle_margin_deg']:.1f}\u00b0)"
        if col["ok"]
        else f"COLLINEAR_RISK ({col['min_angle_margin_deg']:.1f}\u00b0)"
    )
    anchor_rows = []
    for item in [*preview["protein_anchors"], *preview["ligand_anchors"]]:
        anchor_rows.append(
            html.Li(
                f"{item['role']}: {item['resname']} {item['resseq']} {item['name']} (serial {item['serial']})"
            )
        )
    return html.Div(
        className="md3-note-rule",
        children=[
            html.Div(
                style={"display": "flex", "gap": "10px", "alignItems": "center", "flexWrap": "wrap"},
                children=[
                    _render_qc_badge(html, badge_txt, grade),
                    html.Span(
                        f"\u0394G_restr_bulk = {preview['dg_restr_on_bulk_kcal']:+.3f} kcal/mol "
                        f"(quadrature diff = {preview['numerical_abs_diff_kcal']:.4f} kcal/mol)",
                        className="md3-greek",
                    ),
                ],
            ),
            html.P(
                f"r0={eq['r0']:.2f} \u00c5 | \u03b8_A={eq['thA0_deg']:.1f}\u00b0 | "
                f"\u03b8_B={eq['thB0_deg']:.1f}\u00b0 | \u03c6=({eq['phA0_deg']:.1f}\u00b0, "
                f"{eq['phB0_deg']:.1f}\u00b0, {eq['phC0_deg']:.1f}\u00b0)",
                className="md3-caption",
            ),
            html.Ul(anchor_rows, style={"margin": "6px 0", "paddingLeft": "18px", "fontSize": "0.84rem"}),
            html.Pre(preview["q_line"], className="md3-log-pre"),
        ],
    )


def _stage_options_for_run(run_data: Mapping[str, Any]) -> Tuple[List[Dict[str, str]], Optional[str]]:
    protocol = str(run_data.get("protocol", "eq"))
    if protocol == "neq":
        legs = list((run_data.get("legs") or {}).keys())
        opts = [{"label": f"Leg: {leg}", "value": leg} for leg in legs]
        return opts, (legs[0] if legs else None)
    stages = list((run_data.get("stages") or {}).keys())
    opts = [{"label": st, "value": st} for st in stages]
    return opts, (stages[0] if stages else None)


def _resubmit_stage_choices(run_data: Mapping[str, Any]) -> List[Dict[str, str]]:
    protocol = str(run_data.get("protocol", "eq"))
    mode = str(run_data.get("mode", "abfe"))
    if protocol == "neq":
        candidates = ["water/water_coupled_eq", "water/forward", "water/reverse"]
        if mode != "hydration":
            candidates.extend(["complex/holo_eq", "complex/forward", "complex/reverse"])
    else:
        candidates = ["water/1.elec", "water/2.vdw"]
        if mode != "hydration":
            candidates.extend(["complex/1.restr", "complex/2.elec", "complex/3.vdw"])
    return [{"label": c, "value": c} for c in candidates]


def _labeled_input(
    html: Any,
    dcc: Any,
    label: str,
    comp_id: str,
    *,
    value: Any = "",
    input_type: str = "text",
    placeholder: str = "",
    hint_key: Optional[str] = None,
    disabled: bool = False,
    wrapper_id: Optional[str] = None,
    wrapper_style: Optional[Dict[str, Any]] = None,
) -> Any:
    lbl = html.Label(label, htmlFor=comp_id, style={"fontSize": "0.82rem", "fontWeight": "700"})
    if hint_key:
        lbl = with_hint(lbl, hint_key)
    wrap_kw = {}  # type: Dict[str, Any]
    if wrapper_id:
        wrap_kw["id"] = wrapper_id
    if wrapper_style is not None:
        wrap_kw["style"] = wrapper_style
    return html.Div(
        children=[
            lbl,
            dcc.Input(
                id=comp_id,
                type=input_type,
                value=value,
                placeholder=placeholder,
                disabled=disabled,
                className="md3-input",
                style={"width": "100%", "boxSizing": "border-box"},
            ),
        ],
        **wrap_kw,
    )


def _labeled_dropdown(
    html: Any,
    dcc: Any,
    label: str,
    comp_id: str,
    options: Sequence[Mapping[str, Any]],
    *,
    value: Any,
    clearable: bool = False,
    hint_key: Optional[str] = None,
    disabled: bool = False,
    wrapper_id: Optional[str] = None,
    wrapper_style: Optional[Dict[str, Any]] = None,
) -> Any:
    lbl = html.Label(label, htmlFor=comp_id, style={"fontSize": "0.82rem", "fontWeight": "700"})
    if hint_key:
        lbl = with_hint(lbl, hint_key)
    wrap_kw = {}  # type: Dict[str, Any]
    if wrapper_id:
        wrap_kw["id"] = wrapper_id
    if wrapper_style is not None:
        wrap_kw["style"] = wrapper_style
    return html.Div(
        children=[
            lbl,
            dcc.Dropdown(
                id=comp_id,
                options=list(options),
                value=value,
                clearable=clearable,
                disabled=disabled,
            ),
        ],
        **wrap_kw,
    )


def _resolve_qabfe_hmr(
    hmr_on: bool, timestep_override: Optional[str], hmr_mass_override: Any
) -> Tuple[str, float]:
    """HMR ON → ``3fs`` / ``2.5 amu`` (overridable); ``4fs`` → ``3.024 amu``; HMR OFF → ``2fs`` / ``0.0``."""
    ts = str(timestep_override or "auto")
    if ts == "auto":
        ts = "3fs" if hmr_on else "2fs"
    if ts == "4fs":
        try:
            mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 3.024
        except (TypeError, ValueError):
            mass = 3.024
        return ts, mass
    if not hmr_on and ts != "3fs":
        return ts, 0.0
    try:
        mass = float(hmr_mass_override) if hmr_mass_override not in (None, "") else 2.5
    except (TypeError, ValueError):
        mass = 2.5
    return ts, mass


def _qabfe_viewer(spec: Optional[Mapping[str, Any]], *, theme: str, nonce: Any = 0, asrun: bool = False) -> List[Any]:
    """Render 160 px sphere placeholder until protein & anchors load, or WebGL/Mol* (1-line in As-run)."""
    html = get_dash_modules()["html"]
    has_struct = bool(spec and (spec.get("pdb_path") or spec.get("pdb_text") or spec.get("protein_anchors")))
    if not has_struct:
        if asrun:
            return [html.P("Protein PDB: unknown (no 3D scene recorded)", className="md3-caption")]
        return [
            build_viewer_placeholder(
                "Load a protein to preview the sphere",
                comp_id="md3-qabfe-mol-placeholder",
            )
        ]
    if get_dash_modules().get("dash_molstar") is None:
        if asrun:
            pdb_name = Path(str(spec.get("pdb_path") or "")).name if spec else "protein.pdb"
            return [html.P(f"3D complex: {pdb_name} (3D viewer requires WebGL)", className="md3-caption")]
        return [
            html.Div(
                id="md3-qabfe-mol-webgl-fallback",
                className="md3-viewer-placeholder",
                children=[html.Span("3D view needs WebGL", className="md3-caption")],
            )
        ]
    return [
        html.Div(
            key=f"md3-qabfe-mol-{nonce or 0}",
            children=[
                build_mol_viewer_component(
                    dict(spec), theme=theme, component_id="md3-qabfe-mol-viewer", height="320px"
                )
            ],
        )
    ]


def _compute_qabfe_review_and_steps(
    *,
    ligand_path: Optional[str],
    protein_pdb: Optional[str],
    out_dir: Optional[str],
    lig_resname: Optional[str],
    center_str: Optional[str],
    sphere_radius: Any,
    mode_val: Optional[str],
    protocol_val: Optional[str],
    charge_mode: Optional[str],
    softcore: Optional[str],
    ff_val: Optional[str],
    timestep: Optional[str],
    hmr_mass: Any,
    fast_nonbond_toggle: Any,
    nb_precision: Optional[str],
    cluster_val: Optional[str],
    replicates: Any,
    temperature: Any,
    n_restr: Any,
    n_elec: Any,
    n_vdw: Any,
    prod_steps: Any,
    n_switches: Any,
    switch_steps: Any,
    setup_flags: Any,
    scratch_dir: Optional[str],
    hmr_toggle: Any,
    hmr_qatoms_toggle: Any,
    boresch_state: Optional[Mapping[str, Any]] = None,
    thermostat: Optional[str] = None,
    tau_t: Any = None,
    membrane_preset: Optional[str] = None,
    neutralize_sphere: Optional[str] = None,
    coion_env_restraint_k: Any = None,
    vdw_complex_ns: Any = None,
    hrex_toggle: Any = None,
    hrex_stages: Any = None,
    gcmc_toggle: Any = None,
    gcmc_radius: Any = None,
    gcmc_ghost_waters: Any = None,
) -> Dict[str, Any]:
    lig_clean = str(ligand_path or "").strip()
    prot_clean = str(protein_pdb or "").strip()
    out_clean = str(out_dir or "qabfe_run").strip() or "qabfe_run"
    mode_clean = str(mode_val or "abfe").lower()
    proto_clean = str(protocol_val or "eq").lower()
    ff_clean = str(ff_val or QABFE_FORCE_FIELD)
    cluster_clean = str(cluster_val or "ILF")
    rep_val = int(replicates or 5)
    temp_val = float(temperature or 298.15)
    radius_val = float(sphere_radius or 25.0)
    hmr_on = toggle_is_on(hmr_toggle)
    ts_val, mass_val = _resolve_qabfe_hmr(hmr_on, timestep, hmr_mass)
    flags = set(setup_flags or [])

    issues = []  # type: List[Dict[str, str]]
    if not lig_clean:
        issues.append({"message": "Ligand structure (.sdf / .pdb) is required", "target_id": "md3-qabfe-ligand-path"})
    elif not Path(lig_clean).exists() and "dry_run" not in flags:
        issues.append({"message": f"Ligand file not found: {lig_clean}", "target_id": "md3-qabfe-ligand-path"})
    if mode_clean == "abfe":
        if not prot_clean:
            issues.append({"message": "Protein Complex PDB is required for ABFE", "target_id": "md3-qabfe-protein-pdb"})
        elif not Path(prot_clean).exists() and "dry_run" not in flags:
            issues.append({"message": f"Protein PDB not found: {prot_clean}", "target_id": "md3-qabfe-protein-pdb"})
    center_parts: Optional[List[str]] = None
    if center_str and str(center_str).strip():
        parts = str(center_str).replace(",", " ").split()
        try:
            if len(parts) != 3 or any(not math.isfinite(float(p)) for p in parts):
                raise ValueError("invalid")
            center_parts = [f"{float(p):g}" for p in parts]
        except ValueError:
            issues.append({"message": "Sphere center must be 3 numbers (X Y Z)", "target_id": "md3-qabfe-center"})
    if hmr_on and mass_val <= 0:
        issues.append({"message": "HMR mass must be positive when HMR is enabled", "target_id": "md3-qabfe-hmr-mass"})
    if ts_val == "4fs" and not toggle_is_on(hmr_qatoms_toggle):
        issues.append(
            {
                "message": "4 fs timestep requires HMR on Q-atoms (--hmr-qatoms)",
                "target_id": "md3-qabfe-hmr-qatoms-toggle",
            }
        )

    coion_k_val: float = 0.0
    if coion_env_restraint_k not in (None, ""):
        try:
            coion_k_val = float(coion_env_restraint_k)
            if not math.isfinite(coion_k_val) or coion_k_val < 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "Co-ion env restraint k must be >= 0", "target_id": "md3-qabfe-coion-env-restraint-k"})
            coion_k_val = 0.0

    vdw_ns_val: Optional[float] = None
    if vdw_complex_ns not in (None, ""):
        try:
            vdw_ns_val = float(vdw_complex_ns)
            if not math.isfinite(vdw_ns_val) or vdw_ns_val <= 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "complex/3.vdw duration (ns) must be > 0", "target_id": "md3-qabfe-vdw-complex-ns"})
            vdw_ns_val = None

    hrex_on = toggle_is_on(hrex_toggle)
    hrex_stage_list = (
        [tok.strip() for tok in str(hrex_stages or "").replace(",", " ").split() if tok.strip()]
        if hrex_stages
        else []
    )
    if hrex_on and not hrex_stage_list:
        hrex_stage_list = ["complex/3.vdw"]

    gcmc_on = toggle_is_on(gcmc_toggle)
    gcmc_rad_val: Optional[float] = None
    if gcmc_radius not in (None, ""):
        try:
            gcmc_rad_val = float(gcmc_radius)
            if not math.isfinite(gcmc_rad_val) or gcmc_rad_val <= 0.0:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "GCMC radius must be > 0 A", "target_id": "md3-qabfe-gcmc-radius"})
            gcmc_rad_val = None
    gcmc_ghost_val: Optional[int] = None
    if gcmc_ghost_waters not in (None, ""):
        try:
            gcmc_ghost_val = int(gcmc_ghost_waters)
            if gcmc_ghost_val < 1:
                raise ValueError("invalid")
        except (TypeError, ValueError):
            issues.append({"message": "GCMC ghost waters must be >= 1", "target_id": "md3-qabfe-gcmc-ghost-waters"})
            gcmc_ghost_val = None

    cli_tokens = [
        "qabfe",
        "--mode",
        mode_clean,
        "--protocol",
        proto_clean,
        "--ff",
        ff_clean,
        "--cluster",
        cluster_clean,
        "--replicates",
        str(rep_val),
        "--temperature",
        f"{temp_val:g}",
        "--sphere-radius",
        f"{radius_val:g}",
        "--out",
        out_clean,
    ]
    if lig_clean:
        cli_tokens.extend(["--ligand", lig_clean])
    if prot_clean and mode_clean == "abfe":
        cli_tokens.extend(["--protein", prot_clean])
    if lig_resname and str(lig_resname).strip() != "LIG":
        cli_tokens.extend(["--lig-resname", str(lig_resname).strip()])
    if center_parts is not None:
        cli_tokens.extend(["--center", *center_parts])
    cli_tokens.extend(["--timestep", ts_val])
    eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
    eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
    if eff_thermostat:
        cli_tokens.extend(["--thermostat", str(eff_thermostat)])
    if eff_tau_t is not None:
        cli_tokens.extend(["--tau-t", f"{eff_tau_t:g}"])
    if mass_val > 0.0:
        cli_tokens.extend(["--hmr-mass", f"{mass_val:g}"])
        if toggle_is_on(hmr_qatoms_toggle):
            cli_tokens.append("--hmr-qatoms")
    if toggle_is_on(fast_nonbond_toggle):
        cli_tokens.extend(["--fast-nonbond", "on"])
    if nb_precision:
        cli_tokens.extend(["--nb-precision", str(nb_precision)])
    if charge_mode and charge_mode != "auto":
        cli_tokens.extend(["--charge-mode", str(charge_mode)])
    if softcore:
        cli_tokens.extend(["--softcore-method", str(softcore)])
    if n_restr not in (None, ""):
        cli_tokens.extend(["--n-restr-windows", str(n_restr)])
    if n_elec not in (None, ""):
        cli_tokens.extend(["--n-elec-windows", str(n_elec)])
    if n_vdw not in (None, ""):
        cli_tokens.extend(["--n-vdw-windows", str(n_vdw)])
    if proto_clean == "neq":
        cli_tokens.extend(["--n-switches", str(int(n_switches or 100)), "--switch-steps", str(int(switch_steps or 250000))])
    else:
        cli_tokens.extend(["--prod-steps", str(int(prod_steps or 33333))])
    if scratch_dir and str(scratch_dir).strip():
        cli_tokens.extend(["--scratch-dir", str(scratch_dir).strip()])
    mem_clean = str(membrane_preset or "off").strip().lower()
    if mem_clean in ("auto", "on"):
        cli_tokens.extend(["--membrane", mem_clean])
    neut_clean = str(neutralize_sphere or "off").strip().lower()
    if neut_clean and neut_clean != "off":
        cli_tokens.extend(["--neutralize-sphere", neut_clean])
    if coion_k_val > 0.0:
        cli_tokens.extend(["--coion-env-restraint-k", f"{coion_k_val:g}"])
    if vdw_ns_val is not None:
        cli_tokens.extend(["--vdw-complex-ns", f"{vdw_ns_val:g}"])
    if hrex_on:
        cli_tokens.append("--hrex")
        if hrex_stage_list:
            cli_tokens.extend(["--hrex-stages", *hrex_stage_list])
    if gcmc_on:
        cli_tokens.append("--gcmc")
        if gcmc_rad_val is not None:
            cli_tokens.extend(["--gcmc-radius", f"{gcmc_rad_val:g}"])
        if gcmc_ghost_val is not None:
            cli_tokens.extend(["--gcmc-ghost-waters", str(gcmc_ghost_val)])
    if "dry_run" in flags:
        cli_tokens.append("--dry-run")
    if "skip_pb" in flags:
        cli_tokens.append("--skip-pb")
    if "smoke" in flags:
        cli_tokens.append("--smoke")

    lig_lbl = Path(lig_clean).name if lig_clean else ""
    prot_lbl = Path(prot_clean).name if prot_clean else ("Not used" if mode_clean == "hydration" else "")
    if lig_clean or prot_clean:
        inputs_sum = f"{lig_lbl or 'No ligand'} \u00b7 {prot_lbl or 'No protein'} \u00b7 R={radius_val:g} \u00c5"
    else:
        inputs_sum = ""
    if boresch_state and boresch_state.get("collinearity_check"):
        col_ok = bool((boresch_state.get("collinearity_check") or {}).get("ok"))
        boresch_sum = "Anchors OK (6 atoms)" if col_ok else "COLLINEAR_RISK detected"
    elif mode_clean == "hydration":
        boresch_sum = "Skipped (hydration)"
    else:
        boresch_sum = ""

    calc_lbl = "Hydration" if mode_clean == "hydration" else "ABFE"
    proto_lbl = "NEQ" if proto_clean == "neq" else "EQ"
    hmr_lbl = f"{ts_val} HMR" if hmr_on else ts_val
    sim_sum = f"{calc_lbl} \u00b7 {proto_lbl} \u00b7 {ff_clean} \u00b7 {rep_val} reps \u00b7 {temp_val:g} K"
    cluster_sum = f"{cluster_clean} \u00b7 {out_clean}"
    subtitle = f"Q-ABFE \u00b7 {calc_lbl} \u00b7 {proto_lbl}"

    review_rows = [
        ("Calculation", f"{calc_lbl} ({proto_lbl})"),
        ("Ligand", lig_lbl),
        ("Force Field", f"{ff_clean} \u00b7 {hmr_lbl}"),
        ("Sampling", f"{rep_val} reps \u00b7 {temp_val:g} K"),
        ("Cluster", cluster_clean),
        ("Output", out_clean),
    ]
    return {
        "subtitle": subtitle,
        "step_summaries": {
            "inputs": inputs_sum,
            "boresch": boresch_sum,
            "sim": sim_sum,
            "cluster": cluster_sum,
        },
        "review_rows": review_rows,
        "issues": issues,
        "cli_command": " ".join(shlex.quote(tok) for tok in cli_tokens),
    }


def _render_qabfe_postwrite(html: Any, files: Sequence[str], bundle_dir: str) -> List[Any]:
    cmds = manual_submit_commands(bundle_dir or "qabfe_run")
    nodes = []  # type: List[Any]
    if files:
        nodes.append(
            html.Div(
                className="md3-review-files",
                children=[html.Code(str(f)) for f in files],
            )
        )
    nodes.append(
        html.Details(
            className="md3-folded-group",
            children=[
                html.Summary("Submit commands", className="md3-folded-summary"),
                html.Div(
                    style={"position": "relative", "marginTop": "6px"},
                    children=[
                        html.Pre(
                            "\n".join(str(c) for c in cmds),
                            id="md3-qabfe-submit-cmds-pre",
                            className="md3-copy-block",
                        ),
                    ],
                ),
            ],
        )
    )
    return nodes


def _qabfe_prov_val(prov: Optional[Mapping[str, Any]], key: str, default: Any) -> Any:
    entry = (prov or {}).get(key)
    if not isinstance(entry, Mapping):
        return default
    if entry.get("mixed") or entry.get("source") == "unknown" or entry.get("value") in (None, ""):
        return default
    return entry.get("value")


def _build_qabfe_asrun(
    html: Any,
    dcc: Any,
    *,
    theme: str = "light",
    project_dir: str,
    provenance: Mapping[str, Any],
) -> List[Any]:
    """Build Q-ABFE As-run read-only Setup strictly from provenance (§2.1–2.3)."""
    fields = dict(provenance.get("fields") or {})
    meta = provenance.get("_meta") or {}
    if project_dir:
        qproj_path = Path(project_dir) / "qfep_project.json"
        if qproj_path.is_file():
            try:
                qproj_raw = json.loads(qproj_path.read_text(encoding="utf-8", errors="ignore"))
            except (OSError, ValueError, TypeError):
                qproj_raw = {}
            if isinstance(qproj_raw, Mapping):
                sp = qproj_raw.get("setup_params") if isinstance(qproj_raw.get("setup_params"), Mapping) else {}
                for pk in (
                    "neutralize_sphere",
                    "membrane_preset",
                    "coion_env_restraint_k",
                    "vdw_complex_ns",
                    "hrex",
                    "hrex_stages",
                    "gcmc",
                    "gcmc_radius_A",
                    "gcmc_ghost_waters",
                ):
                    if pk not in fields:
                        val = sp.get(pk) if pk in sp and sp.get(pk) not in (None, "") else qproj_raw.get(pk)
                        if val not in (None, ""):
                            fields[pk] = {"value": val, "source": "recorded", "origin": "qfep_project.json"}
    targets = list(meta.get("targets") or [])

    mode_v = (fields.get("mode") or {}).get("value")
    proto_v = (fields.get("protocol") or {}).get("value")
    ff_v = (fields.get("force_field") or {}).get("value")
    rep_v = (fields.get("replicates") or {}).get("value")
    temp_v = (fields.get("temperature") or {}).get("value")
    rad_v = (fields.get("sphere_radius") or {}).get("value")
    cl_v = (fields.get("cluster") or {}).get("value")

    s1_parts = [str(x) for x in ("{0} target(s)".format(len(targets)) if targets else None, "{0} \u00c5".format(rad_v) if rad_v is not None else None) if x]
    s1_sum = " \u00b7 ".join(s1_parts)
    bor_v = (fields.get("boresch_anchors") or {}).get("value")
    s2_sum = "Boresch anchors recorded" if bor_v else ""
    s3_parts = [
        str(x)
        for x in (
            mode_v,
            proto_v,
            ff_v,
            "{0} reps".format(rep_v) if rep_v is not None else None,
            "{0} K".format(temp_v) if temp_v is not None else None,
        )
        if x
    ]
    s3_sum = " \u00b7 ".join(s3_parts)
    s4_sum = " \u00b7 ".join([str(x) for x in (cl_v, Path(project_dir).name if project_dir else None) if x])

    header_bar = build_asrun_header(
        "qabfe",
        setup_date=meta.get("setup_date"),
        duplicate_btn_id="qabfe-duplicate-new-btn",
    )

    t_chips = [html.Span(t, className="md3-file-chip") for t in targets] if len(targets) > 1 else []
    step_inputs = build_setup_step(
        "qabfe-step-inputs",
        1,
        "Ligand, protein and sphere",
        s1_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Targets", fields.get("n_targets")),
                    build_provenance_row("Ligand Structure", fields.get("ligand_path"), hint_key="qabfe.setup.ligand"),
                    build_provenance_row("Protein Complex PDB", fields.get("protein_pdb"), hint_key="qabfe.setup.protein"),
                    build_provenance_row("Ligand Resname", fields.get("lig_resname"), hint_key="qabfe.setup.resname"),
                    build_provenance_row("Sphere Center", fields.get("center"), hint_key="qabfe.setup.center"),
                    build_provenance_row("Sphere Radius", fields.get("sphere_radius"), unit="\u00c5", hint_key="qabfe.setup.radius"),
                ],
            ),
            *( [html.Div(className="md3-files-list", children=t_chips)] if t_chips else [] ),
            html.Div(
                style={"marginTop": "8px"},
                children=_qabfe_viewer(
                    {"pdb_path": (fields.get("protein_pdb") or {}).get("value")} if (fields.get("protein_pdb") or {}).get("value") else None,
                    theme=theme,
                    asrun=True,
                ),
            ),
        ],
        open_=True,
        completed=bool(targets),
        summary_id="qabfe-step-inputs-summary",
        hint_key="qabfe.setup.step_inputs",
    )

    step_boresch = build_setup_step(
        "qabfe-step-boresch",
        2,
        "Boresch anchors",
        s2_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Boresch params", fields.get("boresch_anchors"), hint_key="qabfe.setup.preview_anchors"),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-boresch-summary",
        hint_key="qabfe.setup.step_boresch",
    )

    step_sim = build_setup_step(
        "qabfe-step-sim",
        3,
        "Simulation",
        s3_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Calculation", fields.get("mode"), hint_key="qabfe.setup.calc_mode"),
                    build_provenance_row("Protocol", fields.get("protocol"), hint_key="qabfe.setup.protocol"),
                    build_provenance_row("Force Field", fields.get("force_field"), hint_key="qabfe.setup.forcefield"),
                    build_provenance_row("Replicates", fields.get("replicates"), hint_key="qabfe.setup.replicates"),
                    build_provenance_row("Temperature", fields.get("temperature"), unit="K", hint_key="qabfe.setup.temperature"),
                    build_provenance_row("Charge Mode", fields.get("charge_mode")),
                    build_provenance_row("Softcore", fields.get("softcore_method")),
                    build_provenance_row("Timestep", fields.get("timestep")),
                    build_provenance_row("HMR Mass", fields.get("hmr_mass"), unit="amu", hint_key="qabfe.setup.hmr"),
                    build_provenance_row("HMR Q-atoms", fields.get("hmr_qatoms"), hint_key="qabfe.setup.hmr_qatoms"),
                    build_provenance_row("Fast Nonbonded", fields.get("fast_nonbond"), hint_key="qabfe.setup.fast_nonbond"),
                    build_provenance_row("Compact Outputs", fields.get("compact_outputs"), hint_key="qabfe.setup.compact"),
                    build_provenance_row("Scratch Dir", fields.get("scratch_dir"), hint_key="qabfe.setup.scratch"),
                    build_provenance_row("Membrane Preset", fields.get("membrane_preset")),
                    build_provenance_row("Sphere Neutralization", fields.get("neutralize_sphere")),
                    build_provenance_row("Co-ion Env Restraint k", fields.get("coion_env_restraint_k")),
                    build_provenance_row("complex/3.vdw Length", fields.get("vdw_complex_ns"), unit="ns"),
                    build_provenance_row("HREX", fields.get("hrex")),
                    build_provenance_row("HREX Stages", fields.get("hrex_stages")),
                    build_provenance_row("Active-Site GCMC", fields.get("gcmc")),
                    build_provenance_row("GCMC Radius", fields.get("gcmc_radius_A"), unit="\u00c5"),
                    build_provenance_row("GCMC Ghost Waters", fields.get("gcmc_ghost_waters")),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-sim-summary",
        hint_key="qabfe.setup.step_sim",
    )

    out_entry = {"value": project_dir, "source": "recorded" if (fields.get("cluster") or {}).get("source") == "recorded" else "inferred", "origin": "workspace"}
    step_cluster = build_setup_step(
        "qabfe-step-cluster",
        4,
        "Cluster & output",
        s4_sum,
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_provenance_row("Cluster Profile", fields.get("cluster"), hint_key="qabfe.setup.cluster"),
                    build_provenance_row("Output Directory", out_entry, hint_key="qabfe.setup.out_dir"),
                ],
            )
        ],
        open_=True,
        summary_id="qabfe-step-cluster-summary",
        hint_key="qabfe.setup.step_cluster",
    )

    review_rows = [
        ("Calculation", str(mode_v or "Unknown")),
        ("Protocol", str(proto_v or "Unknown")),
        ("Force Field", str(ff_v or "Unknown")),
        ("Sampling", "{0} reps \u00b7 {1} K".format(rep_v or "?", temp_v or "?")),
        ("Cluster", str(cl_v or "Unknown")),
    ]
    cli_cmds = list(meta.get("cli_commands") or [])
    run_card = build_run_record_card(
        "md3-qabfe",
        subtitle="Q-ABFE \u00b7 As run",
        summary_rows=review_rows,
        cli_command="\n".join(cli_cmds),
        cli_reconstructed=bool(meta.get("cli_reconstructed")),
        files_present=list(meta.get("files_present") or []),
        qfep_version=meta.get("qfep_version"),
        setup_date=meta.get("setup_date"),
    )
    return [
        header_bar,
        build_setup_shell(
            [step_inputs, step_boresch, step_sim, step_cluster],
            run_card,
            shell_id="qabfe-setup-shell",
        ),
    ]


def _build_qabfe_setup_children(
    html: Any,
    dcc: Any,
    *,
    theme: str,
    user_path: Optional[Union[Path, str]],
    env: Mapping[str, Any],
    prefill: Optional[Mapping[str, Any]] = None,
    copy_dir: Optional[str] = None,
) -> List[Any]:
    profiles = get_all_profiles(user_path=user_path)
    cluster_options = [{"label": name, "value": name} for name in sorted(profiles)]
    default_cluster = "ILF" if "ILF" in profiles else next(iter(profiles), "ILF")
    default_compact = bool((profiles.get(default_cluster) or {}).get("COMPACT_OUTPUTS", True))

    pf = prefill or {}
    pf_lig = str(_qabfe_prov_val(pf, "ligand_path", "") or "")
    pf_prot = str(_qabfe_prov_val(pf, "protein_pdb", "") or "")
    pf_resname = str(_qabfe_prov_val(pf, "lig_resname", "LIG") or "LIG")
    pf_rad = float(_qabfe_prov_val(pf, "sphere_radius", 25.0))
    pf_mode = str(_qabfe_prov_val(pf, "mode", "abfe") or "abfe").lower()
    if pf_mode not in ("abfe", "hydration"):
        pf_mode = "abfe"
    pf_proto = str(_qabfe_prov_val(pf, "protocol", "eq") or "eq").lower()
    if pf_proto not in ("eq", "neq"):
        pf_proto = "eq"
    pf_ff = str(_qabfe_prov_val(pf, "force_field", QABFE_FORCE_FIELD) or QABFE_FORCE_FIELD)
    if pf_ff not in QABFE_FORCE_FIELDS:
        pf_ff = QABFE_FORCE_FIELD
    pf_cl = str(_qabfe_prov_val(pf, "cluster", default_cluster) or default_cluster)
    if pf_cl not in profiles:
        pf_cl = default_cluster
    pf_rep = int(_qabfe_prov_val(pf, "replicates", 5))
    pf_temp = float(_qabfe_prov_val(pf, "temperature", 298.15))
    pf_charge = str(_qabfe_prov_val(pf, "charge_mode", "auto") or "auto")
    pf_sc = str(_qabfe_prov_val(pf, "softcore_method", "beutler") or "beutler")
    pf_ts = str(_qabfe_prov_val(pf, "timestep", "auto") or "auto")
    if pf_ts not in ("auto", "1fs", "2fs", "3fs", "4fs"):
        pf_ts = "auto"
    pf_thermostat = str(_qabfe_prov_val(pf, "thermostat", "csvr") or "csvr")
    if pf_thermostat not in ("berendsen", "csvr"):
        pf_thermostat = "csvr"
    pf_tau_t = _qabfe_prov_val(pf, "tau_t", None)
    pf_hmr = _qabfe_prov_val(pf, "hmr_mass", "")
    pf_hmr_on = bool(pf_hmr) if pf else False
    pf_hmr_q = bool(_qabfe_prov_val(pf, "hmr_qatoms", pf_ts == "4fs")) if pf else (pf_ts == "4fs")
    if pf_ts == "auto":
        pf_ts = "3fs" if pf_hmr_on else "2fs"
    pf_fast = bool(_qabfe_prov_val(pf, "fast_nonbond", True)) if pf else True
    pf_comp = bool(_qabfe_prov_val(pf, "compact_outputs", default_compact)) if pf else default_compact
    pf_scratch = str(_qabfe_prov_val(pf, "scratch_dir", "") or "")
    pf_out = str(copy_dir or "qabfe_run")
    pf_ctr_raw = _qabfe_prov_val(pf, "center", None)
    pf_ctr_str = " ".join(str(x) for x in pf_ctr_raw) if isinstance(pf_ctr_raw, (list, tuple)) else ""
    pf_mem = str(_qabfe_prov_val(pf, "membrane_preset", "off") or "off")
    if pf_mem not in ("auto", "on", "off"):
        pf_mem = "off"
    pf_neut = str(_qabfe_prov_val(pf, "neutralize_sphere", "off") or "off")
    if pf_neut not in ("boundary_titrate", "counterions", "off"):
        pf_neut = "off"
    pf_coion_k = _qabfe_prov_val(pf, "coion_env_restraint_k", "")
    if pf_coion_k in (0, 0.0):
        pf_coion_k = ""
    pf_vdw_ns = _qabfe_prov_val(pf, "vdw_complex_ns", "")
    pf_hrex = bool(_qabfe_prov_val(pf, "hrex", False))
    raw_pf_hrex_st = _qabfe_prov_val(pf, "hrex_stages", "")
    pf_hrex_stages = (
        " ".join(str(x) for x in raw_pf_hrex_st)
        if isinstance(raw_pf_hrex_st, (list, tuple))
        else str(raw_pf_hrex_st or "")
    )
    pf_gcmc = bool(_qabfe_prov_val(pf, "gcmc", False))
    pf_gcmc_rad = _qabfe_prov_val(pf, "gcmc_radius_A", "")
    pf_gcmc_ghost = _qabfe_prov_val(pf, "gcmc_ghost_waters", "")

    initial_review = _compute_qabfe_review_and_steps(
        ligand_path=pf_lig,
        protein_pdb=pf_prot,
        out_dir=pf_out,
        lig_resname=pf_resname,
        center_str=pf_ctr_str,
        sphere_radius=pf_rad,
        mode_val=pf_mode,
        protocol_val=pf_proto,
        charge_mode=pf_charge,
        softcore=pf_sc,
        ff_val=pf_ff,
        timestep=pf_ts,
        hmr_mass=pf_hmr,
        fast_nonbond_toggle=["on"] if pf_fast else [],
        nb_precision="double",
        cluster_val=pf_cl,
        replicates=pf_rep,
        temperature=pf_temp,
        n_restr="",
        n_elec="",
        n_vdw="",
        prod_steps=33333,
        n_switches=100,
        switch_steps=250000,
        setup_flags=[],
        scratch_dir=pf_scratch,
        hmr_toggle=["on"] if pf_hmr_on else [],
        hmr_qatoms_toggle=["on"] if pf_hmr_q else [],
        boresch_state={},
        thermostat=pf_thermostat,
        tau_t=pf_tau_t,
        membrane_preset=pf_mem,
        neutralize_sphere=pf_neut,
        coion_env_restraint_k=pf_coion_k,
        vdw_complex_ns=pf_vdw_ns,
        hrex_toggle=["on"] if pf_hrex else [],
        hrex_stages=pf_hrex_stages,
        gcmc_toggle=["on"] if pf_gcmc else [],
        gcmc_radius=pf_gcmc_rad,
        gcmc_ghost_waters=pf_gcmc_ghost,
    )
    sums = initial_review["step_summaries"]

    step_inputs = build_setup_step(
        "qabfe-step-inputs",
        1,
        "Ligand, protein and sphere",
        sums["inputs"],
        [
            html.Div(
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "alignItems": "center", "marginBottom": "10px"},
                children=[
                    with_hint(
                        dcc.RadioItems(
                            id="md3-qabfe-setup-mode",
                            className="md3-segmented",
                            options=[
                                {"label": "Single Ligand", "value": "single"},
                                {"label": "Multi-Ligand Batch (SDF)", "value": "batch"},
                            ],
                            value="single",
                        ),
                        "qabfe.setup.batch_mode",
                    ),
                    build_membrane_prep_button("qabfe"),
                ],
            ),
            html.Div(
                id="md3-qabfe-batch-panel",
                className="md3-card-section",
                style={"display": "none", "marginBottom": "12px"},
                children=[
                    html.Div(
                        className="md3-form-grid",
                        children=[
                            _labeled_input(
                                html,
                                dcc,
                                "Multi-Ligand SDF / Directory",
                                "md3-qabfe-batch-sdf",
                                placeholder="/path/to/ligands.sdf",
                                hint_key="qabfe.setup.batch_sdf",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Experimental dG Property Key",
                                "md3-qabfe-exp-key",
                                value="r_exp_dg",
                                hint_key="qabfe.setup.exp_key",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Parallel qparams Workers",
                                "md3-qabfe-batch-workers",
                                value=4,
                                input_type="number",
                                hint_key="qabfe.setup.batch_workers",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(
                className="md3-form-grid",
                children=[
                    _labeled_input(
                        html,
                        dcc,
                        "Ligand Structure (.sdf / .pdb)",
                        "md3-qabfe-ligand-path",
                        value=pf_lig,
                        placeholder="Ligand (.sdf / .pdb)",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Protein Complex PDB (abfe)",
                        "md3-qabfe-protein-pdb",
                        value=pf_prot,
                        placeholder="Protein PDB",
                    ),
                    _labeled_input(html, dcc, "Ligand Resname", "md3-qabfe-lig-resname", value=pf_resname),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Center X Y Z",
                        "md3-qabfe-center",
                        value=pf_ctr_str,
                        placeholder="auto (ligand COM)",
                    ),
                    _labeled_input(
                        html,
                        dcc,
                        "Sphere Radius (\u00c5)",
                        "md3-qabfe-sphere-radius",
                        value=pf_rad,
                        input_type="number",
                    ),
                ],
            ),
            html.Div(
                style={"marginTop": "12px"},
                children=[
                    build_folded_group(
                        "Optional input files",
                        [
                            html.Div(
                                className="md3-form-grid",
                                children=[
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Ligand PDB",
                                        "md3-qabfe-ligand-pdb",
                                        placeholder="auto <ligand>.pdb",
                                    ),
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Ligand .lib",
                                        "md3-qabfe-ligand-lib",
                                        placeholder="auto <ligand>.lib",
                                    ),
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Ligand .prm",
                                        "md3-qabfe-ligand-prm",
                                        placeholder="auto <ligand>.prm",
                                    ),
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Water Sphere PDB",
                                        "md3-qabfe-water-pdb",
                                        placeholder="optional water.pdb",
                                    ),
                                    _labeled_input(
                                        html,
                                        dcc,
                                        "Trajectory (.dcd/.pdb)",
                                        "md3-qabfe-trajectory-path",
                                        placeholder="optional anchor traj",
                                    ),
                                    _labeled_input(html, dcc, "Cysbond Spec", "md3-qabfe-cysbond", value="auto"),
                                ],
                            )
                        ],
                        open_=False,
                        group_id="qabfe-optional-files-group",
                    )
                ],
            ),
            html.Details(
                className="md3-folded-group",
                open=False,
                children=[
                    with_hint(
                        html.Summary("Stage 1 Prepare checklist", className="md3-folded-summary"),
                        "setup.prepare_checklist",
                    ),
                    render_prepare_checklist(
                        evaluate_prepare_checklist(
                            "qabfe",
                            {
                                "setup_mode": "single",
                                "ligand_path": pf_lig,
                                "protein_pdb": pf_prot,
                                "lig_resname": pf_resname,
                                "mode": pf_mode,
                                "sphere_radius": pf_rad,
                                "boundary_mode": "sphere",
                                "gcmc": pf_gcmc,
                                "timestep": pf_ts,
                                "hmr_qatoms": pf_hmr_q,
                                "cluster": pf_cl,
                            },
                        ),
                        comp_id="md3-qabfe-prepare-checklist",
                        html=html,
                    ),
                ],
            ),
        ],
        open_=True,
        summary_id="qabfe-step-inputs-summary",
        hint_key="qabfe.setup.step_inputs",
    )

    step_boresch = build_setup_step(
        "qabfe-step-boresch",
        2,
        "Boresch anchors",
        sums["boresch"],
        [
            html.Div(
                className="md3-viewer-header",
                children=[
                    html.Span("3D Boresch Anchor Preview", className="md3-field-label"),
                    html.Div(
                        style={"display": "flex", "gap": "8px", "alignItems": "center"},
                        children=[
                            with_hint(
                                html.Button(
                                    "Preview Anchors",
                                    id="md3-qabfe-preview-anchors-btn",
                                    n_clicks=0,
                                    className="md3-btn-secondary",
                                ),
                                "qabfe.setup.preview_anchors",
                            ),
                            with_hint(
                                html.Button(
                                    "\u21ba Reset 3D View",
                                    id="md3-qabfe-mol-reset-btn",
                                    n_clicks=0,
                                    className="md3-reset-btn",
                                ),
                                "qabfe.setup.reset_3d",
                            ),
                        ],
                    ),
                ],
            ),
            html.Div(id="md3-qabfe-mol-container", children=_qabfe_viewer(None, theme=theme)),
            html.Div(
                id="md3-qabfe-boresch-preview-summary",
                style={"marginTop": "8px"},
                children=[],
            ),
        ],
        open_=False,
        summary_id="qabfe-step-boresch-summary",
        hint_key="qabfe.setup.step_boresch",
    )

    step_sim = build_setup_step(
        "qabfe-step-sim",
        3,
        "Simulation",
        sums["sim"],
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_setting_row(
                        "Protocol Preset",
                        "Validated or experimental preset across timestep, HMR, and sphere settings.",
                        dcc.Dropdown(
                            id="md3-qabfe-preset",
                            options=[{"label": "Custom (manual)", "value": "custom"}]
                            + get_protocol_preset_options("qabfe"),
                            value="custom",
                            clearable=False,
                            searchable=False,
                        ),
                        hint_key="qabfe.setup.preset",
                    ),
                    build_setting_row(
                        "Calculation",
                        "Binding (complex + water) or hydration only.",
                        dcc.Dropdown(
                            id="md3-qabfe-mode",
                            options=[
                                {"label": "ABFE (complex + water)", "value": "abfe"},
                                {"label": "Hydration (water)", "value": "hydration"},
                            ],
                            value=pf_mode,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.calc_mode",
                    ),
                    build_setting_row(
                        "Protocol",
                        "Equilibrium MBAR/BAR or NEQ Crooks switching.",
                        dcc.Dropdown(
                            id="md3-qabfe-protocol",
                            options=[
                                {"label": "EQ \u2014 MBAR/BAR", "value": "eq"},
                                {"label": "NEQ \u2014 TI Crooks", "value": "neq"},
                            ],
                            value=pf_proto,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.protocol",
                    ),
                    build_setting_row(
                        "Force Field",
                        "Protein and ligand force field family.",
                        dcc.Dropdown(
                            id="md3-qabfe-ff",
                            options=get_qabfe_forcefield_options(),
                            value=pf_ff,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.forcefield",
                    ),
                    build_setting_row(
                        "Replicates",
                        "Independent seeds per stage.",
                        dcc.Input(
                            id="md3-qabfe-replicates",
                            type="number",
                            value=pf_rep,
                            min=1,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qabfe.setup.replicates",
                    ),
                    build_setting_row(
                        "Temperature (K)",
                        "Simulation temperature in Kelvin.",
                        dcc.Input(
                            id="md3-qabfe-temperature",
                            type="number",
                            value=pf_temp,
                            className="md3-input",
                            style={"width": "90px"},
                        ),
                        hint_key="qabfe.setup.temperature",
                    ),
                    build_setting_row(
                        "Timestep & HMR",
                        "Unified timestep and HMR preset (4 fs auto-enables Q-atom HMR + CSVR).",
                        dcc.Dropdown(
                            id="md3-qabfe-timestep",
                            options=[
                                {"label": "1.0 fs", "value": "1fs"},
                                {"label": "2.0 fs (qualified default)", "value": "2fs"},
                                {"label": "3.0 fs HMR (experimental / unqualified)", "value": "3fs"},
                                {"label": "4.0 fs HMR (experimental / unqualified \u2014 CSVR)", "value": "4fs"},
                            ],
                            value=pf_ts,
                            clearable=False,
                        ),
                        hint_key="qabfe.setup.timestep",
                    ),
                    build_setting_row(
                        "HMR on Q-atoms",
                        "Also repartition perturbed ligand hydrogens (required for 4 fs).",
                        build_toggle_switch("md3-qabfe-hmr-qatoms-toggle", value=pf_hmr_q),
                        hint_key="qabfe.setup.hmr_qatoms",
                    ),
                ],
            ),
            html.Div(
                style={"display": "none"},
                children=[build_toggle_switch("md3-qabfe-hmr-toggle", value=pf_hmr_on)],
            ),
            build_folded_group(
                "Performance & storage",
                [
                    html.Div(
                        className="md3-sim-grid",
                        children=[
                            build_setting_row(
                                "HMR (3.0 fs / 2.5 amu, experimental)",
                                "Unqualified 3 fs HMR; off = qualified 2 fs.",
                                build_toggle_switch("md3-qabfe-hmr-toggle", value=pf_hmr_on),
                                hint_key="qabfe.setup.hmr",
                            ),
                            build_setting_row(
                                "HMR on Q-atoms",
                                "Also repartition perturbed ligand hydrogens.",
                                build_toggle_switch("md3-qabfe-hmr-qatoms-toggle", value=pf_hmr_q),
                                hint_key="qabfe.setup.hmr_qatoms",
                            ),
                            build_setting_row(
                                "Fast Nonbonded SIMD",
                                "Q6 vectorised nonbonded kernel.",
                                build_toggle_switch("md3-qabfe-fast-nonbond-toggle", value=pf_fast),
                                hint_key="qabfe.setup.fast_nonbond",
                            ),
                            build_setting_row(
                                "Compact Outputs & Archive Logs",
                                "Prune intermediate files and zip logs.",
                                build_toggle_switch("md3-qabfe-compact-toggle", value=pf_comp),
                                hint_key="qabfe.setup.compact",
                            ),
                            build_setting_row(
                                "Scratch Dir",
                                "Optional node-local scratch directory.",
                                dcc.Input(
                                    id="md3-qabfe-scratch-dir",
                                    type="text",
                                    value=pf_scratch,
                                    placeholder="cluster default",
                                    className="md3-input",
                                    style={"width": "100%"},
                                ),
                                wide=True,
                                hint_key="qabfe.setup.scratch",
                            ),
                        ],
                    )
                ],
                open_=False,
                group_id="qabfe-perf-group",
            ),
            build_folded_group(
                "Advanced overrides",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(140px, 1fr))"},
                        children=[
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Thermostat",
                                "md3-qabfe-thermostat",
                                [
                                    {"label": "berendsen", "value": "berendsen"},
                                    {"label": "csvr", "value": "csvr"},
                                ],
                                value=pf_thermostat,
                                hint_key="setup.thermostat",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "tau_t (fs)",
                                "md3-qabfe-tau-t",
                                value=pf_tau_t,
                                input_type="number",
                                placeholder="auto",
                                hint_key="setup.tau_t",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "HMR Mass (amu)",
                                "md3-qabfe-hmr-mass",
                                value="",
                                input_type="number",
                                placeholder="2.5",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "NB Precision",
                                "md3-qabfe-nb-precision",
                                [
                                    {"label": "double", "value": "double"},
                                    {"label": "mixed", "value": "mixed"},
                                ],
                                value="double",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Charge Mode",
                                "md3-qabfe-charge-mode",
                                [{"label": m, "value": m} for m in ("auto", "coion", "pb", "none")],
                                value="auto",
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Softcore",
                                "md3-qabfe-softcore",
                                [{"label": m, "value": m} for m in ("beutler", "gapsys")],
                                value="beutler",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Restr Windows",
                                "md3-qabfe-n-restr",
                                value="",
                                input_type="number",
                                placeholder="7",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Elec Windows",
                                "md3-qabfe-n-elec",
                                value="",
                                input_type="number",
                                placeholder="11",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "vdW Windows",
                                "md3-qabfe-n-vdw",
                                value="",
                                input_type="number",
                                placeholder="21",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Prod Steps (EQ)",
                                "md3-qabfe-prod-steps",
                                value=33333,
                                input_type="number",
                                disabled=(pf_proto == "neq"),
                                wrapper_id="md3-qabfe-wrap-prod-steps",
                                wrapper_style={"display": "none"} if pf_proto == "neq" else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switches / Rep",
                                "md3-qabfe-n-switches",
                                value=100,
                                input_type="number",
                                disabled=(pf_proto == "eq"),
                                wrapper_id="md3-qabfe-wrap-n-switches",
                                wrapper_style={"display": "none"} if pf_proto == "eq" else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "NEQ Switch Steps",
                                "md3-qabfe-switch-steps",
                                value=250000,
                                input_type="number",
                                disabled=(pf_proto == "eq"),
                                wrapper_id="md3-qabfe-wrap-switch-steps",
                                wrapper_style={"display": "none"} if pf_proto == "eq" else {},
                            ),
                        ],
                    ),
                    html.Div(
                        style={"marginTop": "10px"},
                        children=[
                            html.Div("Run options", className="md3-field-label"),
                            dcc.Checklist(
                                id="md3-qabfe-setup-flags",
                                options=[
                                    {"label": " Dry-run (skip qprep)", "value": "dry_run"},
                                    {"label": " Skip APBS PB solver", "value": "skip_pb"},
                                    {"label": " Smoke schedule", "value": "smoke"},
                                ],
                                value=[],
                                labelStyle={
                                    "display": "inline-block",
                                    "marginRight": "14px",
                                    "fontSize": "0.85rem",
                                },
                            ),
                        ],
                    ),
                ],
                open_=False,
                group_id="qabfe-advanced-group",
            ),
            build_folded_group(
                "Membrane, neutralization & enhanced sampling",
                [
                    html.Div(
                        className="md3-form-grid",
                        style={"gridTemplateColumns": "repeat(auto-fit, minmax(150px, 1fr))"},
                        children=[
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Membrane Preset",
                                "md3-qabfe-membrane",
                                [
                                    {"label": "Off", "value": "off"},
                                    {"label": "Auto (lipid detect)", "value": "auto"},
                                    {"label": "On (28 \u00c5 / 7 \u00c5)", "value": "on"},
                                ],
                                value=pf_mem,
                            ),
                            _labeled_dropdown(
                                html,
                                dcc,
                                "Sphere Neutralization",
                                "md3-qabfe-neutralize-sphere",
                                [
                                    {"label": "off", "value": "off"},
                                    {"label": "boundary_titrate", "value": "boundary_titrate"},
                                    {"label": "counterions", "value": "counterions"},
                                ],
                                value=pf_neut,
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "Co-ion Env Restraint k",
                                "md3-qabfe-coion-env-restraint-k",
                                value=pf_coion_k,
                                input_type="number",
                                placeholder="0.0",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "complex/3.vdw Length (ns)",
                                "md3-qabfe-vdw-complex-ns",
                                value=pf_vdw_ns,
                                input_type="number",
                                placeholder="auto (e.g. 0.5)",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "HREX Stages",
                                "md3-qabfe-hrex-stages",
                                value=pf_hrex_stages,
                                placeholder="complex/3.vdw",
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "GCMC Radius (\u00c5)",
                                "md3-qabfe-gcmc-radius",
                                value=pf_gcmc_rad,
                                input_type="number",
                                placeholder="6.0",
                                disabled=(not pf_gcmc or pf_bmode == "pbc"),
                                wrapper_id="md3-qabfe-wrap-gcmc-radius",
                                wrapper_style={"display": "none"} if (not pf_gcmc or pf_bmode == "pbc") else {},
                            ),
                            _labeled_input(
                                html,
                                dcc,
                                "GCMC Ghost Waters",
                                "md3-qabfe-gcmc-ghost-waters",
                                value=pf_gcmc_ghost,
                                input_type="number",
                                placeholder="64",
                                disabled=(not pf_gcmc or pf_bmode == "pbc"),
                                wrapper_id="md3-qabfe-wrap-gcmc-ghost-waters",
                                wrapper_style={"display": "none"} if (not pf_gcmc or pf_bmode == "pbc") else {},
                            ),
                        ],
                    ),
                    html.Div(
                        className="md3-sim-grid",
                        style={"marginTop": "10px"},
                        children=[
                            build_setting_row(
                                "Enable HREX",
                                "Hamiltonian replica exchange on selected ABFE stages.",
                                build_toggle_switch("md3-qabfe-hrex-toggle", value=pf_hrex),
                            ),
                            build_setting_row(
                                "Active-Site GCMC",
                                "Enable grand canonical Monte Carlo ghost-water insertion/deletion.",
                                build_toggle_switch("md3-qabfe-gcmc-toggle", value=pf_gcmc),
                            ),
                        ],
                    ),
                ],
                open_=False,
                group_id="qabfe-sampling-group",
            ),
        ],
        open_=False,
        summary_id="qabfe-step-sim-summary",
        hint_key="qabfe.setup.step_sim",
    )

    step_cluster = build_setup_step(
        "qabfe-step-cluster",
        4,
        "Cluster & output",
        sums["cluster"],
        [
            html.Div(
                className="md3-sim-grid",
                children=[
                    build_setting_row(
                        "Cluster Profile",
                        "Slurm preset (edit in Cluster Profiles).",
                        dcc.Dropdown(
                            id="md3-qabfe-cluster", options=cluster_options, value=pf_cl, clearable=False
                        ),
                        hint_key="qabfe.setup.cluster",
                    ),
                    build_setting_row(
                        "Output Bundle Directory",
                        "Target folder for Q-ABFE bundle & scripts.",
                        dcc.Input(
                            id="md3-qabfe-out-dir",
                            type="text",
                            value=pf_out,
                            className="md3-input",
                            style={"width": "100%"},
                        ),
                        wide=True,
                        hint_key="qabfe.setup.out_dir",
                    ),
                ],
            ),
        ],
        open_=False,
        summary_id="qabfe-step-cluster-summary",
        hint_key="qabfe.setup.step_cluster",
    )

    review_card = build_review_write_card(
        "md3-qabfe",
        subtitle=initial_review["subtitle"],
        summary_rows=initial_review["review_rows"],
        issues=initial_review["issues"],
        cli_command=initial_review["cli_command"],
        env=dict(env),
        primary_id="md3-qabfe-export-btn",
        primary_label="Write Bundle",
        submit_id="md3-qabfe-write-only-btn",
        bundle_dir=pf_out,
        status_id="md3-qabfe-setup-status",
        status_children=[],
    )

    return [
        build_setup_shell(
            [step_inputs, step_boresch, step_sim, step_cluster],
            review_card,
            shell_id="qabfe-setup-shell",
        )
    ]

