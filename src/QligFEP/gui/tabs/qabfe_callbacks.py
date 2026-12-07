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
from ..services.option_schema import PROTOCOL_PRESETS_BY_ID, apply_protocol_preset
from ..components.graph_view import QFEP_GRAPH_CONFIG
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

from .qabfe_setup import (
    _compute_qabfe_review_and_steps,
    _labeled_dropdown,
    _labeled_input,
    _qabfe_viewer,
    _render_boresch_preview_summary,
    _render_qabfe_postwrite,
    _resolve_qabfe_hmr,
)
from .qabfe_results import (
    SELECTED_TARGET_STORE,
    _build_qabfe_analyze_children,
    _drawer_summary_for_run,
    _pick_first_valid_target,
    _render_batch_table,
    _render_conv_graph_or_empty,
    _render_overlap_graph_or_empty,
    _render_qabfe_diagnostic_tab,
    _resubmit_stage_choices,
    _stage_options_for_run,
    build_qabfe_ag_grid_columns,
    filter_qabfe_targets,
    format_qabfe_batch_table_rows,
    qabfe_status_and_flag_counts,
)

def register_qabfe_callbacks(
    app: Any,
    *,
    hpc_backend: Any = None,
    job_runner: Any = None,
    user_path: Optional[Union[Path, str]] = None,
) -> None:
    """Register interactive Setup and Results Dash callbacks for the Q-ABFE tab."""
    dash_mods = get_dash_modules()
    html = dash_mods["html"]
    dcc = dash_mods["dcc"]
    ALL = dash_mods["ALL"]
    Input = dash_mods["Input"]
    Output = dash_mods["Output"]
    State = dash_mods["State"]
    callback_context = dash_mods["callback_context"]
    no_update = dash_mods["no_update"]

    @app.callback(
        [Output("md3-qabfe-setup-panel", "style"), Output("md3-qabfe-analyze-panel", "style")],
        [Input("md3-mode-switch", "value")],
    )
    def _switch_qabfe_submode(view_mode: Optional[str]):
        if view_mode == "setup":
            return {"display": "block"}, {"display": "none"}
        return {"display": "none"}, {"display": "block"}

    @app.callback(
        [
            Output("md3-qabfe-boresch-store", "data"),
            Output("md3-qabfe-mol-container", "children"),
            Output("md3-qabfe-boresch-preview-summary", "children"),
        ],
        [Input("md3-qabfe-preview-anchors-btn", "n_clicks"), Input("md3-qabfe-mol-reset-btn", "n_clicks")],
        [
            State("md3-qabfe-protein-pdb", "value"),
            State("md3-qabfe-ligand-pdb", "value"),
            State("md3-qabfe-ligand-path", "value"),
            State("md3-qabfe-trajectory-path", "value"),
            State("md3-qabfe-lig-resname", "value"),
            State("md3-qabfe-sphere-radius", "value"),
            State("md3-qabfe-center", "value"),
            State("md3-qabfe-temperature", "value"),
            State("md3-qabfe-boresch-store", "data"),
        ],
    )
    def _preview_anchors(
        n_clicks: Optional[int],
        reset_clicks: Optional[int],
        protein_pdb: Optional[str],
        ligand_pdb: Optional[str],
        ligand_path: Optional[str],
        trajectory_path: Optional[str],
        lig_resname: Optional[str],
        sphere_radius: Optional[float],
        center_str: Optional[str],
        temperature: Optional[float],
        boresch_state: Optional[Dict[str, Any]] = None,
        theme_val: Optional[str] = "light",
    ):
        cur_theme = theme_val or "light"
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        default_spec = build_mol_viewer_spec(theme=cur_theme, sphere_radius=float(sphere_radius or 25.0))

        if trig_id == "md3-qabfe-mol-reset-btn":
            if not reset_clicks:
                return no_update, no_update, no_update
            spec = (boresch_state or {}).get("viewer_spec")
            return no_update, _qabfe_viewer(spec, theme=cur_theme, nonce=reset_clicks), no_update

        if not n_clicks:
            return (
                {},
                _qabfe_viewer(None, theme=cur_theme),
                html.P(
                    "Click 'Preview Anchors' to compute optimal Boresch anchors.", className="md3-caption"
                ),
            )
        if not protein_pdb:
            return (
                {},
                _qabfe_viewer(None, theme=cur_theme),
                html.P("Enter a Protein Complex PDB path first.", style={"color": GRADE_COLORS["fair"]}),
            )
        center = None
        if center_str and str(center_str).strip():
            try:
                parts = [float(x) for x in str(center_str).replace(",", " ").split()]
            except ValueError:
                parts = []
            if len(parts) == 3:
                center = parts
        try:
            sdf_arg = (
                ligand_path if (ligand_path and str(ligand_path).lower().endswith((".sdf", ".mol"))) else None
            )
            pdb_arg = ligand_pdb or (
                ligand_path if (ligand_path and str(ligand_path).lower().endswith(".pdb")) else None
            )
            prev = preview_boresch_anchors(
                protein_pdb,
                ligand_pdb=pdb_arg,
                ligand_sdf=sdf_arg,
                trajectory_path=trajectory_path or None,
                lig_resname=lig_resname or "LIG",
                sphere_radius=float(sphere_radius or 25.0),
                center=center,
                temperature=float(temperature or 298.15),
            )
            return (
                prev,
                _qabfe_viewer(prev["viewer_spec"], theme=cur_theme, nonce=n_clicks),
                _render_boresch_preview_summary(html, prev),
            )
        except Exception as exc:
            return (
                {},
                _qabfe_viewer(None, theme=cur_theme),
                html.P(f"Anchor preview error: {exc}", style={"color": GRADE_COLORS["bad"]}),
            )

    can_submit_env = bool(get_execution_environment(hpc_backend).get("can_submit_now"))
    export_inputs = [Input("md3-qabfe-export-btn", "n_clicks")]
    if can_submit_env:
        export_inputs.append(Input("md3-qabfe-write-only-btn", "n_clicks"))
    else:
        export_inputs.append(Input({"type": "qabfe-submit-extra", "index": ALL}, "n_clicks"))
    export_inputs.extend(
        [
            Input("md3-qabfe-timestep", "value"),
            Input("md3-membrane-result-store", "data"),
            Input("md3-qabfe-setup-mode", "value"),
            Input("md3-qabfe-gcmc-toggle", "value"),
            Input("md3-qabfe-protocol", "value"),
            Input("md3-qabfe-preset", "value"),
        ]
    )

    @app.callback(
        [
            Output("md3-qabfe-setup-status", "children"),
            Output("md3-qabfe-review-postwrite", "children"),
            Output("md3-qabfe-thermostat", "value"),
            Output("md3-qabfe-tau-t", "value"),
            Output("md3-qabfe-protein-pdb", "value"),
            Output("md3-qabfe-batch-panel", "style"),
            Output("md3-qabfe-hmr-qatoms-toggle", "value"),
            Output("md3-qabfe-wrap-gcmc-radius", "style"),
            Output("md3-qabfe-gcmc-radius", "disabled"),
            Output("md3-qabfe-wrap-gcmc-ghost-waters", "style"),
            Output("md3-qabfe-gcmc-ghost-waters", "disabled"),
            Output("md3-qabfe-wrap-prod-steps", "style"),
            Output("md3-qabfe-prod-steps", "disabled"),
            Output("md3-qabfe-wrap-n-switches", "style"),
            Output("md3-qabfe-n-switches", "disabled"),
            Output("md3-qabfe-wrap-switch-steps", "style"),
            Output("md3-qabfe-switch-steps", "disabled"),
            Output("md3-qabfe-prepare-checklist", "children"),
            Output("md3-qabfe-timestep", "value"),
            Output("md3-qabfe-hmr-mass", "value"),
            Output("md3-qabfe-membrane", "value"),
            Output("md3-qabfe-sphere-radius", "value"),
            Output("md3-qabfe-neutralize-sphere", "value"),
            Output("md3-qabfe-coion-env-restraint-k", "value"),
            Output("md3-qabfe-vdw-complex-ns", "value"),
        ],
        export_inputs,
        [
            State("md3-qabfe-ligand-path", "value"),
            State("md3-qabfe-ligand-pdb", "value"),
            State("md3-qabfe-ligand-lib", "value"),
            State("md3-qabfe-ligand-prm", "value"),
            State("md3-qabfe-protein-pdb", "value"),
            State("md3-qabfe-water-pdb", "value"),
            State("md3-qabfe-trajectory-path", "value"),
            State("md3-qabfe-out-dir", "value"),
            State("md3-qabfe-lig-resname", "value"),
            State("md3-qabfe-cysbond", "value"),
            State("md3-qabfe-center", "value"),
            State("md3-qabfe-sphere-radius", "value"),
            State("md3-qabfe-mode", "value"),
            State("md3-qabfe-charge-mode", "value"),
            State("md3-qabfe-softcore", "value"),
            State("md3-qabfe-ff", "value"),
            State("md3-qabfe-hmr-mass", "value"),
            State("md3-qabfe-fast-nonbond-toggle", "value"),
            State("md3-qabfe-nb-precision", "value"),
            State("md3-qabfe-cluster", "value"),
            State("md3-qabfe-replicates", "value"),
            State("md3-qabfe-temperature", "value"),
            State("md3-qabfe-n-restr", "value"),
            State("md3-qabfe-n-elec", "value"),
            State("md3-qabfe-n-vdw", "value"),
            State("md3-qabfe-prod-steps", "value"),
            State("md3-qabfe-n-switches", "value"),
            State("md3-qabfe-switch-steps", "value"),
            State("md3-qabfe-setup-flags", "value"),
            State("md3-qabfe-scratch-dir", "value"),
            State("md3-qabfe-hmr-toggle", "value"),
            State("md3-qabfe-hmr-qatoms-toggle", "value"),
            State("md3-qabfe-compact-toggle", "value"),
            State("md3-qabfe-thermostat", "value"),
            State("md3-qabfe-tau-t", "value"),
            State("md3-qabfe-batch-sdf", "value"),
            State("md3-qabfe-exp-key", "value"),
            State("md3-qabfe-batch-workers", "value"),
            State("md3-qabfe-membrane", "value"),
            State("md3-qabfe-neutralize-sphere", "value"),
            State("md3-qabfe-coion-env-restraint-k", "value"),
            State("md3-qabfe-vdw-complex-ns", "value"),
            State("md3-qabfe-hrex-toggle", "value"),
            State("md3-qabfe-hrex-stages", "value"),
            State("md3-qabfe-gcmc-radius", "value"),
            State("md3-qabfe-gcmc-ghost-waters", "value"),
        ],
    )
    def _export_setup(
        n_clicks: Optional[int],
        write_clicks: Any = None,
        timestep: Optional[str] = None,
        mem_result: Optional[Dict[str, Any]] = None,
        setup_mode: Optional[str] = None,
        gcmc_toggle: Any = None,
        protocol_val: Optional[str] = None,
        preset_id: Optional[str] = None,
        ligand_path: Optional[str] = None,
        ligand_pdb: Optional[str] = None,
        ligand_lib: Optional[str] = None,
        ligand_prm: Optional[str] = None,
        protein_pdb: Optional[str] = None,
        water_pdb: Optional[str] = None,
        trajectory_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        lig_resname: Optional[str] = None,
        cysbond: Optional[str] = None,
        center_str: Optional[str] = None,
        sphere_radius: Optional[float] = None,
        mode_val: Optional[str] = None,
        charge_mode: Optional[str] = None,
        softcore: Optional[str] = None,
        ff_val: Optional[str] = None,
        hmr_mass: Any = None,
        fast_nonbond_toggle: Any = None,
        nb_precision: Optional[str] = None,
        cluster_val: Optional[str] = None,
        replicates: Optional[int] = None,
        temperature: Optional[float] = None,
        n_restr: Optional[int] = None,
        n_elec: Optional[int] = None,
        n_vdw: Optional[int] = None,
        prod_steps: Optional[int] = None,
        n_switches: Optional[int] = None,
        switch_steps: Optional[int] = None,
        setup_flags: Optional[List[str]] = None,
        scratch_dir: Optional[str] = None,
        hmr_toggle: Any = None,
        hmr_qatoms_toggle: Any = None,
        compact_toggle: Any = None,
        thermostat: Optional[str] = None,
        tau_t: Optional[float] = None,
        batch_sdf: Optional[str] = None,
        exp_key: Optional[str] = None,
        batch_workers: Optional[int] = None,
        membrane_preset: Optional[str] = None,
        neutralize_sphere: Optional[str] = None,
        coion_env_restraint_k: Any = None,
        vdw_complex_ns: Any = None,
        hrex_toggle: Any = None,
        hrex_stages: Any = None,
        gcmc_radius: Any = None,
        gcmc_ghost_waters: Any = None,
    ):
        _no11 = (no_update,) * 11
        _no10 = (no_update,) * 10
        _no_tail = (no_update,) * 7
        checklist_nodes = render_prepare_checklist(
            evaluate_prepare_checklist(
                "qabfe",
                {
                    "setup_mode": setup_mode or "single",
                    "batch_sdf": batch_sdf,
                    "ligand_path": ligand_path,
                    "protein_pdb": protein_pdb,
                    "lig_resname": lig_resname,
                    "mode": mode_val,
                    "sphere_radius": sphere_radius,
                    "boundary_mode": "sphere",
                    "gcmc": bool(gcmc_toggle and "on" in gcmc_toggle),
                    "timestep": timestep,
                    "hmr_qatoms": bool(hmr_qatoms_toggle and "on" in hmr_qatoms_toggle),
                    "cluster": cluster_val,
                },
            ),
            html=html,
        ).children
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id == "md3-qabfe-preset" and preset_id in PROTOCOL_PRESETS_BY_ID:
            merged = apply_protocol_preset(str(preset_id), "qabfe", {})
            p_ts = merged.get("timestep", no_update)
            p_hmr = merged.get("hmr_mass", no_update)
            p_hq = ["on"] if merged.get("hmr_qatoms") else ([] if "hmr_qatoms" in merged else no_update)
            p_therm = merged.get("thermostat", no_update)
            p_tau = merged.get("tau_t", no_update)
            p_mem = merged.get("membrane", no_update)
            p_rad = merged.get("sphere_radius", no_update)
            p_neut = merged.get("neutralize_sphere", no_update)
            p_coion = merged.get("coion_env_restraint_k", no_update)
            p_vdw = merged.get("vdw_complex_ns", no_update)
            return (
                no_update,
                no_update,
                p_therm,
                p_tau,
                no_update,
                no_update,
                p_hq,
                *_no10,
                checklist_nodes,
                p_ts,
                p_hmr,
                p_mem,
                p_rad,
                p_neut,
                p_coion,
                p_vdw,
            )
        if trig_id in ("md3-qabfe-gcmc-toggle", "md3-qabfe-protocol"):
            is_gcmc = bool(gcmc_toggle and "on" in gcmc_toggle)
            is_neq = str(protocol_val or "eq").lower() == "neq"
            gcmc_style = {} if is_gcmc else {"display": "none"}
            eq_style = {"display": "none"} if is_neq else {}
            neq_style = {} if is_neq else {"display": "none"}
            return (
                no_update, no_update, no_update, no_update, no_update, no_update, no_update,
                gcmc_style, not is_gcmc,
                gcmc_style, not is_gcmc,
                eq_style, is_neq,
                neq_style, not is_neq,
                neq_style, not is_neq,
                checklist_nodes,
                *_no_tail,
            )
        if trig_id == "md3-qabfe-timestep":
            if timestep == "4fs":
                return (no_update, no_update, "csvr", 100.0, no_update, no_update, ["on"]) + _no10 + (checklist_nodes,) + _no_tail
            return (no_update,) * 6 + _no11 + (checklist_nodes,) + _no_tail
        if trig_id == "md3-membrane-result-store":
            if isinstance(mem_result, dict) and mem_result.get("pdb_path") and mem_result.get("target_tab") == "qabfe":
                return (no_update, no_update, no_update, no_update, str(mem_result["pdb_path"]), no_update) + _no11 + (checklist_nodes,) + _no_tail
            return (no_update,) * 6 + _no11 + (checklist_nodes,) + _no_tail
        if trig_id == "md3-qabfe-setup-mode":
            panel_style = (
                {"display": "block", "marginBottom": "12px"}
                if setup_mode == "batch"
                else {"display": "none", "marginBottom": "12px"}
            )
            return (no_update, no_update, no_update, no_update, no_update, panel_style) + _no11 + (checklist_nodes,) + _no_tail
        if not (n_clicks or write_clicks) or trig_id not in (
            "md3-qabfe-export-btn",
            "md3-qabfe-write-only-btn",
        ):
            return (html.Span("Ready to configure Q-ABFE."), no_update, no_update, no_update, no_update, no_update) + _no11 + (checklist_nodes,) + _no_tail
        flags = set(setup_flags or [])
        hmr_on = toggle_is_on(hmr_toggle)
        ts_val, mass_val = _resolve_qabfe_hmr(hmr_on, timestep, hmr_mass)
        eff_thermostat = "csvr" if (ts_val == "4fs" and not thermostat) else (thermostat or None)
        eff_tau_t = float(tau_t) if tau_t not in (None, "") else (100.0 if eff_thermostat == "csvr" else None)
        cleaned_scratch = str(scratch_dir or "").strip() or None
        params = {
            "ligand_path": ligand_path,
            "ligand_pdb": ligand_pdb or None,
            "ligand_lib": ligand_lib or None,
            "ligand_prm": ligand_prm or None,
            "protein_pdb": protein_pdb or None,
            "water_pdb": water_pdb or None,
            "trajectory_path": trajectory_path or None,
            "out_dir": out_dir or "qabfe_run",
            "lig_resname": lig_resname or "LIG",
            "cysbond": cysbond or "auto",
            "center": center_str or None,
            "sphere_radius": sphere_radius,
            "mode": mode_val,
            "protocol": protocol_val,
            "charge_mode": charge_mode,
            "softcore_method": softcore,
            "forcefield": ff_val or QABFE_FORCE_FIELD,
            "timestep": ts_val,
            "hmr_mass": mass_val,
            "hmr_qatoms": bool(mass_val > 0.0 and toggle_is_on(hmr_qatoms_toggle)),
            "thermostat": eff_thermostat,
            "tau_t": eff_tau_t,
            "compact_outputs": toggle_is_on(compact_toggle),
            "scratch_dir": cleaned_scratch,
            "fast_nonbond": "on" if toggle_is_on(fast_nonbond_toggle) else "off",
            "nb_precision": nb_precision or None,
            "cluster": cluster_val,
            "replicates": replicates,
            "temperature": temperature,
            "n_restr_windows": n_restr,
            "n_elec_windows": n_elec,
            "n_vdw_windows": n_vdw,
            "prod_steps": prod_steps,
            "n_switches": n_switches,
            "switch_steps": switch_steps,
            "dry_run": ("dry_run" in flags),
            "run_pb": ("skip_pb" not in flags),
            "smoke": ("smoke" in flags),
            "batch_sdf": batch_sdf or ligand_path,
            "exp_key": exp_key or "r_exp_dg",
            "workers": int(batch_workers or 4),
            "membrane_preset": membrane_preset or "off",
            "neutralize_sphere": neutralize_sphere or "off",
            "coion_env_restraint_k": coion_env_restraint_k,
            "vdw_complex_ns": vdw_complex_ns,
            "hrex": toggle_is_on(hrex_toggle),
            "hrex_stages": hrex_stages,
            "gcmc": toggle_is_on(gcmc_toggle),
            "gcmc_radius_A": gcmc_radius,
            "gcmc_ghost_waters": gcmc_ghost_waters,
        }
        review_state = _compute_qabfe_review_and_steps(
            ligand_path=ligand_path,
            protein_pdb=protein_pdb,
            out_dir=out_dir,
            lig_resname=lig_resname,
            center_str=center_str,
            sphere_radius=sphere_radius,
            mode_val=mode_val,
            protocol_val=protocol_val,
            charge_mode=charge_mode,
            softcore=softcore,
            ff_val=ff_val,
            timestep=timestep,
            hmr_mass=hmr_mass,
            fast_nonbond_toggle=fast_nonbond_toggle,
            nb_precision=nb_precision,
            cluster_val=cluster_val,
            replicates=replicates,
            temperature=temperature,
            n_restr=n_restr,
            n_elec=n_elec,
            n_vdw=n_vdw,
            prod_steps=prod_steps,
            n_switches=n_switches,
            switch_steps=switch_steps,
            setup_flags=setup_flags,
            scratch_dir=scratch_dir,
            hmr_toggle=hmr_toggle,
            hmr_qatoms_toggle=hmr_qatoms_toggle,
            thermostat=thermostat,
            tau_t=tau_t,
            membrane_preset=membrane_preset,
            neutralize_sphere=neutralize_sphere,
            coion_env_restraint_k=coion_env_restraint_k,
            vdw_complex_ns=vdw_complex_ns,
            hrex_toggle=hrex_toggle,
            hrex_stages=hrex_stages,
            gcmc_toggle=gcmc_toggle,
            gcmc_radius=gcmc_radius,
            gcmc_ghost_waters=gcmc_ghost_waters,
        )
        params["cli_command"] = review_state["cli_command"]
        if setup_mode == "batch":
            try:
                bres = export_qabfe_batch_bundle(params, user_clusters_path=user_path)
            except Exception as exc:
                return (
                    html.Span(f"Batch setup failed: {exc}", style={"color": GRADE_COLORS["bad"]}),
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                    no_update,
                ) + _no11 + (checklist_nodes,) + _no_tail
            status = html.Span(
                f"Wrote Q-ABFE Batch ({bres['n_ligands']} ligands) to {bres['out_dir']} | "
                f"timestep={bres['timestep']}, thermostat={bres.get('thermostat') or 'default'}"
            )
            postwrite = _render_qabfe_postwrite(
                html,
                [Path(bres["batch_manifest"]).name, Path(bres["submit_batch"]).name, "qfep_project.json"],
                str(bres["out_dir"]),
            )
            return (status, postwrite, no_update, no_update, no_update, no_update) + _no11 + (checklist_nodes,) + _no_tail
        try:
            res = export_qabfe_cluster_bundle(
                params,
                hpc_backend=None,
                user_clusters_path=user_path,
            )
        except Exception as exc:
            return (
                html.Span(f"Setup export failed: {exc}", style={"color": GRADE_COLORS["bad"]}),
                no_update,
                no_update,
                no_update,
                no_update,
                no_update,
            ) + _no11 + (checklist_nodes,) + _no_tail
        if job_runner is not None and hasattr(job_runner, "append_log"):
            try:
                job_runner.append_log(f"[CLI] {review_state['cli_command']}")
            except Exception:
                pass
        env_info = get_execution_environment(hpc_backend)
        submit_now = trig_id == "md3-qabfe-write-only-btn" and bool(env_info.get("can_submit_now"))
        result = dispatch_submission(
            res["out_dir"], backend=hpc_backend, runner=job_runner, submit_now=submit_now
        )
        status = render_dispatch_result(result, bundle_dir=str(res["out_dir"]))
        written_files = [
            f"{p.name}"
            for p in (
                Path(res["out_dir"]) / "run_manifest.json",
                Path(res["out_dir"]) / "qfep_project.json",
                Path(res["out_dir"]) / "submit_all.sh",
                Path(res["out_dir"]) / ".offline_submit_plan.json",
            )
            if p.exists()
        ] or ["run_manifest.json", "qfep_project.json", "submit_all.sh"]
        return (status, _render_qabfe_postwrite(html, written_files, str(res["out_dir"])), no_update, no_update, no_update, no_update) + _no11 + (checklist_nodes,) + _no_tail

    @app.callback(
        [
            Output("md3-qabfe-batch-store", "data"),
            Output("md3-qabfe-run-store", "data"),
            Output("qabfe-project-dir-store", "data"),
        ],
        [
            Input("qabfe-recompute-btn", "n_clicks"),
            Input("md3-project-store", "data"),
        ],
        [
            State("qabfe-project-dir-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _recompute_or_sync_qabfe(
        recompute_clicks: Optional[int],
        project_state: Optional[Mapping[str, Any]],
        stored_dir: Optional[str],
        current_batch: Optional[Dict[str, Any]],
        current_run: Optional[Dict[str, Any]],
        selected_target: Optional[str],
    ) -> Tuple[Any, Any, Any]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        wf = str((project_state or {}).get("workflow") or "")
        state_dir = str(
            (project_state or {}).get("resolved_root") or (project_state or {}).get("path") or ""
        )
        exp_path = (project_state or {}).get("experimental_path") or None

        if trig_id == "qabfe-recompute-btn" and recompute_clicks:
            root_str = str(state_dir or stored_dir or (current_batch or {}).get("batch_dir") or (current_run or {}).get("project_dir") or "")
            if not root_str or not Path(root_str).exists():
                return no_update, no_update, no_update
            targets = list((current_batch or {}).get("targets") or [])
            if len(targets) > 1:
                recomputed_runs = {}  # type: Dict[str, Dict[str, Any]]
                for t in targets:
                    t_dir = t.get("project_dir")
                    if t_dir and Path(str(t_dir)).exists():
                        recomputed_runs[str(t["name"])] = load_qabfe_run(t_dir, recompute=True, cache=False)
                batch_data = load_qabfe_batch(root_str, exp_data=exp_path, cache=False)
                if recomputed_runs:
                    batch_data["runs"] = recomputed_runs
                sel = selected_target if selected_target in (batch_data.get("runs") or {}) else _pick_first_valid_target(batch_data)
                run_data = (batch_data.get("runs") or {}).get(sel, {}) if sel else {}
                return batch_data, run_data, root_str
            run_data = load_qabfe_run(root_str, recompute=True, cache=False)
            return {}, run_data, root_str

        if trig_id == "md3-project-store":
            if wf not in ("qabfe", "qabfe_batch") or not state_dir or not Path(state_dir).exists():
                return no_update, no_update, no_update
            if state_dir == str(stored_dir or "") and (current_batch or current_run):
                return no_update, no_update, no_update
            if wf == "qabfe_batch":
                batch_data = load_qabfe_batch(state_dir, exp_data=exp_path)
                sel = _pick_first_valid_target(batch_data)
                run_data = (batch_data.get("runs") or {}).get(sel, {}) if sel else {}
                return batch_data, run_data, state_dir
            return {}, load_qabfe_run(state_dir), state_dir

        return no_update, no_update, no_update

    @app.callback(
        [
            Output(SELECTED_TARGET_STORE, "data"),
            Output("qabfe-drawer-open-store", "data"),
            Output("qabfe-excluded-store", "data"),
            Output("qabfe-show-excluded-store", "data"),
            Output("qabfe-triage-grid", "selectedRows"),
        ],
        [
            Input("md3-qabfe-batch-bar-graph", "clickData"),
            Input("md3-qabfe-batch-corr-graph", "clickData"),
            Input("qabfe-triage-grid", "cellClicked"),
            Input({"type": "qabfe-row-btn", "index": ALL}, "n_clicks"),
            Input("qabfe-drawer-close-btn", "n_clicks"),
            Input("qabfe-drawer-prev-btn", "n_clicks"),
            Input("qabfe-drawer-next-btn", "n_clicks"),
            Input("qabfe-drawer-exclude-btn", "n_clicks"),
            Input("qabfe-bulk-exclude-btn", "n_clicks"),
            Input("qabfe-bulk-restore-btn", "n_clicks"),
            Input("qabfe-bulk-clear-btn", "n_clicks"),
            Input("qabfe-restore-all-btn", "n_clicks"),
            Input("qabfe-show-excluded-btn", "n_clicks"),
        ],
        [
            State(SELECTED_TARGET_STORE, "data"),
            State("qabfe-drawer-open-store", "data"),
            State("qabfe-excluded-store", "data"),
            State("qabfe-show-excluded-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("qabfe-status-filter", "value"),
            State("qabfe-flags-filter", "value"),
            State("qabfe-search-input", "value"),
            State("qabfe-triage-grid", "selectedRows"),
        ],
    )
    def _handle_qabfe_selection_and_exclusions(
        bar_click: Optional[Dict[str, Any]],
        corr_click: Optional[Dict[str, Any]],
        grid_cell: Optional[Dict[str, Any]],
        _row_btn_clicks: Any,
        drawer_close_clicks: Optional[int],
        drawer_prev_clicks: Optional[int],
        drawer_next_clicks: Optional[int],
        drawer_excl_clicks: Optional[int],
        bulk_excl_clicks: Optional[int],
        bulk_rest_clicks: Optional[int],
        bulk_clear_clicks: Optional[int],
        restore_all_clicks: Optional[int],
        show_excl_clicks: Optional[int],
        cur_target: Optional[str],
        cur_open: Optional[bool],
        cur_excluded: Optional[List[str]],
        cur_show_excl: Optional[bool],
        batch_data: Optional[Mapping[str, Any]],
        status_filter: Optional[str],
        flags_filter: Optional[List[str]],
        search_query: Optional[str],
        selected_rows: Optional[List[Dict[str, Any]]],
    ) -> Tuple[Any, ...]:
        triggered = getattr(callback_context, "triggered", None) or []
        if not triggered:
            return (no_update,) * 5
        prop_id = str(triggered[0].get("prop_id") or "")
        trig_val = triggered[0].get("value")
        trig_id = prop_id.rsplit(".", 1)[0]

        targets = list((batch_data or {}).get("targets") or [])
        valid_names = {str(r.get("name")) for r in targets}
        excl_list = [str(t) for t in (cur_excluded or []) if str(t) in valid_names]
        show_excl = bool(cur_show_excl)

        def _extract_click_target(cd: Optional[Dict[str, Any]]) -> Optional[str]:
            if not cd or not isinstance(cd, dict):
                return None
            pts = cd.get("points") or []
            if not pts:
                return None
            val = pts[0].get("customdata") or pts[0].get("x")
            if isinstance(val, (list, tuple)):
                val = val[0] if val else None
            return str(val) if val in valid_names else None

        if trig_id in ("md3-qabfe-batch-bar-graph", "md3-qabfe-batch-corr-graph"):
            picked = _extract_click_target(
                bar_click if trig_id == "md3-qabfe-batch-bar-graph" else corr_click
            )
            if not picked:
                return (no_update,) * 5
            return picked, True, no_update, no_update, no_update

        if trig_id == "qabfe-triage-grid" and grid_cell:
            if str(grid_cell.get("colId") or "") == "0":
                return (no_update,) * 5
            picked = grid_cell.get("rowId") or (grid_cell.get("data") or {}).get("name")
            if not picked or str(picked) not in valid_names:
                return (no_update,) * 5
            return str(picked), True, no_update, no_update, no_update

        if trig_id.startswith("{") and trig_val:
            try:
                picked = str(json.loads(trig_id).get("index") or "")
            except (TypeError, ValueError):
                picked = ""
            if picked in valid_names:
                return picked, True, no_update, no_update, no_update
            return (no_update,) * 5

        if trig_id == "qabfe-drawer-close-btn" and drawer_close_clicks:
            return cur_target, False, no_update, no_update, no_update

        if trig_id in ("qabfe-drawer-prev-btn", "qabfe-drawer-next-btn"):
            if not (drawer_prev_clicks or drawer_next_clicks):
                return (no_update,) * 5
            filtered = filter_qabfe_targets(
                targets,
                status_filter=status_filter or "all",
                selected_flags=flags_filter or [],
                search_query=search_query or "",
                excluded_targets=excl_list,
                show_excluded_only=show_excl,
            )
            order = [str(r["name"]) for r in filtered] or [str(r["name"]) for r in targets]
            if not order:
                return (no_update,) * 5
            step = -1 if trig_id == "qabfe-drawer-prev-btn" else 1
            if cur_target in order:
                nxt = order[(order.index(cur_target) + step) % len(order)]
            else:
                nxt = order[0]
            return nxt, True, no_update, no_update, no_update

        if trig_id == "qabfe-drawer-exclude-btn" and drawer_excl_clicks and cur_target in valid_names:
            if cur_target in excl_list:
                excl_list = [t for t in excl_list if t != cur_target]
            else:
                excl_list.append(cur_target)
            return no_update, no_update, excl_list, no_update, no_update

        checked_names = [
            str(r.get("name"))
            for r in (selected_rows or [])
            if isinstance(r, dict) and r.get("name") in valid_names
        ]
        if trig_id == "qabfe-bulk-exclude-btn" and bulk_excl_clicks:
            for t in checked_names:
                if t not in excl_list:
                    excl_list.append(t)
            return no_update, no_update, excl_list, no_update, []

        if trig_id == "qabfe-bulk-restore-btn" and bulk_rest_clicks:
            rm = set(checked_names)
            excl_list = [t for t in excl_list if t not in rm]
            if not excl_list:
                show_excl = False
            return no_update, no_update, excl_list, show_excl, []

        if trig_id == "qabfe-bulk-clear-btn" and bulk_clear_clicks:
            return no_update, no_update, no_update, no_update, []

        if trig_id == "qabfe-restore-all-btn" and restore_all_clicks:
            return no_update, no_update, [], False, no_update

        if trig_id == "qabfe-show-excluded-btn" and show_excl_clicks:
            return no_update, no_update, no_update, (not show_excl), no_update

        return (no_update,) * 5

    @app.callback(
        [
            Output("qabfe-strip-counts", "children"),
            Output("qabfe-strip-stats", "children"),
            Output("qabfe-exclusions-segment", "style"),
            Output("qabfe-exclusions-label", "children"),
            Output("qabfe-show-excluded-btn", "children"),
            Output("md3-qabfe-batch-bar-graph", "figure"),
            Output("qabfe-status-filter", "options"),
            Output("qabfe-flags-filter", "options"),
            Output("qabfe-table-container", "children"),
            Output("qabfe-bulk-bar", "style"),
            Output("qabfe-bulk-count", "children"),
            Output("md3-qabfe-batch-corr-graph", "figure"),
        ],
        [
            Input("md3-qabfe-batch-store", "data"),
            Input(SELECTED_TARGET_STORE, "data"),
            Input("qabfe-excluded-store", "data"),
            Input("qabfe-show-excluded-store", "data"),
            Input("qabfe-status-filter", "value"),
            Input("qabfe-flags-filter", "value"),
            Input("qabfe-search-input", "value"),
            Input("qabfe-triage-grid", "selectedRows"),
            Input("qabfe-corr-options", "value"),
        ],
    )
    def _update_qabfe_batch_overview(
        batch_data: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
        excluded_targets: Optional[List[str]],
        show_excl_only: Optional[bool],
        status_filter: Optional[str],
        flags_filter: Optional[List[str]],
        search_query: Optional[str],
        selected_rows: Optional[List[Dict[str, Any]]],
        corr_options: Optional[List[str]],
    ) -> Tuple[Any, ...]:
        targets = list((batch_data or {}).get("targets") or [])
        if len(targets) <= 1:
            return (no_update,) * 12

        excl = [str(t) for t in (excluded_targets or [])]
        stats_payload = compute_qabfe_batch_summary_stats(batch_data or {}, excluded_targets=excl)
        status_counts, flag_opts = qabfe_status_and_flag_counts(targets, excluded_targets=excl)
        filtered = filter_qabfe_targets(
            targets,
            status_filter=status_filter or "all",
            selected_flags=flags_filter or [],
            search_query=search_query or "",
            excluded_targets=excl,
            show_excluded_only=bool(show_excl_only),
        )

        has_exp_active = int((stats_payload.get("metrics") or {}).get("n_with_exp") or 0) > 0
        counts_children = build_summary_count_children(stats_payload, item_label="targets", prefix="qabfe")
        stat_nodes = build_summary_stat_nodes(
            _qabfe_batch_strip_stats(stats_payload),
            has_experimental=has_exp_active,
        )

        excl_n = int(stats_payload["excluded_count"])
        excl_style = {"display": "inline-flex" if excl_n > 0 else "none"}
        excl_label = f"\u25b2 {excl_n} excluded from statistics"
        show_btn_txt = "Show all" if show_excl_only else "Show"

        bar_fig = build_batch_dg_bar_figure(
            batch_data or {},
            theme="light",
            selected_target=selected_target,
            excluded_targets=excl,
            show_title=False,
        )

        chip_opts = build_status_filter_options(status_counts)
        nz_flag_opts = [
            {"label": f"{o['label']} ({o['count']})", "value": o["value"]}
            for o in flag_opts
            if int(o.get("count") or 0) > 0
        ]
        table_node = _render_batch_table(
            html,
            batch_data or {},
            targets_subset=filtered,
            selected_target=selected_target,
            excluded_targets=excl,
        )

        sel_n = len(selected_rows or [])
        bulk_style = {"display": "flex" if sel_n > 0 else "none"}
        bulk_txt = f"{sel_n} selected"

        has_exp = int((stats_payload.get("metrics") or {}).get("n_with_exp") or 0) > 0
        opts_set = set(corr_options or [])
        corr_fig = (
            build_batch_correlation_figure(
                batch_data or {},
                theme="light",
                selected_target=selected_target,
                excluded_targets=excl,
                show_ols=("ols" in opts_set),
                show_quadrants=("quad" in opts_set),
                hover_only_labels=True,
                show_title=False,
                show_stats_annotation=False,
            )
            if has_exp
            else no_update
        )

        return (
            counts_children,
            stat_nodes,
            excl_style,
            excl_label,
            show_btn_txt,
            bar_fig,
            chip_opts,
            nz_flag_opts,
            table_node,
            bulk_style,
            bulk_txt,
            corr_fig,
        )

    @app.callback(
        [
            Output("qabfe-detail-drawer", "className"),
            Output("qabfe-drawer-title", "children"),
            Output("qabfe-drawer-status-pill", "children"),
            Output("qabfe-drawer-reason", "children"),
            Output("qabfe-drawer-summary", "children"),
            Output("qabfe-drawer-exclude-btn", "children"),
            Output("qabfe-drawer-tab-body", "children"),
        ],
        [
            Input(SELECTED_TARGET_STORE, "data"),
            Input("qabfe-drawer-open-store", "data"),
            Input("qabfe-drawer-tabs", "value"),
            Input("md3-qabfe-batch-store", "data"),
            Input("qabfe-excluded-store", "data"),
        ],
    )
    def _update_qabfe_drawer(
        selected_target: Optional[str],
        is_open: Optional[bool],
        active_tab: Optional[str],
        batch_data: Optional[Mapping[str, Any]],
        excluded_targets: Optional[List[str]],
    ) -> Tuple[Any, ...]:
        targets = list((batch_data or {}).get("targets") or [])
        runs = (batch_data or {}).get("runs") or {}
        target_row = next((r for r in targets if r.get("name") == selected_target), None)
        run_data = runs.get(selected_target) if selected_target else None
        drawer_open = bool(is_open and selected_target and (target_row is not None or run_data is not None))
        drawer_cls = "md3-drawer md3-detail-drawer" + (" is-open" if drawer_open else "")
        if not drawer_open:
            return drawer_cls, (selected_target or "Target Details"), [], "", [], "Exclude", []

        info = target_row or run_data or {}
        grade = str(info.get("grade") or "missing").lower()
        reason_txt = format_qabfe_status_reason(info, short=False)
        metrics_nodes = [
            html.Div(
                className="md3-stat-readout",
                children=[html.Span(lbl, className="md3-caption"), html.Strong(val)],
            )
            for lbl, val in _drawer_summary_for_run(target_row, run_data)
        ]
        is_excl = selected_target in set(excluded_targets or [])
        excl_label = "Restore" if is_excl else "Exclude"
        body = _render_qabfe_diagnostic_tab(
            html,
            dcc,
            str(active_tab or "cycle"),
            run_data,
            theme="light",
            in_drawer=True,
        )
        return (
            drawer_cls,
            str(selected_target),
            [status_pill(grade)],
            reason_txt,
            metrics_nodes,
            excl_label,
            body,
        )

    @app.callback(
        Output("qabfe-single-tab-body", "children"),
        [
            Input("qabfe-single-tabs", "value"),
            Input("md3-qabfe-run-store", "data"),
        ],
    )
    def _update_qabfe_single_tab_body(
        active_tab: Optional[str],
        run_data: Optional[Mapping[str, Any]],
    ) -> Any:
        return _render_qabfe_diagnostic_tab(
            html,
            dcc,
            str(active_tab or "cycle"),
            run_data,
            theme="light",
            in_drawer=False,
        )

    @app.callback(
        Output("md3-qabfe-overlap-slot", "children"),
        [
            Input("md3-qabfe-stage-select", "value"),
            Input("md3-qabfe-rep-select", "value"),
        ],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _update_qabfe_overlap_slot(
        stage_key: Optional[str],
        rep_idx: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
    ) -> Any:
        runs = (batch_data or {}).get("runs") or {}
        run_data = runs.get(selected_target) if (runs and selected_target in runs) else (run_store or {})
        return _render_overlap_graph_or_empty(
            dcc,
            run_data,
            stage_key=stage_key,
            rep_idx=int(rep_idx or 0),
            theme="light",
        )

    @app.callback(
        [
            Output("md3-qabfe-compare-metrics", "children"),
            Output("md3-qabfe-compare-graph", "figure"),
            Output("md3-qabfe-compare-graph-wrap", "style"),
        ],
        [
            Input("md3-qabfe-compare-btn", "n_clicks"),
            Input("md3-qabfe-batch-store", "data"),
        ],
        [State("md3-qabfe-compare-qligfep-dir", "value")],
    )
    def _compare_qabfe_vs_qligfep_cb(
        compare_clicks: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        qligfep_dir: Optional[str],
    ) -> Tuple[Any, Any, Dict[str, str]]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""
        if trig_id == "md3-qabfe-compare-btn" and compare_clicks:
            if batch_data and qligfep_dir and str(qligfep_dir).strip():
                try:
                    cmp_res = compare_qabfe_vs_qligfep(batch_data, str(qligfep_dir).strip())
                    has_pairs = bool(cmp_res.get("n_edges", 0))
                    return (
                        format_kpi_cards(cmp_res.get("kpis") or {"n": 0}, html=html),
                        build_abfe_vs_rbfe_figure(cmp_res, theme="light"),
                        {"display": "block" if has_pairs else "none"},
                    )
                except Exception as exc:
                    return (
                        html.Span(f"Comparison error: {exc}", className="md3-caption"),
                        build_abfe_vs_rbfe_figure(None, theme="light"),
                        {"display": "none"},
                    )
            return (
                html.Span("Load a Q-ABFE batch and specify a companion QligFEP directory.", className="md3-caption"),
                build_abfe_vs_rbfe_figure(None, theme="light"),
                {"display": "none"},
            )
        return [], build_abfe_vs_rbfe_figure(None, theme="light"), {"display": "none"}

    @app.callback(
        Output("md3-qabfe-report-status", "children"),
        [Input("qabfe-export-csv-btn", "n_clicks")],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State("qabfe-project-dir-store", "data"),
        ],
    )
    def _export_qabfe_benchmark_csv(
        n_clicks: Optional[int],
        batch_data: Optional[Mapping[str, Any]],
        run_data: Optional[Mapping[str, Any]],
        proj_dir: Optional[str],
    ) -> Any:
        if not n_clicks:
            return no_update
        payload = dict(batch_data) if (batch_data and batch_data.get("targets")) else dict(run_data or {})
        root = Path(str(payload.get("batch_dir") or payload.get("project_dir") or proj_dir or Path.cwd()))
        out_path = root / "reports" / "qabfe_benchmark_metrics.csv"
        export_benchmark_csv("qabfe", payload, output_path=out_path)
        return f"Exported benchmark CSV to {out_path}"

    @app.callback(
        Output("md3-qabfe-conv-slot", "children"),
        [Input("md3-qabfe-conv-stage-select", "value")],
        [
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _update_qabfe_conv_slot(
        stage_key: Optional[str],
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_target: Optional[str],
    ) -> Any:
        runs = (batch_data or {}).get("runs") or {}
        run_data = runs.get(selected_target) if (runs and selected_target in runs) else (run_store or {})
        return _render_conv_graph_or_empty(
            dcc,
            run_data,
            stage_key=stage_key,
            theme="light",
        )

    @app.callback(
        [
            Output("qabfe-resub-open-store", "data"),
            Output("qabfe-resub-targets-store", "data"),
            Output("qabfe-resub-modal", "style"),
            Output("qabfe-resub-legs", "options"),
            Output("qabfe-resub-legs", "value"),
            Output("qabfe-resub-cli-preview", "children"),
            Output("qabfe-resub-files-preview", "children"),
        ],
        [
            Input("qabfe-bulk-resubmit-btn", "n_clicks"),
            Input("qabfe-drawer-resubmit-btn", "n_clicks"),
            Input("qabfe-single-resubmit-btn", "n_clicks"),
            Input("qabfe-resub-close-btn", "n_clicks"),
            Input("qabfe-resub-cancel-btn", "n_clicks"),
            Input("qabfe-resub-write-btn", "n_clicks"),
            Input("qabfe-resub-strategy", "value"),
            Input("qabfe-resub-execution", "value"),
            Input("qabfe-resub-legs", "value"),
            Input("qabfe-resub-extra-reps", "value"),
            Input("qabfe-resub-steps", "value"),
            Input("qabfe-resub-walltime", "value"),
            Input("qabfe-resub-outpath", "value"),
        ],
        [
            State("qabfe-resub-open-store", "data"),
            State("qabfe-resub-targets-store", "data"),
            State("md3-qabfe-batch-store", "data"),
            State("md3-qabfe-run-store", "data"),
            State("qabfe-triage-grid", "selectedRows"),
            State(SELECTED_TARGET_STORE, "data"),
        ],
    )
    def _handle_qabfe_resubmission_dialog(
        bulk_clicks: Optional[int],
        drawer_clicks: Optional[int],
        single_clicks: Optional[int],
        close_clicks: Optional[int],
        cancel_clicks: Optional[int],
        write_clicks: Optional[int],
        strategy: Optional[str],
        execution: Optional[str],
        legs: Optional[List[str]],
        extra_reps: Optional[int],
        steps_str: Optional[str],
        walltime: Optional[str],
        out_path: Optional[str],
        cur_open: Optional[bool],
        cur_targets: Optional[List[str]],
        batch_data: Optional[Mapping[str, Any]],
        run_store: Optional[Mapping[str, Any]],
        selected_rows: Optional[List[Dict[str, Any]]],
        selected_target: Optional[str],
    ) -> Tuple[Any, ...]:
        triggered = getattr(callback_context, "triggered", None) or []
        trig_id = triggered[0].get("prop_id", "").split(".", 1)[0] if triggered else ""

        is_open = bool(cur_open)
        target_names = list(cur_targets or [])
        if trig_id == "qabfe-bulk-resubmit-btn" and bulk_clicks:
            target_names = [
                str(r["name"])
                for r in (selected_rows or [])
                if isinstance(r, dict) and r.get("name")
            ]
            is_open = True
        elif trig_id == "qabfe-drawer-resubmit-btn" and drawer_clicks and selected_target:
            target_names = [str(selected_target)]
            is_open = True
        elif trig_id == "qabfe-single-resubmit-btn" and single_clicks:
            r_name = str((run_store or {}).get("name") or "run")
            target_names = [r_name]
            is_open = True
        elif trig_id in ("qabfe-resub-close-btn", "qabfe-resub-cancel-btn") and (
            close_clicks or cancel_clicks
        ):
            is_open = False

        runs = (batch_data or {}).get("runs") or {}
        sample_run = runs.get(target_names[0]) if (target_names and target_names[0] in runs) else (run_store or {})
        leg_opts = _resubmit_stage_choices(sample_run)
        valid_leg_vals = {o["value"] for o in leg_opts}
        chosen_legs = [lg for lg in (legs or []) if lg in valid_leg_vals]
        if not chosen_legs and leg_opts:
            chosen_legs = [o["value"] for o in leg_opts]

        strat = str(strategy or "failed")
        exec_mode = str(execution or "slurm")
        reps_val = int(extra_reps or 2) if extra_reps is not None else 2
        step_mult = None
        if steps_str and str(steps_str).strip():
            try:
                step_mult = float(str(steps_str).strip())
            except ValueError:
                step_mult = None

        batch_targets = list((batch_data or {}).get("targets") or [])
        proj_root = str((batch_data or {}).get("batch_dir") or (run_store or {}).get("project_dir") or "")
        out_clean = str(out_path or "").strip() or (
            str(Path(proj_root) / "resubmit_selected.sh") if proj_root else "resubmit_selected.sh"
        )
        do_write = trig_id == "qabfe-resub-write-btn" and bool(write_clicks)

        script_chunks = []  # type: List[str]
        if len(batch_targets) > 1:
            sel_dirs = [
                Path(str(t["project_dir"]))
                for t in batch_targets
                if (not target_names or str(t["name"]) in set(target_names)) and t.get("project_dir")
            ]
        elif (run_store or {}).get("project_dir"):
            sel_dirs = [Path(str(run_store["project_dir"]))]
        else:
            sel_dirs = []

        if sel_dirs and chosen_legs:
            for tdir in sel_dirs:
                try:
                    plan = build_qabfe_resubmit_plan(
                        tdir,
                        chosen_legs,
                        strategy=strat,
                        mode=exec_mode,
                        extra_replicates=reps_val,
                        step_multiplier=step_mult,
                        walltime=(str(walltime).strip() if walltime and str(walltime).strip() else None),
                        apply_changes=(do_write and len(sel_dirs) == 1),
                    )
                    script_chunks.append(f"# Target: {tdir.name}\n{plan.get('script_text', '')}")
                except Exception as exc:
                    script_chunks.append(f"# Target: {tdir.name} skipped ({exc})")
            combined_script = "\n\n".join(script_chunks)
            if do_write and len(sel_dirs) > 1:
                Path(out_clean).write_text(combined_script + "\n", encoding="utf-8")
        else:
            combined_script = "#!/bin/bash\n# Select a Q-ABFE target and stages to preview resubmission.\n"

        cmd_parts = [
            "qfep_resubmit",
            "--workflow",
            "qabfe",
        ]
        if proj_root:
            cmd_parts.extend(["--project", shlex.quote(proj_root)])
        cmd_parts.extend(
            [
                "--strategy",
                shlex.quote(strat),
                "--mode",
                shlex.quote(exec_mode),
                "--output",
                shlex.quote(out_clean),
            ]
        )
        if chosen_legs:
            cmd_parts.extend(["--stages", shlex.quote(",".join(chosen_legs))])
        if target_names:
            cmd_parts.extend(["--targets", shlex.quote(",".join(str(t) for t in target_names))])
        if strat == "extend_reps" and reps_val:
            cmd_parts.extend(["--extra-reps", str(int(reps_val))])
        if strat == "extend_md" and step_mult is not None:
            cmd_parts.extend(["--step-multiplier", f"{step_mult:g}"])
        if walltime and str(walltime).strip():
            cmd_parts.extend(["--walltime", shlex.quote(str(walltime).strip())])
        cli_txt = " ".join(cmd_parts)
        files_txt = f"# Written to {out_clean}\n\n{combined_script}" if do_write else combined_script
        if do_write and job_runner is not None:
            try:
                job_runner.append_log(f"[CLI] {cli_txt}")
            except Exception:
                pass

        return (
            is_open,
            target_names,
            {"display": "flex" if is_open else "none"},
            leg_opts,
            chosen_legs,
            cli_txt,
            files_txt,
        )

    @app.callback(
        [
            Output("qabfe-step-inputs-summary", "children"),
            Output("qabfe-step-boresch-summary", "children"),
            Output("qabfe-step-sim-summary", "children"),
            Output("qabfe-step-cluster-summary", "children"),
            Output("md3-qabfe-review-subtitle", "children"),
            Output("md3-qabfe-review-rows", "children"),
            Output("md3-qabfe-review-issues", "children"),
            Output("md3-qabfe-review-cli", "children"),
        ],
        [
            Input("md3-qabfe-ligand-path", "value"),
            Input("md3-qabfe-protein-pdb", "value"),
            Input("md3-qabfe-out-dir", "value"),
            Input("md3-qabfe-lig-resname", "value"),
            Input("md3-qabfe-center", "value"),
            Input("md3-qabfe-sphere-radius", "value"),
            Input("md3-qabfe-mode", "value"),
            Input("md3-qabfe-protocol", "value"),
            Input("md3-qabfe-charge-mode", "value"),
            Input("md3-qabfe-softcore", "value"),
            Input("md3-qabfe-ff", "value"),
            Input("md3-qabfe-timestep", "value"),
            Input("md3-qabfe-hmr-mass", "value"),
            Input("md3-qabfe-fast-nonbond-toggle", "value"),
            Input("md3-qabfe-nb-precision", "value"),
            Input("md3-qabfe-cluster", "value"),
            Input("md3-qabfe-replicates", "value"),
            Input("md3-qabfe-temperature", "value"),
            Input("md3-qabfe-n-restr", "value"),
            Input("md3-qabfe-n-elec", "value"),
            Input("md3-qabfe-n-vdw", "value"),
            Input("md3-qabfe-prod-steps", "value"),
            Input("md3-qabfe-n-switches", "value"),
            Input("md3-qabfe-switch-steps", "value"),
            Input("md3-qabfe-setup-flags", "value"),
            Input("md3-qabfe-scratch-dir", "value"),
            Input("md3-qabfe-hmr-toggle", "value"),
            Input("md3-qabfe-hmr-qatoms-toggle", "value"),
            Input("md3-qabfe-boresch-store", "data"),
            Input("md3-qabfe-thermostat", "value"),
            Input("md3-qabfe-tau-t", "value"),
            Input("md3-qabfe-membrane", "value"),
            Input("md3-qabfe-neutralize-sphere", "value"),
            Input("md3-qabfe-coion-env-restraint-k", "value"),
            Input("md3-qabfe-vdw-complex-ns", "value"),
            Input("md3-qabfe-hrex-toggle", "value"),
            Input("md3-qabfe-hrex-stages", "value"),
            Input("md3-qabfe-gcmc-toggle", "value"),
            Input("md3-qabfe-gcmc-radius", "value"),
            Input("md3-qabfe-gcmc-ghost-waters", "value"),
        ],
    )
    def _update_qabfe_review_and_steps(
        ligand_path,
        protein_pdb,
        out_dir,
        lig_resname,
        center_str,
        sphere_radius,
        mode_val,
        protocol_val,
        charge_mode,
        softcore,
        ff_val,
        timestep,
        hmr_mass,
        fast_nonbond_toggle,
        nb_precision,
        cluster_val,
        replicates,
        temperature,
        n_restr,
        n_elec,
        n_vdw,
        prod_steps,
        n_switches,
        switch_steps,
        setup_flags,
        scratch_dir,
        hmr_toggle,
        hmr_qatoms_toggle,
        boresch_state,
        thermostat=None,
        tau_t=None,
        membrane_preset=None,
        neutralize_sphere=None,
        coion_env_restraint_k=None,
        vdw_complex_ns=None,
        hrex_toggle=None,
        hrex_stages=None,
        gcmc_toggle=None,
        gcmc_radius=None,
        gcmc_ghost_waters=None,
    ):
        info = _compute_qabfe_review_and_steps(
            ligand_path=ligand_path,
            protein_pdb=protein_pdb,
            out_dir=out_dir,
            lig_resname=lig_resname,
            center_str=center_str,
            sphere_radius=sphere_radius,
            mode_val=mode_val,
            protocol_val=protocol_val,
            charge_mode=charge_mode,
            softcore=softcore,
            ff_val=ff_val,
            timestep=timestep,
            hmr_mass=hmr_mass,
            fast_nonbond_toggle=fast_nonbond_toggle,
            nb_precision=nb_precision,
            cluster_val=cluster_val,
            replicates=replicates,
            temperature=temperature,
            n_restr=n_restr,
            n_elec=n_elec,
            n_vdw=n_vdw,
            prod_steps=prod_steps,
            n_switches=n_switches,
            switch_steps=switch_steps,
            setup_flags=setup_flags,
            scratch_dir=scratch_dir,
            hmr_toggle=hmr_toggle,
            hmr_qatoms_toggle=hmr_qatoms_toggle,
            boresch_state=boresch_state,
            thermostat=thermostat,
            tau_t=tau_t,
            membrane_preset=membrane_preset,
            neutralize_sphere=neutralize_sphere,
            coion_env_restraint_k=coion_env_restraint_k,
            vdw_complex_ns=vdw_complex_ns,
            hrex_toggle=hrex_toggle,
            hrex_stages=hrex_stages,
            gcmc_toggle=gcmc_toggle,
            gcmc_radius=gcmc_radius,
            gcmc_ghost_waters=gcmc_ghost_waters,
        )
        sums = info["step_summaries"]
        rows_el = [
            html.Div(
                className="md3-review-row",
                children=[html.Span(lbl, className="md3-caption"), html.Span(val, className="md3-num")],
            )
            for lbl, val in info["review_rows"]
        ]
        issue_nodes = [
            html.A(
                f"\u25b2 {iss['message']}",
                href=f"#{iss['target_id']}",
                className="md3-review-issue",
            )
            for iss in info["issues"]
        ]
        return (
            sums["inputs"],
            sums["boresch"],
            sums["sim"],
            sums["cluster"],
            info["subtitle"],
            rows_el,
            issue_nodes,
            info["cli_command"],
        )

    @app.callback(
        Output({"type": "md3-hook-setup-intent", "index": "qabfe"}, "data"),
        [Input("qabfe-duplicate-new-btn", "n_clicks")],
        [State("qabfe-project-dir-store", "data")],
    )
    def _trigger_qabfe_duplicate(n_dup: Optional[int], proj_dir: Optional[str]) -> Any:
        if not n_dup:
            return no_update
        return {"intent": "duplicate", "source_path": proj_dir or "", "nonce": int(time.time() * 1000)}

    @app.callback(
        [Output("qabfe-status-filter", "value")],
        [Input({"type": "qabfe-strip-chip", "index": ALL}, "n_clicks")],
        [State("qabfe-status-filter", "value")],
    )
    def _click_qabfe_strip_chip(clicks: Any, cur_status: Optional[str]) -> Tuple[Any]:
        trig = getattr(callback_context, "triggered", None) or []
        if not trig or not trig[0].get("value"):
            return (no_update,)
        try:
            key = str(json.loads(str(trig[0]["prop_id"]).rsplit(".", 1)[0]).get("index") or "")
        except (TypeError, ValueError):
            return (no_update,)
        if not key:
            return (no_update,)
        return ("all" if str(cur_status or "all") == key else key,)

