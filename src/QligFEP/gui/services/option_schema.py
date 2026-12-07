"""Unified per-workflow option schema, protocol presets, CLI builder, and provenance lookup.

Single source of truth shared across QligFEP, QresFEP, Q-ABFE, and Q-ABFE Batch:
- option types, defaults, valid choices, and CLI flag mappings
- named Protocol Presets (validated vs experimental)
- schema-driven validation (4 fs -> hmr_qatoms)
- manifest ``config`` + top-level field resolution for :mod:`provenance`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from QligFEP.forcefields.registry import default_forcefield, list_forcefields
from QligFEP.settings.settings import CLUSTER_DICT

DEFAULT_CLUSTER = "ILF" if "ILF" in CLUSTER_DICT else next(iter(sorted(CLUSTER_DICT.keys())))


@dataclass(frozen=True)
class OptionSpec:
    """Declarative specification for one workflow setup option."""

    key: str
    cli_flag: Optional[str] = None
    option_type: str = "str"  # str | int | float | bool | bool_neg | coords | list | csv_coords
    default: Any = None
    choices: Tuple[Any, ...] = ()
    manifest_keys: Tuple[str, ...] = ()
    required: bool = False
    omit_if_none: bool = True
    omit_if_default: bool = False
    experimental: bool = False
    label: str = ""
    help_text: str = ""


@dataclass(frozen=True)
class ProtocolPreset:
    """Named preset mapping onto schema-validated workflow parameters."""

    preset_id: str
    label: str
    tier: str  # "validated" | "experimental"
    description: str
    workflows: Tuple[str, ...]
    params: Dict[str, Any]


PROTOCOL_PRESETS: Tuple[ProtocolPreset, ...] = (
    ProtocolPreset(
        preset_id="standard_2fs",
        label="Standard 2 fs [validated]",
        tier="validated",
        description="Qualified 2.0 fs default without HMR using CSVR thermostat.",
        workflows=("qligfep", "qresfep", "qabfe", "qabfe_batch"),
        params={
            "timestep": "2fs",
            "hmr_mass": 0.0,
            "hmr_qatoms": False,
            "thermostat": "csvr",
            "tau_t": 100.0,
        },
    ),
    ProtocolPreset(
        preset_id="fast_3fs_hmr",
        label="Fast 3 fs HMR [validated]",
        tier="validated",
        description="3.0 fs HMR (2.5 amu solvent/protein hydrogens, Q-atom HMR off, CSVR).",
        workflows=("qligfep", "qresfep", "qabfe", "qabfe_batch"),
        params={
            "timestep": "3fs",
            "hmr_mass": 2.5,
            "hmr_qatoms": False,
            "thermostat": "csvr",
            "tau_t": 100.0,
        },
    ),
    ProtocolPreset(
        preset_id="membrane_gpcr",
        label="Membrane GPCR [validated]",
        tier="validated",
        description="28 A sphere, membrane preset on, boundary neutralization + co-ion restraint, 0.5 ns complex/3.vdw.",
        workflows=("qligfep", "qresfep", "qabfe", "qabfe_batch"),
        params={
            "timestep": "2fs",
            "hmr_mass": 0.0,
            "hmr_qatoms": False,
            "thermostat": "csvr",
            "tau_t": 100.0,
            "membrane": "on",
            "sphere_radius": 28.0,
            "neutralize_sphere": "boundary_titrate",
            "coion_env_restraint_k": 2.5,
            "vdw_complex_ns": 0.5,
        },
    ),
    ProtocolPreset(
        preset_id="experimental_4fs",
        label="Experimental 4 fs HMR [experimental]",
        tier="experimental",
        description="Experimental 4.0 fs HMR (3.024 amu + mandatory Q-atom HMR + CSVR).",
        workflows=("qligfep", "qresfep", "qabfe", "qabfe_batch"),
        params={
            "timestep": "4fs",
            "hmr_mass": 3.024,
            "hmr_qatoms": True,
            "thermostat": "csvr",
            "tau_t": 100.0,
        },
    ),
)

PROTOCOL_PRESETS_BY_ID: Dict[str, ProtocolPreset] = {p.preset_id: p for p in PROTOCOL_PRESETS}


def _build_qabfe_common_specs() -> Dict[str, OptionSpec]:
    ffs = tuple(list_forcefields("qabfe"))
    return {
        "protein_pdb": OptionSpec("protein_pdb", "--protein", "str", None, (), ("protein_pdb",), label="Protein PDB"),
        "water_pdb": OptionSpec("water_pdb", "--water", "str", None, (), ("water_pdb", "water"), label="Water Sphere PDB"),
        "out_dir": OptionSpec("out_dir", "--out", "str", "qabfe_run", (), ("out_dir",), required=True, omit_if_none=False, label="Output Directory"),
        "mode": OptionSpec("mode", "--mode", "str", "abfe", ("abfe", "hydration"), ("mode",), label="Calculation Mode"),
        "protocol": OptionSpec("protocol", "--protocol", "str", "eq", ("eq", "neq"), ("protocol",), label="Protocol"),
        "force_field": OptionSpec("force_field", "--ff", "str", default_forcefield("qabfe"), ffs, ("forcefield", "ff", "force_field"), label="Force Field"),
        "charge_mode": OptionSpec("charge_mode", "--charge-mode", "str", "auto", ("auto", "coion", "pb", "none"), ("charge_mode",), label="Charge Mode"),
        "softcore_method": OptionSpec("softcore_method", "--softcore-method", "str", "beutler", ("beutler", "gapsys"), ("softcore_method", "softcore"), label="Softcore"),
        "cluster": OptionSpec("cluster", "--cluster", "str", DEFAULT_CLUSTER, (), ("cluster",), label="Cluster Profile"),
        "replicates": OptionSpec("replicates", "--replicates", "int", 5, (), ("replicates",), label="Replicates"),
        "temperature": OptionSpec("temperature", "--temperature", "float", 298.15, (), ("temperature_K", "temperature"), label="Temperature (K)"),
        "sphere_radius": OptionSpec("sphere_radius", "--sphere-radius", "float", 25.0, (), ("sphere_radius_A", "sphere_radius"), label="Sphere Radius (A)"),
        "sphere_center": OptionSpec("sphere_center", "--sphere-center", "csv_coords", None, (), ("sphere_center",), label="Sphere Center"),
        "center": OptionSpec("center", "--center", "coords", None, (), ("center",), label="Center XYZ"),
        "lig_resname": OptionSpec("lig_resname", "--lig-resname", "str", "LIG", (), ("lig_resname",), omit_if_default=True, label="Ligand Resname"),
        "cysbond": OptionSpec("cysbond", "--cysbond", "str", "auto", (), ("cysbond",), omit_if_default=True, label="Cysbonds"),
        "timestep": OptionSpec("timestep", "--timestep", "str", "2fs", ("1fs", "2fs", "3fs", "4fs"), ("timestep",), label="Timestep"),
        "hmr_mass": OptionSpec("hmr_mass", "--hmr-mass", "float", 0.0, (), ("hmr_mass",), label="HMR Mass (amu)"),
        "hmr_qatoms": OptionSpec("hmr_qatoms", "--hmr-qatoms", "bool", False, (), ("hmr_qatoms",), label="HMR on Q-atoms"),
        "fast_nonbond": OptionSpec("fast_nonbond", "--fast-nonbond", "str", None, ("on", "off"), ("fast_nonbond",), label="Fast Nonbond"),
        "nb_precision": OptionSpec("nb_precision", "--nb-precision", "str", None, ("double", "mixed"), ("nb_precision",), label="NB Precision"),
        "thermostat": OptionSpec("thermostat", "--thermostat", "str", None, ("berendsen", "csvr"), ("thermostat",), label="Thermostat"),
        "tau_t": OptionSpec("tau_t", "--tau-t", "float", None, (), ("tau_t",), label="tau_t (fs)"),
        "compact_outputs": OptionSpec("compact_outputs", "--compact-outputs", "bool_neg", None, (), ("compact_outputs",), label="Compact Outputs"),
        "scratch_dir": OptionSpec("scratch_dir", "--scratch-dir", "str", None, (), ("scratch_dir",), label="Scratch Dir"),
        "n_restr_windows": OptionSpec("n_restr_windows", "--n-restr-windows", "int", None, (), ("n_restr_windows",), label="Restraint Windows"),
        "n_elec_windows": OptionSpec("n_elec_windows", "--n-elec-windows", "int", None, (), ("n_elec_windows",), label="Elec Windows"),
        "n_vdw_windows": OptionSpec("n_vdw_windows", "--n-vdw-windows", "int", None, (), ("n_vdw_windows",), label="vdW Windows"),
        "prod_steps": OptionSpec("prod_steps", "--prod-steps", "int", None, (), ("prod_steps",), label="Prod Steps"),
        "n_switches": OptionSpec("n_switches", "--n-switches", "int", None, (), ("n_switches_per_rep", "n_switches"), label="NEQ Switches"),
        "switch_steps": OptionSpec("switch_steps", "--switch-steps", "int", None, (), ("switch_steps",), label="NEQ Switch Steps"),
        "membrane": OptionSpec("membrane", "--membrane", "tri", "off", ("auto", "on", "off"), ("membrane", "membrane_preset"), omit_if_default=True, label="Membrane Preset"),
        "neutralize_sphere": OptionSpec("neutralize_sphere", "--neutralize-sphere", "str", "boundary_titrate", ("boundary_titrate", "counterions", "off"), ("neutralize_sphere",), omit_if_default=True, label="Sphere Neutralization"),
        "coion_env_restraint_k": OptionSpec("coion_env_restraint_k", "--coion-env-restraint-k", "float", 0.0, (), ("coion_env_restraint_k",), omit_if_default=True, label="Co-ion Restraint k"),
        "vdw_complex_ns": OptionSpec("vdw_complex_ns", "--vdw-complex-ns", "float", None, (), ("vdw_complex_ns",), label="complex/3.vdw Length (ns)"),
        "hrex": OptionSpec("hrex", "--hrex", "bool", False, (), ("hrex",), label="Enable HREX"),
        "hrex_stages": OptionSpec("hrex_stages", "--hrex-stages", "list", None, (), ("hrex_stages",), label="HREX Stages"),
        "gcmc": OptionSpec("gcmc", "--gcmc", "bool", False, (), ("gcmc",), label="Active-Site GCMC"),
        "gcmc_radius": OptionSpec("gcmc_radius", "--gcmc-radius", "float", None, (), ("gcmc_radius_A", "gcmc_radius"), label="GCMC Radius (A)"),
        "gcmc_ghost_waters": OptionSpec("gcmc_ghost_waters", "--gcmc-ghost-waters", "int", None, (), ("gcmc_ghost_waters",), label="GCMC Ghost Waters"),
        "dry_run": OptionSpec("dry_run", "--dry-run", "bool", False, (), ("dry_run",), label="Dry Run"),
        "skip_pb": OptionSpec("skip_pb", "--skip-pb", "bool", False, (), ("skip_pb",), label="Skip APBS"),
        "smoke": OptionSpec("smoke", "--smoke", "bool", False, (), ("smoke",), label="Smoke Schedule"),
    }


def _build_qabfe_specs() -> Dict[str, OptionSpec]:
    specs = {
        "ligand_path": OptionSpec("ligand_path", "--ligand", "str", None, (), ("ligand_path", "ligand_sdf", "ligand_pdb"), label="Ligand Structure"),
        **_build_qabfe_common_specs(),
    }
    return specs


def _build_qabfe_batch_specs() -> Dict[str, OptionSpec]:
    specs = {
        "batch_sdf": OptionSpec("batch_sdf", "--sdf-batch", "str", None, (), ("sdf_path", "batch_sdf", "ligand_path"), required=True, label="Batch SDF / Directory"),
        "exp_key": OptionSpec("exp_key", "--exp-key", "str", "r_exp_dg", (), ("exp_key",), label="Experimental dG Key"),
        "workers": OptionSpec("workers", "--workers", "int", 4, (), ("workers",), label="Parallel Workers"),
        **_build_qabfe_common_specs(),
    }
    return specs


def _build_qligfep_specs() -> Dict[str, OptionSpec]:
    ffs = tuple(list_forcefields("qligfep"))
    return {
        "lig1": OptionSpec("lig1", "-l1", "str", None, (), ("lig1",), required=True),
        "lig2": OptionSpec("lig2", "-l2", "str", None, (), ("lig2",), required=True),
        "force_field": OptionSpec("force_field", "-FF", "str", default_forcefield("qligfep"), ffs, ("forcefield", "FF", "force_field")),
        "system": OptionSpec("system", "-s", "str", "protein", ("water", "protein", "vacuum"), ("system",)),
        "cluster": OptionSpec("cluster", "-c", "str", DEFAULT_CLUSTER, (), ("cluster",)),
        "temperature": OptionSpec("temperature", "-T", "float", 298.0, (), ("temperature",)),
        "sphere_radius": OptionSpec("sphere_radius", "-r", "float", 25.0, (), ("sphere_radius", "sphereradius")),
        "water_radius": OptionSpec("water_radius", "--water-radius", "float", None, (), ("water_radius",)),
        "sphere_center": OptionSpec("sphere_center", "--sphere-center", "csv_coords", None, (), ("sphere_center",)),
        "replicates": OptionSpec("replicates", "-R", "int", 5, (), ("replicates",)),
        "windows": OptionSpec("windows", "-w", "int", 11, (), ("windows",)),
        "sampling": OptionSpec("sampling", "-S", "str", "sigmoidal", ("linear", "sigmoidal", "exponential", "reverse_exponential", "custom"), ("sampling",)),
        "start": OptionSpec("start", "-l", "str", "1", ("1", "0.5"), ("start",)),
        "timestep": OptionSpec("timestep", "-ts", "str", "2fs", ("1fs", "2fs", "3fs", "4fs"), ("timestep",)),
        "hmr_mass": OptionSpec("hmr_mass", "--hmr-mass", "float", 0.0, (), ("hmr_mass",)),
        "hmr_qatoms": OptionSpec("hmr_qatoms", "--hmr-qatoms", "bool", False, (), ("hmr_qatoms",)),
        "softcore_method": OptionSpec("softcore_method", "-sc", "str", "standard", ("standard", "beutler", "gapsys"), ("softcore_method",)),
        "charge_method": OptionSpec("charge_method", "-cm", "str", "ion_match", ("none", "ion_match", "coalchemical_water"), ("charge_method",)),
        "protocol": OptionSpec("protocol", "--neq", "neq_flag", "eq", ("eq", "neq"), ("protocol",)),
        "fast_nonbond": OptionSpec("fast_nonbond", "--fast-nonbond", "str", None, ("on", "off"), ("fast_nonbond",)),
        "nb_precision": OptionSpec("nb_precision", "--nb-precision", "str", "double", ("double", "mixed"), ("nb_precision",), omit_if_default=True),
        "thermostat": OptionSpec("thermostat", "--thermostat", "str", None, ("berendsen", "csvr"), ("thermostat",)),
        "tau_t": OptionSpec("tau_t", "--tau-t", "float", None, (), ("tau_t",)),
        "parallel_chains": OptionSpec("parallel_chains", "--parallel-chains", "bool", False, (), ("parallel_chains",)),
        "lambda_file": OptionSpec("lambda_file", "--lambda-file", "str", None, (), ("lambda_file",)),
        "minimize": OptionSpec("minimize", "--minimize", "bool", False, (), ("minimize",)),
        "production": OptionSpec("production", "--production", "bool", False, (), ("production",)),
        "compact_outputs": OptionSpec("compact_outputs", "--compact-outputs", "bool_neg", None, (), ("compact_outputs",)),
        "scratch_dir": OptionSpec("scratch_dir", "--scratch-dir", "str", None, (), ("scratch_dir",)),
        "cysbonds": OptionSpec("cysbonds", "-b", "str", None, (), ("cysbonds", "cysbond")),
        "wath": OptionSpec("wath", "-wath", "float", None, (), ("wath",)),
    }


def _build_qresfep_specs() -> Dict[str, OptionSpec]:
    ffs = tuple(list_forcefields("qresfep"))
    return {
        "structure": OptionSpec("structure", "-i", "str", None, (), ("structure",), required=True),
        "mutations": OptionSpec("mutations", "-m", "list", None, (), ("mutations",), required=True),
        "chain": OptionSpec("chain", "-mc", "str", "A", (), ("chain",), required=True),
        "cluster": OptionSpec("cluster", "-c", "str", DEFAULT_CLUSTER, (), ("cluster",), required=True),
        "force_field": OptionSpec("force_field", "-FF", "str", default_forcefield("qresfep"), ffs, ("force_field", "forcefield")),
        "sphere_radius": OptionSpec("sphere_radius", "-r", "float", 25.0, (), ("radius_A", "radius", "sphere_radius")),
        "neutralization_offset": OptionSpec("neutralization_offset", "-nbo", "float", 3.0, (), ("neutralization_offset", "nbo")),
        "center": OptionSpec("center", "-cog", "coords", None, (), ("center", "shared_center")),
        "tripeptide_flanks": OptionSpec("tripeptide_flanks", "-t", "str", "A", ("A", "G", "X", "Z"), ("tripeptide_flanks", "flanks")),
        "windows": OptionSpec("windows", "-w", "int", 25, (), ("windows",)),
        "sampling": OptionSpec("sampling", "-s", "str", "exponential", ("linear", "sigmoidal", "exponential", "reverse_exponential"), ("sampling",)),
        "start": OptionSpec("start", "-l", "str", "1", ("1", "0.5", "0"), ("start",)),
        "timestep": OptionSpec("timestep", "-ts", "str", "2fs", ("1fs", "2fs", "3fs", "4fs"), ("timestep",)),
        "temperature": OptionSpec("temperature", "-T", "str", "298", (), ("temperature",)),
        "replicates": OptionSpec("replicates", "-R", "int", 10, (), ("replicates",)),
        "production_steps": OptionSpec("production_steps", "-ps", "int", 10000, (), ("production_steps", "prod_steps")),
        "softcore_method": OptionSpec("softcore_method", "-sc", "str", "standard", ("standard", "gapsys", "beutler"), ("softcore_method",)),
        "workdir": OptionSpec("workdir", "-o", "str", "./qresfep_run", (), ("workdir", "out_dir")),
        "hmr_mass": OptionSpec("hmr_mass", "--hmr-mass", "float", 0.0, (), ("hmr_mass",)),
        "hmr_qatoms": OptionSpec("hmr_qatoms", "--hmr-qatoms", "bool", False, (), ("hmr_qatoms",)),
        "fast_nonbond": OptionSpec("fast_nonbond", "--fast-nonbond", "str", None, ("on", "off"), ("fast_nonbond",)),
        "nb_precision": OptionSpec("nb_precision", "--nb-precision", "str", None, ("double", "mixed"), ("nb_precision",)),
        "thermostat": OptionSpec("thermostat", "--thermostat", "str", None, ("berendsen", "csvr"), ("thermostat",)),
        "tau_t": OptionSpec("tau_t", "--tau-t", "float", None, (), ("tau_t",)),
        "compact_outputs": OptionSpec("compact_outputs", "--compact-outputs", "bool_neg", None, (), ("compact_outputs",)),
        "scratch_dir": OptionSpec("scratch_dir", "--scratch-dir", "str", None, (), ("scratch_dir",)),
        "eq5_steps": OptionSpec("eq5_steps", "-eqs", "int", None, (), ("eq5_steps",)),
        "mp_dir": OptionSpec("mp_dir", "-mp", "str", None, (), ("mp_dir",)),
        "cofactors": OptionSpec("cofactors", "-cof", "list", None, (), ("cofactors",)),
        "protocol_preset": OptionSpec("protocol_preset", "--protocol", "str", "custom", ("qresfep2", "manuscript", "custom"), ("protocol_preset",), omit_if_default=True),
    }


WORKFLOW_OPTION_SCHEMAS: Dict[str, Dict[str, OptionSpec]] = {
    "qligfep": _build_qligfep_specs(),
    "qresfep": _build_qresfep_specs(),
    "qabfe": _build_qabfe_specs(),
    "qabfe_batch": _build_qabfe_batch_specs(),
}

_WORKFLOW_PROGS: Dict[str, str] = {
    "qligfep": "qligfep",
    "qresfep": "setup_resFEP",
    "qabfe": "qabfe",
    "qabfe_batch": "qabfe_batch",
}


def get_workflow_schema(workflow: str) -> Dict[str, OptionSpec]:
    """Return the option schema dict for ``workflow`` (``qligfep|qresfep|qabfe|qabfe_batch``)."""
    wf = str(workflow or "").strip().lower()
    if wf not in WORKFLOW_OPTION_SCHEMAS:
        raise ValueError(f"Unknown workflow {workflow!r}; expected one of {sorted(WORKFLOW_OPTION_SCHEMAS)}")
    return WORKFLOW_OPTION_SCHEMAS[wf]


def get_protocol_preset_options(workflow: str = "qabfe") -> List[Dict[str, str]]:
    """Return dropdown options for named Protocol Presets applicable to ``workflow``."""
    wf = str(workflow or "qabfe").strip().lower()
    return [
        {"label": p.label, "value": p.preset_id}
        for p in PROTOCOL_PRESETS
        if wf in p.workflows
    ]


def apply_protocol_preset(
    preset_id: str,
    workflow: str = "qabfe",
    current: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Merge named preset ``preset_id`` onto ``current`` filtered by ``workflow`` schema."""
    pid = str(preset_id or "").strip()
    if pid not in PROTOCOL_PRESETS_BY_ID:
        raise ValueError(f"Unknown protocol preset {preset_id!r}; expected one of {sorted(PROTOCOL_PRESETS_BY_ID)}")
    preset = PROTOCOL_PRESETS_BY_ID[pid]
    schema = get_workflow_schema(workflow)
    merged = dict(current or {})
    for k, v in preset.params.items():
        if k in schema:
            merged[k] = v
    return merged


def _coerce_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("on", "true", "1", "yes")
    if isinstance(val, (list, tuple, set)):
        return "on" in val or True in val
    return bool(val)


def _normalize_timestep_value(val: Any) -> Optional[str]:
    if val is None or val == "":
        return None
    s = str(val).strip().lower()
    if s in ("1fs", "2fs", "3fs", "4fs"):
        return s
    try:
        num = float(s.rstrip("fs"))
        if abs(num - round(num)) < 1e-6 and int(round(num)) in (1, 2, 3, 4):
            return f"{int(round(num))}fs"
    except (TypeError, ValueError):
        pass
    return s


def validate_schema_options(workflow: str, values: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """Validate option mapping against ``workflow`` schema, returning ``(errors, warnings)``."""
    schema = get_workflow_schema(workflow)
    errors: List[str] = []
    warnings: List[str] = []

    for key, spec in schema.items():
        val = values.get(key, spec.default)
        if spec.required and (val is None or val == "" or val == []):
            errors.append(f"Missing required option {spec.label or key!r}.")
            continue
        if val is None or val == "":
            continue
        if spec.choices and val not in spec.choices:
            if not (spec.option_type == "tri" and isinstance(val, bool)):
                errors.append(f"Invalid {key}={val!r}; expected one of {spec.choices}.")

    ts = _normalize_timestep_value(values.get("timestep", schema["timestep"].default if "timestep" in schema else None))
    hmr_q = _coerce_bool(values.get("hmr_qatoms", False))
    if ts == "4fs" and not hmr_q:
        errors.append("4fs timestep requires hmr_qatoms=True (--hmr-qatoms) so perturbed Q-atoms are repartitioned.")
    if ts in ("3fs", "4fs"):
        warnings.append(f"Timestep {ts} uses HMR and should be verified against 2 fs.")

    return errors, warnings


def resolve_manifest_config_field(
    workflow: str,
    key: str,
    manifest: Optional[Mapping[str, Any]],
    manifest_cfg: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Resolve ``key`` using ``workflow`` schema: ``manifest['config']`` first, then top-level ``manifest``."""
    schema = WORKFLOW_OPTION_SCHEMAS.get(str(workflow or "").lower(), {})
    spec = schema.get(key)
    lookup: Tuple[str, ...] = spec.manifest_keys if (spec and spec.manifest_keys) else (key,)
    cfg = manifest_cfg if isinstance(manifest_cfg, Mapping) else {}
    top = manifest if isinstance(manifest, Mapping) else {}
    for rk in lookup:
        val = cfg.get(rk)
        if val is not None and val != "":
            return val
        val = top.get(rk)
        if val is not None and val != "":
            return val
    return None


def _fmt_num(val: float) -> str:
    return f"{float(val):g}"


def build_cli_tokens_from_schema(
    workflow: str,
    values: Mapping[str, Any],
    *,
    prog: Optional[str] = None,
    keys: Optional[Iterable[str]] = None,
) -> List[str]:
    """Emit ``argparse``-compatible CLI tokens for ``workflow`` driven by ``WORKFLOW_OPTION_SCHEMAS``."""
    wf = str(workflow or "").strip().lower()
    schema = get_workflow_schema(wf)
    ordered = list(keys) if keys is not None else list(schema.keys())
    toks: List[str] = [prog or _WORKFLOW_PROGS[wf]]

    for key in ordered:
        spec = schema.get(key)
        if spec is None or not spec.cli_flag:
            continue
        if key not in values:
            continue
        val = values.get(key)
        if val is None or val == "":
            if spec.omit_if_none:
                continue
        if spec.omit_if_default and val == spec.default:
            continue

        otype = spec.option_type
        flag = spec.cli_flag

        if otype == "bool":
            if _coerce_bool(val):
                toks.append(flag)
        elif otype == "bool_neg":
            if val is True:
                toks.append(flag)
            elif val is False:
                toks.append("--no-" + flag.lstrip("-"))
        elif otype == "tri":
            s = "on" if val is True else ("off" if val is False else str(val).strip().lower())
            if s in ("on", "auto"):
                toks.extend([flag, s])
        elif otype == "neq_flag":
            if str(val).strip().lower() == "neq":
                toks.append(flag)
        elif otype == "coords":
            if isinstance(val, (list, tuple)) and len(val) == 3:
                toks.extend([flag, _fmt_num(val[0]), _fmt_num(val[1]), _fmt_num(val[2])])
            elif isinstance(val, str) and val.strip():
                parts = [p for p in val.replace(",", " ").split() if p]
                if len(parts) == 3:
                    toks.extend([flag, *parts])
        elif otype == "csv_coords":
            if isinstance(val, (list, tuple)) and len(val) == 3:
                csv_s = ",".join(_fmt_num(v) for v in val)
            else:
                parts = [p.strip() for p in str(val).replace(",", " ").split() if p.strip()]
                csv_s = ",".join(parts) if len(parts) == 3 else str(val).strip()
            if csv_s:
                if wf == "qligfep" and csv_s.startswith("-"):
                    toks.append(f"{flag}={csv_s}")
                else:
                    toks.extend([flag, csv_s])
        elif otype == "list":
            items = (
                [str(x) for x in val]
                if isinstance(val, (list, tuple))
                else [t for t in str(val).replace(",", " ").split() if t]
            )
            if items:
                toks.extend([flag, *items])
        elif otype == "int":
            toks.extend([flag, str(int(float(val)))])
        elif otype == "float":
            if key == "hmr_mass" and float(val) <= 0.0:
                continue
            toks.extend([flag, _fmt_num(float(val))])
        else:
            if key == "timestep":
                ts = _normalize_timestep_value(val)
                if ts not in ("1fs", "2fs", "3fs", "4fs"):
                    continue
                toks.extend([flag, ts])
            else:
                toks.extend([flag, str(val)])
    return toks


__all__ = [
    "DEFAULT_CLUSTER",
    "OptionSpec",
    "PROTOCOL_PRESETS",
    "PROTOCOL_PRESETS_BY_ID",
    "WORKFLOW_OPTION_SCHEMAS",
    "apply_protocol_preset",
    "build_cli_tokens_from_schema",
    "get_protocol_preset_options",
    "get_workflow_schema",
    "resolve_manifest_config_field",
    "validate_schema_options",
]
