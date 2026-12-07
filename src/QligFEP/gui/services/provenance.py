"""Read-only setup provenance parser for Q-FEP GUI v3.1 (§2.3).

Recovers actual setup parameters from existing project directories on disk
strictly read-only (never writes files or creates cache directories) and
never invents default values when a parameter cannot be proven from disk.

Precedence:
1. ``qfep_project.json`` -> ``source="recorded"``
2. Q-ABFE ``run_manifest.json`` -> ``source="recorded"``
3. Mapping JSONs (``mapping.json`` / ``lomap.json`` / ``qmap.json``) & run-tree
   files (``fep_config.json``, ``inputfiles/md_*.inp``, ``run*.sh``, ``FEP1/<T>/``,
   ``boresch_params.json``, root ``*.pdb`` / ``*.sdf`` / ``*.smi``) -> ``source="inferred"``
4. Unrecoverable -> ``value=None, source="unknown"``
"""

import json
import os
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union


from QligFEP.forcefields.registry import FORCEFIELDS

_STAGE_CLUSTER_RE = re.compile(r"^run([A-Za-z0-9_]+)\.sh$")
_SLURM_RUN_RE = re.compile(r"^slurm\.run\d+.*\.out$")
_RESFEP_DIR_RE = re.compile(r"^FEP_([A-Z]{3}\d+[A-Z]{3})$")
_SBATCH_ARRAY_RE = re.compile(r"#SBATCH\s+--array\s*=\s*(\d+)\s*-\s*(\d+)")
_SEEDS_RE = re.compile(r"seeds\s*=\s*\(([^)]+)\)")
_STEPSIZE_RE = re.compile(r"^\s*stepsize\s+([0-9]+(?:\.[0-9]+)?)\b", re.MULTILINE | re.IGNORECASE)
_STEPS_RE = re.compile(r"^\s*steps\s+(\d+)\b", re.MULTILINE | re.IGNORECASE)
_RADIUS_RE = re.compile(r"^\s*shell_radius\s+([0-9]+(?:\.[0-9]+)?)\b", re.MULTILINE | re.IGNORECASE)
_TEMP_LINE_RE = re.compile(r"^\s*temperature\s+([0-9]+(?:\.[0-9]+)?)\b", re.MULTILINE | re.IGNORECASE)
_TOPOLOGY_RE = re.compile(r"^\s*topology\s+(\S+)", re.MULTILINE | re.IGNORECASE)
_PARAM_LINE_RE = re.compile(
    "(" + "|".join(re.escape(k) for k in list(FORCEFIELDS.keys()) + ["AMBER"]) + ")",
    re.IGNORECASE,
)


def prov_value(
    value: Any,
    source: str = "unknown",
    origin: str = "",
    *,
    mixed: bool = False,
    values: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Build a normalized ``ProvValue`` record."""
    if source not in ("recorded", "inferred", "unknown"):
        source = "unknown"
    return {
        "value": value,
        "source": source,
        "origin": str(origin or ""),
        "mixed": bool(mixed),
        "values": list(values) if values is not None else ([] if value is None else [value]),
    }


def _safe_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _rel(root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name


def _canonical_key(val: Any) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    if isinstance(val, list):
        return json.dumps(val, sort_keys=True)
    return str(val)


def _merge_observations(
    obs: Sequence[Tuple[Any, str]],
    *,
    source_if_present: str = "inferred",
) -> Dict[str, Any]:
    """Collapse multiple ``(value, origin)`` observations into one ``ProvValue``."""
    clean = [(v, orig) for v, orig in obs if v is not None and v != ""]
    if not clean:
        return prov_value(None, "unknown", "")
    seen = {}  # type: Dict[str, Tuple[Any, str]]
    order = []  # type: List[str]
    for val, orig in clean:
        ck = _canonical_key(val)
        if ck not in seen:
            seen[ck] = (val, orig)
            order.append(ck)
    if len(order) == 1:
        val0, orig0 = seen[order[0]]
        return prov_value(val0, source_if_present, orig0)
    uniq_vals = [seen[k][0] for k in order]
    uniq_origins = []  # type: List[str]
    for k in order:
        o = seen[k][1]
        if o and o not in uniq_origins:
            uniq_origins.append(o)
    vals_preview = ", ".join(str(v) for v in uniq_vals)
    origin_txt = "{0} across {1}".format(vals_preview, "; ".join(uniq_origins[:3]))
    return prov_value(
        "Mixed ({0} values)".format(len(uniq_vals)),
        source_if_present,
        origin_txt,
        mixed=True,
        values=uniq_vals,
    )


def _parse_inp_fields(inp_path: Path) -> Dict[str, Any]:
    """Parse ``stepsize``, ``steps``, ``shell_radius``, ``temperature``, and FF hints from an ``.inp`` file."""
    out = {}  # type: Dict[str, Any]
    try:
        text = inp_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return out
    m_ts = _STEPSIZE_RE.search(text)
    if m_ts:
        try:
            fs = float(m_ts.group(1))
            out["timestep"] = "{0:g}fs".format(fs)
        except ValueError:
            pass
    m_steps = _STEPS_RE.search(text)
    if m_steps:
        try:
            out["steps"] = int(m_steps.group(1))
        except ValueError:
            pass
    m_rad = _RADIUS_RE.search(text)
    if m_rad:
        try:
            out["sphere_radius"] = float(m_rad.group(1))
        except ValueError:
            pass
    m_tmp = _TEMP_LINE_RE.search(text)
    if m_tmp:
        try:
            tval = float(m_tmp.group(1))
            out["temperature"] = int(tval) if tval.is_integer() else tval
        except ValueError:
            pass
    m_ff = _PARAM_LINE_RE.search(text)
    if m_ff:
        out["force_field"] = m_ff.group(1)
    return out


def _parse_run_sh(sh_path: Path) -> Dict[str, Any]:
    """Parse cluster name, Slurm resources, seeds, and array size from ``run*.sh``."""
    out = {}  # type: Dict[str, Any]
    m_name = _STAGE_CLUSTER_RE.match(sh_path.name)
    if m_name:
        out["cluster"] = m_name.group(1)
    try:
        text = sh_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return out
    m_arr = _SBATCH_ARRAY_RE.search(text)
    if m_arr:
        try:
            lo, hi = int(m_arr.group(1)), int(m_arr.group(2))
            if hi >= lo:
                out["array_replicates"] = hi - lo + 1
        except ValueError:
            pass
    m_seeds = _SEEDS_RE.search(text)
    if m_seeds:
        tokens = [t for t in m_seeds.group(1).strip().split() if t.strip()]
        if tokens:
            out["seed_replicates"] = len(tokens)
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#SBATCH --partition="):
            out["partition"] = s.split("=", 1)[1].strip()
        elif s.startswith("#SBATCH --qos="):
            out["qos"] = s.split("=", 1)[1].strip()
        elif s.startswith("#SBATCH --time="):
            out["walltime"] = s.split("=", 1)[1].strip()
        elif s.startswith("hmr_mass") and "=" in s:
            val = s.split("=", 1)[1].strip().strip("\"'")
            try:
                out["hmr_mass"] = float(val)
            except ValueError:
                pass
    return out


def _normalize_timestamp(raw: Any) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:19].replace("T", " ")
    return s


def _oldest_file_date(root: Path, paths: Sequence[Path]) -> Optional[str]:
    from datetime import datetime, timezone

    mtimes = []  # type: List[float]
    for p in paths:
        try:
            if p.exists():
                mtimes.append(p.stat().st_mtime)
        except OSError:
            pass
    if not mtimes:
        return None
    dt = datetime.fromtimestamp(min(mtimes), tz=timezone.utc)
    return dt.strftime("%Y-%m-%d")


def has_existing_run_or_manifest(
    project_dir: Optional[Union[Path, str]],
    workflow: Optional[str] = None,
) -> bool:
    """Return True if ``project_dir`` contains a manifest or existing run tree on disk."""
    if not project_dir:
        return False
    root = Path(project_dir)
    if not root.is_dir():
        return False
    if (root / "qfep_project.json").is_file() or (root / "run_manifest.json").is_file():
        return True
    wf = str(workflow or "").lower()
    if wf in ("qligfep", ""):
        for leg in ("1.water", "2.protein"):
            ldir = root / leg
            if ldir.is_dir() and any(p.is_dir() and p.name.startswith("FEP_") for p in ldir.iterdir()):
                return True
    if wf in ("qresfep", ""):
        for leg in ("protein", "tripeptide"):
            ldir = root / leg
            if ldir.is_dir() and any(p.is_dir() and p.name.startswith("FEP_") for p in ldir.iterdir()):
                return True
    if wf in ("qabfe", "qabfe_batch", ""):
        if (root / "water").is_dir() or (root / "complex").is_dir():
            return True
        for sub in root.iterdir():
            if sub.is_dir() and (
                (sub / "run_manifest.json").is_file()
                or (sub / "qfep_project.json").is_file()
                or (sub / "abfe_results.json").is_file()
                or (sub / "neq_abfe_results.json").is_file()
            ):
                return True
    return False


def _extract_manifest_fields(
    manifest: Mapping[str, Any],
    fields: Dict[str, Dict[str, Any]],
    *,
    recorded_keys: Sequence[Tuple[str, Sequence[str]]],
    origin: str = "qfep_project.json",
) -> None:
    setup_plan = manifest.get("setup_plan") if isinstance(manifest.get("setup_plan"), Mapping) else {}
    setup_params = manifest.get("setup_params") if isinstance(manifest.get("setup_params"), Mapping) else {}
    for target_key, lookup_keys in recorded_keys:
        for k in lookup_keys:
            val = None
            for container in (setup_params, setup_plan, manifest):
                if isinstance(container, Mapping) and k in container and container.get(k) not in (None, ""):
                    val = container.get(k)
                    break
            if val is not None:
                fields[target_key] = prov_value(val, "recorded", origin)
                break


def _collect_root_files(root: Path, max_files: int = 80) -> List[str]:
    names = []  # type: List[str]
    try:
        entries = sorted(root.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    except OSError:
        return names
    for p in entries[:max_files]:
        if p.name.startswith("."):
            continue
        names.append(p.name + ("/" if p.is_dir() else ""))
    return names


def _build_qligfep_provenance(root: Path, manifest: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    fields = {}  # type: Dict[str, Dict[str, Any]]
    meta = {
        "workflow": "qligfep",
        "project_dir": str(root),
        "is_as_run": has_existing_run_or_manifest(root, "qligfep"),
        "setup_date": None,
        "qfep_version": None,
        "cli_commands": [],
        "cli_reconstructed": False,
        "files_present": _collect_root_files(root),
        "network": None,
        "ligands": [],
        "edges": [],
        "slurm": {},
    }  # type: Dict[str, Any]

    # 1. Recorded manifest (`qfep_project.json`)
    if manifest:
        key_map = [
            ("protocol", ("protocol",)),
            ("force_field", ("force_field", "ff")),
            ("cluster", ("cluster",)),
            ("replicates", ("replicates",)),
            ("windows", ("windows",)),
            ("temperature", ("temperature",)),
            ("sampling", ("sampling",)),
            ("start", ("start",)),
            ("timestep", ("timestep",)),
            ("sphere_radius", ("sphere_radius", "sphereradius")),
            ("sphere_center", ("sphere_center", "center")),
            ("cysbonds", ("cysbonds", "cysbond")),
            ("wath", ("wath", "water_thresh")),
            ("softcore_method", ("softcore_method",)),
            ("charge_method", ("charge_method",)),
            ("hmr_mass", ("hmr_mass",)),
            ("fast_nonbond", ("fast_nonbond",)),
            ("nb_precision", ("nb_precision",)),
            ("compact_outputs", ("compact_outputs",)),
            ("scratch_dir", ("scratch_dir",)),
            ("minimize", ("minimize",)),
            ("production", ("production",)),
            ("receptor_pdb", ("receptor_pdb",)),
            ("water_pdb", ("water_pdb",)),
            ("param_dir", ("param_dir",)),
            ("map_method", ("map_method",)),
        ]
        _extract_manifest_fields(manifest, fields, recorded_keys=key_map)
        meta["setup_date"] = _normalize_timestamp(manifest.get("created_at") or manifest.get("updated_at"))
        if manifest.get("qfep_version"):
            meta["qfep_version"] = str(manifest["qfep_version"])
        rec_cmds = (manifest.get("cli_commands") or (manifest.get("setup_plan") or {}).get("cli_commands"))
        if isinstance(rec_cmds, list) and rec_cmds:
            meta["cli_commands"] = [str(c) for c in rec_cmds]

    # 2. Root files (ligands, pdb, experimental, mapping)
    lig_sdfs = sorted(p for p in root.glob("*.sdf") if p.is_file())
    lig_smis = sorted(p for p in root.glob("*.smi") if p.is_file())
    if lig_sdfs or lig_smis:
        all_lig_files = [p.name for p in lig_sdfs + lig_smis]
        if "ligand_files" not in fields:
            fields["ligand_files"] = prov_value(all_lig_files, "inferred", ", ".join(all_lig_files[:6]))
        meta["ligands"] = sorted({p.stem for p in lig_sdfs})
    if (root / "protein.pdb").is_file() and "receptor_pdb" not in fields:
        fields["receptor_pdb"] = prov_value("protein.pdb", "inferred", "protein.pdb")
    else:
        pdbs = sorted(p for p in root.glob("*.pdb") if p.is_file() and p.name.lower() != "water.pdb")
        if pdbs and "receptor_pdb" not in fields:
            fields["receptor_pdb"] = prov_value(pdbs[0].name, "inferred", pdbs[0].name)
    if (root / "water.pdb").is_file() and "water_pdb" not in fields:
        fields["water_pdb"] = prov_value("water.pdb", "inferred", "water.pdb")
    exp_csv = sorted(p for p in root.glob("*exp*.csv")) or ([root / "experimental.csv"] if (root / "experimental.csv").is_file() else [])
    if exp_csv:
        fields["experimental_csv"] = prov_value(exp_csv[0].name, "inferred", exp_csv[0].name)

    mapping_data = None
    mapping_name = ""
    for cand in ("mapping.json", "lomap.json", "qmap.json"):
        d = _safe_json(root / cand)
        if d is not None:
            mapping_data = d
            mapping_name = cand
            break
    if mapping_data is not None:
        raw_nodes = list(mapping_data.get("nodes") or [])
        raw_edges = list(mapping_data.get("edges") or [])
        m_nodes = []  # type: List[str]
        for n in raw_nodes:
            if isinstance(n, str):
                m_nodes.append(n)
            elif isinstance(n, Mapping):
                nm = n.get("id") or n.get("name") or n.get("label")
                if nm:
                    m_nodes.append(str(nm))
        if m_nodes:
            meta["ligands"] = sorted(set(meta["ligands"]) | set(m_nodes))
        for e in raw_edges:
            if isinstance(e, Mapping) and e.get("from") and e.get("to"):
                meta["edges"].append("FEP_{0}_{1}".format(e["from"], e["to"]))
        meta["network"] = mapping_data
        if "mapping_file" not in fields:
            fields["mapping_file"] = prov_value(mapping_name, "inferred", mapping_name)

    # 3. Run tree (`1.water/FEP_*`, `2.protein/FEP_*`)
    edge_names_seen = set(meta["edges"])
    obs_proto = []  # type: List[Tuple[Any, str]]
    obs_ff = []  # type: List[Tuple[Any, str]]
    obs_cluster = []  # type: List[Tuple[Any, str]]
    obs_temp = []  # type: List[Tuple[Any, str]]
    obs_reps = []  # type: List[Tuple[Any, str]]
    obs_wins = []  # type: List[Tuple[Any, str]]
    obs_ts = []  # type: List[Tuple[Any, str]]
    obs_rad = []  # type: List[Tuple[Any, str]]
    obs_samp = []  # type: List[Tuple[Any, str]]
    obs_start = []  # type: List[Tuple[Any, str]]
    obs_cys = []  # type: List[Tuple[Any, str]]
    obs_wath = []  # type: List[Tuple[Any, str]]
    obs_sc = []  # type: List[Tuple[Any, str]]
    obs_cm = []  # type: List[Tuple[Any, str]]
    obs_steps = []  # type: List[Tuple[Any, str]]
    obs_neq_reps = []  # type: List[Tuple[Any, str]]
    obs_neq_steps = []  # type: List[Tuple[Any, str]]
    fep_cfg_cmds = []  # type: List[str]
    date_candidates = []  # type: List[Path]

    for leg in ("1.water", "2.protein"):
        leg_dir = root / leg
        if not leg_dir.is_dir():
            continue
        for ed in sorted(leg_dir.glob("FEP_*")):
            if not ed.is_dir():
                continue
            edge_names_seen.add(ed.name)
            date_candidates.append(ed)
            inp_dir = ed / "inputfiles"
            cfg_path = inp_dir / "fep_config.json"
            cfg = _safe_json(cfg_path)
            if cfg is not None:
                o_cfg = _rel(root, cfg_path)
                if cfg.get("neq"):
                    obs_proto.append(("neq", o_cfg))
                if cfg.get("FF"):
                    obs_ff.append((cfg["FF"], o_cfg))
                if cfg.get("cluster"):
                    obs_cluster.append((cfg["cluster"], o_cfg))
                if cfg.get("temperature") is not None:
                    obs_temp.append((str(cfg["temperature"]), o_cfg))
                if cfg.get("replicates") is not None:
                    try:
                        obs_reps.append((int(cfg["replicates"]), o_cfg))
                    except (TypeError, ValueError):
                        pass
                if cfg.get("sampling"):
                    obs_samp.append((cfg["sampling"], o_cfg))
                if cfg.get("start") is not None:
                    obs_start.append((str(cfg["start"]), o_cfg))
                if cfg.get("timestep"):
                    obs_ts.append((str(cfg["timestep"]), o_cfg))
                if cfg.get("sphereradius") is not None:
                    try:
                        obs_rad.append((float(cfg["sphereradius"]), o_cfg))
                    except (TypeError, ValueError):
                        pass
                if cfg.get("cysbond"):
                    obs_cys.append((str(cfg["cysbond"]), o_cfg))
                if cfg.get("water_thresh") is not None:
                    obs_wath.append((float(cfg["water_thresh"]), o_cfg))
                if cfg.get("softcore_method"):
                    obs_sc.append((str(cfg["softcore_method"]), o_cfg))
                if cfg.get("charge_method"):
                    obs_cm.append((str(cfg["charge_method"]), o_cfg))
                if cfg.get("neq_reps") is not None:
                    obs_neq_reps.append((int(cfg["neq_reps"]), o_cfg))
                if cfg.get("neq_steps") is not None:
                    obs_neq_steps.append((int(cfg["neq_steps"]), o_cfg))
                if cfg.get("command_str") and str(cfg["command_str"]) not in fep_cfg_cmds:
                    fep_cfg_cmds.append(str(cfg["command_str"]))
                if cfg.get("time") and not meta["setup_date"]:
                    meta["setup_date"] = _normalize_timestamp(cfg["time"])
                if cfg.get("QligFEP_version") and not meta["qfep_version"]:
                    meta["qfep_version"] = str(cfg["QligFEP_version"])

            # Windowed `.inp` inspection
            md_inps = sorted(inp_dir.glob("md_*.inp")) if inp_dir.is_dir() else []
            if md_inps:
                o_inp = _rel(root, md_inps[0])
                obs_wins.append((len(md_inps), _rel(root, inp_dir)))
                if cfg is None:
                    obs_proto.append(("eq", o_inp))
                parsed_md = _parse_inp_fields(md_inps[0])
                if parsed_md.get("timestep"):
                    obs_ts.append((parsed_md["timestep"], o_inp))
                if parsed_md.get("steps") is not None:
                    obs_steps.append((parsed_md["steps"], o_inp))
                if parsed_md.get("sphere_radius") is not None:
                    obs_rad.append((parsed_md["sphere_radius"], o_inp))
                if parsed_md.get("force_field"):
                    obs_ff.append((parsed_md["force_field"], o_inp))
                date_candidates.append(md_inps[0])

            # Run script inspection
            sh_info = {}  # type: Dict[str, Any]
            sh_files = sorted(inp_dir.glob("run*.sh")) if inp_dir.is_dir() else []
            if sh_files:
                sh_info = _parse_run_sh(sh_files[0])
                o_sh = _rel(root, sh_files[0])
                if sh_info.get("cluster"):
                    obs_cluster.append((sh_info["cluster"], o_sh))
                for sk in ("partition", "qos", "walltime"):
                    if sh_info.get(sk) and sk not in meta["slurm"]:
                        meta["slurm"][sk] = sh_info[sk]

            # Temperature + replicate folders under FEP1/<T>/<rep>/ and slurm outputs
            fep1 = ed / "FEP1"
            edge_rep_count = None
            edge_rep_origin = ""
            if fep1.is_dir():
                t_dirs = sorted(p for p in fep1.iterdir() if p.is_dir() and re.match(r"^\d+(?:\.\d+)?$", p.name))
                for td in t_dirs:
                    obs_temp.append((td.name, _rel(root, td)))
                    r_dirs = sorted(p for p in td.iterdir() if p.is_dir() and p.name.isdigit())
                    if r_dirs:
                        edge_rep_count = len(r_dirs)
                        edge_rep_origin = _rel(root, td)
            slurm_outs = [p for p in ed.iterdir() if p.is_file() and _SLURM_RUN_RE.match(p.name)]
            if slurm_outs and edge_rep_count is None:
                edge_rep_count = len(slurm_outs)
                edge_rep_origin = "{0}/slurm.run*.out".format(_rel(root, ed))
            if edge_rep_count is None and sh_files:
                fallback_r = sh_info.get("array_replicates") or sh_info.get("seed_replicates")
                if fallback_r:
                    edge_rep_count = int(fallback_r)
                    edge_rep_origin = _rel(root, sh_files[0])
            if cfg is None and edge_rep_count is not None:
                obs_reps.append((edge_rep_count, edge_rep_origin))

    meta["edges"] = sorted(edge_names_seen)
    if not meta["ligands"] and edge_names_seen:
        # Recover ligand names only if unambiguous or already listed
        pass
    fields.setdefault("n_ligands", prov_value(len(meta["ligands"]), "recorded" if manifest else ("inferred" if meta["ligands"] else "unknown"), mapping_name or (", ".join([p.name for p in lig_sdfs[:2]]) if lig_sdfs else "")))
    fields.setdefault("n_edges", prov_value(len(meta["edges"]), "recorded" if manifest else ("inferred" if meta["edges"] else "unknown"), mapping_name or ("1.water/FEP_*" if meta["edges"] else "")))

    inferred_map = [
        ("protocol", obs_proto),
        ("force_field", obs_ff),
        ("cluster", obs_cluster),
        ("temperature", obs_temp),
        ("replicates", obs_reps),
        ("windows", obs_wins),
        ("timestep", obs_ts),
        ("sphere_radius", obs_rad),
        ("sampling", obs_samp),
        ("start", obs_start),
        ("cysbonds", obs_cys),
        ("wath", obs_wath),
        ("softcore_method", obs_sc),
        ("charge_method", obs_cm),
        ("production_steps", obs_steps),
        ("neq_reps", obs_neq_reps),
        ("neq_steps", obs_neq_steps),
    ]
    for k, obs_list in inferred_map:
        if k not in fields:
            fields[k] = _merge_observations(obs_list)

    # Known blanks stay explicit Unknown (never defaults!)
    for req_k in (
        "protocol", "force_field", "cluster", "replicates", "windows", "temperature",
        "sampling", "start", "timestep", "sphere_radius", "sphere_center", "cysbonds",
        "wath", "hmr_mass", "fast_nonbond", "compact_outputs", "scratch_dir",
        "minimize", "production", "receptor_pdb", "param_dir", "map_method",
    ):
        fields.setdefault(req_k, prov_value(None, "unknown", ""))

    if not meta["setup_date"] and date_candidates:
        meta["setup_date"] = _oldest_file_date(root, date_candidates)

    if not meta["cli_commands"]:
        if fep_cfg_cmds:
            meta["cli_commands"] = fep_cfg_cmds
            meta["cli_reconstructed"] = False
        elif meta["edges"]:
            rebuilt = []  # type: List[str]
            sys_leg = "protein" if (root / "2.protein").is_dir() else ("water" if (root / "1.water").is_dir() else None)
            for ename in meta["edges"][:20]:
                parts = ename[4:].split("_", 1) if ename.startswith("FEP_") else []
                cmd_toks = ["qligfep"]
                if len(parts) == 2:
                    cmd_toks += ["-l1", parts[0], "-l2", parts[1]]
                if fields["force_field"]["value"]:
                    cmd_toks += ["-FF", str(fields["force_field"]["value"])]
                if sys_leg:
                    cmd_toks += ["-s", sys_leg]
                if fields["cluster"]["value"]:
                    cmd_toks += ["-c", str(fields["cluster"]["value"])]
                if fields["replicates"]["value"] and not fields["replicates"]["mixed"]:
                    cmd_toks += ["-R", str(fields["replicates"]["value"])]
                if fields["windows"]["value"] and not fields["windows"]["mixed"]:
                    cmd_toks += ["-w", str(fields["windows"]["value"])]
                if fields["timestep"]["value"]:
                    cmd_toks += ["-ts", str(fields["timestep"]["value"])]
                if fields["protocol"]["value"] == "neq":
                    cmd_toks.append("--neq")
                rebuilt.append(" ".join(shlex.quote(t) if " " in t else t for t in cmd_toks))
            meta["cli_commands"] = rebuilt
            meta["cli_reconstructed"] = True

    res = dict(fields)
    res["fields"] = fields
    res["_meta"] = meta
    return res


def _build_qresfep_provenance(root: Path, manifest: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    fields = {}  # type: Dict[str, Dict[str, Any]]
    meta = {
        "workflow": "qresfep",
        "project_dir": str(root),
        "is_as_run": has_existing_run_or_manifest(root, "qresfep"),
        "setup_date": None,
        "qfep_version": None,
        "cli_commands": [],
        "cli_reconstructed": False,
        "files_present": _collect_root_files(root),
        "mutations": [],
        "slurm": {},
    }  # type: Dict[str, Any]

    if manifest:
        key_map = [
            ("structure", ("structure", "receptor_pdb", "pdb_path")),
            ("chain", ("chain",)),
            ("force_field", ("force_field",)),
            ("cluster", ("cluster",)),
            ("sphere_mode", ("sphere_mode",)),
            ("sphere_radius", ("radius_A", "radius", "sphere_radius")),
            ("sphere_center", ("center", "shared_center")),
            ("neutralization_offset", ("neutralization_offset", "nbo")),
            ("tripeptide_flanks", ("tripeptide_flanks", "flanks")),
            ("windows", ("windows",)),
            ("sampling", ("sampling",)),
            ("start", ("start",)),
            ("timestep", ("timestep",)),
            ("hmr_mass", ("hmr_mass",)),
            ("fast_nonbond", ("fast_nonbond",)),
            ("nb_precision", ("nb_precision",)),
            ("temperature", ("temperature",)),
            ("replicates", ("replicates",)),
            ("production_steps", ("production_steps", "prod_steps")),
            ("softcore_method", ("softcore_method",)),
            ("compact_outputs", ("compact_outputs",)),
            ("scratch_dir", ("scratch_dir",)),
            ("mutations", ("mutations",)),
        ]
        _extract_manifest_fields(manifest, fields, recorded_keys=key_map)
        meta["setup_date"] = _normalize_timestamp(manifest.get("created_at") or manifest.get("updated_at"))
        if manifest.get("qfep_version"):
            meta["qfep_version"] = str(manifest["qfep_version"])
        if manifest.get("cli_command"):
            meta["cli_commands"] = [str(manifest["cli_command"])]
        if fields.get("mutations", {}).get("value"):
            meta["mutations"] = list(fields["mutations"]["value"])

    pdbs = sorted(p for p in root.glob("*.pdb") if p.is_file())
    if pdbs and "structure" not in fields:
        fields["structure"] = prov_value(pdbs[0].name, "inferred", pdbs[0].name)
    exp_csv = root / "experimental.csv"
    if exp_csv.is_file():
        fields["experimental_csv"] = prov_value("experimental.csv", "inferred", "experimental.csv")

    muts_seen = set(meta["mutations"])
    obs_cluster = []  # type: List[Tuple[Any, str]]
    obs_temp = []  # type: List[Tuple[Any, str]]
    obs_reps = []  # type: List[Tuple[Any, str]]
    obs_wins = []  # type: List[Tuple[Any, str]]
    obs_ts = []  # type: List[Tuple[Any, str]]
    obs_rad = []  # type: List[Tuple[Any, str]]
    obs_steps = []  # type: List[Tuple[Any, str]]
    date_candidates = []  # type: List[Path]

    for leg in ("protein", "tripeptide"):
        leg_dir = root / leg
        if not leg_dir.is_dir():
            continue
        for md in sorted(leg_dir.glob("FEP_*")):
            if not md.is_dir():
                continue
            m_mut = _RESFEP_DIR_RE.match(md.name)
            mut_name = m_mut.group(1) if m_mut else md.name[4:]
            muts_seen.add(mut_name)
            date_candidates.append(md)
            inp_dir = md / "inputfiles"
            if inp_dir.is_dir():
                stage1_inps = sorted(inp_dir.glob("md_1_*.inp"))
                all_inps = stage1_inps or sorted(inp_dir.glob("md_*.inp"))
                if all_inps:
                    o_inp = _rel(root, all_inps[0])
                    obs_wins.append((len(all_inps), _rel(root, inp_dir)))
                    parsed = _parse_inp_fields(all_inps[0])
                    if parsed.get("timestep"):
                        obs_ts.append((parsed["timestep"], o_inp))
                    if parsed.get("steps") is not None:
                        obs_steps.append((parsed["steps"], o_inp))
                    if parsed.get("sphere_radius") is not None:
                        obs_rad.append((parsed["sphere_radius"], o_inp))
                    date_candidates.append(all_inps[0])
                sh_files = sorted(inp_dir.glob("run*.sh"))
                sh_info = {}  # type: Dict[str, Any]
                if sh_files:
                    sh_info = _parse_run_sh(sh_files[0])
                    if sh_info.get("cluster"):
                        obs_cluster.append((sh_info["cluster"], _rel(root, sh_files[0])))
                    for sk in ("partition", "qos", "walltime"):
                        if sh_info.get(sk) and sk not in meta["slurm"]:
                            meta["slurm"][sk] = sh_info[sk]

            fep1 = md / "FEP1"
            m_rep = None
            m_rep_orig = ""
            if fep1.is_dir():
                t_dirs = sorted(p for p in fep1.iterdir() if p.is_dir() and re.match(r"^\d+(?:\.\d+)?$", p.name))
                for td in t_dirs:
                    obs_temp.append((td.name, _rel(root, td)))
                    r_dirs = [p for p in td.iterdir() if p.is_dir() and p.name.isdigit()]
                    if r_dirs:
                        m_rep = len(r_dirs)
                        m_rep_orig = _rel(root, td)
            slurm_outs = [p for p in md.iterdir() if p.is_file() and _SLURM_RUN_RE.match(p.name)]
            if slurm_outs and m_rep is None:
                m_rep = len(slurm_outs)
                m_rep_orig = "{0}/slurm.run*.out".format(_rel(root, md))
            if m_rep is not None:
                obs_reps.append((m_rep, m_rep_orig))

    meta["mutations"] = sorted(muts_seen)
    if "mutations" not in fields and meta["mutations"]:
        fields["mutations"] = prov_value(meta["mutations"], "inferred", "protein/FEP_*")
    fields["n_mutations"] = prov_value(
        len(meta["mutations"]),
        "recorded" if (manifest and manifest.get("mutations")) else ("inferred" if meta["mutations"] else "unknown"),
        "qfep_project.json" if (manifest and manifest.get("mutations")) else ("protein/FEP_*" if meta["mutations"] else ""),
    )

    for k, obs_list in (
        ("cluster", obs_cluster),
        ("temperature", obs_temp),
        ("replicates", obs_reps),
        ("windows", obs_wins),
        ("timestep", obs_ts),
        ("sphere_radius", obs_rad),
        ("production_steps", obs_steps),
    ):
        if k not in fields:
            fields[k] = _merge_observations(obs_list)

    for req_k in (
        "structure", "chain", "force_field", "cluster", "sphere_mode", "sphere_radius",
        "sphere_center", "neutralization_offset", "tripeptide_flanks", "windows", "sampling",
        "start", "timestep", "hmr_mass", "fast_nonbond", "nb_precision", "temperature",
        "replicates", "production_steps", "softcore_method", "compact_outputs", "scratch_dir", "mutations",
    ):
        fields.setdefault(req_k, prov_value(None, "unknown", ""))

    if not meta["setup_date"] and date_candidates:
        meta["setup_date"] = _oldest_file_date(root, date_candidates)

    if not meta["cli_commands"] and (meta["mutations"] or fields["structure"]["value"]):
        toks = ["setup_resFEP"]
        if fields["structure"]["value"]:
            toks += ["-i", str(fields["structure"]["value"])]
        if meta["mutations"]:
            toks += ["-m"] + list(meta["mutations"])
        if fields["force_field"]["value"]:
            toks += ["-FF", str(fields["force_field"]["value"])]
        if fields["chain"]["value"]:
            toks += ["-mc", str(fields["chain"]["value"])]
        if fields["cluster"]["value"]:
            toks += ["-c", str(fields["cluster"]["value"])]
        if fields["sphere_radius"]["value"] is not None:
            toks += ["-r", "{0:g}".format(float(fields["sphere_radius"]["value"]))]
        if fields["windows"]["value"] is not None and not fields["windows"]["mixed"]:
            toks += ["-w", str(fields["windows"]["value"])]
        if fields["timestep"]["value"]:
            toks += ["-ts", str(fields["timestep"]["value"])]
        if fields["temperature"]["value"] is not None:
            toks += ["-T", str(fields["temperature"]["value"])]
        if fields["replicates"]["value"] is not None and not fields["replicates"]["mixed"]:
            toks += ["-R", str(fields["replicates"]["value"])]
        meta["cli_commands"] = [" ".join(shlex.quote(t) if " " in t else t for t in toks)]
        meta["cli_reconstructed"] = True

    res = dict(fields)
    res["fields"] = fields
    res["_meta"] = meta
    return res


def _scan_qabfe_single_target(root: Path, run_dir: Path, qproj: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Extract raw observations from one Q-ABFE target directory."""
    rm_path = run_dir / "run_manifest.json"
    rm = _safe_json(rm_path)
    bor_path = run_dir / "boresch_params.json"
    bor = _safe_json(bor_path)
    origin_rm = _rel(root, rm_path) if rm is not None else ""
    obs = {}  # type: Dict[str, Tuple[Any, str, str]]

    def _put(key: str, val: Any, src: str, orig: str) -> None:
        if val not in (None, "") and key not in obs:
            obs[key] = (val, src, orig)

    if qproj:
        p = qproj.get("setup_params") if isinstance(qproj.get("setup_params"), Mapping) else {}
        for k, lookup in (
            ("protocol", ("protocol",)),
            ("mode", ("mode",)),
            ("force_field", ("forcefield", "force_field")),
            ("cluster", ("cluster",)),
            ("replicates", ("replicates",)),
            ("temperature", ("temperature",)),
            ("sphere_radius", ("sphere_radius", "sphere_radius_A")),
            ("center", ("center",)),
            ("charge_mode", ("charge_mode",)),
            ("softcore_method", ("softcore_method", "softcore")),
            ("timestep", ("timestep",)),
            ("hmr_mass", ("hmr_mass",)),
            ("hmr_qatoms", ("hmr_qatoms",)),
            ("fast_nonbond", ("fast_nonbond",)),
            ("nb_precision", ("nb_precision",)),
            ("compact_outputs", ("compact_outputs",)),
            ("scratch_dir", ("scratch_dir",)),
            ("lig_resname", ("lig_resname",)),
            ("cysbond", ("cysbond",)),
            ("ligand_path", ("ligand_path",)),
            ("protein_pdb", ("protein_pdb",)),
            ("n_switches", ("n_switches",)),
            ("switch_steps", ("switch_steps",)),
            ("prod_steps", ("prod_steps",)),
        ):
            for lk in lookup:
                v = p.get(lk) if isinstance(p, Mapping) and p.get(lk) not in (None, "") else qproj.get(lk)
                if v not in (None, ""):
                    _put(k, v, "recorded", _rel(root, run_dir / "qfep_project.json"))
                    break

    if rm is not None:
        rm_cfg = rm.get("config") if isinstance(rm.get("config"), Mapping) else {}

        def _rm_get(*keys: str) -> Any:
            for rk in keys:
                val = rm_cfg.get(rk)
                if val is not None and val != "":
                    return val
                val = rm.get(rk)
                if val is not None and val != "":
                    return val
            return None

        proto_val = _rm_get("protocol") or ("neq" if isinstance(rm.get("legs"), Mapping) else "eq")
        _put("protocol", proto_val, "recorded", origin_rm)
        for k, rks in (
            ("mode", ("mode",)),
            ("force_field", ("forcefield", "ff", "force_field")),
            ("charge_mode", ("charge_mode",)),
            ("softcore_method", ("softcore_method", "softcore")),
            ("sphere_radius", ("sphere_radius_A", "sphere_radius")),
            ("center", ("center",)),
            ("temperature", ("temperature_K", "temperature")),
            ("cluster", ("cluster",)),
            ("replicates", ("replicates",)),
            ("timestep", ("timestep",)),
            ("hmr_mass", ("hmr_mass",)),
            ("hmr_qatoms", ("hmr_qatoms",)),
            ("fast_nonbond", ("fast_nonbond",)),
            ("nb_precision", ("nb_precision",)),
            ("compact_outputs", ("compact_outputs",)),
            ("scratch_dir", ("scratch_dir",)),
            ("lig_resname", ("lig_resname",)),
            ("cysbond", ("cysbond",)),
            ("ligand_path", ("ligand_path", "ligand_sdf", "ligand_pdb")),
            ("protein_pdb", ("protein_pdb",)),
            ("n_switches", ("n_switches_per_rep", "n_switches")),
            ("switch_steps", ("switch_steps",)),
            ("prod_steps", ("prod_steps",)),
        ):
            val = _rm_get(*rks)
            if val is not None and val != "":
                _put(k, val, "recorded", origin_rm)

    if bor is not None:
        _put("boresch_anchors", "present", "inferred", _rel(root, bor_path))

    # Stage shell scripts for replicates/timestep fallback
    for stage_dir in sorted(p for p in (run_dir / "water", run_dir / "complex") if p.is_dir()):
        for sub in sorted(stage_dir.iterdir()):
            if not sub.is_dir():
                continue
            for sh in sorted(sub.glob("run*.sh")):
                sh_info = _parse_run_sh(sh)
                if sh_info.get("cluster"):
                    _put("cluster", sh_info["cluster"], "inferred", _rel(root, sh))
                r_cnt = sh_info.get("array_replicates") or sh_info.get("seed_replicates")
                if r_cnt:
                    _put("replicates", int(r_cnt), "inferred", _rel(root, sh))
                if sh_info.get("hmr_mass") is not None:
                    _put("hmr_mass", sh_info["hmr_mass"], "inferred", _rel(root, sh))
                break
            break
    return obs


def _build_qabfe_provenance(root: Path, manifest: Optional[Mapping[str, Any]], workflow: str) -> Dict[str, Any]:
    target_dirs = []  # type: List[Path]
    is_single = (
        (root / "qfep_project.json").is_file()
        or (root / "run_manifest.json").is_file()
        or (root / "water").is_dir()
        or (root / "complex").is_dir()
    )
    if is_single:
        target_dirs = [root]
    else:
        for sub in sorted(root.iterdir()):
            if sub.is_dir() and not sub.name.startswith(".") and (
                (sub / "run_manifest.json").is_file()
                or (sub / "qfep_project.json").is_file()
                or (sub / "abfe_results.json").is_file()
                or (sub / "neq_abfe_results.json").is_file()
                or (sub / "water").is_dir()
                or (sub / "complex").is_dir()
            ):
                target_dirs.append(sub)

    per_key_obs = {}  # type: Dict[str, List[Tuple[Any, str, str]]]
    date_candidates = []  # type: List[Path]
    cli_cmds = []  # type: List[str]
    cli_reconstructed = False
    setup_date = None
    qfep_version = None

    if manifest:
        setup_date = _normalize_timestamp(manifest.get("created_at") or manifest.get("updated_at"))
        if manifest.get("qfep_version"):
            qfep_version = str(manifest["qfep_version"])
        if manifest.get("cli_command"):
            cli_cmds = [str(manifest["cli_command"])]

    for td in target_dirs:
        local_qproj = manifest if td == root else _safe_json(td / "qfep_project.json")
        if local_qproj and not setup_date:
            setup_date = _normalize_timestamp(local_qproj.get("created_at") or local_qproj.get("updated_at"))
        if local_qproj and not qfep_version and local_qproj.get("qfep_version"):
            qfep_version = str(local_qproj["qfep_version"])
        if local_qproj and local_qproj.get("cli_command") and not cli_cmds:
            cli_cmds.append(str(local_qproj["cli_command"]))
        rm_p = td / "run_manifest.json"
        if rm_p.exists():
            date_candidates.append(rm_p)
        obs = _scan_qabfe_single_target(root, td, local_qproj)
        for k, triple in obs.items():
            per_key_obs.setdefault(k, []).append(triple)

    fields = {}  # type: Dict[str, Dict[str, Any]]
    for k, triples in per_key_obs.items():
        all_rec = all(src == "recorded" for _, src, _ in triples)
        src_lbl = "recorded" if all_rec else "inferred"
        fields[k] = _merge_observations([(v, orig) for v, _, orig in triples], source_if_present=src_lbl)

    exp_csv = sorted(p for p in root.glob("*exp*.csv"))
    if exp_csv:
        fields["experimental_csv"] = prov_value(exp_csv[0].name, "inferred", exp_csv[0].name)

    if len(target_dirs) > 1:
        fields["targets"] = prov_value([td.name for td in target_dirs], "inferred", ", ".join(td.name for td in target_dirs))
        fields["n_targets"] = prov_value(len(target_dirs), "inferred", "subfolders")
    elif len(target_dirs) == 1:
        fields["n_targets"] = prov_value(1, "recorded" if manifest or (root / "run_manifest.json").is_file() else "inferred", "run_manifest.json")

    for req_k in (
        "protocol", "mode", "force_field", "cluster", "replicates", "temperature",
        "sphere_radius", "center", "charge_mode", "softcore_method", "timestep",
        "hmr_mass", "hmr_qatoms", "fast_nonbond", "nb_precision", "compact_outputs",
        "scratch_dir", "lig_resname", "cysbond", "ligand_path", "protein_pdb",
        "n_switches", "switch_steps", "prod_steps",
    ):
        fields.setdefault(req_k, prov_value(None, "unknown", ""))

    if not setup_date and date_candidates:
        setup_date = _oldest_file_date(root, date_candidates)

    if not cli_cmds and target_dirs:
        toks = ["qabfe", "--out", str(root)]
        for k, flag in (
            ("ligand_path", "--ligand"),
            ("protein_pdb", "--protein"),
            ("mode", "--mode"),
            ("protocol", "--protocol"),
            ("force_field", "--ff"),
            ("lig_resname", "--lig-resname"),
            ("charge_mode", "--charge-mode"),
            ("softcore_method", "--softcore-method"),
            ("cluster", "--cluster"),
            ("replicates", "--replicates"),
            ("temperature", "--temperature"),
            ("sphere_radius", "--sphere-radius"),
            ("timestep", "--timestep"),
            ("hmr_mass", "--hmr-mass"),
            ("prod_steps", "--prod-steps"),
            ("n_switches", "--n-switches"),
            ("switch_steps", "--switch-steps"),
        ):
            entry = fields.get(k) or {}
            if entry.get("value") is not None and not entry.get("mixed"):
                toks += [flag, str(entry["value"])]
        hmr_q_entry = fields.get("hmr_qatoms") or {}
        if hmr_q_entry.get("value") is True and not hmr_q_entry.get("mixed"):
            toks.append("--hmr-qatoms")
        cys_entry = fields.get("cysbond") or {}
        if isinstance(cys_entry.get("value"), str) and cys_entry.get("value") and not cys_entry.get("mixed"):
            toks += ["--cysbond", cys_entry["value"]]
        ctr_entry = fields.get("center") or {}
        ctr_val = ctr_entry.get("value")
        if isinstance(ctr_val, (list, tuple)) and len(ctr_val) == 3 and not ctr_entry.get("mixed"):
            toks += ["--center", str(ctr_val[0]), str(ctr_val[1]), str(ctr_val[2])]
        cli_cmds = [" ".join(shlex.quote(t) if (" " in t or "\t" in t) else t for t in toks)]
        cli_reconstructed = True

    meta = {
        "workflow": workflow or ("qabfe_batch" if len(target_dirs) > 1 else "qabfe"),
        "project_dir": str(root),
        "is_as_run": has_existing_run_or_manifest(root, workflow or "qabfe"),
        "setup_date": setup_date,
        "qfep_version": qfep_version,
        "cli_commands": cli_cmds,
        "cli_reconstructed": cli_reconstructed,
        "files_present": _collect_root_files(root),
        "targets": [td.name for td in target_dirs],
        "slurm": {},
    }
    res = dict(fields)
    res["fields"] = fields
    res["_meta"] = meta
    return res


def load_setup_provenance(
    project_dir: Optional[Union[Path, str]],
    workflow: str,
) -> Dict[str, Any]:
    """Read-only recovery of Setup parameters & origin markers for any workflow.

    Returns a dictionary containing per-field ``ProvValue`` dicts plus ``fields``
    and ``_meta``. Never modifies ``project_dir`` and never invents defaults.
    """
    wf = str(workflow or "").strip().lower()
    if not project_dir:
        return {"fields": {}, "_meta": {"workflow": wf, "project_dir": "", "is_as_run": False, "files_present": []}}
    root = Path(project_dir)
    if not root.is_dir():
        return {"fields": {}, "_meta": {"workflow": wf, "project_dir": str(root), "is_as_run": False, "files_present": []}}

    manifest = _safe_json(root / "qfep_project.json")
    if wf == "qligfep":
        return _build_qligfep_provenance(root, manifest)
    if wf == "qresfep":
        return _build_qresfep_provenance(root, manifest)
    if wf in ("qabfe", "qabfe_batch"):
        return _build_qabfe_provenance(root, manifest, wf)
    return {"fields": {}, "_meta": {"workflow": wf, "project_dir": str(root), "is_as_run": False, "files_present": _collect_root_files(root)}}


__all__ = [
    "prov_value",
    "has_existing_run_or_manifest",
    "load_setup_provenance",
]
