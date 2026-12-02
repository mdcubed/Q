"""Equilibrium staged ABFE and hydration setup generator for Q6."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..forcefields.registry import default_forcefield, get_forcefield
from ..forcefields.water_models import get_water_model
from ..IO import get_force_field_paths
from ..logger import logger
from ..pdb_utils import pdb_parse_in, pdb_parse_out
from ..settings.settings import CLUSTER_DICT, resolve_io_options
from ..templates.md_template import (
    derive_window_seed,
    format_lincs_and_verlet_lines,
    validate_lincs_and_verlet,
)
from .anchors import select_boresch_anchors
from .charge_correction import (
    APBS_BIN,
    BORN_DIELECTRIC_DEFAULT,
    WATER_RESNAMES,
    _fmt_cwt_float,
    analytical_born_sphere,
    build_coion_water_leg_position,
    compute_pb_outer_sphere_correction,
    detect_cysbonds,
    detect_membrane_slab,
    extract_engine_born_params,
    extract_offxml_sha256,
    is_heavy_atom_record,
    resolve_born_dielectric,
    select_coion_water,
    split_receptor_heavy_coords,
    validate_membrane_slab,
    write_cwt_parameters,
)
from .restraint_math import (
    BoreschParams,
    analytical_dg_restr,
    ligand_symmetry_correction,
    ligand_symmetry_number,
    resolve_ligand_symmetry,
)


def _default_windows(n: int) -> list[float]:
    if n < 2:
        raise ValueError(f"Window count must be >= 2, got {n}")
    return [round(float(x), 4) for x in np.linspace(0.0, 1.0, n)]


TIMESTEP_FS: dict[str, float] = {"1fs": 1.0, "2fs": 2.0, "3fs": 3.0, "4fs": 4.0}
DEFAULT_NONBOND_INTERVAL: dict[str, int] = {"1fs": 25, "2fs": 25, "3fs": 16, "4fs": 12}
HMR_TIMESTEPS: frozenset[str] = frozenset({"3fs", "4fs"})


def validate_timestep_and_perf(
    timestep: str,
    hmr_mass: float,
    fast_nonbond: str | None,
    nb_precision: str | None,
    interval_non_bond: int | None,
) -> tuple[str | None, int]:
    """Validate timestep/HMR/fast-nonbond flags and resolve defaults."""
    if timestep not in TIMESTEP_FS:
        raise ValueError(f"Unsupported timestep: {timestep!r}")
    if hmr_mass < 0.0:
        raise ValueError(f"hmr_mass must be >= 0.0, got {hmr_mass}")
    if timestep in HMR_TIMESTEPS and hmr_mass <= 0.0:
        raise ValueError(
            f"timestep={timestep!r} requires HMR (hmr_mass > 0.0, e.g. 2.5 for 3fs, 3.024 for 4fs)"
        )
    if fast_nonbond is not None and fast_nonbond not in {"on", "off"}:
        raise ValueError(f"Unsupported fast_nonbond: {fast_nonbond!r}")
    if nb_precision is not None and nb_precision not in {"double", "mixed"}:
        raise ValueError(f"Unsupported nb_precision: {nb_precision!r}")
    resolved_precision = "double" if (fast_nonbond != "off" and nb_precision is None) else nb_precision
    if interval_non_bond is None:
        resolved_nonbond = DEFAULT_NONBOND_INTERVAL[timestep]
    elif interval_non_bond < 1:
        raise ValueError(f"interval_non_bond must be >= 1, got {interval_non_bond}")
    else:
        resolved_nonbond = interval_non_bond
    return resolved_precision, resolved_nonbond


def validate_thermostat_options(
    thermostat: str | None,
    tau_t: float | None,
) -> tuple[str | None, float | None]:
    """Validate and normalize thermostat and tau_t (fs) options."""
    if thermostat is not None:
        thermostat = thermostat.strip().lower()
        if thermostat not in {"berendsen", "csvr"}:
            raise ValueError(f"Unsupported thermostat: {thermostat!r}")
    if tau_t is not None:
        tau_t = float(tau_t)
        if not math.isfinite(tau_t) or tau_t <= 0.0:
            raise ValueError(f"tau_t must be positive and finite, got {tau_t!r}")
    return thermostat, tau_t


def resolve_eq_stage_md_params(
    timestep: str,
    idx_eq: int,
    thermostat: str | None = None,
    tau_t: float | None = None,
) -> tuple[float, float, int | None]:
    """Return (stepsize_fs, bath_coupling_fs, interval_non_bond) for eq1..eq5."""
    stepsize = TIMESTEP_FS[timestep]
    eq5_bc = tau_t if tau_t is not None else (100.0 if thermostat == "csvr" else 10.0)
    if timestep in HMR_TIMESTEPS:
        eq5_dt = 2.0 if timestep == "4fs" else stepsize
        eq_dt = {1: 0.1, 2: 1.0, 3: 2.0, 4: 2.0, 5: eq5_dt}[idx_eq]
        eq_bc = {1: 0.2, 2: 2.0, 3: 2.0, 4: 2.0, 5: eq5_bc}[idx_eq]
        eq_nb = 25 if (idx_eq <= 4 or timestep == "4fs") else None
        return eq_dt, eq_bc, eq_nb
    eq_dt = 0.2 if idx_eq == 1 else stepsize
    eq_bc = 0.2 if idx_eq == 1 else (max(2.0, stepsize) if idx_eq <= 4 else eq5_bc)
    return eq_dt, eq_bc, None


def render_scratch_preamble(
    cluster_cfg: Mapping[str, Any],
    *,
    compact_outputs: bool | None = None,
    archive_logs: bool | None = None,
    scratch_dir: str | None = None,
) -> list[str]:
    """Return shared bash scratch resolution + failure-sync/EXPRESS LOG trap helpers."""
    io_opts = resolve_io_options(
        cluster_cfg,
        compact_outputs=compact_outputs,
        archive_logs=archive_logs,
        scratch_dir=scratch_dir,
    )
    scratch_base = io_opts["scratch_dir"]
    archive_flag = 1 if io_opts["archive_logs"] else 0
    compact_flag = 1 if io_opts["compact_outputs"] else 0
    return [
        f'SCRATCH_BASE="{scratch_base}"',
        f"ARCHIVE_LOGS={archive_flag}",
        f"COMPACT_OUTPUTS={compact_flag}",
        "",
        "resolve_scratch_base() {",
        '    local base="$1"',
        '    local user_tag="${USER:-$(id -un 2>/dev/null || echo user)}"',
        '    local candidate=""',
        '    local probe=""',
        '    for parent in "$base" "${TMPDIR:-/tmp}"; do',
        '        if [ -z "$parent" ]; then continue; fi',
        '        candidate="${parent%/}/$user_tag"',
        '        if mkdir -p "$candidate" 2>/dev/null; then',
        '            probe="$candidate/.qfep_write_probe.$$.$RANDOM"',
        '            if : > "$probe" 2>/dev/null; then',
        '                rm -f -- "$probe"',
        '                printf \'%s\\n\' "$candidate"',
        "                return 0",
        "            fi",
        "        fi",
        "    done",
        "    return 1",
        "}",
        "",
        'active_scratch_dir=""',
        'active_rundir=""',
        "starttime=$(date +%s)",
        "starttime_readable=$(date)",
        "",
        "write_footer() {",
        "    rc=$?",
        '    if [ "$rc" -ne 0 ] && [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ -n "${active_rundir:-}" ] && [ "$active_scratch_dir" != "$active_rundir" ]; then',
        '        mkdir -p "$active_rundir"',
        '        for diag in "$active_scratch_dir"/*.log "$active_scratch_dir"/*.tar.gz "$active_scratch_dir"/*.gz \\',
        '                    "$active_scratch_dir"/qfep.out "$active_scratch_dir"/*.status \\',
        '                    "$active_scratch_dir"/*.work "$active_scratch_dir"/*.done; do',
        '            if [ -f "$diag" ]; then cp -f -- "$diag" "$active_rundir/" 2>/dev/null || true; fi',
        "        done",
        "    fi",
        '    if [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ "$active_scratch_dir" != "${active_rundir:-}" ]; then',
        '        rm -rf -- "$active_scratch_dir" 2>/dev/null || true',
        "    fi",
        "    endtime=$(date +%s)",
        "    runtime=$((endtime - starttime))",
        '    echo "#    EXPRESS LOG for jobid: ${SLURM_JOB_ID:-local}"',
        '    echo "#    Slurm tasks: ${SLURM_NTASKS:-1}"',
        '    echo "#    Starttime: $starttime_readable"',
        '    echo "#    Endtime: $(date)"',
        '    echo "#    Runtime: $((runtime / 3600))h:$((runtime % 3600 / 60))m:$((runtime % 60))s"',
        '    echo "#    Random seed: ${seed:-unknown}"',
        '    echo "#    Replicate Number: ${run_num:-${rep:-unknown}}"',
        '    echo "#    Working Directory: ${workdir:-unknown}"',
        '    echo "#    Exit status: $rc"',
        "}",
        "trap write_footer EXIT",
    ]


def render_scratch_enter(stage_tag: str) -> list[str]:
    """Return bash lines entering local scratch when ``SCRATCH_BASE`` is configured."""
    return [
        'mkdir -p "$rundir"',
        'active_rundir="$rundir"',
        'execdir="$rundir"',
        'if [ -n "$SCRATCH_BASE" ]; then',
        '    if scratch_root=$(resolve_scratch_base "$SCRATCH_BASE"); then',
        f'        execdir="$scratch_root/qfep_${{SLURM_JOB_ID:-$$}}_${{SLURM_ARRAY_TASK_ID:-0}}_{stage_tag}"',
        '        mkdir -p "$execdir"',
        '        active_scratch_dir="$execdir"',
        "    else",
        '        active_scratch_dir=""',
        "    fi",
        "else",
        '    active_scratch_dir=""',
        "fi",
        'cd "$execdir"',
    ]


def render_scratch_sync() -> list[str]:
    """Return bash lines syncing preserved outputs from ``active_scratch_dir`` back to ``$rundir``."""
    return [
        'if [ -n "${active_scratch_dir:-}" ] && [ "$active_scratch_dir" != "$rundir" ]; then',
        "    sync_files=()",
        '    for sf in *; do',
        '        if [ -f "$sf" ]; then sync_files+=("$sf"); fi',
        "    done",
        '    if [ ${#sync_files[@]} -gt 0 ]; then',
        '        cp -f -- "${sync_files[@]}" "$rundir/"',
        "    fi",
        '    cd "$rundir"',
        '    rm -rf -- "$active_scratch_dir"',
        '    active_scratch_dir=""',
        "fi",
    ]


@dataclass
class QABFEConfig:
    """Configuration for staged equilibrium ABFE or hydration free energy setup."""

    ligand_sdf: Path | None = None
    ligand_pdb: Path | None = None
    ligand_lib: Path | None = None
    ligand_prm: Path | None = None
    protein_pdb: Path | None = None
    water_pdb: Path | None = None
    trajectory_path: Path | None = None
    out_dir: Path = Path("qabfe_run")

    mode: Literal["abfe", "hydration"] = "abfe"
    forcefield: str = default_forcefield("qabfe")
    charge_mode: Literal["auto", "coion", "pb", "none"] = "auto"
    softcore_method: Literal["beutler", "gapsys"] = "beutler"
    foreign_targets: Literal["all", "adjacent"] = "all"
    sphere_radius: float = 25.0
    center: tuple[float, float, float] | None = None
    membrane_slab: tuple[float, float] | None = None

    cluster: str = "ILF"
    q_bin: Path | None = None
    apbs_bin: Path = Path(APBS_BIN)
    replicates: int = 5
    temperature: float = 298.15
    timestep: Literal["1fs", "2fs", "3fs", "4fs"] = "2fs"
    hmr_mass: float = 0.0
    hmr_qatoms: bool = True
    fast_nonbond: Literal["on", "off"] | None = None
    nb_precision: Literal["double", "mixed"] | None = None
    thermostat: Literal["berendsen", "csvr"] | None = None
    tau_t: float | None = None
    lincs_order: int | None = None
    lincs_iter: int | None = None
    lincs_max_iter: int | None = None
    lincs_tol: float | None = None
    verlet_skin: float | None = None
    compact_outputs: bool | None = None
    scratch_dir: str | None = None
    random_seed: int = 42

    # Stage schedules (state-2 lambda weights from 0 -> 1)
    restr_lambdas: list[float] = field(
        default_factory=lambda: [0.0, 0.05, 0.15, 0.3, 0.5, 0.75, 1.0]
    )
    elec_lambdas: list[float] = field(
        default_factory=lambda: [round(float(x), 4) for x in np.linspace(0.0, 1.0, 11)]
    )
    vdw_lambdas: list[float] = field(
        default_factory=lambda: [
            0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65,
            0.7, 0.75, 0.8, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99, 1.0,
        ]
    )

    # MD steps
    eq_steps: int = 5000
    eq_final_steps: int = 25000
    prod_steps: int = 50000
    interval_output: int = 25
    interval_energy: int = 10
    interval_trajectory: int = 500
    interval_non_bond: int | None = None

    # Boresch parameters
    kr: float = 10.0
    kangle: float = 10.0
    kdihedral: float = 10.0
    symmetry_correction: Literal["off", "anchor"] = "off"
    ligand_sigma: int | None = None
    born_dielectric: float | None = None
    lig_resname: str = "LIG"
    cysbond: str = "auto"
    smoke: bool = False
    dry_run: bool = False
    run_pb: bool = True

    def __post_init__(self) -> None:
        if self.born_dielectric is None:
            self.born_dielectric = resolve_born_dielectric(self.forcefield)
        else:
            self.born_dielectric = float(self.born_dielectric)
        if self.mode not in {"abfe", "hydration"}:
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.charge_mode not in {"auto", "coion", "pb", "none"}:
            raise ValueError(f"Unsupported charge_mode: {self.charge_mode!r}")
        if self.softcore_method not in {"beutler", "gapsys"}:
            raise ValueError(f"Unsupported softcore_method: {self.softcore_method!r}")
        if self.symmetry_correction not in {"off", "anchor"}:
            raise ValueError(
                f"Unsupported symmetry_correction: {self.symmetry_correction!r}; expected 'off' or 'anchor'"
            )
        if self.ligand_sigma is not None and (
            isinstance(self.ligand_sigma, bool) or int(self.ligand_sigma) < 1 or int(self.ligand_sigma) != self.ligand_sigma
        ):
            raise ValueError(f"ligand_sigma must be an integer >= 1, got {self.ligand_sigma!r}")
        if self.born_dielectric <= 1.0 or not np.isfinite(self.born_dielectric):
            raise ValueError(f"born_dielectric must be > 1.0, got {self.born_dielectric!r}")
        self.nb_precision, self.interval_non_bond = validate_timestep_and_perf(
            self.timestep,
            self.hmr_mass,
            self.fast_nonbond,
            self.nb_precision,
            self.interval_non_bond,
        )
        self.membrane_slab = validate_membrane_slab(self.membrane_slab)
        self.thermostat, self.tau_t = validate_thermostat_options(self.thermostat, self.tau_t)
        self.lincs_tol, self.verlet_skin = validate_lincs_and_verlet(
            lincs_order=self.lincs_order,
            lincs_iter=self.lincs_iter,
            lincs_max_iter=self.lincs_max_iter,
            lincs_tol=self.lincs_tol,
            verlet_skin=self.verlet_skin,
        )
        if self.cluster not in CLUSTER_DICT:
            raise ValueError(f"Unknown cluster {self.cluster!r}; expected one of {sorted(CLUSTER_DICT)}")
        if self.smoke:
            self.restr_lambdas = [0.0, 0.5, 1.0]
            self.elec_lambdas = [0.0, 0.5, 1.0]
            self.vdw_lambdas = [0.0, 0.25, 0.5, 0.75, 1.0]
            self.eq_steps = 200
            self.eq_final_steps = 500
            self.prod_steps = 500
            self.interval_output = 10
            self.interval_energy = 5
            self.interval_trajectory = 100
            self.replicates = min(self.replicates, 2)


def _parse_lib_atoms(lib_path: Path) -> list[dict[str, Any]]:
    atoms: list[dict[str, Any]] = []
    in_atoms = False
    for raw in lib_path.read_text().splitlines():
        s = raw.strip()
        if not s or s.startswith(("!", "*")):
            continue
        if s.startswith("["):
            in_atoms = s.lower() == "[atoms]"
            continue
        if in_atoms:
            parts = s.split()
            if len(parts) >= 4:
                atoms.append(
                    {
                        "idx": int(parts[0]),
                        "name": parts[1],
                        "type": parts[2],
                        "charge": float(parts[3]),
                    }
                )
    if not atoms:
        raise ValueError(f"No [atoms] found in ligand library {lib_path}")
    return atoms


def _parse_prm_sections(prm_path: Path) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {
        "atom_types": [],
        "bonds": [],
        "angles": [],
        "torsions": [],
        "impropers": [],
    }
    cur: str | None = None
    for raw in prm_path.read_text().splitlines():
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            key = s[1:-1].lower()
            cur = key if key in sections else None
            continue
        if cur is not None and s and not s.startswith("!"):
            sections[cur].append(raw.rstrip("\n"))
    return sections


def _parse_pdb_coords(pdb_path: Path) -> tuple[list[list[Any]], np.ndarray]:
    records: list[list[Any]] = []
    coords: list[list[float]] = []
    for raw in pdb_path.read_text().splitlines():
        if raw.startswith(("ATOM  ", "HETATM")):
            line = raw.ljust(80)
            if not line[54:60].strip():
                line = line[:54] + "  1.00" + line[60:]
            if not line[60:66].strip():
                line = line[:60] + "  0.00" + line[66:]
            parsed = pdb_parse_in(line)
            if isinstance(parsed, list):
                records.append(parsed)
                coords.append([float(parsed[8]), float(parsed[9]), float(parsed[10])])
    if not records:
        raise ValueError(f"No ATOM/HETATM records found in {pdb_path}")
    return records, np.asarray(coords, dtype=float)


def _merge_prm_files(
    ff_prm_path: Path,
    lig_prm_path: Path,
    out_prm_path: Path,
    cwt_prm_text: str | None = None,
) -> list[str]:
    """Merge force-field, ligand, and optional CWT parameters into one Q `.prm` file."""
    lig_sec = _parse_prm_sections(lig_prm_path)
    cwt_sec = {k: [] for k in lig_sec}
    if cwt_prm_text:
        cur = None
        for raw in cwt_prm_text.splitlines():
            s = raw.strip()
            if s.startswith("[") and s.endswith("]"):
                key = s[1:-1].lower()
                cur = key if key in cwt_sec else None
                continue
            if cur is not None and s and not s.startswith("!"):
                cwt_sec[cur].append(raw)

    # Deduplicate CWT atom_types against FF atom_types already present
    ff_text = ff_prm_path.read_text()
    existing_types: set[str] = set()
    in_at = False
    for raw in ff_text.splitlines():
        s = raw.strip()
        if s == "[atom_types]":
            in_at = True
            continue
        if in_at and s.startswith("["):
            break
        if in_at and s and not s.startswith("!"):
            existing_types.add(s.split()[0])

    lig_types = {line.split()[0] for line in lig_sec["atom_types"] if line.split()}
    cwt_at_filtered = [
        line for line in cwt_sec["atom_types"] if line.split()[0] not in (existing_types | lig_types)
    ]

    marker_map = {
        "! Ligand vdW parameters": lig_sec["atom_types"] + cwt_at_filtered,
        "! Ligand bond parameters": lig_sec["bonds"] + cwt_sec["bonds"],
        "! Ligand angle parameters": lig_sec["angles"] + cwt_sec["angles"],
        "! Ligand torsion parameters": lig_sec["torsions"] + cwt_sec["torsions"],
        "! Ligand improper parameters": lig_sec["impropers"] + cwt_sec["impropers"],
    }

    out_lines: list[str] = []
    for raw in ff_text.splitlines():
        out_lines.append(raw)
        stripped = raw.strip()
        if stripped in marker_map:
            out_lines.extend(marker_map[stripped])

    out_prm_path.write_text("\n".join(out_lines) + "\n")

    fep_vdw_lines: list[str] = []
    for line in lig_sec["atom_types"]:
        parts = line.split()
        if len(parts) >= 7:
            cols = [parts[0], parts[1], parts[3], "0", "0", parts[4], parts[5], parts[6]]
            fep_vdw_lines.append("".join(f"{v:<10}" if len(v) < 10 else f"{v} " for v in cols))
    return fep_vdw_lines


class QABFESetup:
    """Build staged equilibrium ABFE (`complex` + `water`) or `hydration` setups."""

    def __init__(self, config: QABFEConfig) -> None:
        self.cfg = config
        self._resolve_paths()
        self.ff_spec = get_forcefield(self.cfg.forcefield)
        self.ff_lib, self.ff_prm = (Path(p) for p in get_force_field_paths(self.cfg.forcefield))
        self.water_model = get_water_model(self.ff_spec.water_model)

    def _resolve_paths(self) -> None:
        anchor = self.cfg.ligand_sdf or self.cfg.ligand_pdb or self.cfg.ligand_lib
        if anchor is None:
            raise ValueError("At least one of ligand_sdf, ligand_pdb, or ligand_lib must be provided")
        stem = anchor.with_suffix("")
        if self.cfg.ligand_sdf is None and stem.with_suffix(".sdf").exists():
            self.cfg.ligand_sdf = stem.with_suffix(".sdf")
        if self.cfg.ligand_pdb is None:
            self.cfg.ligand_pdb = stem.with_suffix(".pdb")
        if self.cfg.ligand_lib is None:
            self.cfg.ligand_lib = stem.with_suffix(".lib")
        if self.cfg.ligand_prm is None:
            self.cfg.ligand_prm = stem.with_suffix(".prm")
        for p in (self.cfg.ligand_pdb, self.cfg.ligand_lib, self.cfg.ligand_prm):
            if not p.exists():
                raise FileNotFoundError(f"Required ligand file not found: {p}")
        if self.cfg.mode == "abfe":
            if self.cfg.protein_pdb is None or not self.cfg.protein_pdb.exists():
                raise FileNotFoundError(f"protein_pdb required for mode='abfe', got {self.cfg.protein_pdb}")

    def _q_binaries(self) -> dict[str, str]:
        cluster_cfg = dict(CLUSTER_DICT[self.cfg.cluster])
        use_mpi = bool(cluster_cfg.get("USE_MPI", self.cfg.cluster != "LOCAL"))
        if self.cfg.q_bin is not None:
            qb = Path(self.cfg.q_bin)
            qdyn_name = "qdynp" if use_mpi else "qdyn"
            return {
                "QDYN": f"qdyn={qb / qdyn_name}" if self.cfg.cluster not in {"LOCAL", "LOCALP"} else str(qb / qdyn_name),
                "QPREP": str(qb / "qprep"),
                "QFEP": str(qb / "qfep"),
            }
        return {
            "QDYN": cluster_cfg["QDYN"],
            "QPREP": cluster_cfg["QPREP"],
            "QFEP": cluster_cfg["QFEP"],
        }

    def _write_fep_file(
        self,
        out_path: Path,
        stage_kind: Literal["restr", "elec", "vdw"],
        lig_atoms: list[dict[str, Any]],
        lig_serials: list[int],
        fep_vdw_lines: list[str],
        cwt_serials: list[list[int]] | None = None,
        cwt_info: dict[str, Any] | None = None,
    ) -> None:
        lines = [
            f"! QABFE stage={stage_kind} softcore={self.cfg.softcore_method}",
            "[FEP]",
            "states 2",
            "decouple_only on",
        ]
        if stage_kind == "vdw":
            lines.append("softcore_use_max_potential off")
            lines.append(f"softcore_method {self.cfg.softcore_method}")
        else:
            lines.append("softcore_use_max_potential off")
        lines.append("")

        # [atoms]
        lines.append("[atoms]")
        q_idx = 0
        lig_q_indices: list[int] = []
        for s in lig_serials:
            q_idx += 1
            lines.append(f"{q_idx:<5d}{s:<6d}")
            lig_q_indices.append(q_idx)
        cwt_q_indices: list[list[int]] = []
        if cwt_serials:
            for triple in cwt_serials:
                grp = []
                for s in triple:
                    q_idx += 1
                    lines.append(f"{q_idx:<5d}{s:<6d}")
                    grp.append(q_idx)
                cwt_q_indices.append(grp)
        lines.append("")

        if cwt_q_indices:
            lines.append("[decouple_groups]")
            for qi in lig_q_indices:
                lines.append(f"{qi:<5d} 1")
            for g_num, grp in enumerate(cwt_q_indices, start=2):
                for qi in grp:
                    lines.append(f"{qi:<5d} {g_num}")
            lines.append("")

        # [change_charges]
        lines.append("[change_charges]")
        for qi, atom in zip(lig_q_indices, lig_atoms):
            q = atom["charge"]
            if stage_kind == "restr":
                q1, q2 = q, q
            elif stage_kind == "elec":
                q1, q2 = q, 0.0
            else:  # vdw: already uncharged
                q1, q2 = 0.0, 0.0
            lines.append(f"{qi:<5d}{q1:>10.4f}{q2:>10.4f}")
        if cwt_q_indices and cwt_info is not None:
            for grp in cwt_q_indices:
                for qi, qa in zip(grp, cwt_info["qatoms_per_cwt"]):
                    if stage_kind == "elec":
                        q1, q2 = qa["charge_s1"], qa["charge_s2"]
                    elif stage_kind == "vdw":
                        q1, q2 = qa["charge_s2"], qa["charge_s2"]
                    else:
                        q1, q2 = qa["charge_s1"], qa["charge_s1"]
                    q1_s = _fmt_cwt_float(q1, 4, 6)
                    q2_s = _fmt_cwt_float(q2, 4, 6)
                    lines.append(f"{qi:<5d}{q1_s:>10s}{q2_s:>10s}")
        lines.append("")

        # [atom_types]
        lines.append("[atom_types]")
        lines.extend(fep_vdw_lines)
        if cwt_info is not None:
            lines.extend(cwt_info["fep_atom_types"])
        lines.append("DUM       0.0000    0.0000    0         0         0.0000    0.0000    1.0080")
        lines.append("")

        # [softcore]
        lines.append("[softcore]")
        for qi in lig_q_indices:
            if stage_kind == "vdw":
                lines.append(f"{qi:<5d}{'1':>10}{'0':>10}")
            else:
                lines.append(f"{qi:<5d}{'0':>10}{'0':>10}")
        if cwt_q_indices:
            for grp in cwt_q_indices:
                for qi in grp:
                    lines.append(f"{qi:<5d}{'0':>10}{'0':>10}")
        lines.append("")

        # [change_atoms]
        lines.append("[change_atoms]")
        for qi, atom in zip(lig_q_indices, lig_atoms):
            t = atom["type"]
            t1, t2 = (t, "DUM") if stage_kind == "vdw" else (t, t)
            lines.append(f"{qi:<5d}{t1:>10s}{t2:>10s}")
        if cwt_q_indices and cwt_info is not None:
            for grp in cwt_q_indices:
                for qi, qa in zip(grp, cwt_info["qatoms_per_cwt"]):
                    if stage_kind == "elec":
                        t1, t2 = qa["type_s1"], qa["type_s2"]
                    elif stage_kind == "vdw":
                        t1, t2 = qa["type_s2"], qa["type_s2"]
                    else:
                        t1, t2 = qa["type_s1"], qa["type_s1"]
                    lines.append(f"{qi:<5d}{t1:>10s}{t2:>10s}")
        lines.append("")

        out_path.write_text("\n".join(lines))

    def _render_inp(
        self,
        steps: int,
        stepsize: float,
        temperature: str | float,
        bath_coupling: float,
        lambda1: str,
        lambda2: str,
        final_file: str,
        restart_file: str | None = None,
        energy_file: str | None = None,
        trajectory_file: str | None = None,
        is_eq1: bool = False,
        boresch_line: str = "",
        seq_restraints: str = "",
        foreign_lambdas: list[str] | None = None,
        charge_changing_solvent: bool = True,
        interval_non_bond: int | None = None,
        thermostat: str | None = None,
        random_seed: int | str | None = None,
        lincs_order: int | None = None,
        lincs_iter: int | None = None,
        lincs_max_iter: int | None = None,
        lincs_tol: float | None = None,
        verlet_skin: float | None = None,
    ) -> str:
        constrain_h = "on" if self.cfg.timestep != "1fs" and not is_eq1 else "off"
        if is_eq1:
            seed_tok = random_seed if random_seed is not None else "SEED_VAR"
            eq_start = f"random_seed               {seed_tok}\ninitial_temperature       1\n"
        elif random_seed is not None:
            eq_start = f"random_seed               {random_seed}\n"
        else:
            eq_start = ""
        thermo_line = f"thermostat                {thermostat}\n" if thermostat is not None else ""
        if float(stepsize) > 2.0:
            excl_mode = "separate" if thermostat == "csvr" else "none"
            excl_thermo_line = f"excluded_thermostat       {excl_mode}\n"
        else:
            excl_thermo_line = ""
        hmr_qatoms_line = "hmr_qatoms                on\n" if self.cfg.hmr_qatoms else ""
        hmr_line = (
            f"hmr_mass                  {self.cfg.hmr_mass}\n"
            f"{hmr_qatoms_line}"
            if self.cfg.hmr_mass > 0.0
            else ""
        )
        fast_nb_line = (
            f"fast_nonbond              {self.cfg.fast_nonbond}\n"
            if self.cfg.fast_nonbond is not None
            else ""
        )
        nb_prec_line = (
            f"nb_precision              {self.cfg.nb_precision}\n"
            if self.cfg.nb_precision is not None
            else ""
        )
        lincs_verlet_lines = format_lincs_and_verlet_lines(
            lincs_order=self.cfg.lincs_order if lincs_order is None else lincs_order,
            lincs_iter=self.cfg.lincs_iter if lincs_iter is None else lincs_iter,
            lincs_max_iter=self.cfg.lincs_max_iter if lincs_max_iter is None else lincs_max_iter,
            lincs_tol=self.cfg.lincs_tol if lincs_tol is None else lincs_tol,
            verlet_skin=self.cfg.verlet_skin if verlet_skin is None else verlet_skin,
        )
        ene_int = f"energy                    {self.cfg.interval_energy}\n" if energy_file else ""
        traj_int = self.cfg.interval_trajectory if trajectory_file else 0
        rst_line = f"restart                   {restart_file}\n" if restart_file else ""
        ene_line = f"energy                    {energy_file}\n" if energy_file else ""
        traj_line = f"trajectory                {trajectory_file}\n" if trajectory_file else ""
        foreign_sec = (
            "\n[foreign_lambdas]\n" + "\n".join(foreign_lambdas) + "\n" if foreign_lambdas else ""
        )
        boresch_sec = f"\n[boresch_restraints]\n{boresch_line}\n" if boresch_line else ""
        emit_born_eps = (
            self.ff_spec.ligand_offxml is not None
            or abs(float(self.cfg.born_dielectric) - BORN_DIELECTRIC_DEFAULT) > 1e-6
        )
        born_eps_line = (
            f"born_dielectric           {self.cfg.born_dielectric:.2f}\n"
            if charge_changing_solvent and emit_born_eps
            else ""
        )
        solvent_extra = (
            "charge_correction         off\n"
            "perstate_born_correction  on\n"
            f"{born_eps_line}"
            "polarization_adaptation   off\n"
            "polarization_zero_offsets on\n"
            if charge_changing_solvent
            else ""
        )

        return (
            f"[MD]\n"
            f"steps                     {steps}\n"
            f"stepsize                  {stepsize}\n"
            f"temperature               {temperature}\n"
            f"bath_coupling             {bath_coupling}\n"
            f"{eq_start}"
            f"constrain_solvent         on\n"
            f"constrain_hydrogens       {constrain_h}\n"
            f"constrain_solute          off\n"
            f"constraint_algorithm      lincs settle\n"
            f"lrf                       on\n"
            f"separate_scaling          on\n"
            f"{thermo_line}{excl_thermo_line}{hmr_line}{fast_nb_line}{nb_prec_line}{lincs_verlet_lines}\n"
            f"[cut-offs]\n"
            f"solute_solvent            10\n"
            f"solute_solute             10\n"
            f"solvent_solvent           10\n"
            f"q_atom                    99\n"
            f"lrf                       99\n\n"
            f"[sphere]\n"
            f"shell_force               10.0\n"
            f"shell_radius              {0.85 * self.cfg.sphere_radius:.2f}\n\n"
            f"[solvent]\n"
            f"radial_force              60.0\n"
            f"polarization              on\n"
            f"polarization_force        20.0\n"
            f"{solvent_extra}\n"
            f"[intervals]\n"
            f"output                    {self.cfg.interval_output}\n"
            f"{ene_int}"
            f"trajectory                {traj_int}\n"
            f"non_bond                  {self.cfg.interval_non_bond if interval_non_bond is None else interval_non_bond}\n\n"
            f"[files]\n"
            f"topology                  dualtop.top\n"
            f"{traj_line}{rst_line}{ene_line}"
            f"final                     {final_file}\n"
            f"fep                       FEP_VAR\n\n"
            f"[trajectory_atoms]\n"
            f"not excluded\n\n"
            f"[lambdas]\n"
            f"{lambda1} {lambda2}\n"
            f"{foreign_sec}\n"
            f"[sequence_restraints]\n"
            f"{seq_restraints}\n"
            f"{boresch_sec}"
        )

    def _write_stage_files(
        self,
        stage_dir: Path,
        stage_kind: Literal["restr", "elec", "vdw"],
        lambdas: list[float],
        leg_name: str,
        lig_atoms: list[dict[str, Any]],
        lig_serials: list[int],
        fep_vdw_lines: list[str],
        merged_pdb_path: Path,
        merged_prm_path: Path,
        center: np.ndarray,
        solvate_cmd: str,
        solute_density: float,
        cwt_serials: list[list[int]] | None,
        cwt_info: dict[str, Any] | None,
        boresch_params: BoreschParams | None,
        cysbonds: str = "",
        water_pdb_src: Path | None = None,
        prev_stage_dir: Path | None = None,
        prev_final_re: str | None = None,
    ) -> dict[str, Any]:
        inputdir = stage_dir / "inputfiles"
        inputdir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(self.cfg.ligand_lib, inputdir / self.cfg.ligand_lib.name)
        shutil.copy2(merged_pdb_path, inputdir / "system_abfe.pdb")
        shutil.copy2(merged_prm_path, inputdir / "abfe_merged.prm")
        if water_pdb_src is not None and water_pdb_src.exists():
            raw_wat = water_pdb_src.read_text().splitlines()
            first = raw_wat[0].strip() if raw_wat else ""
            has_qprep_sphere_hdr = (
                bool(first)
                and first.upper().endswith("SPHERE")
                and not first.upper().startswith(("TITLE", "REMARK", "ATOM", "HETATM"))
            )
            if has_qprep_sphere_hdr:
                wat_out_lines = raw_wat
            else:
                wat_atom_lines = [ln for ln in raw_wat if ln.startswith(("ATOM  ", "HETATM"))]
                wat_out_lines = [f"{self.cfg.sphere_radius:.1f} SPHERE", *wat_atom_lines]
            (inputdir / "water.pdb").write_text("\n".join(wat_out_lines) + "\n")

        if cwt_info is not None:
            (inputdir / "cwt.lib").write_text(cwt_info["lib_text"])

        qprep_lines = [
            f"rl {self.ff_lib}",
            *([f"rl cwt.lib"] if cwt_info is not None else []),
            f"rl {self.cfg.ligand_lib.name}",
            "rprm abfe_merged.prm",
            "rp system_abfe.pdb",
            "set solvent_pack 2.3",
            f"set solute_density {solute_density:.5f}",
            f"boundary 1 {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f}",
            f"solvate {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} {self.cfg.sphere_radius:.1f} {solvate_cmd}",
        ]
        if cysbonds:
            qprep_lines.append(cysbonds.rstrip())
        qprep_lines.extend(
            [
                "maketop ABFE_p",
                "writetop dualtop.top",
                "wp top_p.pdb y",
                "rt dualtop.top",
                "mask none",
                "mask not excluded",
                "wp complexnotexcluded.pdb y",
                "q",
            ]
        )
        (inputdir / "qprep.inp").write_text("\n".join(qprep_lines) + "\n")

        bins = self._q_binaries()
        if not self.cfg.dry_run:
            qprep_exe = Path(bins["QPREP"])
            if not qprep_exe.exists():
                raise FileNotFoundError(f"qprep binary not found: {qprep_exe}")
            with (inputdir / "qprep.inp").open() as fin, (inputdir / "qprep.out").open("w") as fout:
                proc = subprocess.run([str(qprep_exe)], stdin=fin, stdout=fout, stderr=subprocess.STDOUT, cwd=str(inputdir))
            if proc.returncode != 0:
                raise RuntimeError(f"qprep failed in {inputdir} (rc={proc.returncode}); check qprep.out")
            # Refresh serials from top_p.pdb if present
            top_p = inputdir / "top_p.pdb"
            if top_p.exists():
                recs, top_coords = _parse_pdb_coords(top_p)
                lig_serials = [int(r[1]) for r in recs if r[4] == self.cfg.lig_resname]
                if cwt_serials is not None:
                    cwt_atoms_top = [int(r[1]) for r in recs if r[4] == "CWT"]
                    cwt_serials = [cwt_atoms_top[i : i + 3] for i in range(0, len(cwt_atoms_top), 3)]
                if boresch_params is not None:
                    # Remap Boresch 1-based anchor indices from merged PDB to qprep topology order
                    merged_recs, merged_coords = _parse_pdb_coords(merged_pdb_path)
                    merged_serial_to_xyz = {int(r[1]): xyz for r, xyz in zip(merged_recs, merged_coords)}
                    remapped: list[int] = []
                    for old_idx in (
                        boresch_params.iA,
                        boresch_params.iB,
                        boresch_params.iC,
                        boresch_params.ia,
                        boresch_params.ib,
                        boresch_params.ic,
                    ):
                        target_xyz = merged_serial_to_xyz[old_idx]
                        dists = np.linalg.norm(top_coords - target_xyz[None, :], axis=1)
                        best = int(np.argmin(dists))
                        if dists[best] > 0.05:
                            raise RuntimeError(
                                f"Failed to remap Boresch anchor {old_idx} into top_p.pdb (min dist {dists[best]:.3f} A)"
                            )
                        remapped.append(int(recs[best][1]))
                    boresch_params = BoreschParams(
                        iA=remapped[0],
                        iB=remapped[1],
                        iC=remapped[2],
                        ia=remapped[3],
                        ib=remapped[4],
                        ic=remapped[5],
                        r0=boresch_params.r0,
                        thA0_deg=boresch_params.thA0_deg,
                        thB0_deg=boresch_params.thB0_deg,
                        phA0_deg=boresch_params.phA0_deg,
                        phB0_deg=boresch_params.phB0_deg,
                        phC0_deg=boresch_params.phC0_deg,
                        kr=boresch_params.kr,
                        kthA=boresch_params.kthA,
                        kthB=boresch_params.kthB,
                        kphA=boresch_params.kphA,
                        kphB=boresch_params.kphB,
                        kphC=boresch_params.kphC,
                    )

        self._write_fep_file(
            inputdir / "FEP1.fep",
            stage_kind=stage_kind,
            lig_atoms=lig_atoms,
            lig_serials=lig_serials,
            fep_vdw_lines=fep_vdw_lines,
            cwt_serials=cwt_serials,
            cwt_info=cwt_info,
        )

        # Sequence restraints (water leg center restraint + CWT oxygen restraint)
        seq_lines: list[str] = []
        if leg_name == "water":
            seq_lines.append(f"{lig_serials[0]:<7d}{lig_serials[-1]:<7d} 1.0 0 1")
        if cwt_serials and cwt_info is not None:
            k_cwt = cwt_info["restraint_force_kcal_A2"]
            for grp in cwt_serials:
                seq_lines.append(f"{grp[0]:<6d} {grp[0]:<6d} {k_cwt:>4.1f} 0  0")
        prod_seq = "\n".join(seq_lines)

        # Write eq1..eq5 (first stage only, or self-contained)
        stepsize = TIMESTEP_FS[self.cfg.timestep]
        eq_temps = [1, 50, 150, 275, "T_VAR"]
        eq_steps = [self.cfg.eq_steps] * 4 + [self.cfg.eq_final_steps]
        eq_files: list[str] = []
        b_eq = boresch_params.to_q_line(ipsi=0, lambda_restr=0.0 if stage_kind == "restr" else 1.0) if boresch_params else ""
        for idx_eq, (t_eq, s_eq) in enumerate(zip(eq_temps, eq_steps), start=1):
            eq_seq = prod_seq
            if idx_eq <= 4:
                eq_seq = f"{lig_serials[0]:<6d} {lig_serials[-1]:<6d} 10.0 0  0"
                if prod_seq:
                    eq_seq = f"{eq_seq}\n{prod_seq}"
            eq_dt, eq_bc, eq_nb = resolve_eq_stage_md_params(
                self.cfg.timestep,
                idx_eq,
                thermostat=self.cfg.thermostat if idx_eq == 5 else None,
                tau_t=self.cfg.tau_t if idx_eq == 5 else None,
            )
            eq_thermo = (
                self.cfg.thermostat
                if idx_eq == 5
                else ("berendsen" if self.cfg.thermostat is not None else None)
            )
            eq_seed = (
                derive_window_seed(1, 0, self.cfg.random_seed)
                if (idx_eq == 5 and self.cfg.thermostat == "csvr")
                else None
            )
            inp_txt = self._render_inp(
                steps=s_eq,
                stepsize=eq_dt,
                temperature=t_eq,
                bath_coupling=eq_bc,
                interval_non_bond=eq_nb,
                lambda1="1.000",
                lambda2="0.000",
                final_file=f"eq{idx_eq}.re",
                restart_file=f"eq{idx_eq - 1}.re" if idx_eq > 1 else None,
                trajectory_file=f"eq{idx_eq}.dcd",
                is_eq1=(idx_eq == 1),
                boresch_line=b_eq,
                seq_restraints=eq_seq,
                foreign_lambdas=None,
                thermostat=eq_thermo,
                random_seed=eq_seed,
            )
            (inputdir / f"eq{idx_eq}.inp").write_text(inp_txt)
            eq_files.append(f"eq{idx_eq}")

        # Production MD windows (0 -> 1 in state-2 weight)
        if self.cfg.foreign_targets not in ("all", "adjacent"):
            raise ValueError(
                f"Unsupported foreign_targets={self.cfg.foreign_targets!r}; expected 'all' or 'adjacent'"
            )
        md_files: list[str] = []
        lam_strs = [f"{w:.3f}" for w in lambdas]
        prev_re = "eq5.re"
        for idx_w, l2_val in enumerate(lambdas):
            l2_s = f"{l2_val:.3f}"
            l1_s = f"{1.0 - l2_val:.3f}"
            stem = f"md_{l1_s.replace('.', '')}_{l2_s.replace('.', '')}"

            if self.cfg.foreign_targets == "adjacent":
                adj_indices = [i for i in (idx_w - 1, idx_w + 1) if 0 <= i < len(lam_strs)]
                window_foreign = [lam_strs[i] for i in adj_indices]
            else:
                window_foreign = lam_strs

            if stage_kind == "restr":
                b_line = boresch_params.to_q_line(ipsi=2, lambda_restr=1.0) if boresch_params else ""
                md_l1, md_l2 = l1_s, l2_s
                foreign = window_foreign
            elif stage_kind == "vdw":
                b_line = boresch_params.to_q_line(ipsi=0, lambda_restr=1.0) if boresch_params else ""
                md_l1, md_l2 = l1_s, l2_s
                foreign = window_foreign
            else:  # elec
                b_line = boresch_params.to_q_line(ipsi=0, lambda_restr=1.0) if boresch_params else ""
                md_l1, md_l2 = l1_s, l2_s
                foreign = window_foreign

            prod_thermo = (
                self.cfg.thermostat
                if self.cfg.thermostat is not None
                else ("csvr" if self.cfg.timestep == "4fs" else None)
            )
            prod_bc = (
                self.cfg.tau_t
                if self.cfg.tau_t is not None
                else (100.0 if prod_thermo == "csvr" else 10.0)
            )
            win_seed = (
                derive_window_seed(1, idx_w + 1, self.cfg.random_seed)
                if prod_thermo == "csvr"
                else None
            )
            prod_lincs_tol = (
                self.cfg.lincs_tol
                if self.cfg.lincs_tol is not None
                else (1e-4 if self.cfg.timestep == "4fs" else None)
            )
            prod_verlet_skin = (
                self.cfg.verlet_skin
                if self.cfg.verlet_skin is not None
                else (1.5 if self.cfg.timestep == "4fs" else None)
            )
            inp_txt = self._render_inp(
                steps=self.cfg.prod_steps,
                stepsize=stepsize,
                temperature="T_VAR",
                bath_coupling=prod_bc,
                lambda1=md_l1,
                lambda2=md_l2,
                final_file=f"{stem}.re",
                restart_file=prev_re,
                energy_file=f"{stem}.en",
                trajectory_file=f"{stem}.dcd",
                is_eq1=False,
                boresch_line=b_line,
                seq_restraints=prod_seq,
                foreign_lambdas=foreign,
                thermostat=prod_thermo,
                random_seed=win_seed,
                lincs_tol=prod_lincs_tol,
                verlet_skin=prod_verlet_skin,
            )
            (inputdir / f"{stem}.inp").write_text(inp_txt)
            md_files.append(stem)
            prev_re = f"{stem}.re"

        # Write SLURM run script (ILFGrid --cpus-per-task=2 aware via CLUSTER_DICT)
        self._write_run_script(
            stage_dir,
            leg_name,
            stage_kind,
            eq_files,
            md_files,
            bins,
            prev_stage_dir,
            prev_final_re=prev_final_re,
        )

        return {
            "stage_dir": str(stage_dir),
            "stage_kind": stage_kind,
            "n_windows": len(lambdas),
            "lambdas": lambdas,
            "md_files": md_files,
            "final_re": f"{md_files[-1]}.re" if md_files else "eq5.re",
        }

    def _write_run_script(
        self,
        stage_dir: Path,
        leg_name: str,
        stage_kind: str,
        eq_files: list[str],
        md_files: list[str],
        bins: dict[str, str],
        prev_stage_dir: Path | None,
        prev_final_re: str | None = None,
    ) -> None:
        cluster_cfg = dict(CLUSTER_DICT[self.cfg.cluster])
        rng = np.random.default_rng(self.cfg.random_seed)
        seeds = rng.integers(0, 32767, size=int(self.cfg.replicates)).tolist()
        seeds_str = " ".join(str(s) for s in seeds)
        temp_str = f"{self.cfg.temperature:.2f}"
        is_local = self.cfg.cluster in {"LOCAL", "LOCALP"}
        use_mpi = bool(cluster_cfg.get("USE_MPI", not is_local))
        mpirun = (
            "$qdyn"
            if is_local
            else ("time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn" if use_mpi else "time $qdyn")
        )

        lines = [
            "#!/bin/bash",
        ]
        if not is_local:
            lines.extend(
                [
                    f"#SBATCH --nodes={cluster_cfg['NODES']}",
                    f"#SBATCH --ntasks-per-node={cluster_cfg['NTASKS']}",
                    "#SBATCH --mem-per-cpu=512",
                    f"#SBATCH --time={cluster_cfg['TIME']}",
                    f"#SBATCH -J qabfe_{leg_name}_{stage_kind}",
                    f"#SBATCH --array=1-{self.cfg.replicates}",
                    "#SBATCH -o slurm.run%a.%N.%j.out",
                ]
            )
            if "ACCOUNT" in cluster_cfg:
                lines.append(f"#SBATCH -A {cluster_cfg['ACCOUNT']}")
        lines.extend(
            [
                "",
                cluster_cfg.get("MODULES", "").rstrip(),
                bins["QDYN"] if "=" in bins["QDYN"] else f"qdyn={bins['QDYN']}",
                "export OMP_NUM_THREADS=1",
                "set -eo pipefail",
                "",
                f"seeds=({seeds_str})",
                f"temperature={temp_str}",
                "run_num=${SLURM_ARRAY_TASK_ID:-1}",
                "seed=${seeds[$((run_num - 1))]}",
                f'workdir="{stage_dir.resolve()}"',
                'inputfiles="$workdir/inputfiles"',
                'rundir="$workdir/FEP1/$temperature/$run_num"',
                *render_scratch_preamble(
                    cluster_cfg,
                    compact_outputs=self.cfg.compact_outputs,
                    scratch_dir=self.cfg.scratch_dir,
                ),
                *render_scratch_enter(f"abfe_{leg_name}_{stage_kind}"),
                'cp "$inputfiles"/*.inp "$inputfiles"/*.top "$inputfiles"/*.fep .',
                'sed -i "s/T_VAR/$temperature/g" *.inp',
                'sed -i "s/FEP_VAR/FEP1.fep/g" *.inp',
                'sed -i "s/SEED_VAR/$seed/g" eq1.inp',
                'for inp_f in *.inp; do',
                '    [ "$inp_f" = "eq1.inp" ] && continue',
                '    if grep -q \'^random_seed[[:space:]]\' "$inp_f" 2>/dev/null; then',
                '        awk -v rep="$run_num" -v rseed="$seed" \'/^random_seed[[:space:]]+/ { if (rep > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\\n", val; next } } {print}\' "$inp_f" > "$inp_f.tmp" && mv "$inp_f.tmp" "$inp_f"',
                '    fi',
                'done',
                "",
            ]
        )
        if prev_stage_dir is not None:
            prev_re_name = prev_final_re or "eq5.re"
            lines.append(
                f'prev_re="{prev_stage_dir.resolve()}/FEP1/$temperature/$run_num/{prev_re_name}"'
            )
            lines.append('if [ -s "$prev_re" ]; then cp "$prev_re" eq5.re && touch eq5.done; fi')
        lines.append('if [ ! -f eq5.done ]; then')
        for eqf in eq_files:
            lines.append(f"  {mpirun} {eqf}.inp > {eqf}.log")
            lines.append(
                f'  grep -q "terminated normally" "{eqf}.log" 2>/dev/null || {{ echo "ERROR: {eqf}.log incomplete" >&2; exit 1; }}'
            )
        lines.append("  touch eq5.done")
        lines.append("fi")
        for mdf in md_files:
            lines.append(f"{mpirun} {mdf}.inp > {mdf}.log")
        lines.extend(
            [
                "",
                "incomplete_md=()",
                f"for mdf in {' '.join(md_files)}; do",
                '    if ! grep -q "terminated normally" "${mdf}.log" 2>/dev/null; then incomplete_md+=("${mdf}.log"); fi',
                "done",
                'if [ ${#incomplete_md[@]} -gt 0 ]; then',
                '    echo "ERROR: QABFE logs incomplete: ${incomplete_md[*]}" >&2',
                "    exit 1",
                "fi",
            ]
        )
        final_re_name = f"{md_files[-1]}.re" if md_files else "eq5.re"
        lines.extend(
            [
                f'final_re_keep="{final_re_name}"',
                'if [ "${COMPACT_OUTPUTS:-0}" -eq 1 ]; then',
                '    if [ "${ARCHIVE_LOGS:-0}" -eq 1 ]; then',
                "        log_files=()",
                "        for lf in eq*.log md*.log; do",
                '            if [ -f "$lf" ]; then log_files+=("$lf"); fi',
                "        done",
                '        if [ ${#log_files[@]} -gt 0 ]; then',
                '            tar -czf "logs_rep${run_num}.tar.gz" "${log_files[@]}"',
                '            rm -f -- "${log_files[@]}"',
                "        fi",
                "    fi",
                "    for gf in *.dcd *.en *.top *.inp *.fep; do",
                '        if [ -e "$gf" ]; then rm -f -- "$gf"; fi',
                "    done",
                "    for rf in *.re; do",
                '        if [ ! -e "$rf" ]; then continue; fi',
                '        if [ "$rf" = "$final_re_keep" ]; then continue; fi',
                '        rm -f -- "$rf"',
                "    done",
                "fi",
                *render_scratch_sync(),
                "",
            ]
        )

        script_path = stage_dir / f"run{self.cfg.cluster}.sh"
        script_path.write_text("\n".join(lines))
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IEXEC)

    def run(self) -> dict[str, Any]:
        """Generate the complete staged QABFE project directory and `run_manifest.json`."""
        out_dir = self.cfg.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        lig_atoms = _parse_lib_atoms(self.cfg.ligand_lib)
        lig_charge = float(sum(a["charge"] for a in lig_atoms))
        lig_records, lig_coords = _parse_pdb_coords(self.cfg.ligand_pdb)
        center = (
            np.asarray(self.cfg.center, dtype=float)
            if self.cfg.center is not None
            else lig_coords.mean(axis=0)
        )

        # Resolve charge mode
        effective_charge_mode = self.cfg.charge_mode
        if effective_charge_mode == "auto":
            effective_charge_mode = "coion" if abs(lig_charge) > 0.01 else "none"

        cwt_info = (
            write_cwt_parameters(lig_charge, forcefield=self.cfg.forcefield)
            if effective_charge_mode == "coion" and abs(lig_charge) > 0.01
            else None
        )

        merged_prm_path = out_dir / "abfe_merged.prm"
        fep_vdw_lines = _merge_prm_files(
            self.ff_prm,
            self.cfg.ligand_prm,
            merged_prm_path,
            cwt_prm_text=cwt_info["prm_text"] if cwt_info is not None else None,
        )

        # Resolve initial symmetry metadata (anchor mode is refined after Boresch anchor selection)
        sigma_lig, dg_sym, sigma_method = resolve_ligand_symmetry(
            None,
            method=self.cfg.symmetry_correction,
            ligand_sigma=self.cfg.ligand_sigma,
            temperature=self.cfg.temperature,
        )

        manifest: dict[str, Any] = {
            "mode": self.cfg.mode,
            "forcefield": self.cfg.forcefield,
            "charge_mode": effective_charge_mode,
            "softcore_method": self.cfg.softcore_method,
            "foreign_targets": self.cfg.foreign_targets,
            "sphere_radius_A": float(self.cfg.sphere_radius),
            "apbs_sphere_radius_A": float(self.cfg.sphere_radius),
            "apbs_eps_water": float(self.cfg.born_dielectric),
            "center": center.tolist(),
            "ligand_charge": lig_charge,
            "ligand_sigma": int(sigma_lig),
            "sigma_lig": int(sigma_lig),
            "sigma_method": sigma_method,
            "dg_sym_kcal": float(dg_sym),
            "temperature_K": float(self.cfg.temperature),
            "hmr_qatoms": bool(self.cfg.hmr_mass > 0.0 and self.cfg.hmr_qatoms),
            "cluster": self.cfg.cluster,
            "q_bin": str(self.cfg.q_bin) if self.cfg.q_bin else None,
            "dg_restr_on_bulk_kcal": 0.0,
            "dg_charge_water_kcal": 0.0,
            "dg_charge_complex_kcal": 0.0,
            "dg_charge_kcal": 0.0,
            "stages": {},
        }

        # Build water leg PDB (ligand + optional coion water at matched r_ion)
        water_leg_dir = out_dir / "water"
        water_leg_dir.mkdir(parents=True, exist_ok=True)
        complex_cwt_info: dict[str, Any] | None = None
        water_cwt_serials: list[list[int]] | None = None
        r_ion_matched: float | None = None

        # Complex leg first (so co-ion r_ion can be matched to water leg)
        boresch_params: BoreschParams | None = None
        boresch_diag: dict[str, Any] | None = None
        membrane_slab = None

        if self.cfg.mode == "abfe":
            complex_dir = out_dir / "complex"
            complex_dir.mkdir(parents=True, exist_ok=True)
            prot_records, _ = _parse_pdb_coords(self.cfg.protein_pdb)
            membrane_slab = (
                self.cfg.membrane_slab
                if self.cfg.membrane_slab is not None
                else detect_membrane_slab(self.cfg.protein_pdb)
            )
            manifest["membrane_slab_A"] = list(membrane_slab) if membrane_slab else None

            # Separate solute vs embedded water records so waters are NEVER placed before LIG
            # (Q6 qprep treats any HOH appearing before the last solute residue as solute,
            # which breaks SETTLE and causes LINCS deadlocks on 3-bond water triangles).
            prot_solute_records = [r for r in prot_records if str(r[4]).strip() not in WATER_RESNAMES]
            prot_water_records = [r for r in prot_records if str(r[4]).strip() in WATER_RESNAMES]

            water_pdb_for_stages = self.cfg.water_pdb
            cwt_from_water_pdb: list[list[Any]] = []
            if cwt_info is not None:
                if self.cfg.water_pdb is None:
                    coion_sel = select_coion_water(
                        self.cfg.protein_pdb,
                        center=center,
                        sphere_radius=self.cfg.sphere_radius,
                        lig_resname=self.cfg.lig_resname,
                    )
                else:
                    # Waters live in water_pdb: combine solute + ligand + water_pdb to compute exact
                    # clearances against protein + lipids + ligand, then remove the chosen water
                    # from water_pdb and append it as CWT after LIG in complex_merged.pdb.
                    wat_records, _ = _parse_pdb_coords(self.cfg.water_pdb)
                    comb_pdb = complex_dir / "_coion_search.pdb"
                    comb_lines: list[str] = []
                    ser_tmp = 0
                    wat_map: dict[int, list[Any]] = {}
                    for r in prot_solute_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        comb_lines.append(pdb_parse_out(rc))
                    for r in lig_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        rc[4] = self.cfg.lig_resname
                        comb_lines.append(pdb_parse_out(rc))
                    for r in wat_records:
                        ser_tmp += 1
                        rc = list(r)
                        rc[1] = ser_tmp
                        wat_map[ser_tmp] = r
                        comb_lines.append(pdb_parse_out(rc))
                    comb_pdb.write_text("\n".join(comb_lines) + "\n")
                    coion_sel = select_coion_water(
                        comb_pdb,
                        center=center,
                        sphere_radius=self.cfg.sphere_radius,
                        lig_resname=self.cfg.lig_resname,
                    )
                    chosen_orig_serials = {int(wat_map[s][1]) for s in coion_sel["atom_indices"] if s in wat_map}
                    cwt_from_water_pdb = [wat_map[s] for s in coion_sel["atom_indices"] if s in wat_map]
                    # Write filtered water.pdb preserving TITLE/header lines and excluding promoted co-ion water
                    filtered_wat_pdb = complex_dir / "water_without_coion.pdb"
                    filt_lines: list[str] = []
                    for raw_w in self.cfg.water_pdb.read_text().splitlines():
                        if raw_w.startswith(("ATOM  ", "HETATM")):
                            try:
                                ser_w = int(raw_w[6:11].strip())
                            except ValueError:
                                ser_w = -1
                            if ser_w in chosen_orig_serials:
                                continue
                        filt_lines.append(raw_w)
                    filtered_wat_pdb.write_text("\n".join(filt_lines) + "\n")
                    water_pdb_for_stages = filtered_wat_pdb
                    comb_pdb.unlink(missing_ok=True)
                r_ion_matched = float(coion_sel["r_ion"])
                manifest["complex_coion_water"] = coion_sel
                complex_cwt_info = cwt_info

            # Merge in strict Q6 qprep order: protein/lipid solute -> LIG -> CWT -> solvent waters (only if water_pdb is None)
            complex_merged_pdb = complex_dir / "complex_merged.pdb"
            serial = 0
            resseq = 0
            out_lines: list[str] = []
            cwt_target_serials = (
                set(manifest["complex_coion_water"]["atom_indices"])
                if ("complex_coion_water" in manifest and not cwt_from_water_pdb)
                else set()
            )
            complex_cwt_serials_list: list[int] = []
            for rec in prot_solute_records:
                serial += 1
                rec_copy = list(rec)
                rec_copy[1] = serial
                out_lines.append(pdb_parse_out(rec_copy))
                resseq = max(resseq, int(rec[6]))

            # Append ligand atoms immediately after non-water solute.
            resseq += 1
            lig_serials_complex: list[int] = []
            for rec in lig_records:
                serial += 1
                rec_copy = list(rec)
                rec_copy[1] = serial
                rec_copy[4] = self.cfg.lig_resname
                rec_copy[6] = resseq
                lig_serials_complex.append(serial)
                out_lines.append(pdb_parse_out(rec_copy))

            # Append promoted co-ion water as CWT solute residue (O, H1, H2)
            cwt_source_recs = (
                cwt_from_water_pdb
                if cwt_from_water_pdb
                else [rec for rec in prot_water_records if rec[1] in cwt_target_serials]
            )
            if cwt_source_recs:
                resseq += 1
                for aname, rec in zip(("O", "H1", "H2"), cwt_source_recs):
                    serial += 1
                    rec_copy = list(rec)
                    rec_copy[1] = serial
                    rec_copy[2] = aname
                    rec_copy[4] = "CWT"
                    rec_copy[6] = resseq
                    complex_cwt_serials_list.append(serial)
                    out_lines.append(pdb_parse_out(rec_copy))

            # Append remaining embedded solvent waters ONLY after LIG & CWT (and only when water_pdb is not supplied)
            if self.cfg.water_pdb is None:
                for rec in prot_water_records:
                    if rec[1] in cwt_target_serials:
                        continue
                    serial += 1
                    rec_copy = list(rec)
                    rec_copy[1] = serial
                    out_lines.append(pdb_parse_out(rec_copy))
            complex_merged_pdb.write_text("\n".join(out_lines) + "\n")

            # Select Boresch anchors on the merged complex PDB (or trajectory)
            boresch_params, boresch_diag = select_boresch_anchors(
                complex_merged_pdb,
                trajectory_path=self.cfg.trajectory_path,
                lig_resname=self.cfg.lig_resname,
                default_kr=self.cfg.kr,
                default_kangle=self.cfg.kangle,
                default_kdihedral=self.cfg.kdihedral,
                temperature=self.cfg.temperature,
            )
            dg_restr_bulk = analytical_dg_restr(boresch_params, temperature=self.cfg.temperature)
            manifest["dg_restr_on_bulk_kcal"] = float(dg_restr_bulk)
            manifest["boresch_diagnostics"] = boresch_diag
            (out_dir / "boresch_params.json").write_text(json.dumps(boresch_params.to_dict(), indent=2) + "\n")

            if self.cfg.ligand_sigma is None and self.cfg.symmetry_correction == "anchor":
                sym_source = self.cfg.ligand_sdf or self.cfg.ligand_pdb
                if sym_source is not None and sym_source.exists():
                    try:
                        serial_to_idx = {s: idx for idx, s in enumerate(lig_serials_complex)}
                        anchor_xyz = [
                            lig_coords[serial_to_idx[s]]
                            for s in (boresch_params.ia, boresch_params.ib, boresch_params.ic)
                        ]
                        sigma_lig, dg_sym, sigma_method = resolve_ligand_symmetry(
                            sym_source,
                            method="anchor",
                            anchor_coords=anchor_xyz,
                            temperature=self.cfg.temperature,
                        )
                    except Exception as exc:
                        logger.warning(f"Anchor symmetry analysis skipped for {sym_source}: {exc}")
                        sigma_lig, dg_sym, sigma_method = 1, 0.0, "anchor"
                    manifest["ligand_sigma"] = int(sigma_lig)
                    manifest["sigma_lig"] = int(sigma_lig)
                    manifest["sigma_method"] = sigma_method
                    manifest["dg_sym_kcal"] = float(dg_sym)

            solvate_complex = "4 water.pdb" if self.cfg.water_pdb is not None else "1 HOH"
            complex_cwt_triples = (
                [complex_cwt_serials_list[i : i + 3] for i in range(0, len(complex_cwt_serials_list), 3)]
                if complex_cwt_serials_list
                else None
            )
            solute_density = 0.045 if membrane_slab is not None else 0.05794

            # Auto-detect CYX disulfide bonds (SG-SG < 2.5 A) or parse explicit cysbond list
            cysbond_cmds = detect_cysbonds(prot_records, self.cfg.cysbond)
            cysbond_str = "\n".join(cysbond_cmds)

            s_restr = self._write_stage_files(
                complex_dir / "1.restr",
                stage_kind="restr",
                lambdas=self.cfg.restr_lambdas,
                leg_name="complex",
                lig_atoms=lig_atoms,
                lig_serials=lig_serials_complex,
                fep_vdw_lines=fep_vdw_lines,
                merged_pdb_path=complex_merged_pdb,
                merged_prm_path=merged_prm_path,
                center=center,
                solvate_cmd=solvate_complex,
                solute_density=solute_density,
                cwt_serials=complex_cwt_triples,
                cwt_info=complex_cwt_info,
                boresch_params=boresch_params,
                cysbonds=cysbond_str,
                water_pdb_src=water_pdb_for_stages,
            )
            s_celec = self._write_stage_files(
                complex_dir / "2.elec",
                stage_kind="elec",
                lambdas=self.cfg.elec_lambdas,
                leg_name="complex",
                lig_atoms=lig_atoms,
                lig_serials=lig_serials_complex,
                fep_vdw_lines=fep_vdw_lines,
                merged_pdb_path=complex_merged_pdb,
                merged_prm_path=merged_prm_path,
                center=center,
                solvate_cmd=solvate_complex,
                solute_density=solute_density,
                cwt_serials=complex_cwt_triples,
                cwt_info=complex_cwt_info,
                boresch_params=boresch_params,
                cysbonds=cysbond_str,
                water_pdb_src=water_pdb_for_stages,
                prev_stage_dir=complex_dir / "1.restr",
                prev_final_re=s_restr["final_re"],
            )
            s_cvdw = self._write_stage_files(
                complex_dir / "3.vdw",
                stage_kind="vdw",
                lambdas=self.cfg.vdw_lambdas,
                leg_name="complex",
                lig_atoms=lig_atoms,
                lig_serials=lig_serials_complex,
                fep_vdw_lines=fep_vdw_lines,
                merged_pdb_path=complex_merged_pdb,
                merged_prm_path=merged_prm_path,
                center=center,
                solvate_cmd=solvate_complex,
                solute_density=solute_density,
                cwt_serials=complex_cwt_triples,
                cwt_info=complex_cwt_info,
                boresch_params=boresch_params,
                cysbonds=cysbond_str,
                water_pdb_src=water_pdb_for_stages,
                prev_stage_dir=complex_dir / "2.elec",
                prev_final_re=s_celec["final_re"],
            )
            manifest["stages"]["complex/1.restr"] = s_restr
            manifest["stages"]["complex/2.elec"] = s_celec
            manifest["stages"]["complex/3.vdw"] = s_cvdw

        # Water leg
        water_merged_pdb = water_leg_dir / "water_merged.pdb"
        serial = 0
        lig_serials_water: list[int] = []
        water_lines: list[str] = []
        for rec in lig_records:
            serial += 1
            rec_copy = list(rec)
            rec_copy[1] = serial
            rec_copy[4] = self.cfg.lig_resname
            rec_copy[6] = 1
            lig_serials_water.append(serial)
            water_lines.append(pdb_parse_out(rec_copy))

        water_cwt_o_xyz: list[float] | None = None
        if cwt_info is not None:
            r_ion = r_ion_matched if r_ion_matched is not None else max(10.0, self.cfg.sphere_radius - 10.0)
            water_cwt_serials = []
            for i_cwt in range(cwt_info["n_cwt"]):
                ang = 2.0 * np.pi * i_cwt / max(1, cwt_info["n_cwt"])
                cwt_pos = build_coion_water_leg_position(
                    center,
                    r_ion,
                    direction=(np.cos(ang), np.sin(ang), 0.0),
                    water_model=self.water_model,
                )
                if water_cwt_o_xyz is None:
                    water_cwt_o_xyz = [float(v) for v in cwt_pos["O"]]
                resseq_cwt = 2 + i_cwt
                grp_serials = []
                for aname, elem in (("O", " O"), ("H1", " H"), ("H2", " H")):
                    serial += 1
                    grp_serials.append(serial)
                    water_lines.append(
                        pdb_parse_out(
                            ["ATOM  ", serial, aname, " ", "CWT", " ", resseq_cwt, " ", *cwt_pos[aname], 1.0, 0.0, elem, "  "]
                        )
                    )
                water_cwt_serials.append(grp_serials)
            manifest["water_coion_r_ion_A"] = float(r_ion)

        water_merged_pdb.write_text("\n".join(water_lines) + "\n")

        s_welec = self._write_stage_files(
            water_leg_dir / "1.elec",
            stage_kind="elec",
            lambdas=self.cfg.elec_lambdas,
            leg_name="water",
            lig_atoms=lig_atoms,
            lig_serials=lig_serials_water,
            fep_vdw_lines=fep_vdw_lines,
            merged_pdb_path=water_merged_pdb,
            merged_prm_path=merged_prm_path,
            center=center,
            solvate_cmd="1 HOH",
            solute_density=0.05794,
            cwt_serials=water_cwt_serials,
            cwt_info=cwt_info,
            boresch_params=None,
        )
        s_wvdw = self._write_stage_files(
            water_leg_dir / "2.vdw",
            stage_kind="vdw",
            lambdas=self.cfg.vdw_lambdas,
            leg_name="water",
            lig_atoms=lig_atoms,
            lig_serials=lig_serials_water,
            fep_vdw_lines=fep_vdw_lines,
            merged_pdb_path=water_merged_pdb,
            merged_prm_path=merged_prm_path,
            center=center,
            solvate_cmd="1 HOH",
            solute_density=0.05794,
            cwt_serials=water_cwt_serials,
            cwt_info=cwt_info,
            boresch_params=None,
            prev_stage_dir=water_leg_dir / "1.elec",
            prev_final_re=s_welec["final_re"],
        )
        manifest["stages"]["water/1.elec"] = s_welec
        manifest["stages"]["water/2.vdw"] = s_wvdw

        # Charge correction (analytical Born / APBS PB, Q_prot & perstate_born aware)
        # Extract engine effective solvent radius (rwat) and born_dielectric from qprep.out
        # so APBS outer-sphere and analytical Born use the exact same dielectric boundary as Q6.
        water_qprep_out = out_dir / "water" / "1.elec" / "inputfiles" / "qprep.out"
        complex_qprep_out = out_dir / "complex" / "1.restr" / "inputfiles" / "qprep.out"
        water_born = extract_engine_born_params(
            water_qprep_out,
            fallback_radius=self.cfg.sphere_radius,
            fallback_eps=self.cfg.born_dielectric,
        )
        complex_born = (
            extract_engine_born_params(
                complex_qprep_out,
                fallback_radius=self.cfg.sphere_radius,
                fallback_eps=self.cfg.born_dielectric,
            )
            if self.cfg.mode == "abfe"
            else None
        )
        apbs_r_water = float(water_born["sphere_radius_A"])
        apbs_eps_water = float(water_born["eps_water"])
        apbs_r_complex = float(complex_born["sphere_radius_A"]) if complex_born is not None else apbs_r_water
        apbs_eps_complex = float(complex_born["eps_water"]) if complex_born is not None else apbs_eps_water
        manifest["apbs_sphere_radius_water_A"] = apbs_r_water
        if self.cfg.mode == "abfe":
            manifest["apbs_sphere_radius_complex_A"] = apbs_r_complex
            manifest["apbs_sphere_radius_A"] = apbs_r_complex
            manifest["apbs_eps_water"] = apbs_eps_complex
        else:
            manifest["apbs_sphere_radius_A"] = apbs_r_water
            manifest["apbs_eps_water"] = apbs_eps_water
        if (
            self.ff_spec.ligand_offxml is not None
            or abs(float(manifest["apbs_eps_water"]) - BORN_DIELECTRIC_DEFAULT) > 1e-6
        ):
            manifest["eps_water"] = float(manifest["apbs_eps_water"])
            manifest["forcefield_id"] = self.ff_spec.id
            manifest["offxml_sha256"] = extract_offxml_sha256(self.cfg.ligand_prm, self.ff_prm)

        # Parse environment net charge from complex qprep.out ("total charge of not excluded: X")
        complex_env_charge = 0.0
        if self.cfg.mode == "abfe" and not self.cfg.dry_run:
            if complex_qprep_out.exists():
                import re as _re

                m_q = _re.search(r"total charge of not excluded:\s*([-+0-9.]+)", complex_qprep_out.read_text())
                if m_q:
                    complex_env_charge = float(m_q.group(1)) - lig_charge
        manifest["complex_env_net_charge"] = float(complex_env_charge)

        if abs(lig_charge) > 0.01:
            if self.cfg.dry_run:
                if effective_charge_mode in {"pb", "coion"} and self.cfg.run_pb:
                    logger.warning(
                        "Deferring APBS outer-sphere charge correction in --dry-run mode "
                        "(complex_env_net_charge requires qprep.out from a live setup)."
                    )
                    manifest["apbs_deferred_dry_run"] = True
                manifest["dg_charge_water_kcal"] = 0.0
                manifest["dg_charge_complex_kcal"] = 0.0
                manifest["dg_charge_kcal"] = 0.0
            elif effective_charge_mode == "pb":
                pqr_rows = [
                    [float(c[0]), float(c[1]), float(c[2]), float(a["charge"]), 2.0]
                    for c, a in zip(lig_coords, lig_atoms)
                ]
                if self.cfg.run_pb and self.cfg.apbs_bin.exists():
                    pb_wat = compute_pb_outer_sphere_correction(
                        pqr_rows,
                        center=center,
                        sphere_radius=apbs_r_water,
                        eps_water=apbs_eps_water,
                        env_net_charge=0.0,
                        subtract_isotropic_born=True,
                        temperature=self.cfg.temperature,
                        apbs_bin=self.cfg.apbs_bin,
                    )
                    manifest["pb_water"] = pb_wat
                    manifest["dg_charge_water_kcal"] = pb_wat["dg_pb_outer_kcal"]
                    if self.cfg.mode == "abfe":
                        prot_heavy, _ = split_receptor_heavy_coords(self.cfg.protein_pdb)
                        pb_cpx = compute_pb_outer_sphere_correction(
                            pqr_rows,
                            center=center,
                            sphere_radius=apbs_r_complex,
                            eps_water=apbs_eps_complex,
                            membrane_slab=membrane_slab,
                            exterior_protein_coords=prot_heavy,
                            env_net_charge=complex_env_charge,
                            subtract_isotropic_born=True,
                            temperature=self.cfg.temperature,
                            apbs_bin=self.cfg.apbs_bin,
                        )
                        manifest["pb_complex"] = pb_cpx
                        manifest["dg_charge_complex_kcal"] = pb_cpx["dg_pb_outer_kcal"]
                        manifest["dg_charge_kcal"] = float(
                            pb_cpx["dg_pb_outer_kcal"] - pb_wat["dg_pb_outer_kcal"]
                        )
                else:
                    # perstate_born_correction on already includes isotropic Born in MD energies
                    manifest["dg_charge_water_kcal"] = 0.0
                    manifest["dg_charge_complex_kcal"] = 0.0
                    manifest["dg_charge_kcal"] = 0.0
            elif effective_charge_mode == "coion":
                # Co-ion cancels leading monopole; compute residual dipole/membrane PB correction via APBS
                if self.cfg.run_pb and self.cfg.apbs_bin.exists() and water_cwt_o_xyz is not None:
                    pqr_lig = [
                        [float(c[0]), float(c[1]), float(c[2]), float(a["charge"]), 2.0]
                        for c, a in zip(lig_coords, lig_atoms)
                    ]
                    coion_idx = len(pqr_lig)
                    pqr_wat = [*pqr_lig, [water_cwt_o_xyz[0], water_cwt_o_xyz[1], water_cwt_o_xyz[2], 0.0, 2.0]]
                    pb_wat = compute_pb_outer_sphere_correction(
                        pqr_wat,
                        center=center,
                        sphere_radius=apbs_r_water,
                        eps_water=apbs_eps_water,
                        coion_atom_index=coion_idx,
                        coion_charge=lig_charge,
                        env_net_charge=0.0,
                        subtract_isotropic_born=True,
                        temperature=self.cfg.temperature,
                        apbs_bin=self.cfg.apbs_bin,
                    )
                    manifest["pb_water"] = pb_wat
                    manifest["dg_charge_water_kcal"] = float(pb_wat["dg_pb_outer_kcal"])
                    if self.cfg.mode == "abfe" and "complex_coion_water" in manifest:
                        cpx_ion_xyz = manifest["complex_coion_water"]["xyz"]
                        pqr_cpx = [*pqr_lig, [float(cpx_ion_xyz[0]), float(cpx_ion_xyz[1]), float(cpx_ion_xyz[2]), 0.0, 2.0]]
                        prot_heavy, lipid_heavy = split_receptor_heavy_coords(self.cfg.protein_pdb)
                        pb_cpx = compute_pb_outer_sphere_correction(
                            pqr_cpx,
                            center=center,
                            sphere_radius=apbs_r_complex,
                            eps_water=apbs_eps_complex,
                            membrane_slab=membrane_slab,
                            exterior_protein_coords=prot_heavy,
                            coion_atom_index=coion_idx,
                            coion_charge=lig_charge,
                            env_net_charge=0.0,
                            subtract_isotropic_born=True,
                            temperature=self.cfg.temperature,
                            apbs_bin=self.cfg.apbs_bin,
                            lipid_coords=lipid_heavy if len(lipid_heavy) > 0 else None,
                        )
                        manifest["pb_env_net_charge_mode"] = "coion_conserved_zero"
                        manifest["pb_complex"] = pb_cpx
                        manifest["dg_charge_complex_kcal"] = float(pb_cpx["dg_pb_outer_kcal"])
                        manifest["dg_charge_kcal"] = float(
                            pb_cpx["dg_pb_outer_kcal"] - pb_wat["dg_pb_outer_kcal"]
                        )
                    else:
                        manifest["dg_charge_complex_kcal"] = 0.0
                        manifest["dg_charge_kcal"] = 0.0
                else:
                    manifest["dg_charge_water_kcal"] = 0.0
                    manifest["dg_charge_complex_kcal"] = 0.0
                    manifest["dg_charge_kcal"] = 0.0

        # Write top-level dependency-chained submit_all.sh for Slurm clusters
        if self.cfg.cluster not in {"LOCAL", "LOCALP"}:
            sub_lines = ["#!/bin/bash", "set -euo pipefail", f'root="{out_dir.resolve()}"']
            run_sh = f"run{self.cfg.cluster}.sh"
            sub_lines.append(f'jid_we=$(sbatch --parsable "$root/water/1.elec/{run_sh}")')
            sub_lines.append(f'jid_wv=$(sbatch --parsable --dependency=afterok:$jid_we "$root/water/2.vdw/{run_sh}")')
            sub_lines.append('echo "Submitted water: 1.elec=$jid_we -> 2.vdw=$jid_wv"')
            if self.cfg.mode == "abfe":
                sub_lines.append(f'jid_cr=$(sbatch --parsable "$root/complex/1.restr/{run_sh}")')
                sub_lines.append(f'jid_ce=$(sbatch --parsable --dependency=afterok:$jid_cr "$root/complex/2.elec/{run_sh}")')
                sub_lines.append(f'jid_cv=$(sbatch --parsable --dependency=afterok:$jid_ce "$root/complex/3.vdw/{run_sh}")')
                sub_lines.append('echo "Submitted complex: 1.restr=$jid_cr -> 2.elec=$jid_ce -> 3.vdw=$jid_cv"')
            sub_path = out_dir / "submit_all.sh"
            sub_path.write_text("\n".join(sub_lines) + "\n")
            os.chmod(sub_path, os.stat(sub_path).st_mode | stat.S_IEXEC)
            manifest["submit_script"] = str(sub_path)

        manifest["config"] = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(self.cfg).items()
        }
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
