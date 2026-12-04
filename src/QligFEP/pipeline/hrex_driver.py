"""File-based Hamiltonian Replica Exchange (HREX) prototype driver for Q6.

Runs one serial ``qdyn`` process per lambda window for short MD segments,
extracts full-precision potential energies for the final restart state from
binary ``.en`` output (via ``[intervals] energy_final on`` and
:func:`QligFEP.estimators.read_en`), evaluates alternating even/odd neighbour
Metropolis exchanges at shared temperature ``T``, and atomically swaps whole
binary ``.re`` restart files on accepted moves.

Physics and statistical mechanics notes:
  - CSVR thermostat (``thermostat csvr``) is used by default with deterministic
    distinct ``random_seed`` values per ``(replicate, segment, window)`` so
    velocity/thermostat noise stays canonical and uncorrelated across exchanges.
  - Because all replicas run at the same temperature ``T``, the kinetic energy
    weight cancels identically when swapping whole ``.re`` restart files
    (coordinates + velocities).
  - For linear Q6 FEP states (``U(lam, x) = E_env(x) + lam . E_Q(x)``), the
    exact reduced exchange energy difference between states ``i`` and ``j`` is:

        Delta = beta * (lam_i - lam_j) . (E_Q(x_j) - E_Q(x_i))

    which reduces for 2-state ``lam = (1 - l, l)`` to
    ``beta * (l_i - l_j) * (dE(x_j) - dE(x_i))`` where ``dE = E_2 - E_1``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Sequence

import numpy as np

from ..analyze_fhe import LAMBDA_ATOL as _FHE_LAMBDA_ATOL
from ..analyze_fhe import ForeignHamiltonianSamples, read_fhe
from ..estimators import read_en
from ..qabfe.restraint_math import KB_KCAL
from ..templates.md_template import derive_window_seed

logger = logging.getLogger(__name__)

_SECTION_RE = re.compile(r"^\s*\[([^\]]+)\]\s*(?:[!#*].*)?$")
_KV_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s+(.*?)\s*$")
_COMMENT_SPLIT_RE = re.compile(r"[!#*]")
_NONLINEAR_SOFTCORE_METHODS = frozenset({"beutler", "gapsys"})
_DEFAULT_ALLOWED_THERMOSTATS = {"berendsen", "csvr"}


@dataclass(frozen=True)
class OverheadReport:
    """Measured ``qdyn`` process startup overhead relative to a segment."""

    probe_1step_ms: float
    probe_nstep_ms: float
    probe_steps: int
    step_ms: float
    startup_ms: float
    segment_ms: float
    overhead_fraction: float
    recommended_steps: int
    max_overhead_fraction: float
    lengthened: bool


@dataclass
class HREXConfig:
    """Configuration for a file-based Q6 HREX run."""

    workdir: Path
    qdyn_cmd: str | Sequence[str] = "qdyn"
    window_inputs: list[Path] = field(default_factory=list)
    n_segments: int = 20
    segment_steps: int = 500
    energy_interval: int = 10
    trajectory_interval: int = 0
    output_interval: int = 0
    temperature: float = 298.0
    thermostat: str = "csvr"
    tau_t: float | None = 100.0
    replicate: int = 1
    base_seed: int = 1
    eq_restart: Path | None = None
    max_workers: int | None = None
    energy_final: bool = True
    require_energy_final: bool = False
    measure_overhead: bool = True
    auto_lengthen: bool = True
    preserve_total_steps: bool = True
    max_overhead_fraction: float = 0.10
    overhead_repeats: int = 3
    keep_segment_files: bool = True

    def __post_init__(self) -> None:
        self.workdir = Path(self.workdir)
        self.window_inputs = [Path(p) for p in self.window_inputs]
        if self.eq_restart is not None:
            self.eq_restart = Path(self.eq_restart)
        t_mode = self.thermostat.strip().lower()
        if t_mode not in _DEFAULT_ALLOWED_THERMOSTATS:
            raise ValueError(f"Unsupported thermostat {self.thermostat!r}; expected berendsen or csvr")
        self.thermostat = t_mode
        if self.n_segments < 1:
            raise ValueError(f"n_segments must be >= 1, got {self.n_segments}")
        if self.segment_steps < 1:
            raise ValueError(f"segment_steps must be >= 1, got {self.segment_steps}")
        if self.energy_interval < 0:
            raise ValueError(f"energy_interval must be >= 0, got {self.energy_interval}")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not (0.0 < self.max_overhead_fraction < 1.0):
            raise ValueError(
                f"max_overhead_fraction must be in (0, 1), got {self.max_overhead_fraction}"
            )
        if self.thermostat == "csvr" and self.tau_t is None:
            self.tau_t = 100.0


@dataclass
class PairStats:
    """Exchange acceptance counts for one adjacent window pair ``(i, i + 1)``."""

    i: int
    j: int
    attempts: int = 0
    accepts: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepts / self.attempts if self.attempts > 0 else 0.0


@dataclass
class HREXResult:
    """Summary and sampled energy arrays produced by :func:`run_hrex`."""

    workdir: Path
    lambdas: np.ndarray
    window_energies: list[np.ndarray]
    pair_stats: list[PairStats]
    overall_acceptance: float
    walker_trajectories: list[list[int]]
    end_to_end_transits: list[int]
    round_trips_per_walker: list[int]
    total_round_trips: int
    n_segments: int
    segment_steps: int
    used_energy_final_engine: bool
    overhead_report: OverheadReport | None
    energies_npz: Path
    summary_json: Path
    nonlinear_fhe: bool = False
    fhe_files: list[Path] = field(default_factory=list)


def _split_cmd(cmd: str | Sequence[str]) -> list[str]:
    if isinstance(cmd, str):
        parts = shlex.split(cmd)
        if not parts:
            raise ValueError("qdyn command cannot be empty")
        return parts
    parts = [str(x) for x in cmd if str(x)]
    if not parts:
        raise ValueError("qdyn command cannot be empty")
    return parts


def derive_segment_seed(replicate: int, segment: int, window: int, base_seed: int = 0) -> int:
    """Return a deterministic positive 31-bit integer seed for ``(replicate, segment, window)``.

    Chaining :func:`QligFEP.templates.md_template.derive_window_seed` mixes
    ``base_seed``, ``replicate``, ``segment``, and ``window`` without linear
    index collisions.
    """
    seg_seed = derive_window_seed(replicate=segment, window=window, base_seed=base_seed)
    return derive_window_seed(replicate=replicate, window=window, base_seed=seg_seed)


def derive_swap_rng(replicate: int, base_seed: int = 0) -> np.random.Generator:
    """Create a deterministic NumPy RNG for HREX Metropolis decisions."""
    s1 = derive_window_seed(replicate=replicate, window=0, base_seed=base_seed)
    s2 = derive_window_seed(replicate=replicate, window=1, base_seed=base_seed ^ 0x5A5A5A5A)
    return np.random.default_rng([int(s1), int(s2), int(replicate) & 0x7FFFFFFF])


def neighbour_pairs(n_windows: int, parity: int) -> list[tuple[int, int]]:
    """Return alternating even (``parity % 2 == 0``) or odd neighbour pairs."""
    if n_windows < 2:
        return []
    start = parity % 2
    return [(i, i + 1) for i in range(start, n_windows - 1, 2)]


def compute_metropolis_delta(
    lam_i: Sequence[float] | np.ndarray,
    eq_i: Sequence[float] | np.ndarray,
    lam_j: Sequence[float] | np.ndarray,
    eq_j: Sequence[float] | np.ndarray,
    temperature: float,
) -> float:
    """Return reduced Metropolis exchange exponent ``Delta`` for two linear FEP windows.

    ``Delta = beta * (lam_i - lam_j) . (E_Q(x_j) - E_Q(x_i))`` where
    ``beta = 1 / (k_B * T)``. For 2-state ``lam = (1 - l, l)``, this equals
    ``beta * (l_i - l_j) * (dE(x_j) - dE(x_i))`` with ``dE = E_2 - E_1``.
    Accept with probability ``min(1, exp(-Delta))``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    li = np.asarray(lam_i, dtype=np.float64)
    lj = np.asarray(lam_j, dtype=np.float64)
    ei = np.asarray(eq_i, dtype=np.float64)
    ej = np.asarray(eq_j, dtype=np.float64)
    if li.ndim != 1 or lj.ndim != 1 or ei.ndim != 1 or ej.ndim != 1:
        raise ValueError("lam_i, eq_i, lam_j, eq_j must all be 1-D arrays")
    if not (li.shape == lj.shape == ei.shape == ej.shape) or li.shape[0] < 2:
        raise ValueError(
            f"Incompatible state vector shapes: lam_i={li.shape}, eq_i={ei.shape}, "
            f"lam_j={lj.shape}, eq_j={ej.shape}"
        )
    if not (np.all(np.isfinite(ei)) and np.all(np.isfinite(ej))):
        raise ValueError("Non-finite Q energies encountered in Metropolis evaluation")
    beta = 1.0 / (KB_KCAL * float(temperature))
    delta_u = float(np.dot(li - lj, ej - ei))
    return beta * delta_u


def compute_foreign_work_metropolis_delta(w_ij: float, w_ji: float, temperature: float) -> float:
    """Compute reduced Metropolis exchange ``Delta`` from exact nonlinear foreign works.

    Given single-configuration foreign Hamiltonian differences in ``kcal/mol``:
      - ``W_ij = U_j(x_i) - U_i(x_i)``
      - ``W_ji = U_i(x_j) - U_j(x_j)``
    the exact reduced exchange exponent ``Delta = beta * [(U_j(x_i) + U_i(x_j)) - (U_i(x_i) + U_j(x_j))]``
    equals ``(W_ij + W_ji) / (k_B * T)`` with zero linear-Hamiltonian approximation.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    wij = float(w_ij)
    wji = float(w_ji)
    if not (math.isfinite(wij) and math.isfinite(wji)):
        raise ValueError(f"Non-finite foreign work encountered in Metropolis evaluation: W_ij={w_ij!r}, W_ji={w_ji!r}")
    beta = 1.0 / (KB_KCAL * float(temperature))
    return beta * (wij + wji)


def metropolis_accept(delta: float, rng: np.random.Generator) -> tuple[bool, float]:
    """Evaluate ``min(1, exp(-delta))`` and draw a Metropolis accept decision."""
    if not math.isfinite(delta):
        return False, 0.0
    if delta <= 0.0:
        return True, 1.0
    if delta > 709.0:
        return False, 0.0
    p_acc = math.exp(-delta)
    return bool(rng.random() < p_acc), p_acc


def count_round_trips(trajectory: Sequence[int], n_windows: int) -> tuple[int, int]:
    """Count end-to-end transits and full round trips for one replica trajectory.

    Returns ``(end_to_end_transits, full_round_trips)`` where each transit between
    ``0`` and ``n_windows - 1`` increments ``end_to_end_transits`` by 1, and each
    complete cycle (``0 -> W-1 -> 0`` or ``W-1 -> 0 -> W-1``) increments
    ``full_round_trips`` by 1.
    """
    if n_windows < 2 or not trajectory:
        return 0, 0
    top = n_windows - 1
    last_extreme: int | None = None
    transits = 0
    for w in trajectory:
        if w == 0:
            if last_extreme == top:
                transits += 1
            last_extreme = 0
        elif w == top:
            if last_extreme == 0:
                transits += 1
            last_extreme = top
    return transits, transits // 2


# ---------------------------------------------------------------------------
# Q input parsing, rewriting, and window discovery
# ---------------------------------------------------------------------------


def parse_q_sections(text: str) -> list[tuple[str, list[str]]]:
    """Parse a Q ``.inp`` file into an ordered list of ``(section_name, body_lines)``."""
    sections: list[tuple[str, list[str]]] = []
    current_name: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            if current_name is not None:
                sections.append((current_name, current_lines))
            current_name = m.group(1).strip()
            current_lines = []
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        sections.append((current_name, current_lines))
    return sections


def _find_section_index(sections: list[tuple[str, list[str]]], name: str) -> int | None:
    target = name.lower().replace("-", "_")
    for idx, (sec_name, _) in enumerate(sections):
        if sec_name.lower().replace("-", "_") == target:
            return idx
    return None


def _upsert_kv(lines: list[str], key: str, value: str | None) -> list[str]:
    """Set or delete ``key`` in a key-value Q section preserving line order."""
    key_norm = key.lower()
    out: list[str] = []
    replaced = False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("!") or stripped.startswith("#"):
            out.append(line)
            continue
        m = _KV_RE.match(line)
        if m and m.group(1).lower() == key_norm:
            if value is not None and not replaced:
                out.append(f"{key:<25s} {value}")
                replaced = True
            continue
        out.append(line)
    if value is not None and not replaced:
        out.append(f"{key:<25s} {value}")
    return out


def _get_kv(lines: list[str], key: str) -> str | None:
    key_norm = key.lower()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("!") or stripped.startswith("#"):
            continue
        m = _KV_RE.match(line)
        if m and m.group(1).lower() == key_norm:
            return m.group(2).strip()
    return None


def extract_lambdas_from_inp(inp_path: Path | str) -> np.ndarray:
    """Parse the ``[lambdas]`` vector from a Q input file."""
    text = Path(inp_path).read_text(encoding="utf-8")
    sections = parse_q_sections(text)
    idx = _find_section_index(sections, "lambdas")
    if idx is None:
        raise ValueError(f"Missing [lambdas] section in {inp_path}")
    for line in sections[idx][1]:
        clean = line.split("!", 1)[0].strip()
        if not clean:
            continue
        vals = [float(tok) for tok in clean.split()]
        if len(vals) < 2:
            raise ValueError(f"Expected >= 2 lambda values in {inp_path}, got {clean!r}")
        return np.asarray(vals, dtype=np.float64)
    raise ValueError(f"Empty [lambdas] section in {inp_path}")


def discover_window_inputs(workdir: Path | str) -> list[Path]:
    """Discover and lambda-sort ``md_*.inp`` window inputs in ``workdir``."""
    root = Path(workdir)
    candidates = []
    for path in sorted(root.glob("md_*.inp")):
        name = path.name
        if "XXXX" in name or "LIE" in name:
            continue
        try:
            lams = extract_lambdas_from_inp(path)
        except ValueError:
            continue
        sort_key = (float(lams[1]), -float(lams[0]), name)
        candidates.append((sort_key, path))
    if not candidates:
        raise FileNotFoundError(f"No md_*.inp window files with [lambdas] found in {root}")
    candidates.sort(key=lambda item: item[0])
    return [path for _, path in candidates]


def detect_fep_coupling(fep_path: Path | str) -> tuple[bool, bool]:
    """Return ``(has_nonlinear_softcore, has_lambda_scaling)`` for a Q ``.fep`` file."""
    p = Path(fep_path)
    if not p.is_file():
        return False, False
    sections = parse_q_sections(p.read_text(encoding="utf-8"))
    has_nl_softcore = False
    has_lambda_scaling = False
    for sec_name, body in sections:
        norm = sec_name.lower().replace("-", "_")
        if norm == "lambda_scaling":
            has_lambda_scaling = True
        if norm == "fep":
            for line in body:
                clean = _COMMENT_SPLIT_RE.split(line, maxsplit=1)[0].strip()
                if not clean:
                    continue
                tokens = clean.split()
                if len(tokens) >= 2 and tokens[0].lower() == "softcore_method":
                    if tokens[1].lower() in _NONLINEAR_SOFTCORE_METHODS:
                        has_nl_softcore = True
                    # Q6 prm_get_string_by_key uses the first matching key in [FEP].
                    break
    return has_nl_softcore, has_lambda_scaling


def detect_nonlinear_fep(fep_path: Path | str) -> bool:
    """Return True if a Q ``.fep`` file enables nonlinear lambda coupling.

    Matches Q6 ``qatom_load_atoms`` / ``prmfile`` rules: nonlinear softcore is
    enabled when ``[FEP]`` sets ``softcore_method`` to ``beutler`` or ``gapsys``
    (case-insensitive), or when a ``[lambda_scaling]`` section is present. A
    ``[softcore]`` section without a lambda-dependent ``softcore_method`` is
    Q6's standard lambda-independent LJ softcore and remains linear in lambda.
    """
    nl_sc, has_ls = detect_fep_coupling(fep_path)
    return bool(nl_sc or has_ls)


def extract_foreign_lambdas_from_inp(inp_text: str) -> list[float]:
    """Parse state-2 weight floats from an optional ``[foreign_lambdas]`` section."""
    sections = parse_q_sections(inp_text)
    idx = _find_section_index(sections, "foreign_lambdas")
    if idx is None:
        return []
    out: list[float] = []
    for line in sections[idx][1]:
        clean = _COMMENT_SPLIT_RE.split(line, maxsplit=1)[0].strip()
        if not clean:
            continue
        for tok in clean.split():
            out.append(float(tok))
    return out


def _dedup_sorted_lambdas(values: Sequence[float], atol: float = 1e-8) -> list[float]:
    unique: list[float] = []
    for v in sorted(float(x) for x in values):
        if not any(abs(v - u) <= atol for u in unique):
            unique.append(v)
    return unique


def prepare_segment_input(
    base_inp_text: str,
    *,
    steps: int,
    seed: int,
    temperature: float | None = None,
    thermostat: str = "csvr",
    tau_t: float | None = None,
    energy_interval: int = 10,
    energy_final: bool = True,
    trajectory_interval: int = 0,
    output_interval: int = 0,
    restart_file: str | None = None,
    final_file: str = "seg.re",
    energy_file: str | None = "seg.en",
    trajectory_file: str | None = None,
    topology_override: str | None = None,
    fep_override: str | None = None,
    stepsize_override: float | None = None,
    lambdas: Sequence[float] | None = None,
    foreign_lambdas: Sequence[float] | None = None,
    foreign_hamiltonian_mode: str | None = None,
) -> str:
    """Return a segment Q ``.inp`` string derived from ``base_inp_text``."""
    sections = parse_q_sections(base_inp_text)
    if _find_section_index(sections, "MD") is None:
        raise ValueError("Base input does not contain an [MD] section")

    md_idx = _find_section_index(sections, "MD")
    assert md_idx is not None
    md_lines = list(sections[md_idx][1])
    md_lines = _upsert_kv(md_lines, "steps", str(int(steps)))
    if stepsize_override is not None:
        md_lines = _upsert_kv(md_lines, "stepsize", f"{float(stepsize_override):g}")
    if temperature is not None:
        md_lines = _upsert_kv(md_lines, "temperature", f"{float(temperature):g}")
    else:
        raw_t = _get_kv(md_lines, "temperature")
        if raw_t is None or "T_VAR" in raw_t:
            raise ValueError("Unresolved T_VAR in [MD] temperature and no temperature override given")

    md_lines = _upsert_kv(md_lines, "thermostat", thermostat)
    if tau_t is not None:
        md_lines = _upsert_kv(md_lines, "bath_coupling", f"{float(tau_t):g}")
    md_lines = _upsert_kv(md_lines, "random_seed", str(int(seed)))
    if restart_file is not None:
        md_lines = _upsert_kv(md_lines, "initial_temperature", None)

    raw_dt = _get_kv(md_lines, "stepsize")
    try:
        dt_val = float(raw_dt) if raw_dt is not None else 2.0
    except ValueError:
        dt_val = 2.0
    if dt_val > 2.0 and _get_kv(md_lines, "excluded_thermostat") is None:
        md_lines = _upsert_kv(
            md_lines,
            "excluded_thermostat",
            "separate" if thermostat == "csvr" else "none",
        )
    if foreign_hamiltonian_mode is not None:
        md_lines = _upsert_kv(md_lines, "foreign_hamiltonian_mode", foreign_hamiltonian_mode)
    elif foreign_lambdas and _get_kv(md_lines, "foreign_hamiltonian_mode") is None:
        md_lines = _upsert_kv(md_lines, "foreign_hamiltonian_mode", "correction")
    sections[md_idx] = (sections[md_idx][0], md_lines)

    iv_idx = _find_section_index(sections, "intervals")
    if iv_idx is None:
        sections.append(("intervals", []))
        iv_idx = len(sections) - 1
    iv_lines = list(sections[iv_idx][1])
    iv_lines = _upsert_kv(iv_lines, "output", str(int(output_interval)))
    iv_lines = _upsert_kv(iv_lines, "energy", str(int(energy_interval)))
    iv_lines = _upsert_kv(iv_lines, "energy_final", "on" if energy_final else None)
    iv_lines = _upsert_kv(
        iv_lines,
        "trajectory",
        str(int(trajectory_interval)) if trajectory_file else "0",
    )
    sections[iv_idx] = (sections[iv_idx][0], iv_lines)

    fl_idx = _find_section_index(sections, "files")
    if fl_idx is None:
        sections.append(("files", []))
        fl_idx = len(sections) - 1
    fl_lines = list(sections[fl_idx][1])
    if topology_override is not None:
        fl_lines = _upsert_kv(fl_lines, "topology", topology_override)
    if fep_override is not None:
        fl_lines = _upsert_kv(fl_lines, "fep", fep_override)
    eff_energy_file = energy_file if energy_interval > 0 else None
    fl_lines = _upsert_kv(fl_lines, "restart", restart_file)
    fl_lines = _upsert_kv(fl_lines, "final", final_file)
    fl_lines = _upsert_kv(fl_lines, "energy", eff_energy_file)
    fl_lines = _upsert_kv(fl_lines, "trajectory", trajectory_file)
    sections[fl_idx] = (sections[fl_idx][0], fl_lines)

    if lambdas is not None:
        lam_idx = _find_section_index(sections, "lambdas")
        lam_line = " ".join(f"{float(v):.6f}" for v in lambdas)
        if lam_idx is None:
            sections.append(("lambdas", [lam_line]))
        else:
            sections[lam_idx] = (sections[lam_idx][0], [lam_line])

    if foreign_lambdas is not None:
        flam_lines = [f"{float(v):.6f}" for v in _dedup_sorted_lambdas(foreign_lambdas)]
        flam_idx = _find_section_index(sections, "foreign_lambdas")
        if flam_idx is None:
            sections.append(("foreign_lambdas", flam_lines))
        else:
            sections[flam_idx] = (sections[flam_idx][0], flam_lines)

    rendered: list[str] = []
    for name, body in sections:
        rendered.append(f"[{name}]")
        rendered.extend(body)
        rendered.append("")
    return "\n".join(rendered).rstrip() + "\n"


def _resolve_file_ref(workdir: Path, win_dir: Path, raw_path: str) -> str:
    p = Path(raw_path)
    if p.is_absolute():
        return str(p)
    in_work = workdir / p
    if in_work.exists():
        return os.path.relpath(in_work, start=win_dir)
    return raw_path


def _extract_inp_file_refs(base_inp_text: str) -> tuple[str | None, str | None, str | None]:
    sections = parse_q_sections(base_inp_text)
    fl_idx = _find_section_index(sections, "files")
    if fl_idx is None:
        return None, None, None
    fl_lines = sections[fl_idx][1]
    return (
        _get_kv(fl_lines, "topology"),
        _get_kv(fl_lines, "fep"),
        _get_kv(fl_lines, "restart"),
    )


def _extract_inp_temperature(base_inp_text: str) -> float | None:
    sections = parse_q_sections(base_inp_text)
    md_idx = _find_section_index(sections, "MD")
    if md_idx is None:
        return None
    raw = _get_kv(sections[md_idx][1], "temperature")
    if raw is None or "T_VAR" in raw:
        return None
    return float(raw)


# ---------------------------------------------------------------------------
# Subprocess qdyn execution & binary .en final-energy extraction
# ---------------------------------------------------------------------------


def _run_qdyn(qdyn_parts: list[str], inp_name: str, cwd: Path, log_path: Path) -> None:
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    res = subprocess.run(
        [*qdyn_parts, inp_name],
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )
    log_path.write_text(res.stdout + ("\n" + res.stderr if res.stderr else ""), encoding="utf-8")
    if res.returncode != 0 or "terminated normally" not in res.stdout:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-25:])
        raise RuntimeError(
            f"qdyn failed in {cwd} ({inp_name}, rc={res.returncode}):\n{tail}"
        )


def expected_en_records(steps: int, energy_interval: int, energy_final: bool) -> int:
    """Return expected binary ``.en`` record count written by Q6 ``md.f90``.

    In Q6, ``put_ene`` fires during ``istep = 0..steps-1`` whenever
    ``istep > 0 and istep % energy_interval == 0``, yielding
    ``(steps - 1) // energy_interval`` records. When ``[intervals] energy_final on``
    is active in the engine, one extra record is written at ``istep = steps``.
    """
    base = (steps - 1) // energy_interval if energy_interval > 0 else 0
    return base + (1 if energy_final else 0)


def probe_final_restart_energy(
    *,
    qdyn_parts: list[str],
    base_inp_text: str,
    restart_path: Path,
    nstates: int,
    temperature: float,
    topology_ref: str | None,
    fep_ref: str | None,
    lambdas: Sequence[float] | None,
    probe_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact FP64 binary ``.en`` Q-energies at ``restart_path`` with ``stepsize 0``.

    Fallback used only when the local ``qdyn`` binary does not yet emit the
    final-step record for ``[intervals] energy_final on``. Never parses logs.
    """
    probe_dir.mkdir(parents=True, exist_ok=True)
    probe_re = probe_dir / "probe_in.re"
    shutil.copyfile(restart_path, probe_re)
    probe_inp = prepare_segment_input(
        base_inp_text,
        steps=2,
        seed=1,
        temperature=temperature,
        thermostat="berendsen",
        tau_t=100.0,
        energy_interval=1,
        energy_final=False,
        trajectory_interval=0,
        output_interval=0,
        restart_file=probe_re.name,
        final_file="probe_out.re",
        energy_file="probe.en",
        trajectory_file=None,
        topology_override=topology_ref,
        fep_override=fep_ref,
        stepsize_override=0.0,
        lambdas=lambdas,
    )
    (probe_dir / "probe.inp").write_text(probe_inp, encoding="utf-8")
    _run_qdyn(qdyn_parts, "probe.inp", probe_dir, probe_dir / "probe.log")
    lam, eq = read_en(probe_dir / "probe.en", nstates)
    if lam is None or eq is None or eq.shape[0] < 1:
        raise RuntimeError(f"Zero-step binary .en probe produced no records in {probe_dir / 'probe.en'}")
    return lam, eq[0]


def extract_final_en_energy(
    *,
    en_path: Path,
    nstates: int,
    steps: int,
    energy_interval: int,
    require_energy_final: bool = False,
    probe_callback: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Read segment binary ``.en`` via :func:`read_en` and return final-state energies.

    Returns ``(lambdas, segment_eqtot, final_eqtot, used_energy_final_engine)``.
    When the engine supports ``[intervals] energy_final on``, ``segment_eqtot``
    already ends at ``istep = steps`` and ``used_energy_final_engine`` is True.
    If the binary wrote only ``(steps - 1) // energy_interval`` records and
    ``require_energy_final`` is False, ``probe_callback()`` evaluates the exact
    binary ``.en`` at the restart configuration.
    """
    n_with = expected_en_records(steps, energy_interval, energy_final=True)
    n_without = expected_en_records(steps, energy_interval, energy_final=False)

    lam: np.ndarray | None = None
    eq: np.ndarray | None = None
    if en_path.is_file():
        lam, eq = read_en(en_path, nstates)

    if eq is not None and eq.shape[0] == n_with:
        assert lam is not None
        return lam, eq, eq[-1].copy(), True

    if (eq is not None and eq.shape[0] == n_without) or (n_without == 0 and en_path.exists()):
        if require_energy_final or probe_callback is None:
            got = 0 if eq is None else int(eq.shape[0])
            raise RuntimeError(
                f"{en_path} has {got} binary records (expected {n_with} with energy_final on). "
                "Compile qdyn with [intervals] energy_final support or allow binary .en probe fallback."
            )
        p_lam, p_eq = probe_callback()
        if eq is None or eq.shape[0] == 0:
            full_eq = p_eq[np.newaxis, :]
            return p_lam, full_eq, p_eq.copy(), False
        full_eq = np.vstack([eq, p_eq[np.newaxis, :]])
        assert lam is not None
        return lam, full_eq, p_eq.copy(), False

    got = 0 if eq is None else int(eq.shape[0])
    raise RuntimeError(
        f"Unexpected .en record count in {en_path}: got {got}, expected {n_with} "
        f"(energy_final on) or {n_without}"
    )


# ---------------------------------------------------------------------------
# Startup overhead benchmarking & smart segment-length auto-sizing
# ---------------------------------------------------------------------------


def recommend_segment_steps(
    startup_ms: float,
    step_ms: float,
    current_steps: int,
    energy_interval: int,
    max_overhead_fraction: float = 0.10,
) -> tuple[int, bool]:
    """Compute minimum segment steps keeping ``startup / segment <= max_overhead_fraction``."""
    if step_ms <= 0.0 or startup_ms <= 0.0:
        return current_steps, False
    segment_ms = startup_ms + current_steps * step_ms
    if segment_ms <= 0.0 or (startup_ms / segment_ms) <= max_overhead_fraction:
        return current_steps, False
    min_steps = math.ceil(
        startup_ms * (1.0 - max_overhead_fraction) / (max_overhead_fraction * step_ms)
    )
    target = max(current_steps, min_steps)
    if energy_interval > 0 and target % energy_interval != 0:
        target = ((target // energy_interval) + 1) * energy_interval
    return target, target > current_steps


def measure_startup_overhead(
    *,
    qdyn_cmd: str | Sequence[str],
    workdir: Path,
    base_inp_text: str,
    segment_steps: int,
    energy_interval: int,
    temperature: float,
    thermostat: str = "csvr",
    tau_t: float | None = 100.0,
    eq_restart: Path | None = None,
    max_overhead_fraction: float = 0.10,
    repeats: int = 3,
    foreign_lambdas: Sequence[float] | None = None,
) -> OverheadReport:
    """Measure ``qdyn`` process startup overhead vs ``segment_steps`` on the target system."""
    qdyn_parts = _split_cmd(qdyn_cmd)
    probe_steps = max(50, min(int(segment_steps), 500))
    if energy_interval > 0 and probe_steps % energy_interval != 0:
        probe_steps = max(energy_interval, (probe_steps // energy_interval) * energy_interval)

    with tempfile.TemporaryDirectory(dir=workdir, prefix=".hrex_overhead_") as td:
        pdir = Path(td)
        top_ref, fep_ref, inp_rst = _extract_inp_file_refs(base_inp_text)
        top_rel = _resolve_file_ref(workdir, pdir, top_ref) if top_ref else None
        fep_rel = _resolve_file_ref(workdir, pdir, fep_ref) if fep_ref else None

        src_restart: Path | None = None
        if eq_restart is not None and eq_restart.is_file():
            src_restart = eq_restart
        elif inp_rst and (workdir / inp_rst).is_file():
            src_restart = workdir / inp_rst

        if src_restart is not None:
            shutil.copyfile(src_restart, pdir / "bench_start.re")
            rst_name: str | None = "bench_start.re"
        else:
            # Generate one short restart snapshot from scratch so restarted timing matches segments.
            warm_inp = prepare_segment_input(
                base_inp_text,
                steps=10,
                seed=42,
                temperature=temperature,
                thermostat=thermostat,
                tau_t=tau_t,
                energy_interval=0,
                energy_final=False,
                trajectory_interval=0,
                output_interval=0,
                restart_file=None,
                final_file="bench_start.re",
                energy_file=None,
                trajectory_file=None,
                topology_override=top_rel,
                fep_override=fep_rel,
            )
            (pdir / "warm.inp").write_text(warm_inp, encoding="utf-8")
            _run_qdyn(qdyn_parts, "warm.inp", pdir, pdir / "warm.log")
            rst_name = "bench_start.re"

        timings: dict[int, float] = {}
        for nst in (1, probe_steps):
            samples: list[float] = []
            for rep_i in range(max(1, repeats)):
                inp_txt = prepare_segment_input(
                    base_inp_text,
                    steps=nst,
                    seed=100 + rep_i,
                    temperature=temperature,
                    thermostat=thermostat,
                    tau_t=tau_t,
                    energy_interval=max(1, min(energy_interval, nst)) if energy_interval > 0 else 1,
                    energy_final=True,
                    trajectory_interval=0,
                    output_interval=0,
                    restart_file=rst_name,
                    final_file="bench_out.re",
                    energy_file="bench.en",
                    trajectory_file=None,
                    topology_override=top_rel,
                    fep_override=fep_rel,
                    foreign_lambdas=foreign_lambdas,
                )
                (pdir / "bench.inp").write_text(inp_txt, encoding="utf-8")
                t0 = time.perf_counter()
                _run_qdyn(qdyn_parts, "bench.inp", pdir, pdir / "bench.log")
                t1 = time.perf_counter()
                samples.append((t1 - t0) * 1000.0)
            timings[nst] = float(median(samples))

    t1_ms = timings[1]
    tn_ms = timings[probe_steps]
    step_ms = max(0.0, (tn_ms - t1_ms) / max(1, probe_steps - 1))
    startup_ms = max(0.0, t1_ms - step_ms)
    segment_ms = startup_ms + segment_steps * step_ms
    overhead_fraction = startup_ms / segment_ms if segment_ms > 0.0 else 0.0
    rec_steps, lengthened = recommend_segment_steps(
        startup_ms=startup_ms,
        step_ms=step_ms,
        current_steps=segment_steps,
        energy_interval=energy_interval,
        max_overhead_fraction=max_overhead_fraction,
    )
    return OverheadReport(
        probe_1step_ms=t1_ms,
        probe_nstep_ms=tn_ms,
        probe_steps=probe_steps,
        step_ms=step_ms,
        startup_ms=startup_ms,
        segment_ms=segment_ms,
        overhead_fraction=overhead_fraction,
        recommended_steps=rec_steps,
        max_overhead_fraction=max_overhead_fraction,
        lengthened=lengthened,
    )


# ---------------------------------------------------------------------------
# Restart swapping & HREX main loop
# ---------------------------------------------------------------------------


def swap_restart_files(re_i: Path, re_j: Path) -> None:
    """Atomically exchange two binary ``.re`` restart files on disk."""
    tmp_i = re_i.with_name(f".swap_{os.getpid()}_{re_i.name}")
    tmp_j = re_j.with_name(f".swap_{os.getpid()}_{re_j.name}")
    shutil.copyfile(re_i, tmp_j)
    shutil.copyfile(re_j, tmp_i)
    os.replace(tmp_i, re_i)
    os.replace(tmp_j, re_j)


def _write_hrex_energies_npz(
    dest: Path,
    lambdas: np.ndarray,
    window_energies: list[np.ndarray],
    temperature: float,
    window_names: list[str],
) -> Path:
    n_win, nstates = lambdas.shape
    n_k = np.asarray([arr.shape[0] for arr in window_energies], dtype=np.int64)
    max_f = int(n_k.max())
    eqtot = np.full((n_win, max_f, nstates), np.nan, dtype=np.float64)
    for idx, arr in enumerate(window_energies):
        eqtot[idx, : arr.shape[0], :] = arr
    kt = float(KB_KCAL * float(temperature))
    tmp_dest = dest.with_name(f".tmp_{os.getpid()}_{dest.name}")
    np.savez_compressed(
        tmp_dest,
        lambdas=lambdas.astype(np.float64),
        EQtot=eqtot,
        N_k=n_k,
        kT=np.float64(kt),
        skip=np.int64(0),
        files=np.asarray(window_names),
    )
    os.replace(tmp_dest, dest)
    return dest


def _lookup_foreign_work(samples: ForeignHamiltonianSamples, target_lam2: float) -> float:
    """Return final-frame foreign work ``W(source -> target_lam2)`` from ``samples``."""
    idx = np.flatnonzero(np.isclose(samples.targets, float(target_lam2), atol=_FHE_LAMBDA_ATOL, rtol=0.0))
    if idx.size != 1:
        raise KeyError(
            f"{samples.path}: target state-2 weight {target_lam2:.6f} not found in "
            f"[foreign_lambdas] targets={samples.targets.tolist()}"
        )
    return float(samples.values[-1, int(idx[0])])


def _write_consolidated_fhe(dest: Path, blocks: Sequence[ForeignHamiltonianSamples]) -> Path:
    """Write a concatenated ``Q_FOREIGN_WORKS_V2`` sidecar readable by :func:`analyze_fhe.read_fhe`."""
    if not blocks:
        raise ValueError(f"Cannot write empty consolidated .fhe sidecar {dest}")
    first = blocks[0]
    targets = np.asarray(first.targets, dtype=float)
    stacked = np.vstack([np.asarray(b.values, dtype=float) for b in blocks])
    lines = [
        "# Q_FOREIGN_WORKS_V2",
        "# units kcal/mol",
        f"# method {first.method or 'standard'}",
    ]
    if first.softcore_parameters:
        params_tok = " ".join(f"{float(v):.16e}" for v in first.softcore_parameters)
        lines.append(f"# softcore_parameters {params_tok}")
    tgt_tok = " ".join(f"{float(v):.16e}" for v in targets)
    lines.append(f"# target_state2_weights {tgt_tok}")
    lines.append("# columns frame source_lambda1 source_lambda2 W(source_to_target_1) ...")

    l1 = float(first.source_lambda1)
    l2 = float(first.source_lambda2)
    for frame_idx, row in enumerate(stacked, start=1):
        vals_tok = " ".join(f"{float(v):.16e}" for v in row)
        lines.append(f"{frame_idx:10d} {l1:.16e} {l2:.16e} {vals_tok}")

    tmp_dest = dest.with_name(f".tmp_{os.getpid()}_{dest.name}")
    tmp_dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp_dest, dest)
    return dest


def run_hrex(config: HREXConfig) -> HREXResult:
    """Execute a complete file-based HREX simulation using serial ``qdyn`` per window."""
    workdir = config.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    qdyn_parts = _split_cmd(config.qdyn_cmd)

    inp_paths = config.window_inputs if config.window_inputs else discover_window_inputs(workdir)
    n_win = len(inp_paths)
    if n_win < 2:
        raise ValueError(f"HREX requires at least 2 lambda windows, got {n_win}")

    base_texts = [Path(p).read_text(encoding="utf-8") for p in inp_paths]
    lambdas = np.vstack([extract_lambdas_from_inp(p) for p in inp_paths]).astype(np.float64)
    nstates = lambdas.shape[1]

    # Resolve run temperature from config or base input
    temp_val = config.temperature
    inferred_t = _extract_inp_temperature(base_texts[0])
    if inferred_t is not None and config.temperature == 298.0:
        temp_val = inferred_t

    # Reject [lambda_scaling] (time/step-dependent NEQ switching); allow nonlinear softcore via .fhe
    win_nonlinear: list[bool] = []
    for idx, txt in enumerate(base_texts):
        inp_sections = parse_q_sections(txt)
        if _find_section_index(inp_sections, "lambda_scaling") is not None:
            raise ValueError(
                f"Window {idx} ({inp_paths[idx].name}) contains a [lambda_scaling] section; "
                "equilibrium HREX is incompatible with step-dependent [lambda_scaling]."
            )
        _, fep_ref, _ = _extract_inp_file_refs(txt)
        is_win_nl = False
        if fep_ref is not None:
            fep_name = _COMMENT_SPLIT_RE.split(fep_ref, maxsplit=1)[0].strip()
            fep_path = Path(fep_name)
            if not fep_path.is_absolute():
                cand = workdir / fep_path
                fep_path = cand if cand.is_file() else (inp_paths[idx].parent / fep_path)
            nl_sc, has_ls = detect_fep_coupling(fep_path)
            if has_ls:
                raise ValueError(
                    f"Window {idx} ({inp_paths[idx].name}) references {fep_name} with [lambda_scaling]; "
                    "equilibrium HREX is incompatible with step-dependent [lambda_scaling]."
                )
            is_win_nl = nl_sc
        win_nonlinear.append(is_win_nl)
    is_nonlinear = any(win_nonlinear)

    win_foreign_targets: list[list[float] | None] = [None] * n_win
    if is_nonlinear:
        if not config.energy_final:
            raise ValueError("Nonlinear softcore .fhe HREX requires energy_final=True")
        for w in range(n_win):
            existing_f = extract_foreign_lambdas_from_inp(base_texts[w])
            needed = [float(lambdas[w, 1])]
            if w > 0:
                needed.append(float(lambdas[w - 1, 1]))
            if w < n_win - 1:
                needed.append(float(lambdas[w + 1, 1]))
            win_foreign_targets[w] = _dedup_sorted_lambdas([*existing_f, *needed])

    segment_steps = config.segment_steps
    n_segments = config.n_segments
    overhead_report: OverheadReport | None = None
    if config.measure_overhead:
        eq_rst_path = config.eq_restart
        if eq_rst_path is not None and not eq_rst_path.is_absolute():
            eq_rst_path = workdir / eq_rst_path
        overhead_report = measure_startup_overhead(
            qdyn_cmd=qdyn_parts,
            workdir=workdir,
            base_inp_text=base_texts[0],
            segment_steps=segment_steps,
            energy_interval=config.energy_interval,
            temperature=temp_val,
            thermostat=config.thermostat,
            tau_t=config.tau_t,
            eq_restart=eq_rst_path,
            max_overhead_fraction=config.max_overhead_fraction,
            repeats=config.overhead_repeats,
            foreign_lambdas=win_foreign_targets[0],
        )
        logger.info(
            "qdyn startup overhead: %.2f ms (%.1f%% of %d-step segment, %.2f ms total)",
            overhead_report.startup_ms,
            100.0 * overhead_report.overhead_fraction,
            segment_steps,
            overhead_report.segment_ms,
        )
        if overhead_report.lengthened:
            msg = (
                f"qdyn startup overhead is {100.0 * overhead_report.overhead_fraction:.1f}% "
                f"(> {100.0 * config.max_overhead_fraction:.1f}%) of a {segment_steps}-step segment."
            )
            if config.auto_lengthen:
                old_total = n_segments * segment_steps
                segment_steps = overhead_report.recommended_steps
                if config.preserve_total_steps:
                    n_segments = max(2, math.ceil(old_total / segment_steps))
                logger.warning(
                    "%s Auto-lengthened segments to %d steps (%d segments).",
                    msg,
                    segment_steps,
                    n_segments,
                )
            else:
                logger.warning("%s Keeping requested %d steps (--no-auto-lengthen).", msg, segment_steps)

    # Set up per-window directories and initial restart files
    win_dirs = [workdir / f"hrex_win_{w:02d}" for w in range(n_win)]
    current_re: list[Path] = []
    has_initial_re: list[bool] = []
    eq_global = config.eq_restart
    if eq_global is not None and not eq_global.is_absolute():
        eq_global = workdir / eq_global

    for w, wdir in enumerate(win_dirs):
        wdir.mkdir(parents=True, exist_ok=True)
        cur = wdir / "current.re"
        current_re.append(cur)
        _, _, inp_rst = _extract_inp_file_refs(base_texts[w])
        src_re: Path | None = None
        if eq_global is not None and eq_global.is_file():
            src_re = eq_global
        elif inp_rst is not None and (workdir / inp_rst).is_file():
            src_re = workdir / inp_rst
        if src_re is not None:
            shutil.copyfile(src_re, cur)
            has_initial_re.append(True)
        else:
            has_initial_re.append(False)

    max_workers = config.max_workers or min(n_win, os.cpu_count() or 4)
    rng = derive_swap_rng(config.replicate, config.base_seed)
    pair_stats = [PairStats(i=i, j=i + 1) for i in range(n_win - 1)]
    walker_at_window = list(range(n_win))
    walker_trajectories: list[list[int]] = [[w] for w in range(n_win)]
    window_energy_blocks: list[list[np.ndarray]] = [[] for _ in range(n_win)]
    window_fhe_blocks: list[list[ForeignHamiltonianSamples]] = [[] for _ in range(n_win)]
    used_energy_final_engine = True

    def _run_window_segment(
        w: int, seg: int
    ) -> tuple[int, np.ndarray, np.ndarray, bool, ForeignHamiltonianSamples | None]:
        wdir = win_dirs[w]
        top_ref, fep_ref, _ = _extract_inp_file_refs(base_texts[w])
        top_rel = _resolve_file_ref(workdir, wdir, top_ref) if top_ref else None
        fep_rel = _resolve_file_ref(workdir, wdir, fep_ref) if fep_ref else None

        use_restart = seg > 0 or has_initial_re[w]
        rst_name = "current.re" if use_restart else None
        seg_tag = f"seg_{seg:04d}"
        seg_inp = f"{seg_tag}.inp"
        seg_re = f"{seg_tag}.re"
        seg_en = f"{seg_tag}.en"
        seg_log = f"{seg_tag}.log"
        seg_dcd = f"{seg_tag}.dcd" if config.trajectory_interval > 0 else None

        seed = derive_segment_seed(config.replicate, seg, w, config.base_seed)
        inp_text = prepare_segment_input(
            base_texts[w],
            steps=segment_steps,
            seed=seed,
            temperature=temp_val,
            thermostat=config.thermostat,
            tau_t=config.tau_t,
            energy_interval=config.energy_interval,
            energy_final=config.energy_final,
            trajectory_interval=config.trajectory_interval,
            output_interval=config.output_interval,
            restart_file=rst_name,
            final_file=seg_re,
            energy_file=seg_en,
            trajectory_file=seg_dcd,
            topology_override=top_rel,
            fep_override=fep_rel,
            lambdas=lambdas[w],
            foreign_lambdas=win_foreign_targets[w],
        )
        (wdir / seg_inp).write_text(inp_text, encoding="utf-8")
        _run_qdyn(qdyn_parts, seg_inp, wdir, wdir / seg_log)
        os.replace(wdir / seg_re, current_re[w])

        def _probe() -> tuple[np.ndarray, np.ndarray]:
            return probe_final_restart_energy(
                qdyn_parts=qdyn_parts,
                base_inp_text=base_texts[w],
                restart_path=current_re[w],
                nstates=nstates,
                temperature=temp_val,
                topology_ref=top_rel,
                fep_ref=fep_rel,
                lambdas=lambdas[w],
                probe_dir=wdir,
            )

        _, seg_eq, final_eq, used_ef = extract_final_en_energy(
            en_path=wdir / seg_en,
            nstates=nstates,
            steps=segment_steps,
            energy_interval=config.energy_interval,
            require_energy_final=config.require_energy_final or is_nonlinear,
            probe_callback=_probe,
        )
        seg_fhe: ForeignHamiltonianSamples | None = None
        fhe_p = wdir / f"{seg_en}.fhe"
        if is_nonlinear:
            if not fhe_p.is_file():
                raise RuntimeError(
                    f"Nonlinear HREX window {w} segment {seg} did not emit foreign-work file {fhe_p}"
                )
            seg_fhe = read_fhe(fhe_p)
            n_exp = expected_en_records(segment_steps, config.energy_interval, energy_final=True)
            if seg_fhe.values.shape[0] != n_exp:
                raise RuntimeError(
                    f"{fhe_p} has {seg_fhe.values.shape[0]} rows, expected {n_exp} with energy_final on"
                )
        if not config.keep_segment_files:
            for stale in (wdir / seg_inp, wdir / seg_en, fhe_p, wdir / seg_log):
                if stale.exists():
                    stale.unlink()
        return w, seg_eq, final_eq, used_ef, seg_fhe

    for seg in range(n_segments):
        final_eq_by_win: dict[int, np.ndarray] = {}
        final_fhe_by_win: dict[int, ForeignHamiltonianSamples] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_window_segment, w, seg) for w in range(n_win)]
            for fut in concurrent.futures.as_completed(futs):
                w, seg_eq, final_eq, used_ef, seg_fhe = fut.result()
                window_energy_blocks[w].append(seg_eq)
                final_eq_by_win[w] = final_eq
                if seg_fhe is not None:
                    window_fhe_blocks[w].append(seg_fhe)
                    final_fhe_by_win[w] = seg_fhe
                used_energy_final_engine = used_energy_final_engine and used_ef

        for i, j in neighbour_pairs(n_win, parity=seg):
            if is_nonlinear:
                w_ij = _lookup_foreign_work(final_fhe_by_win[i], float(lambdas[j, 1]))
                w_ji = _lookup_foreign_work(final_fhe_by_win[j], float(lambdas[i, 1]))
                delta = compute_foreign_work_metropolis_delta(w_ij, w_ji, temp_val)
            else:
                delta = compute_metropolis_delta(
                    lambdas[i], final_eq_by_win[i], lambdas[j], final_eq_by_win[j], temp_val
                )
            accepted, _ = metropolis_accept(delta, rng)
            pair_stats[i].attempts += 1
            if accepted:
                pair_stats[i].accepts += 1
                swap_restart_files(current_re[i], current_re[j])
                walker_at_window[i], walker_at_window[j] = walker_at_window[j], walker_at_window[i]

        for w, walker_id in enumerate(walker_at_window):
            walker_trajectories[walker_id].append(w)

    window_energies = [np.vstack(blocks) for blocks in window_energy_blocks]
    total_attempts = sum(ps.attempts for ps in pair_stats)
    total_accepts = sum(ps.accepts for ps in pair_stats)
    overall_acc = total_accepts / total_attempts if total_attempts > 0 else 0.0

    transits_list: list[int] = []
    round_trips_list: list[int] = []
    for traj in walker_trajectories:
        tr, rt = count_round_trips(traj, n_win)
        transits_list.append(tr)
        round_trips_list.append(rt)

    window_names = [f"hrex_win_{w:02d}" for w in range(n_win)]
    energies_npz = _write_hrex_energies_npz(
        workdir / "energies.npz",
        lambdas=lambdas,
        window_energies=window_energies,
        temperature=temp_val,
        window_names=window_names,
    )
    fhe_files: list[Path] = []
    if is_nonlinear:
        fhe_files = [
            _write_consolidated_fhe(workdir / f"hrex_win_{w:02d}.fhe", window_fhe_blocks[w])
            for w in range(n_win)
        ]

    summary_payload = {
        "n_windows": n_win,
        "n_segments": n_segments,
        "segment_steps": segment_steps,
        "total_steps_per_window": n_segments * segment_steps,
        "energy_interval": config.energy_interval,
        "temperature": temp_val,
        "thermostat": config.thermostat,
        "tau_t": config.tau_t,
        "replicate": config.replicate,
        "base_seed": config.base_seed,
        "used_energy_final_engine": used_energy_final_engine,
        "nonlinear_fhe": is_nonlinear,
        "fhe_files": [str(p) for p in fhe_files],
        "lambdas": lambdas.tolist(),
        "overall_acceptance": overall_acc,
        "total_attempts": total_attempts,
        "total_accepts": total_accepts,
        "pair_acceptance": [
            {
                "i": ps.i,
                "j": ps.j,
                "attempts": ps.attempts,
                "accepts": ps.accepts,
                "acceptance_rate": ps.acceptance_rate,
            }
            for ps in pair_stats
        ],
        "end_to_end_transits": transits_list,
        "round_trips_per_walker": round_trips_list,
        "total_round_trips": int(sum(round_trips_list)),
        "walker_trajectories": walker_trajectories,
        "startup_overhead": asdict(overhead_report) if overhead_report is not None else None,
    }
    summary_json = workdir / "hrex_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    return HREXResult(
        workdir=workdir,
        lambdas=lambdas,
        window_energies=window_energies,
        pair_stats=pair_stats,
        overall_acceptance=overall_acc,
        walker_trajectories=walker_trajectories,
        end_to_end_transits=transits_list,
        round_trips_per_walker=round_trips_list,
        total_round_trips=int(sum(round_trips_list)),
        n_segments=n_segments,
        segment_steps=segment_steps,
        used_energy_final_engine=used_energy_final_engine,
        overhead_report=overhead_report,
        energies_npz=energies_npz,
        summary_json=summary_json,
        nonlinear_fhe=is_nonlinear,
        fhe_files=fhe_files,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for ``python -m QligFEP.pipeline.hrex_driver``."""
    p = argparse.ArgumentParser(
        description="File-based Hamiltonian Replica Exchange (HREX) driver for Q6."
    )
    p.add_argument("--workdir", type=Path, default=Path("."), help="Directory with window md_*.inp files")
    p.add_argument("--qdyn", default="qdyn", help="Path/command for serial qdyn binary")
    p.add_argument("--inputs", nargs="+", type=Path, default=None, help="Explicit ordered window .inp paths")
    p.add_argument("--segments", type=int, default=20, help="Number of HREX exchange segments")
    p.add_argument("--segment-steps", type=int, default=500, help="MD steps per segment (default: 500)")
    p.add_argument("--energy-interval", type=int, default=10, help="Binary .en write interval")
    p.add_argument("--temperature", type=float, default=298.0, help="Target simulation temperature (K)")
    p.add_argument("--thermostat", choices=["berendsen", "csvr"], default="csvr")
    p.add_argument("--tau-t", type=float, default=100.0, help="Thermostat bath_coupling in fs")
    p.add_argument("--replicate", type=int, default=1, help="Replicate index for deterministic RNG")
    p.add_argument("--base-seed", type=int, default=1, help="Base seed for deterministic RNG")
    p.add_argument("--eq-restart", type=Path, default=None, help="Initial equilibrated .re file (e.g. eq5.re)")
    p.add_argument("--workers", type=int, default=None, help="Max concurrent serial qdyn processes")
    p.add_argument("--no-measure-overhead", action="store_true", help="Skip startup overhead probe")
    p.add_argument("--no-auto-lengthen", action="store_true", help="Do not auto-lengthen short segments")
    p.add_argument("--max-overhead-fraction", type=float, default=0.10, help="Max allowed startup/segment fraction")
    p.add_argument("--require-energy-final", action="store_true", help="Fail if qdyn omits energy_final record")
    p.add_argument("--no-keep-segment-files", action="store_true", help="Delete per-segment .en/.inp/.log")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    cfg = HREXConfig(
        workdir=args.workdir,
        qdyn_cmd=args.qdyn,
        window_inputs=args.inputs or [],
        n_segments=args.segments,
        segment_steps=args.segment_steps,
        energy_interval=args.energy_interval,
        temperature=args.temperature,
        thermostat=args.thermostat,
        tau_t=args.tau_t,
        replicate=args.replicate,
        base_seed=args.base_seed,
        eq_restart=args.eq_restart,
        max_workers=args.workers,
        measure_overhead=not args.no_measure_overhead,
        auto_lengthen=not args.no_auto_lengthen,
        max_overhead_fraction=args.max_overhead_fraction,
        require_energy_final=args.require_energy_final,
        keep_segment_files=not args.no_keep_segment_files,
    )
    res = run_hrex(cfg)
    print(
        f"HREX complete: {len(res.lambdas)} windows x {res.n_segments}x{res.segment_steps} steps | "
        f"acceptance={100.0 * res.overall_acceptance:.1f}% | round_trips={res.total_round_trips} | "
        f"summary={res.summary_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
