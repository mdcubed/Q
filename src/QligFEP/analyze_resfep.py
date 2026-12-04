"""Collect and combine the results of amino-acid mutation FEPs (QresFEP).

The ligand workflow needs a mapping file to know which perturbations exist,
because the edges of a ligand network are an arbitrary choice made upstream. A
mutation set is not arbitrary: every perturbation is fully described by its own
name, so the results are discovered by walking the directory tree that
``qresfep`` created.

A mutation is only meaningful once both legs have run::

    ddG_fold = dG_protein - dG_tripeptide

so the two legs are matched by mutation name and combined here. The layout this
walks is the one the run script produces::

    <leg>/FEP_<WT><POS><MUT>/FEP<stage>/<temperature>/<replicate>/qfep.out
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .estimators import (
    bar_dg,
    detect_equilibration,
    load_replicate_windows,
    mbar_dg,
    orientation_sign,
    zwanzig,
)
from .IO import read_qfep_profiles

try:
    from .logger import logger, setup_logger
except ImportError:
    import logging

    logger = logging.getLogger(__name__)

    def setup_logger(level: str = "INFO") -> None:
        logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO))

#: Free energy estimators read from each qfep.out, in reporting order. BAR is the
#: primary result; the one-directional Zwanzig sums are kept because the gap
#: between them is the most direct signal that a stage is underconverged.
ESTIMATORS = ("dG", "dG_forward", "dG_reverse", "dG_bar")
CLI_ESTIMATORS = ("bar", "mbar", "pybar", "dG", "dG_forward", "dG_reverse", "dG_bar")
EQUIL_MODES = ("fixed", "auto")

#: Directory name pattern written by `qresfep`.
_FEP_DIR = re.compile(r"^FEP_([A-Z]{3})(\d+)([A-Z]{3})$")

#: Section labels in qfep output, keyed by the fourth token of each heading.
_QFEP_BLOCKS = {
    "Free": "zwanzig",
    "Termodynamic": "ti",
    "Overlap": "overlap",
    "BAR": "bar",
    "Reaction": None,
}


@dataclass
class LegResult:
    """One leg (protein or reference) of one mutation.

    Attributes:
        leg: ``protein`` or ``tripeptide``.
        replicates: Per-replicate total free energies, keyed by estimator; each
            total is the sum over the two FEP stages.
        crashed: Replicates that did not produce a readable result, with a reason.
    """

    leg: str
    replicates: dict[str, list[float]] = field(default_factory=dict)
    crashed: list[str] = field(default_factory=list)
    #: Replicate directory names for which *both* FEP stages produced a result,
    #: in the same order as the values in :attr:`replicates`.
    complete_replicates: list[str] = field(default_factory=list)

    def mean(self, estimator: str = "dG_bar") -> float:
        values = [v for v in self.replicates.get(estimator, []) if not math.isnan(v)]
        return float(np.mean(values)) if values else math.nan

    def sem(self, estimator: str = "dG_bar") -> float:
        """Standard error over replicates; NaN with fewer than two."""
        values = [v for v in self.replicates.get(estimator, []) if not math.isnan(v)]
        if len(values) < 2:
            return math.nan
        return float(np.std(values, ddof=1) / math.sqrt(len(values)))

    @property
    def n_replicates(self) -> int:
        values = self.replicates.get("dG_bar", [])
        return sum(1 for v in values if not math.isnan(v))


@dataclass
class MutationResult:
    """Both legs of one mutation, and the folding free energy shift they imply."""

    mutation: str
    wild_type: str
    position: int
    mutant: str
    legs: dict[str, LegResult] = field(default_factory=dict)

    def ddG(self, estimator: str = "dG_bar") -> float:
        """Return ddG_fold = dG_protein - dG_tripeptide, or NaN if a leg is missing."""
        if "protein" not in self.legs or "tripeptide" not in self.legs:
            return math.nan
        return self.legs["protein"].mean(estimator) - self.legs["tripeptide"].mean(estimator)

    def ddG_sem(self, estimator: str = "dG_bar") -> float:
        """Propagate the two legs' standard errors, which are independent."""
        if "protein" not in self.legs or "tripeptide" not in self.legs:
            return math.nan
        protein = self.legs["protein"].sem(estimator)
        reference = self.legs["tripeptide"].sem(estimator)
        if math.isnan(protein) or math.isnan(reference):
            return math.nan
        return math.sqrt(protein**2 + reference**2)


def read_qfep_stage(qfep_out: Path, reverse_direction: bool) -> dict[str, float]:
    """Read one stage's free energies from a ``qfep.out``.

    Args:
        qfep_out: The qfep output file.
        reverse_direction: True when the stage was run from lambda 0 to 1 rather
            than 1 to 0, in which case the reported values carry the opposite
            sign. Mutations out of glycine are run this way, because the
            transformation has to start from the larger side chain.

    Returns:
        One value per entry of :data:`ESTIMATORS`; NaN where qfep reported
        ``-Infinity`` or the block was absent.

    Raises:
        OSError: If qfep recorded an error instead of results.
    """
    start, end = ("0.000000", "1.000000") if reverse_direction else ("1.000000", "0.000000")
    sign = -1.0 if reverse_direction else 1.0
    results = dict.fromkeys(ESTIMATORS, math.nan)

    def value(token: str) -> float:
        return math.nan if token == "-Infinity" else sign * float(token)

    block = None
    for raw in qfep_out.read_text(errors="ignore").splitlines():
        if "ERROR:" in raw:
            raise OSError(f"qfep reported an error in {qfep_out}: {raw.strip()}")
        tokens = raw.split()
        if len(tokens) > 3:
            block = _QFEP_BLOCKS.get(tokens[3], block)
        if len(tokens) < 2:
            continue

        if block == "zwanzig":
            if tokens[0] == start and len(tokens) > 4:
                results["dG_reverse"] = value(tokens[4])
            elif tokens[0] == end and len(tokens) > 5:
                results["dG_forward"] = value(tokens[2])
                results["dG"] = value(tokens[5])
        elif block == "bar" and tokens[0] == end:
            results["dG_bar"] = value(tokens[2])

    return results


def read_foreign_bar_stage(result_file: Path, temperature: float) -> dict[str, float]:
    """Read one stage's free energy from a nonlinear soft-core ``foreign_bar.json``.

    The foreign work is oriented H(state 2) - H(state 1) of the stage's FEP file
    whatever direction the windows ran in, which is the orientation
    :func:`read_qfep_stage` normalises to, so no sign flip is needed. Only the
    BAR estimate exists; the Zwanzig entries are NaN.

    Raises:
        ValueError: If the result is for another temperature or is not finite.
    """
    result = json.loads(result_file.read_text())
    if not math.isclose(float(result["temperature_K"]), temperature):
        raise ValueError(f"{result_file}: foreign BAR temperature does not match {temperature}")
    value = float(result["total_delta_g_kcal"])
    if not math.isfinite(value):
        raise ValueError(f"{result_file}: non-finite foreign BAR result")
    if result.get("poor_windows"):
        logger.warning(f"{result_file}: {result['poor_windows']} poor-overlap BAR windows")
    values = dict.fromkeys(ESTIMATORS, math.nan)
    values["dG_bar"] = value
    return values


def read_raw_stage(
    run_dir: Path,
    estimator: str = "pybar",
    equil: str = "fixed",
) -> dict[str, float]:
    """Compute one stage's free energies from ``energies.npz`` / ``*.en`` via ``QligFEP.estimators``."""
    lams, e_raw, kt, skip = load_replicate_windows(run_dir)
    e_wins: list[np.ndarray] = []
    for arr in e_raw:
        if equil == "auto":
            de = arr[:, 0] - arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0]
            t0, _, _ = detect_equilibration(de)
        else:
            t0 = skip
        if arr.shape[0] <= t0 + 2:
            raise ValueError(f"{run_dir}: too few frames ({arr.shape[0]}) after skip={t0}")
        e_wins.append(arr[t0:])

    sign = orientation_sign(lams)
    beta = 1.0 / kt
    dgf_sum = 0.0
    dgr_sum = 0.0
    for idx in range(lams.shape[0] - 1):
        dl = lams[idx + 1] - lams[idx]
        dgf_sum += zwanzig(e_wins[idx] @ dl, beta)
        dgr_sum += zwanzig(-(e_wins[idx + 1] @ dl), beta)
    dg_fwd = sign * dgf_sum
    dg_rev = sign * dgr_sum
    dg_zw = 0.5 * (dg_fwd - dg_rev)

    if estimator == "mbar":
        dg_est, _ = mbar_dg(lams, e_wins, kt)
    else:
        dg_est, _ = bar_dg(lams, e_wins, kt)

    return {
        "dG": dg_zw,
        "dG_forward": dg_fwd,
        "dG_reverse": dg_rev,
        "dG_bar": sign * dg_est,
    }


def _stage_direction(wild_type: str, start: str, stage: int) -> bool:
    """Return whether a stage ran from lambda 0 to 1.

    Mutations out of glycine are set up in the reverse direction throughout. A
    run started at mid-lambda splits: its first stage goes one way, its second
    the other.
    """
    if wild_type == "GLY":
        return True
    if start == "0.5":
        return stage == 1
    return False


def _normalize_profile_to_canonical(
    part1_df: pd.DataFrame | None,
    part5_df: pd.DataFrame | None,
    part6_df: pd.DataFrame | None,
    reverse_direction: bool,
) -> tuple[pd.DataFrame | None, dict[str, float]]:
    """Normalize Part 1 / Part 5 / Part 6 cumulative profiles into ``progress`` ``0 -> 1``.

    When ``reverse_direction`` is ``False`` (``lambda(1): 1.0 -> 0.0``), ``progress``
    equals ``1.0 - lambda_val`` and cumulative forward/BAR/OS curves already start at 0 at
    ``progress=0`` while ``rev_dG`` is anchored at 0 via ``sum_dGr - sum_dGr[start]``.
    When ``reverse_direction`` is ``True`` (``lambda(1): 0.0 -> 1.0``, e.g. ``GLY`` or
    ``start="0.5"`` stage 1), signs and zero-offsets are inverted so ``progress=0``
    (``lambda(1)=1.0``) sits at 0.0 and ``progress=1`` (``lambda(1)=0.0``) matches
    :func:`read_qfep_stage` endpoints (``dG_forward``, ``-dG_reverse``, ``dG_bar``).
    """
    summary = {
        "dG": math.nan,
        "dG_forward": math.nan,
        "dG_reverse": math.nan,
        "dG_bar": math.nan,
        "hysteresis": math.nan,
    }
    if part1_df is None or part1_df.empty:
        return None, summary

    df = pd.DataFrame({"lambda_val": part1_df["lambda_val"].astype(float)})
    df["progress"] = 1.0 - df["lambda_val"]

    if reverse_direction:
        end_idx = df["lambda_val"].idxmax()  # lambda == 1.000 (WT / stage start)
        fwd_anchor = float(part1_df.loc[end_idx, "sum_dGf"])
        df["fwd_dG"] = part1_df["sum_dGf"].astype(float) - fwd_anchor
        df["rev_dG"] = part1_df["sum_dGr"].astype(float)
        # Note: sum_dGf - fwd_anchor starts at 0 at end_idx and arrives at -sum_dGf[end_idx]
        # at progress=1, matching read_qfep_stage's dG_forward = -sum_dGf[end_idx].
        start_idx = df["lambda_val"].idxmin()  # lambda == 0.000
        dG_f = float(df.loc[start_idx, "fwd_dG"])
        dG_r = float(-df.loc[start_idx, "rev_dG"])
        mid_anchor = float(part1_df.loc[end_idx, "dG"])
        df["mid_dG"] = part1_df["dG"].astype(float) - mid_anchor
    else:
        start_idx = df["lambda_val"].idxmax()  # lambda == 1.000 (WT / stage start)
        end_idx = df["lambda_val"].idxmin()  # lambda == 0.000 (MUT / stage end)
        rev_anchor = float(part1_df.loc[start_idx, "sum_dGr"])
        df["fwd_dG"] = part1_df["sum_dGf"].astype(float)
        df["rev_dG"] = part1_df["sum_dGr"].astype(float) - rev_anchor
        df["mid_dG"] = part1_df["dG"].astype(float)
        dG_f = float(part1_df.loc[end_idx, "sum_dGf"])
        dG_r = float(part1_df.loc[start_idx, "sum_dGr"])

    summary["dG_forward"] = dG_f
    summary["dG_reverse"] = dG_r
    summary["dG"] = (
        0.5 * (dG_f - dG_r) if math.isfinite(dG_f) and math.isfinite(dG_r) else math.nan
    )
    summary["hysteresis"] = (
        abs(dG_f + dG_r) if math.isfinite(dG_f) and math.isfinite(dG_r) else math.nan
    )

    for label, part_df in (("os_dG", part5_df), ("bar_dG", part6_df)):
        if part_df is not None and len(part_df) == len(part1_df):
            vals = part_df["sum_dG"].astype(float)
            if reverse_direction:
                anchor_pos = int(df["lambda_val"].values.argmax())
                norm_vals = vals.to_numpy() - float(vals.iloc[anchor_pos])
            else:
                norm_vals = vals.to_numpy()
            df[label] = norm_vals
        else:
            df[label] = np.nan

    df = df.sort_values("progress", kind="mergesort").reset_index(drop=True)
    if np.isfinite(df["bar_dG"].iloc[-1]):
        summary["dG_bar"] = float(df["bar_dG"].iloc[-1])
    return df, summary


def read_qfep_stage_profile(qfep_out: Path, reverse_direction: bool) -> dict:
    """Read and direction-normalize Part 1/5/6 cumulative profiles from one ``qfep.out``."""
    profiles = read_qfep_profiles(qfep_out)
    df, summary = _normalize_profile_to_canonical(
        profiles["part1"], profiles["part5"], profiles["part6"], reverse_direction
    )
    return {
        "profile": df,
        "reverse_direction": reverse_direction,
        "error": profiles["error"],
        **summary,
    }


def _aggregate_stage_profiles(replicates: dict[str, dict]) -> dict:
    """Aggregate per-replicate normalized curves across a common ``progress`` grid."""
    valid_frames = [
        rep["profile"]
        for rep in replicates.values()
        if rep.get("profile") is not None and not rep["profile"].empty
    ]
    if not valid_frames:
        return {
            "summary_df": None,
            "n_valid": 0,
            "mean_hysteresis": math.nan,
            "max_hysteresis": math.nan,
        }

    ref_progress = valid_frames[0]["progress"].to_numpy(dtype=float)
    metrics = {}
    for col in ("fwd_dG", "rev_dG", "bar_dG", "os_dG", "mid_dG"):
        stacked = []
        for frame in valid_frames:
            if len(frame) == len(ref_progress) and np.allclose(
                frame["progress"].to_numpy(dtype=float), ref_progress, atol=1e-4
            ):
                stacked.append(frame[col].to_numpy(dtype=float))
            else:
                stacked.append(
                    np.interp(
                        ref_progress,
                        frame["progress"].to_numpy(dtype=float),
                        frame[col].to_numpy(dtype=float),
                    )
                )
        arr = np.vstack(stacked)
        with np.errstate(all="ignore"):
            metrics[f"{col}_mean"] = np.nanmean(arr, axis=0)
            metrics[f"{col}_std"] = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(ref_progress)

    summary_df = pd.DataFrame({"progress": ref_progress, "lambda_val": 1.0 - ref_progress, **metrics})
    hyst_vals = [
        float(rep["hysteresis"])
        for rep in replicates.values()
        if math.isfinite(rep.get("hysteresis", math.nan))
    ]
    return {
        "summary_df": summary_df,
        "n_valid": len(valid_frames),
        "mean_hysteresis": float(np.mean(hyst_vals)) if hyst_vals else math.nan,
        "max_hysteresis": float(np.max(hyst_vals)) if hyst_vals else math.nan,
    }


def read_resfep_stage_profiles(
    fep_dir: Path,
    leg: str = "protein",
    temperature: str = "298",
    stages: tuple[int, ...] = (1, 2),
) -> dict:
    """Read stage-split forward/reverse ``ΔG(λ)`` profiles for one QresFEP mutation leg.

    Strictly applies :func:`_stage_direction` (including ``GLY`` reverse transformations and
    ``start == "0.5"`` split runs) so all stages share a canonical ``0 -> 1`` reaction coordinate.
    Never raises on missing directories or incomplete replicates.
    """
    fep_dir = Path(fep_dir)
    match = _FEP_DIR.match(fep_dir.name)
    wild_type = match.group(1) if match else ""

    start = "1"
    config = fep_dir / "inputfiles" / "resfep_config.json"
    if config.exists():
        try:
            start = str(json.loads(config.read_text()).get("start", "1"))
        except (OSError, ValueError, TypeError):
            start = "1"

    stage_payloads: dict[str, dict] = {}
    for stage in stages:
        stage_name = f"FEP{stage}"
        reverse_dir = _stage_direction(wild_type, start, stage)
        temp_dir = fep_dir / stage_name / str(temperature)
        rep_map: dict[str, dict] = {}
        missing_reps: list[str] = []

        if temp_dir.is_dir():
            rep_dirs = sorted(
                (p for p in temp_dir.iterdir() if p.is_dir()),
                key=lambda p: (0, int(p.name)) if p.name.isdigit() else (1, p.name),
            )
            for rep_dir in rep_dirs:
                qfep_out = rep_dir / "qfep.out"
                if qfep_out.exists():
                    rep_map[rep_dir.name] = read_qfep_stage_profile(qfep_out, reverse_dir)
                else:
                    missing_reps.append(rep_dir.name)

        agg = _aggregate_stage_profiles(rep_map)
        stage_payloads[stage_name] = {
            "stage": stage,
            "reverse_direction": reverse_dir,
            "replicates": rep_map,
            "missing_replicates": missing_reps,
            **agg,
        }

    return {
        "mutation": fep_dir.name.removeprefix("FEP_"),
        "leg": leg,
        "wild_type": wild_type,
        "start": start,
        "temperature": str(temperature),
        "stages": stage_payloads,
    }


def read_mutation_leg(
    fep_dir: Path,
    leg: str,
    temperature: str,
    estimator: str = "bar",
    equil: str = "fixed",
) -> LegResult:
    """Sum both FEP stages for every replicate of one leg.

    A replicate only counts when both stages produced a result: the stages are
    consecutive halves of one transformation, so half of one is not a free energy.

    Args:
        fep_dir: The ``FEP_<mutation>`` directory.
        leg: Name to record for this leg.
        temperature: Temperature subdirectory to read.
        estimator: Estimator selector (``bar``, ``mbar``, ``pybar``, or legacy ``ESTIMATORS``).
        equil: Equilibration skip policy (``fixed`` or ``auto``).
    """
    if equil not in EQUIL_MODES:
        raise ValueError(f"Unsupported equil mode {equil!r}; expected 'fixed' or 'auto'")
    est_norm = "bar" if estimator in ESTIMATORS else estimator.lower()
    if est_norm not in {"bar", "mbar", "pybar"}:
        raise ValueError(f"Unsupported estimator {estimator!r}")

    result = LegResult(leg=leg)
    match = _FEP_DIR.match(fep_dir.name)
    wild_type = match.group(1) if match else ""

    start = "1"
    config = fep_dir / "inputfiles" / "resfep_config.json"
    if config.exists():
        start = str(json.loads(config.read_text()).get("start", "1"))

    stage_dirs = [fep_dir / "FEP1", fep_dir / "FEP2"]
    existing_stages = [stage for stage in stage_dirs if stage.is_dir()]
    if not existing_stages:
        logger.debug(f"{fep_dir.name} ({leg}): no FEP stage directories yet")
        return result

    replicates = sorted(
        {
            path.name
            for stage in existing_stages
            for path in (stage / temperature).glob("*")
            if path.is_dir()
        },
        key=lambda name: int(name) if name.isdigit() else 0,
    )

    for replicate in replicates:
        totals = dict.fromkeys(ESTIMATORS, 0.0)
        failed = None
        for stage_dir in stage_dirs:
            stage = int(stage_dir.name[-1])
            run_dir = stage_dir / temperature / replicate
            qfep_out = run_dir / "qfep.out"
            foreign_bar = run_dir / "foreign_bar.json"
            from .analyze_fhe import analyze_fhe, discover_foreign_work_inputs

            has_foreign_raw = any(run_dir.glob("*.fhe"))
            has_raw = (run_dir / "energies.npz").is_file() or (run_dir / "qfep.inp").is_file()
            use_raw = (est_norm in {"mbar", "pybar"} or equil == "auto") and not foreign_bar.exists() and not has_foreign_raw
            if not qfep_out.exists() and not foreign_bar.exists() and not has_foreign_raw and not has_raw:
                failed = f"replicate {replicate}: {stage_dir.name} has no qfep.out"
                break
            try:
                if foreign_bar.exists():
                    values = read_foreign_bar_stage(foreign_bar, float(temperature))
                elif has_foreign_raw:
                    fb_res = analyze_fhe(
                        discover_foreign_work_inputs(run_dir),
                        temperature=float(temperature),
                    )
                    values = dict.fromkeys(ESTIMATORS, math.nan)
                    values["dG_bar"] = float(fb_res["total_delta_g_kcal"])
                elif use_raw or (not qfep_out.exists() and has_raw):
                    values = read_raw_stage(
                        run_dir,
                        estimator=("mbar" if est_norm == "mbar" else "pybar"),
                        equil=equil,
                    )
                else:
                    values = read_qfep_stage(
                        qfep_out, _stage_direction(wild_type, start, stage)
                    )
            except (OSError, ValueError, KeyError, FileNotFoundError) as exc:
                failed = f"replicate {replicate}: {exc}"
                break
            for est_key in ESTIMATORS:
                totals[est_key] += values[est_key]

        if failed:
            result.crashed.append(failed)
            logger.debug(failed)
            continue
        for est_key in ESTIMATORS:
            result.replicates.setdefault(est_key, []).append(totals[est_key])
        result.complete_replicates.append(replicate)

    return result


def count_complete_mutation_replicates(
    fep_dir: str | Path,
    temperature: str | float | int,
    estimator: str = "bar",
    equil: str = "fixed",
    leg: str = "protein",
) -> tuple[int, LegResult]:
    """Count replicates of one QresFEP leg for which both FEP1 and FEP2 completed.

    This is the same two-stage completeness rule the ``qresfep_analyze`` CLI uses
    (:func:`read_mutation_leg`): a replicate counts only when *both* consecutive
    stages produced a finite estimate for the selected estimator, because half of
    the transformation is not a free energy. GUI and batch consumers should call
    this instead of re-implementing the rule, and must not publish a leg free
    energy when the count is zero.

    Args:
        fep_dir: The ``FEP_<WT><POS><MUT>`` directory of one leg.
        temperature: Temperature subdirectory name (e.g. ``"298"``) or number.
        estimator: ``bar`` (qfep.out BAR), ``mbar`` / ``pybar`` (raw energies), or a
            legacy :data:`ESTIMATORS` key.
        equil: Equilibration policy, ``fixed`` or ``auto``.
        leg: Label recorded on the returned :class:`LegResult`.

    Returns:
        ``(n_complete, leg_result)``: the number of replicates whose two-stage
        total is finite for the selected estimator, and the full
        :class:`LegResult` (per-replicate totals in ``replicates``, replicate ids in
        ``complete_replicates``, reasons for exclusions in ``crashed``).
    """
    temp_str = str(temperature)
    if isinstance(temperature, float) and float(temperature).is_integer():
        temp_str = str(int(temperature))
    result = read_mutation_leg(Path(fep_dir), leg, temp_str, estimator=estimator, equil=equil)
    est_key = estimator if estimator in ESTIMATORS else "dG_bar"
    values = result.replicates.get(est_key, [])
    n_complete = sum(1 for v in values if not math.isnan(v))
    return n_complete, result


def collect(
    protein_dir: Path,
    tripeptide_dir: Path,
    temperature: str = "298",
    estimator: str = "bar",
    equil: str = "fixed",
) -> list[MutationResult]:
    """Find every mutation that has been set up and read whatever has finished.

    Mutations present in only one leg are still reported, with a NaN ddG, so that
    an incomplete set is visible rather than silently dropped.

    Args:
        protein_dir: Directory holding the protein leg's ``FEP_*`` directories.
        tripeptide_dir: Same for the reference peptide leg.
        temperature: Temperature subdirectory to read.
        estimator: Free-energy estimator (``bar``, ``mbar``, ``pybar``, or legacy ``ESTIMATORS``).
        equil: Equilibration skip policy (``fixed`` or ``auto``).
    """
    found: dict[str, MutationResult] = {}
    for leg, directory in (("protein", Path(protein_dir)), ("tripeptide", Path(tripeptide_dir))):
        if not directory.is_dir():
            logger.warning(f"{directory} does not exist; skipping the {leg} leg")
            continue
        for fep_dir in sorted(directory.glob("FEP_*")):
            match = _FEP_DIR.match(fep_dir.name)
            if not match:
                logger.debug(f"Skipping {fep_dir.name}: not a mutation directory")
                continue
            wild_type, position, mutant = match.group(1), int(match.group(2)), match.group(3)
            name = f"{wild_type}{position}{mutant}"
            record = found.setdefault(
                name,
                MutationResult(
                    mutation=name, wild_type=wild_type, position=position, mutant=mutant
                ),
            )
            record.legs[leg] = read_mutation_leg(
                fep_dir, leg, temperature, estimator=estimator, equil=equil
            )

    return [found[name] for name in sorted(found, key=lambda n: found[n].position)]


def to_frame(results: list[MutationResult], estimator: str = "dG_bar") -> pd.DataFrame:
    """Lay the results out as one row per mutation.

    Args:
        results: Output of :func:`collect`.
        estimator: Which estimator the reported values come from.

    Returns:
        A DataFrame with the per-leg free energies, the folding shift and the
        replicate counts.
    """
    rows = []
    for record in results:
        protein = record.legs.get("protein")
        reference = record.legs.get("tripeptide")
        rows.append(
            {
                "mutation": record.mutation,
                "wild_type": record.wild_type,
                "position": record.position,
                "mutant": record.mutant,
                "dG_protein": protein.mean(estimator) if protein else math.nan,
                "dG_protein_sem": protein.sem(estimator) if protein else math.nan,
                "n_protein": protein.n_replicates if protein else 0,
                "dG_tripeptide": reference.mean(estimator) if reference else math.nan,
                "dG_tripeptide_sem": reference.sem(estimator) if reference else math.nan,
                "n_tripeptide": reference.n_replicates if reference else 0,
                "ddG_fold": record.ddG(estimator),
                "ddG_fold_sem": record.ddG_sem(estimator),
                "crashes": (len(protein.crashed) if protein else 0)
                + (len(reference.crashed) if reference else 0),
            }
        )
    return pd.DataFrame(rows)


def compare_to_experiment(frame: pd.DataFrame, experimental_csv: Path) -> pd.DataFrame:
    """Join experimental values onto the results and report the deviations.

    Args:
        frame: Output of :func:`to_frame`.
        experimental_csv: CSV with a ``mutation`` column and a ``ddG_exp`` column.

    Returns:
        The frame with ``ddG_exp`` and ``error`` columns added, restricted to
        mutations that carry an experimental value.

    Raises:
        ValueError: If the CSV lacks either required column.
    """
    experimental = pd.read_csv(experimental_csv)
    missing = {"mutation", "ddG_exp"} - set(experimental.columns)
    if missing:
        raise ValueError(f"{experimental_csv} is missing column(s): {', '.join(sorted(missing))}")

    merged = frame.merge(experimental[["mutation", "ddG_exp"]], on="mutation", how="left")
    merged["error"] = merged["ddG_fold"] - merged["ddG_exp"]
    return merged


def summarize(frame: pd.DataFrame) -> str:
    """Return a short report of agreement with experiment, for logging."""
    scored = frame.dropna(subset=["ddG_fold", "ddG_exp"]) if "ddG_exp" in frame else pd.DataFrame()
    if scored.empty:
        return "No mutations have both a computed and an experimental value."

    error = scored["error"]
    rmse = float(np.sqrt((error**2).mean()))
    mue = float(error.abs().mean())
    correlation = float(scored["ddG_fold"].corr(scored["ddG_exp"]))
    return (
        f"{len(scored)} mutation(s) with experimental data: "
        f"RMSE {rmse:.2f}, MUE {mue:.2f}, R {correlation:.2f} kcal/mol"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="qresfep_analyze",
        description=(
            "Collect QresFEP results and report the folding free energy shift of each "
            "mutation. Mutations are discovered from the FEP_<WT><POS><MUT> directory "
            "names, so no mapping file is needed."
        ),
    )
    parser.add_argument(
        "-p",
        "--protein",
        dest="protein_dir",
        default="protein",
        help="Directory holding the protein leg's FEP_* directories. Defaults to `protein`.",
    )
    parser.add_argument(
        "-t",
        "--tripeptide",
        dest="tripeptide_dir",
        default="tripeptide",
        help="Directory holding the reference leg's FEP_* directories. Defaults to `tripeptide`.",
    )
    parser.add_argument(
        "-T",
        "--temperature",
        dest="temperature",
        default="298",
        help="Temperature subdirectory to read. Defaults to 298.",
    )
    parser.add_argument(
        "-e",
        "--estimator",
        dest="estimator",
        default="bar",
        choices=list(CLI_ESTIMATORS),
        help="Free energy estimator to report (bar, mbar, pybar, or legacy dG_*). Defaults to bar.",
    )
    parser.add_argument(
        "--equil",
        dest="equil",
        default="fixed",
        choices=list(EQUIL_MODES),
        help="Equilibration skip policy: fixed (qfep.inp skip) or auto (Chodera N_eff maximization).",
    )
    parser.add_argument(
        "-exp",
        "--experimental",
        dest="experimental",
        default=None,
        help="Optional CSV with `mutation` and `ddG_exp` columns, to score the results against.",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        default="resfep_results.csv",
        help="Where to write the results table. Defaults to resfep_results.csv.",
    )
    parser.add_argument(
        "-log",
        "--log-level",
        dest="log",
        default="info",
        choices=["trace", "debug", "info", "warning", "error", "critical"],
        help="Log level. Defaults to info.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> pd.DataFrame:
    """Collect the results, write the table and report what was found."""
    args = args or parse_arguments()
    setup_logger(level=args.log.upper())

    equil = getattr(args, "equil", "fixed")
    results = collect(
        Path(args.protein_dir),
        Path(args.tripeptide_dir),
        args.temperature,
        estimator=args.estimator,
        equil=equil,
    )
    if not results:
        logger.warning(
            f"No FEP_* directories found under {args.protein_dir} or {args.tripeptide_dir}"
        )
        return pd.DataFrame()

    frame_col = args.estimator if args.estimator in ESTIMATORS else "dG_bar"
    frame = to_frame(results, frame_col)
    if args.experimental:
        frame = compare_to_experiment(frame, Path(args.experimental))
        logger.info(summarize(frame))

    frame.to_csv(args.output, index=False)
    logger.info(f"{len(frame)} mutation(s) written to {args.output}")

    incomplete = frame[frame["ddG_fold"].isna()]
    if not incomplete.empty:
        logger.warning(
            f"{len(incomplete)} mutation(s) have no ddG yet (a leg is missing or unfinished): "
            + ", ".join(incomplete["mutation"])
        )
    crashed = frame[frame["crashes"] > 0]
    if not crashed.empty:
        logger.warning(
            f"{int(crashed['crashes'].sum())} replicate(s) failed across "
            f"{len(crashed)} mutation(s): " + ", ".join(crashed["mutation"])
        )
    return frame


def main_exe():
    main()


if __name__ == "__main__":
    main_exe()
