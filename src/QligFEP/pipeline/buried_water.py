"""Buried-water diagnostic for windowed QligFEP / QresFEP trajectories (WP-13).

Counts water molecules within a distance cutoff (default 4.5 A) of ligand heavy
atoms from kept ``.dcd`` trajectories using MDAnalysis, aggregates per-window and
per-replicate statistics, and correlates buried-water counts / exchange metrics with
replicate ``dG`` and ``windowed_convergence`` outlier flags.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import distance_array
from scipy import stats

DEFAULT_CUTOFF_A = 4.5
DEFAULT_WATER_RESNAMES = ("HOH", "WAT", "SOL", "TIP3", "T3P", "SPC")
DEFAULT_LIGAND_RESNAMES = ("LIG", "LID")
DEFAULT_ION_AND_LIPID_RESNAMES = ("SOD", "NA", "CL", "CHL", "K", "MG", "ZN", "CA", "POP", "POPC")
SKIP_DIRS = (".retry_archive", ".archive", "windowed_convergence", "neq_convergence", "inputfiles")

_MD_LAMBDA_RE = re.compile(r"^md_(\d{4})_(\d{4})\.dcd$")
_STAGE_DIR_RE = re.compile(r"^FEP(\d+)$")


@dataclass
class WindowWaterStats:
    """Buried-water summary for a single window ``.dcd`` trajectory."""

    name: str
    leg: str
    replicate: str
    stage: str
    window_file: str
    lambda1: float | None
    lambda2: float | None
    n_frames: int
    n_ligand_heavy: int
    n_water_oxygens: int
    cutoff_a: float
    mean_waters: float
    sd_waters: float
    min_waters: int
    max_waters: int
    median_waters: float
    n_unique_waters: int
    exchange_events: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReplicateWaterStats:
    """Aggregated buried-water summary for one replicate of a leg."""

    name: str
    leg: str
    replicate: str
    n_windows: int
    n_frames_total: int
    mean_waters: float
    sd_waters_windows: float
    min_waters: float
    max_waters: float
    mean_unique_waters: float
    total_exchange_events: int
    endpoint_delta_waters: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CorrelationSummary:
    """Correlation of buried-water diagnostics with replicate dG & outliers."""

    name: str
    leg: str
    n_replicates: int
    n_outliers: int
    pearson_r_dg: float
    pearson_p_dg: float
    spearman_rho_dg: float
    spearman_p_dg: float
    pearson_r_abs_dev: float
    pearson_p_abs_dev: float
    spearman_rho_abs_dev: float
    spearman_p_abs_dev: float
    pearson_r_exchange_abs_dev: float
    pearson_p_exchange_abs_dev: float
    outlier_mean_waters: float
    non_outlier_mean_waters: float
    delta_outlier_waters: float
    outlier_z_waters: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rep_sort_key(name: str) -> tuple[int, int, str]:
    return (0, int(name), "") if name.isdigit() else (1, 0, name)


def _parse_window_lambdas(filename: str) -> tuple[float | None, float | None]:
    m = _MD_LAMBDA_RE.match(os.path.basename(filename))
    if not m:
        return None, None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def _resolve_ligand_selection(universe: mda.Universe, ligand_selection: str | None = None) -> str:
    if ligand_selection:
        ag = universe.select_atoms(ligand_selection)
        if len(ag) == 0:
            raise ValueError(f"Ligand selection matched 0 atoms: {ligand_selection!r}")
        return ligand_selection

    lig_res_sel = f"resname {' '.join(DEFAULT_LIGAND_RESNAMES)} and not name H* pseu"
    if len(universe.select_atoms(lig_res_sel)) > 0:
        return lig_res_sel

    excluded_res = " ".join(DEFAULT_WATER_RESNAMES + DEFAULT_ION_AND_LIPID_RESNAMES)
    fallback_sel = f"not protein and not (resname {excluded_res}) and not name H* pseu"
    if len(universe.select_atoms(fallback_sel)) > 0:
        return fallback_sel

    raise ValueError(
        "Could not auto-detect ligand heavy atoms; pass ligand_selection explicitly "
        "(e.g. 'resname UNK and not name H*')."
    )


def _resolve_water_selection(universe: mda.Universe, water_selection: str | None = None) -> str:
    if water_selection:
        ag = universe.select_atoms(water_selection)
        if len(ag) == 0:
            raise ValueError(f"Water selection matched 0 atoms: {water_selection!r}")
        return water_selection

    wat_res = " ".join(DEFAULT_WATER_RESNAMES)
    sel_o = f"resname {wat_res} and (name O OW OH2 OT)"
    if len(universe.select_atoms(sel_o)) > 0:
        return sel_o

    sel_elem = f"resname {wat_res} and not name H*"
    if len(universe.select_atoms(sel_elem)) > 0:
        return sel_elem

    raise ValueError(
        "Could not auto-detect water oxygen atoms; pass water_selection explicitly "
        "(e.g. 'resname HOH and name O')."
    )


def count_buried_waters_frames(
    topology: str | os.PathLike[str],
    trajectory: str | os.PathLike[str],
    *,
    cutoff: float = DEFAULT_CUTOFF_A,
    ligand_selection: str | None = None,
    water_selection: str | None = None,
    start: int = 0,
    stride: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Count water oxygens within ``cutoff`` A of ligand heavy atoms for each frame.

    Returns:
        ``(counts_per_frame, metadata)`` where ``counts_per_frame`` is an integer
        1-D NumPy array and ``metadata`` includes ``n_ligand_heavy``,
        ``n_water_oxygens``, ``n_unique_waters``, and ``exchange_events``.
    """
    if cutoff <= 0.0:
        raise ValueError(f"cutoff must be positive, got {cutoff}")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if start < 0:
        raise ValueError(f"start must be >= 0, got {start}")

    universe = mda.Universe(str(topology), str(trajectory))
    lig_sel = _resolve_ligand_selection(universe, ligand_selection)
    wat_sel = _resolve_water_selection(universe, water_selection)

    lig_atoms = universe.select_atoms(lig_sel)
    wat_atoms = universe.select_atoms(wat_sel)

    counts: list[int] = []
    seen_water_indices: set[int] = set()
    prev_set: set[int] | None = None
    exchange_events = 0

    for ts in universe.trajectory[start::stride]:
        box = ts.dimensions if (ts.dimensions is not None and np.all(ts.dimensions[:3] > 0.0)) else None
        dists = distance_array(lig_atoms.positions, wat_atoms.positions, box=box)
        within_mask = np.any(dists <= cutoff, axis=0)
        present_idx = {int(wat_atoms.indices[j]) for j in np.flatnonzero(within_mask)}
        counts.append(len(present_idx))
        seen_water_indices.update(present_idx)
        if prev_set is not None and present_idx != prev_set:
            exchange_events += 1
        prev_set = present_idx

    arr = np.asarray(counts, dtype=int)
    meta = {
        "n_ligand_heavy": int(len(lig_atoms)),
        "n_water_oxygens": int(len(wat_atoms)),
        "n_unique_waters": len(seen_water_indices),
        "exchange_events": exchange_events,
        "ligand_selection": lig_sel,
        "water_selection": wat_sel,
    }
    return arr, meta


def analyze_window_dcd(
    topology: str | os.PathLike[str],
    trajectory: str | os.PathLike[str],
    *,
    name: str = "",
    leg: str = "",
    replicate: str = "",
    stage: str = "",
    cutoff: float = DEFAULT_CUTOFF_A,
    ligand_selection: str | None = None,
    water_selection: str | None = None,
    start: int = 0,
    stride: int = 1,
) -> WindowWaterStats:
    """Compute buried-water summary statistics for a single window ``.dcd`` file."""
    trj_path = Path(trajectory)
    counts, meta = count_buried_waters_frames(
        topology,
        trj_path,
        cutoff=cutoff,
        ligand_selection=ligand_selection,
        water_selection=water_selection,
        start=start,
        stride=stride,
    )
    if counts.size == 0:
        raise ValueError(f"Trajectory {trj_path} produced 0 frames (start={start}, stride={stride})")

    lam1, lam2 = _parse_window_lambdas(trj_path.name)
    return WindowWaterStats(
        name=name,
        leg=leg,
        replicate=replicate,
        stage=stage,
        window_file=trj_path.name,
        lambda1=lam1,
        lambda2=lam2,
        n_frames=int(counts.size),
        n_ligand_heavy=meta["n_ligand_heavy"],
        n_water_oxygens=meta["n_water_oxygens"],
        cutoff_a=float(cutoff),
        mean_waters=float(np.mean(counts)),
        sd_waters=float(np.std(counts, ddof=1)) if counts.size > 1 else 0.0,
        min_waters=int(np.min(counts)),
        max_waters=int(np.max(counts)),
        median_waters=float(np.median(counts)),
        n_unique_waters=int(meta["n_unique_waters"]),
        exchange_events=int(meta["exchange_events"]),
    )


def aggregate_replicate_stats(window_stats: Sequence[WindowWaterStats]) -> list[ReplicateWaterStats]:
    """Aggregate per-window buried-water stats into per-(name, leg, replicate) summaries."""
    grouped: dict[tuple[str, str, str], list[WindowWaterStats]] = defaultdict(list)
    for w in window_stats:
        grouped[(w.name, w.leg, w.replicate)].append(w)

    out: list[ReplicateWaterStats] = []
    for (name, leg, rep) in sorted(grouped, key=lambda k: (k[0], k[1], _rep_sort_key(k[2]))):
        wins = grouped[(name, leg, rep)]
        means = np.array([w.mean_waters for w in wins], dtype=float)
        lam_wins = [w for w in wins if w.lambda1 is not None]
        if len(lam_wins) >= 2:
            lam_sorted = sorted(lam_wins, key=lambda w: float(w.lambda1))
            endpoint_delta = float(lam_sorted[-1].mean_waters - lam_sorted[0].mean_waters)
        else:
            endpoint_delta = float(wins[-1].mean_waters - wins[0].mean_waters) if len(wins) >= 2 else 0.0

        out.append(
            ReplicateWaterStats(
                name=name,
                leg=leg,
                replicate=rep,
                n_windows=len(wins),
                n_frames_total=int(sum(w.n_frames for w in wins)),
                mean_waters=float(np.mean(means)),
                sd_waters_windows=float(np.std(means, ddof=1)) if means.size > 1 else 0.0,
                min_waters=float(min(w.min_waters for w in wins)),
                max_waters=float(max(w.max_waters for w in wins)),
                mean_unique_waters=float(np.mean([w.n_unique_waters for w in wins])),
                total_exchange_events=int(sum(w.exchange_events for w in wins)),
                endpoint_delta_waters=endpoint_delta,
            )
        )
    return out


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan"), float("nan")
    res = stats.pearsonr(x, y)
    return float(res.statistic), float(res.pvalue)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if x.size < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan"), float("nan")
    res = stats.spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def load_convergence_replicates(convergence_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read all ``*_replicates.csv`` files produced by ``windowed_convergence``."""
    conv_path = Path(convergence_dir)
    rows: list[dict[str, Any]] = []
    for csv_path in sorted(conv_path.glob("*_replicates.csv")):
        with csv_path.open(newline="") as fh:
            for raw in csv.DictReader(fh):
                if not raw.get("dG_bar"):
                    continue
                rec = dict(raw)
                for num_key in ("dG_bar", "dev_from_median", "robust_z", "hysteresis", "drift", "block_sem"):
                    val = raw.get(num_key, "")
                    rec[num_key] = float(val) if val not in ("", None) else float("nan")
                rows.append(rec)
    return rows


def correlate_with_convergence(
    replicate_water: Sequence[ReplicateWaterStats | dict[str, Any]],
    convergence_rows: Sequence[dict[str, Any]],
) -> tuple[list[CorrelationSummary], list[dict[str, Any]]]:
    """Correlate per-replicate buried-water counts with ``dG_bar`` and convergence outliers.

    Returns:
        ``(summaries, joined_rows)`` where ``summaries`` has one :class:`CorrelationSummary`
        per ``(name, leg)`` and ``joined_rows`` has the merged per-replicate records.
    """
    water_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in replicate_water:
        rec = item.to_dict() if isinstance(item, ReplicateWaterStats) else dict(item)
        water_by_key[(str(rec["name"]), str(rec["leg"]), str(rec["replicate"]))] = rec

    joined_by_group: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    joined_all: list[dict[str, Any]] = []

    for crow in convergence_rows:
        name = str(crow.get("name", ""))
        leg = str(crow.get("leg", ""))
        rep = str(crow.get("replicate", ""))
        wrec = water_by_key.get((name, leg, rep))
        if wrec is None:
            continue
        dg = float(crow["dG_bar"])
        if not math.isfinite(dg):
            continue
        dev = float(crow.get("dev_from_median", float("nan")))
        flags = str(crow.get("flags", "")).strip()
        is_outlier = ("outlier" in flags.split(";")) or bool(flags and flags != "ok")
        merged = {
            **wrec,
            "dG_bar": dg,
            "dev_from_median": dev,
            "abs_dev_from_median": abs(dev) if math.isfinite(dev) else float("nan"),
            "robust_z": float(crow.get("robust_z", float("nan"))),
            "hysteresis": float(crow.get("hysteresis", float("nan"))),
            "drift": float(crow.get("drift", float("nan"))),
            "flags": flags,
            "is_outlier": is_outlier,
        }
        joined_by_group[(name, leg)].append(merged)
        joined_all.append(merged)

    # Fill missing dev_from_median if caller passed minimal dicts without it
    for (_name, _leg), group in joined_by_group.items():
        dgs = np.array([r["dG_bar"] for r in group], dtype=float)
        med = float(np.median(dgs))
        for r in group:
            if not math.isfinite(r["dev_from_median"]):
                r["dev_from_median"] = r["dG_bar"] - med
                r["abs_dev_from_median"] = abs(r["dev_from_median"])

    summaries: list[CorrelationSummary] = []
    for (name, leg) in sorted(joined_by_group):
        group = sorted(joined_by_group[(name, leg)], key=lambda r: _rep_sort_key(str(r["replicate"])))
        waters = np.array([r["mean_waters"] for r in group], dtype=float)
        dg = np.array([r["dG_bar"] for r in group], dtype=float)
        abs_dev = np.array([r["abs_dev_from_median"] for r in group], dtype=float)
        exch = np.array([r["total_exchange_events"] for r in group], dtype=float)

        r_dg, p_dg = _safe_pearson(waters, dg)
        rho_dg, sp_p_dg = _safe_spearman(waters, dg)
        r_dev, p_dev = _safe_pearson(waters, abs_dev)
        rho_dev, sp_p_dev = _safe_spearman(waters, abs_dev)
        r_ex, p_ex = _safe_pearson(exch, abs_dev)

        out_w = np.array([r["mean_waters"] for r in group if r["is_outlier"]], dtype=float)
        ok_w = np.array([r["mean_waters"] for r in group if not r["is_outlier"]], dtype=float)
        out_mean = float(np.mean(out_w)) if out_w.size else float("nan")
        ok_mean = float(np.mean(ok_w)) if ok_w.size else float("nan")
        delta_out = out_mean - ok_mean if (out_w.size and ok_w.size) else float("nan")
        if out_w.size and ok_w.size > 1 and np.std(ok_w, ddof=1) > 0.0:
            z_out = float((out_mean - ok_mean) / np.std(ok_w, ddof=1))
        else:
            z_out = float("nan")

        summaries.append(
            CorrelationSummary(
                name=name,
                leg=leg,
                n_replicates=len(group),
                n_outliers=int(out_w.size),
                pearson_r_dg=r_dg,
                pearson_p_dg=p_dg,
                spearman_rho_dg=rho_dg,
                spearman_p_dg=sp_p_dg,
                pearson_r_abs_dev=r_dev,
                pearson_p_abs_dev=p_dev,
                spearman_rho_abs_dev=rho_dev,
                spearman_p_abs_dev=sp_p_dev,
                pearson_r_exchange_abs_dev=r_ex,
                pearson_p_exchange_abs_dev=p_ex,
                outlier_mean_waters=out_mean,
                non_outlier_mean_waters=ok_mean,
                delta_outlier_waters=delta_out,
                outlier_z_waters=z_out,
            )
        )

    return summaries, joined_all


def _discover_topology_for_replicate(rep_dir: Path, root: Path, explicit_top: Path | None) -> Path | None:
    if explicit_top is not None:
        return explicit_top
    candidates = [
        rep_dir / "complexnotexcluded.pdb",
        rep_dir.parent.parent.parent / "inputfiles" / "complexnotexcluded.pdb",
        rep_dir.parent.parent.parent / "complexnotexcluded.pdb",
        rep_dir.parent.parent.parent / "inputfiles" / "protein.pdb",
        root / "complexnotexcluded.pdb",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def scan_buried_waters(
    root: str | os.PathLike[str],
    *,
    topology: str | os.PathLike[str] | None = None,
    cutoff: float = DEFAULT_CUTOFF_A,
    ligand_selection: str | None = None,
    water_selection: str | None = None,
    temperature: float | None = None,
    edge: Sequence[str] | None = None,
    start: int = 0,
    stride: int = 1,
) -> tuple[list[WindowWaterStats], list[ReplicateWaterStats]]:
    """Scan a windowed FEP tree for kept ``md_*.dcd`` trajectories and count buried waters."""
    root_path = Path(root).resolve()
    explicit_top = Path(topology).resolve() if topology is not None else None
    edge_filter = {e if e.startswith("FEP_") else f"FEP_{e}" for e in edge} if edge else None

    window_stats: list[WindowWaterStats] = []
    for leg_dir in sorted(root_path.iterdir()):
        if not leg_dir.is_dir() or leg_dir.name in SKIP_DIRS:
            continue
        leg = leg_dir.name
        for fep_dir in sorted(leg_dir.glob("FEP_*")):
            if not fep_dir.is_dir():
                continue
            name = fep_dir.name
            if edge_filter is not None and name not in edge_filter:
                continue
            stage_dirs = sorted(
                (d for d in fep_dir.glob("FEP*") if d.is_dir() and _STAGE_DIR_RE.match(d.name)),
                key=lambda d: int(_STAGE_DIR_RE.match(d.name).group(1)),
            )
            for sdir in stage_dirs:
                temp_dirs = sorted(
                    d for d in sdir.iterdir()
                    if d.is_dir() and re.match(r"^\d+(?:\.\d+)?$", d.name)
                )
                if temperature is not None:
                    temp_dirs = [d for d in temp_dirs if float(d.name) == float(temperature)]
                for tdir in temp_dirs:
                    for rdir in sorted(tdir.iterdir(), key=lambda p: _rep_sort_key(p.name)):
                        if not rdir.is_dir() or rdir.name in SKIP_DIRS:
                            continue
                        dcds = sorted(rdir.glob("md_*.dcd"))
                        if not dcds:
                            continue
                        top_path = _discover_topology_for_replicate(rdir, root_path, explicit_top)
                        if top_path is None:
                            raise FileNotFoundError(
                                f"No matching topology PDB found for {rdir}; pass --topology"
                            )
                        for dcd in dcds:
                            window_stats.append(
                                analyze_window_dcd(
                                    top_path,
                                    dcd,
                                    name=name,
                                    leg=leg,
                                    replicate=rdir.name,
                                    stage=sdir.name,
                                    cutoff=cutoff,
                                    ligand_selection=ligand_selection,
                                    water_selection=water_selection,
                                    start=start,
                                    stride=stride,
                                )
                            )

    rep_stats = aggregate_replicate_stats(window_stats)
    return window_stats, rep_stats


def _write_dicts_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            formatted = {
                k: (f"{v:.4f}" if isinstance(v, float) and math.isfinite(v) else ("" if isinstance(v, float) else v))
                for k, v in row.items()
            }
            writer.writerow(formatted)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Count waters within cutoff (default 4.5 A) of ligand heavy atoms across "
        "windowed .dcd trajectories and correlate with windowed_convergence dG / outliers."
    )
    p.add_argument("root", help="Windowed FEP root holding leg folders (e.g. 4_fep or staged analysis root)")
    p.add_argument("--topology", help="Topology PDB matching the .dcd atom count (e.g. complexnotexcluded.pdb)")
    p.add_argument("--convergence-dir", help="windowed_convergence directory (default: <root>/windowed_convergence)")
    p.add_argument("-o", "--output", help="Output directory (default: <root>/buried_water)")
    p.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF_A, help="Distance cutoff in Angstrom (default 4.5)")
    p.add_argument("--ligand-selection", help="Explicit MDAnalysis selection for ligand heavy atoms")
    p.add_argument("--water-selection", help="Explicit MDAnalysis selection for water oxygen atoms")
    p.add_argument("-T", "--temperature", type=float, help="Temperature folder to scan")
    p.add_argument("--edge", nargs="+", help="Restrict to these perturbation directories (FEP_x or x)")
    p.add_argument("--start", type=int, default=0, help="First trajectory frame index (default 0)")
    p.add_argument("--stride", type=int, default=1, help="Frame stride (default 1)")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root).resolve()
    outdir = Path(args.output).resolve() if args.output else root / "buried_water"
    conv_dir = Path(args.convergence_dir).resolve() if args.convergence_dir else root / "windowed_convergence"

    win_stats, rep_stats = scan_buried_waters(
        root,
        topology=args.topology,
        cutoff=args.cutoff,
        ligand_selection=args.ligand_selection,
        water_selection=args.water_selection,
        temperature=args.temperature,
        edge=args.edge,
        start=args.start,
        stride=args.stride,
    )
    if not win_stats:
        print(f"No kept md_*.dcd trajectories found under {root}")
        return 1

    _write_dicts_csv(outdir / "buried_water_windows.csv", [w.to_dict() for w in win_stats])
    _write_dicts_csv(outdir / "buried_water_replicates.csv", [r.to_dict() for r in rep_stats])

    if conv_dir.is_dir():
        conv_rows = load_convergence_replicates(conv_dir)
        summaries, joined = correlate_with_convergence(rep_stats, conv_rows)
        if summaries:
            _write_dicts_csv(outdir / "buried_water_correlations.csv", [s.to_dict() for s in summaries])
            _write_dicts_csv(outdir / "buried_water_joined.csv", joined)
            for s in summaries:
                print(
                    f"{s.name} | {s.leg}: n={s.n_replicates} (outliers={s.n_outliers}) "
                    f"r(waters,dG)={s.pearson_r_dg:+.3f} (p={s.pearson_p_dg:.3g}) "
                    f"r(waters,|dev|)={s.pearson_r_abs_dev:+.3f} (p={s.pearson_p_abs_dev:.3g}) "
                    f"delta_outlier={s.delta_outlier_waters:+.2f}"
                )
    return 0


def main_exe() -> None:
    sys.exit(main())


if __name__ == "__main__":
    main_exe()
