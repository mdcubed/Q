"""CLI (`qfep_benchmark_eval`) for unified QligFEP / QresFEP / QABFE benchmark evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..analysis_qc import (
    extract_mapping_anchors,
    solve_cycle_closure_mle,
    solve_cycle_closure_sfc,
)
from ..benchmark_metrics import (
    compare_abfe_vs_rbfe,
    compare_arms,
    compute_benchmark_metrics,
    format_metrics_markdown,
    metrics_to_dataframe,
)


def _read_exp_map(exp_path: Path) -> dict[str, float]:
    """Load an experimental reference CSV or JSON into ``{identifier: value}``."""
    if exp_path.suffix.lower() == ".json":
        payload = json.loads(exp_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "nodes" in payload:
            return extract_mapping_anchors(payload)
        if isinstance(payload, dict):
            out = {}
            for k, v in payload.items():
                try:
                    val = float(v["value"] if isinstance(v, dict) else v)
                    if math.isfinite(val):
                        out[str(k)] = val
                except (TypeError, ValueError, KeyError):
                    continue
            return out
        df = pd.DataFrame(payload)
    else:
        df = pd.read_csv(exp_path)

    id_col = next(
        (c for c in ("id", "node_id", "ligand", "name", "mutation", "edge_id") if c in df.columns),
        None,
    )
    val_col = next(
        (c for c in ("dg_exp", "ddg_exp", "ddG_exp", "r_exp_dg", "exp", "value", "dg_value", "ddg_value") if c in df.columns),
        None,
    )
    if id_col is None or val_col is None:
        raise ValueError(f"Could not find id and experimental value columns in {exp_path}")
    out = {}
    for row in df.itertuples(index=False):
        val = getattr(row, val_col)
        if pd.notna(val) and math.isfinite(float(val)):
            out[str(getattr(row, id_col))] = float(val)
    return out


def _detect_and_load_json(path: Path, fmt: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    # FepReader ddG JSON (`{"result": {"ddGbar": ..., "experimental": ...}}`)
    if fmt in ("auto", "qligfep") and isinstance(payload, dict) and "result" in payload:
        ddg_map = payload["result"].get("ddGbar", {})
        exp_map = payload["result"].get("experimental", {})
        rows = []
        for edge_id, rec in ddg_map.items():
            rows.append(
                {
                    "edge_id": str(edge_id),
                    "from": str(rec["from"]),
                    "to": str(rec["to"]),
                    "ddg": rec.get("ddGbar_avg"),
                    "sem": rec.get("ddGbar_sem"),
                    "ddg_exp": exp_map.get(edge_id, {}).get("value"),
                    "y_pred": rec.get("ddGbar_avg"),
                    "y_true": exp_map.get(edge_id, {}).get("value"),
                    "id": str(edge_id),
                }
            )
        return {"kind": "qligfep_edges", "df": pd.DataFrame(rows), "raw": payload}

    # Network MLE/SFC JSON (`{"nodes": ..., "edges": ...}`) or mapping.json with Q_ddG_avg
    if fmt in ("auto", "qligfep") and isinstance(payload, dict) and "edges" in payload:
        edges_raw = payload["edges"]
        if isinstance(edges_raw, list):
            edge_rows = []
            for idx, e in enumerate(edges_raw):
                pred = e.get("ddg_ccc") if e.get("ddg_ccc") is not None else e.get("ddg", e.get("Q_ddG_avg"))
                exp = e.get("ddg_exp", e.get("ddg_value"))
                edge_id = str(e.get("edge_id") or f"FEP_{e['from']}_{e['to']}_{idx}")
                edge_rows.append(
                    {
                        "edge_id": edge_id,
                        "from": str(e["from"]),
                        "to": str(e["to"]),
                        "ddg": e.get("ddg", e.get("Q_ddG_avg")),
                        "ddg_ccc": e.get("ddg_ccc"),
                        "sem": e.get("sem", e.get("Q_ddG_sem")),
                        "ddg_exp": exp,
                        "y_pred": pred,
                        "y_true": exp,
                        "id": edge_id,
                    }
                )
            nodes_raw = payload.get("nodes", {})
            node_rows = []
            if isinstance(nodes_raw, dict):
                anchors = extract_mapping_anchors(payload)
                for nid, info in sorted(nodes_raw.items()):
                    if not isinstance(info, dict):
                        continue
                    dg_val = info.get("dg")
                    dg_exp = info.get("dg_exp", anchors.get(str(nid)))
                    if dg_val is not None:
                        node_rows.append(
                            {
                                "node_id": str(nid),
                                "id": str(nid),
                                "dg": float(dg_val),
                                "sem": info.get("sem"),
                                "dg_exp": dg_exp,
                                "y_pred": float(dg_val),
                                "y_true": dg_exp,
                            }
                        )
            if node_rows and any(r["y_true"] is not None for r in node_rows):
                return {"kind": "qligfep_nodes", "df": pd.DataFrame(node_rows), "edges_df": pd.DataFrame(edge_rows)}
            return {"kind": "qligfep_edges", "df": pd.DataFrame(edge_rows)}

    # QABFE single-ligand JSON (`abfe_results.json`)
    if fmt in ("auto", "qabfe") and isinstance(payload, dict) and (
        "dG_total" in payload or "dg_total" in payload or "ligand" in payload
    ):
        if isinstance(payload.get("results"), list):
            df = pd.DataFrame(payload["results"])
        elif isinstance(payload.get("ligands"), list):
            df = pd.DataFrame(payload["ligands"])
        else:
            dg_val = payload.get("dG_total", payload.get("dg_total", payload.get("dg")))
            sem_val = payload.get("sem_total", payload.get("sem"))
            exp_val = payload.get("r_exp_dg", payload.get("dg_exp", payload.get("exp_dg")))
            df = pd.DataFrame(
                [
                    {
                        "id": str(payload.get("ligand", path.stem)),
                        "node_id": str(payload.get("ligand", path.stem)),
                        "dg": dg_val,
                        "sem": sem_val,
                        "dg_exp": exp_val,
                        "y_pred": dg_val,
                        "y_true": exp_val,
                    }
                ]
            )
            return {"kind": "qabfe", "df": df}
    elif isinstance(payload, list):
        df = pd.DataFrame(payload)
    elif isinstance(payload, dict):
        df = pd.DataFrame([payload])
    else:
        raise ValueError(f"Unsupported JSON benchmark format in {path}")
    return _normalize_loaded_df(df, fmt=fmt, source=path)


def _normalize_loaded_df(df: pd.DataFrame, *, fmt: str, source: Path) -> dict[str, Any]:
    df = df.copy()
    # QresFEP CSV
    if fmt == "qresfep" or ("mutation" in df.columns and "ddG_fold" in df.columns):
        id_col = "mutation"
        pred_col = "ddG_fold"
        sem_col = "ddG_fold_sem" if "ddG_fold_sem" in df.columns else None
        exp_col = next((c for c in ("ddG_exp", "ddg_exp", "exp") if c in df.columns), None)
        kind = "qresfep"
    # QABFE summary CSV
    elif fmt == "qabfe" or any(c in df.columns for c in ("dG_total", "dg_abfe", "r_exp_dg")):
        id_col = next((c for c in ("node_id", "ligand", "name", "id") if c in df.columns), None)
        pred_col = next((c for c in ("dg", "dG_total", "dg_abfe", "dG", "y_pred") if c in df.columns), None)
        sem_col = next((c for c in ("sem", "sem_total", "dg_sem") if c in df.columns), None)
        exp_col = next((c for c in ("dg_exp", "r_exp_dg", "exp_dg", "dG_exp", "y_true", "exp") if c in df.columns), None)
        kind = "qabfe"
    # QligFEP edges CSV
    elif {"from", "to"}.issubset(df.columns):
        id_col = next((c for c in ("edge_id", "fep", "id") if c in df.columns), None)
        pred_col = next((c for c in ("ddg_ccc", "ddg", "ddg_bar", "ddGbar", "Q_ddG_avg", "y_pred") if c in df.columns), None)
        sem_col = next((c for c in ("sem_ccc", "sem", "ddg_sem", "Q_ddG_sem") if c in df.columns), None)
        exp_col = next((c for c in ("ddg_exp", "ddg_value", "exp_ddg", "y_true", "exp") if c in df.columns), None)
        kind = "qligfep_edges"
    else:
        id_col = next((c for c in ("id", "node_id", "ligand", "name", "edge_id", "mutation") if c in df.columns), None)
        pred_col = next((c for c in ("y_pred", "dg", "ddg", "ddg_ccc", "ddg_bar", "pred") if c in df.columns), None)
        sem_col = next((c for c in ("sem", "sem_ccc", "dg_sem", "ddg_sem") if c in df.columns), None)
        exp_col = next((c for c in ("y_true", "dg_exp", "ddg_exp", "ddG_exp", "r_exp_dg", "exp") if c in df.columns), None)
        kind = "qligfep_nodes" if "node_id" in df.columns else "generic"

    if pred_col is None:
        raise ValueError(f"Could not infer prediction column in {source} (columns: {list(df.columns)})")

    if id_col is None:
        df["id"] = [f"item_{i}" for i in range(len(df))]
        id_col = "id"
    else:
        df["id"] = df[id_col].astype(str)

    df["y_pred"] = pd.to_numeric(df[pred_col], errors="coerce")
    df["sem"] = pd.to_numeric(df[sem_col], errors="coerce") if sem_col else np.nan
    df["y_true"] = pd.to_numeric(df[exp_col], errors="coerce") if exp_col else np.nan
    if kind == "qabfe":
        df["node_id"] = df["id"]
        df["dg"] = df["y_pred"]
        df["dg_exp"] = df["y_true"]
    return {"kind": kind, "df": df}


def load_benchmark_input(
    path: str | Path,
    *,
    fmt: str = "auto",
    exp_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a ``qligfep``, ``qresfep``, ``qabfe``, CSV, or JSON result file."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Benchmark input not found: {src}")
    if src.suffix.lower() == ".json":
        loaded = _detect_and_load_json(src, fmt)
    else:
        loaded = _normalize_loaded_df(pd.read_csv(src), fmt=fmt, source=src)

    df = loaded["df"]
    if exp_path is not None:
        exp_map = _read_exp_map(Path(exp_path))
        mapped = df["id"].map(exp_map)
        df["y_true"] = mapped.where(mapped.notna(), df["y_true"])
        if loaded["kind"] == "qabfe":
            df["dg_exp"] = df["y_true"]
    return loaded


def _format_arms_markdown(arm_res: dict[str, Any]) -> str:
    lines = ["## Arm Comparison (Holm–Bonferroni Adjusted)", ""]
    if arm_res.get("summary"):
        lines.extend(
            [
                "### Arm Summary",
                "",
                "| Panel | Arm | n | Mean | Median | SD |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in arm_res["summary"]:
            sd_str = f"{row['std']:.3f}" if row["std"] is not None else "NA"
            lines.append(
                f"| {row['panel']} | {row['arm']} | {row['n']} | {row['mean']:.3f} | {row['median']:.3f} | {sd_str} |"
            )
        lines.append("")

    if arm_res.get("comparisons"):
        lines.extend(
            [
                "### Pairwise Tests",
                "",
                "| Panel | Arm A | Arm B | Diff Mean | MWU p | MWU p_adj | Wilcoxon p | Wilcoxon p_adj |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in arm_res["comparisons"]:
            wp = f"{row['wilcoxon_p']:.4g}" if row["wilcoxon_p"] is not None else "NA"
            wpa = f"{row['wilcoxon_p_adj']:.4g}" if row["wilcoxon_p_adj"] is not None else "NA"
            mp = f"{row['mwu_p']:.4g}" if row["mwu_p"] is not None else "NA"
            mpa = f"{row['mwu_p_adj']:.4g}" if row["mwu_p_adj"] is not None else "NA"
            lines.append(
                f"| {row['panel']} | {row['arm_a']} | {row['arm_b']} | {row['diff_mean']:+.3f} | {mp} | {mpa} | {wp} | {wpa} |"
            )
    return "\n".join(lines) + "\n"


def _write_outputs(
    out_dir: Path,
    prefix: str,
    payload: dict[str, Any],
    csv_frames: dict[str, pd.DataFrame],
    markdown_text: str,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{prefix}.json"
    md_path = out_dir / f"{prefix}.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    md_path.write_text(markdown_text, encoding="utf-8")
    written = {"json": json_path, "md": md_path}
    for suffix, frame in csv_frames.items():
        name = f"{prefix}.csv" if suffix == "main" else f"{prefix}_{suffix}.csv"
        csv_path = out_dir / name
        frame.to_csv(csv_path, index=False)
        written[suffix] = csv_path
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qfep_benchmark_eval",
        description="Unified benchmark evaluation, Holm-adjusted arm comparison, and ABFE-vs-RBFE comparator.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Input result CSV/JSON file(s) from qligfep, qresfep, or qabfe.",
    )
    parser.add_argument(
        "-i",
        "--input",
        dest="input_flags",
        action="append",
        type=Path,
        default=[],
        help="Additional input CSV/JSON path (repeatable).",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "qligfep", "qresfep", "qabfe", "csv", "json"],
        default="auto",
        help="Input schema hint (default: auto).",
    )
    parser.add_argument(
        "--exp",
        "--experimental",
        dest="experimental",
        type=Path,
        default=None,
        help="Optional experimental reference CSV/JSON with identifier and dG/ddG columns.",
    )
    parser.add_argument(
        "--closure",
        choices=["mle", "sfc"],
        default="mle",
        help="Cycle-closure solver when solving RBFE networks (default: mle).",
    )
    parser.add_argument(
        "--compare-abfe",
        nargs=2,
        metavar=("ABFE_PATH", "RBFE_PATH"),
        type=Path,
        default=None,
        help="Compare per-ligand ABFE results against an RBFE edge network.",
    )
    parser.add_argument(
        "--compare-arms",
        nargs="+",
        metavar="SPEC",
        default=None,
        help="Compare multiple arms (either LABEL=PATH entries or a single CSV with arm/panel columns).",
    )
    parser.add_argument("--baseline", type=str, default=None, help="Optional baseline arm name for --compare-arms.")
    parser.add_argument(
        "--arm-metric",
        choices=["abs_error", "sq_error", "signed_error"],
        default="abs_error",
        help="Error quantity compared in --compare-arms (default: abs_error).",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="Holm-adjusted significance alpha (default: 0.05).")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples (default: 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--ci", type=float, default=0.95, help="Confidence level (default: 0.95).")
    parser.add_argument("--mcc-cutoff", type=float, default=None, help="Classification cutoff for MCC/accuracy.")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("."), help="Output directory (default: .).")
    parser.add_argument("--prefix", default="benchmark_eval", help="Output filename prefix (default: benchmark_eval).")
    return parser


def main(args: argparse.Namespace | None = None) -> dict[str, Any]:
    if args is None:
        args = build_parser().parse_args()

    out_dir = Path(args.output_dir)

    if args.compare_abfe is not None:
        abfe_path, rbfe_path = args.compare_abfe
        abfe_loaded = load_benchmark_input(abfe_path, fmt="qabfe" if args.format == "auto" else args.format, exp_path=args.experimental)
        rbfe_loaded = load_benchmark_input(rbfe_path, fmt="qligfep" if args.format == "auto" else args.format, exp_path=args.experimental)
        comp = compare_abfe_vs_rbfe(
            abfe_loaded["df"],
            rbfe_loaded["df"],
            closure_method=args.closure,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            ci=args.ci,
            mcc_cutoff=args.mcc_cutoff,
        )
        stat_frames = [
            metrics_to_dataframe(stat_payload, label=key)
            for key, stat_payload in comp["stats"].items()
        ]
        main_csv = pd.concat(stat_frames, ignore_index=True) if stat_frames else pd.DataFrame()
        md_blocks = [
            format_metrics_markdown(stat_payload, title=f"ABFE vs RBFE ({args.closure.upper()}): {key}")
            for key, stat_payload in comp["stats"].items()
        ]
        markdown = "\n".join(md_blocks) if md_blocks else "# ABFE vs RBFE Comparison\n\nNo overlapping edges/nodes found.\n"
        _write_outputs(
            out_dir,
            args.prefix,
            comp,
            {
                "main": main_csv,
                "edges": pd.DataFrame(comp["edge_comparison"]),
                "nodes": pd.DataFrame(comp["node_comparison"]),
            },
            markdown,
        )
        print(markdown)
        return comp

    if args.compare_arms is not None:
        specs = list(args.compare_arms)
        arm_metrics_frames: list[pd.DataFrame] = []
        md_parts: list[str] = []
        if len(specs) == 1 and "=" not in specs[0]:
            df_arms = pd.read_csv(Path(specs[0]))
            arm_res = compare_arms(df_arms, baseline=args.baseline, metric=args.arm_metric, alpha=args.alpha)
        else:
            arm_panels: dict[str, dict[str, Any]] = {}
            for spec in specs:
                if "=" not in spec:
                    raise ValueError(f"--compare-arms expects LABEL=PATH entries or a single CSV path, got {spec!r}")
                label, raw_path = spec.split("=", 1)
                panel_name = "overall"
                if ":" in label:
                    label, panel_name = label.split(":", 1)
                loaded = load_benchmark_input(Path(raw_path), fmt=args.format, exp_path=args.experimental)
                df_arm = loaded["df"]
                panel_payload: dict[str, Any] = {
                    "y_true": df_arm["y_true"].to_numpy(dtype=float),
                    "y_pred": df_arm["y_pred"].to_numpy(dtype=float),
                    "ids": df_arm["id"].astype(str).tolist(),
                }
                arm_panels.setdefault(label, {})[panel_name] = panel_payload
                if df_arm["y_true"].notna().sum() >= 2:
                    m_res = compute_benchmark_metrics(
                        df_arm["y_true"],
                        df_arm["y_pred"],
                        n_bootstrap=args.n_bootstrap,
                        seed=args.seed,
                        ci=args.ci,
                        mcc_cutoff=args.mcc_cutoff,
                    )
                    arm_metrics_frames.append(metrics_to_dataframe(m_res, label=f"{label}:{panel_name}"))
                    md_parts.append(format_metrics_markdown(m_res, title=f"Arm {label} ({panel_name})"))
            arm_res = compare_arms(arm_panels, baseline=args.baseline, metric=args.arm_metric, alpha=args.alpha)

        md_parts.append(_format_arms_markdown(arm_res))
        markdown = "\n".join(md_parts)
        payload = {"arm_comparison": arm_res}
        comp_df = pd.DataFrame(arm_res["comparisons"])
        main_df = pd.concat(arm_metrics_frames, ignore_index=True) if arm_metrics_frames else comp_df
        _write_outputs(
            out_dir,
            args.prefix,
            payload,
            {"main": main_df, "pairwise": comp_df, "summary": pd.DataFrame(arm_res["summary"])},
            markdown,
        )
        print(markdown)
        return payload

    all_inputs = list(args.inputs) + list(args.input_flags)
    if not all_inputs:
        raise ValueError("Provide at least one input file, --compare-abfe, or --compare-arms")

    frames = []
    summaries: dict[str, Any] = {}
    md_sections = []
    metric_tables = []

    for inp in all_inputs:
        loaded = load_benchmark_input(inp, fmt=args.format, exp_path=args.experimental)
        df = loaded["df"]
        label = inp.stem
        frames.append(df.assign(source=label))

        if loaded["kind"] == "qligfep_edges" and args.closure in ("mle", "sfc"):
            solver = solve_cycle_closure_mle if args.closure == "mle" else solve_cycle_closure_sfc
            anchors = _read_exp_map(args.experimental) if args.experimental else None
            closure_res = solver(df.to_dict(orient="records"), anchors=anchors)
            summaries[f"{label}_closure"] = {
                "method": args.closure,
                "total_chi2": closure_res["total_chi2"],
                "total_dof": closure_res["total_dof"],
                "nodes": closure_res["nodes"],
            }

        m_res = compute_benchmark_metrics(
            df["y_true"],
            df["y_pred"],
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            ci=args.ci,
            mcc_cutoff=args.mcc_cutoff,
        )
        summaries[label] = m_res
        metric_tables.append(metrics_to_dataframe(m_res, label=label))
        md_sections.append(format_metrics_markdown(m_res, title=f"{label} ({loaded['kind']})"))

    if len(all_inputs) > 1:
        pooled = pd.concat(frames, ignore_index=True)
        pooled_res = compute_benchmark_metrics(
            pooled["y_true"],
            pooled["y_pred"],
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            ci=args.ci,
            mcc_cutoff=args.mcc_cutoff,
        )
        summaries["pooled"] = pooled_res
        metric_tables.append(metrics_to_dataframe(pooled_res, label="pooled"))
        md_sections.append(format_metrics_markdown(pooled_res, title="Pooled"))

    combined_csv = pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()
    markdown = "\n".join(md_sections)
    _write_outputs(out_dir, args.prefix, summaries, {"main": combined_csv}, markdown)
    print(markdown)
    return summaries


def main_exe() -> None:
    main()


if __name__ == "__main__":
    main_exe()
