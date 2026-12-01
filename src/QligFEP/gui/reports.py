"""Phase 6 reporting & MD³ publication figure exporter across QligFEP, QresFEP, and QABFE.

Generates:
1. Self-contained offline HTML convergence reports (zero external CDNs, inline MD³ CSS,
   unmodified embedded SVG logo mark, colorblind-safe grades, and embedded SVG charts).
2. MD³ Publication-Figure bundles (white ``#FFFFFF`` canvas, ``Arial`` typography, working
   palette ``#202B3E #0167A8 #028E99 #C13536 #EA6302 #9D4489 #8F9816 #8C97A9`` — never navy/gold).
"""

import csv
import html as _html
import io
import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from QligFEP import __version__

from . import load_theme_css, logo_data_uri, qfep_logo_data_uri

MD3_PUBLICATION_PALETTE = (
    "#202B3E",
    "#0167A8",
    "#028E99",
    "#C13536",
    "#EA6302",
    "#9D4489",
    "#8F9816",
    "#8C97A9",
)
MD3_PUB_BG = "#FFFFFF"
MD3_PUB_INK = "#202B3E"
MD3_PUB_GRID = "#E5E9F0"
MD3_PUB_FONT = "Arial, Helvetica, sans-serif"

_GRADE_META = {
    "GOOD": ("#028E99", "md3-badge-good", "\u2713 Good"),
    "FAIR": ("#EA6302", "md3-badge-fair", "\u25b2 Fair"),
    "BAD": ("#C13536", "md3-badge-bad", "\u2715 Bad"),
    "FAILED": ("#C13536", "md3-badge-bad", "\u2715 Failed"),
    "MISSING": ("#8C97A9", "md3-badge-missing", "\u25cb Missing"),
}


def _fmt_signed(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "\u2014"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "\u2014"
    if math.isnan(num):
        return "\u2014"
    if num < 0:
        return f"\u2212{abs(num):.{decimals}f}"
    if num > 0:
        return f"+{num:.{decimals}f}"
    return f"{0.0:.{decimals}f}"


def _fmt_num(val: Any, decimals: int = 2) -> str:
    if val is None:
        return "\u2014"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "\u2014"
    if math.isnan(num):
        return "\u2014"
    return f"{num:.{decimals}f}"


def _norm_grade(raw: Any) -> str:
    text = str(raw or "MISSING").strip().upper()
    if text in _GRADE_META:
        return text
    if text in ("GOOD", "PASS", "OK"):
        return "GOOD"
    if text in ("FAIR", "WARN"):
        return "FAIR"
    if text in ("BAD", "FAIL", "FAILED", "ERROR"):
        return "BAD"
    return "MISSING"


def _grade_badge_html(grade: str, label_override: Optional[str] = None) -> str:
    norm = _norm_grade(grade)
    _, css_cls, default_lbl = _GRADE_META[norm]
    lbl = _html.escape(label_override or default_lbl)
    return f'<span class="md3-grade-badge {css_cls}">{lbl}</span>'


def _count_grades(grades: Sequence[str]) -> Dict[str, int]:
    counts = {"GOOD": 0, "FAIR": 0, "BAD": 0, "MISSING": 0}
    for g in grades:
        norm = _norm_grade(g)
        if norm == "FAILED":
            norm = "BAD"
        counts[norm] = counts.get(norm, 0) + 1
    return counts


def _svg_horizontal_bar_chart(
    items: Sequence[Tuple[str, float, str]],
    *,
    title: str,
    unit_label: str = "kcal/mol",
    width: int = 680,
) -> str:
    """Render a deterministic zero-JS, zero-CDN inline SVG bar chart for reports."""
    if not items:
        return '<div class="md3-note-rule"><p>No numeric values available for summary chart.</p></div>'

    capped = list(items[:24])
    row_h = 26
    pad_top = 40
    pad_bottom = 26
    pad_left = 155
    pad_right = 75
    height = pad_top + len(capped) * row_h + pad_bottom
    plot_w = width - pad_left - pad_right

    max_abs = max(abs(v) for _, v, _ in capped) or 1.0
    has_neg = any(v < 0 for _, v, _ in capped)
    has_pos = any(v > 0 for _, v, _ in capped)
    if has_neg and has_pos:
        zero_x = pad_left + plot_w * 0.5
        scale = (plot_w * 0.48) / max_abs
    elif has_neg:
        zero_x = pad_left + plot_w
        scale = (plot_w * 0.94) / max_abs
    else:
        zero_x = pad_left
        scale = (plot_w * 0.94) / max_abs

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" style="max-width:{width}px;font-family:Arial,Helvetica,sans-serif;" '
        f'role="img" aria-label="{_html.escape(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF" rx="4"/>',
        f'<text x="{pad_left}" y="22" font-size="13" font-weight="700" fill="#202B3E">{_html.escape(title)} ({_html.escape(unit_label)})</text>',
        f'<line x1="{zero_x:.1f}" y1="{pad_top - 6}" x2="{zero_x:.1f}" y2="{height - pad_bottom}" stroke="#202B3E" stroke-width="1"/>',
    ]

    for idx, (label, value, grade) in enumerate(capped):
        cy = pad_top + idx * row_h
        bar_y = cy + 4
        bar_h = 16
        color = _GRADE_META[_norm_grade(grade)][0]
        w_px = abs(value) * scale
        bar_x = zero_x if value >= 0 else zero_x - w_px
        safe_lbl = _html.escape(label[:22])
        val_txt = _html.escape(_fmt_signed(value, 2))
        txt_x = (bar_x + w_px + 6) if value >= 0 else (bar_x - 6)
        anchor = "start" if value >= 0 else "end"

        svg_parts.append(
            f'<text x="{pad_left - 8}" y="{cy + 16}" font-size="11" text-anchor="end" fill="#202B3E">{safe_lbl}</text>'
        )
        svg_parts.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y}" width="{max(w_px, 1.5):.1f}" height="{bar_h}" fill="{color}" rx="2"/>'
        )
        svg_parts.append(
            f'<text x="{txt_x:.1f}" y="{cy + 16}" font-size="10.5" text-anchor="{anchor}" fill="#202B3E">{val_txt}</text>'
        )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)


def _render_report_shell(
    *,
    title: str,
    workflow_label: str,
    eyebrow: str,
    theme: str,
    project_root: str,
    kpis_html: str,
    body_html: str,
) -> str:
    if theme not in ("light", "dark"):
        raise ValueError(f"Invalid theme {theme!r}; expected 'light' or 'dark'")

    css_text = load_theme_css()
    logo_uri = logo_data_uri("dark" if theme == "dark" else "blue")
    qfep_uri = qfep_logo_data_uri("lockup-dark" if theme == "dark" else "lockup-light")
    favicon_uri = qfep_logo_data_uri("small")
    generated_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    ramp_divs = "".join(f'<div class="md3-ramp-step-{i}"></div>' for i in range(1, 11))

    return f"""<!DOCTYPE html>
<html lang="en" data-md3-theme="{_html.escape(theme)}">
<head>
<meta charset="utf-8">
<title>{_html.escape(title)}</title>
<link rel="icon" type="image/svg+xml" href="{favicon_uri}">
<style>
{css_text}
.md3-report-table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
.md3-report-table th, .md3-report-table td {{
  padding: 7px 10px; border-bottom: 1px solid var(--md3-hairline); text-align: left;
}}
.md3-report-table td.num, .md3-report-table th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.md3-kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.md3-kpi-val {{ font-family: var(--md3-font-heading); font-weight: 700; font-size: 1.45rem; color: var(--md3-heading); margin: 4px 0; }}
</style>
</head>
<body class="md3-app-shell" data-md3-theme="{_html.escape(theme)}">
  <div class="md3-ramp-strip">{ramp_divs}</div>
  <header class="md3-navbar">
    <div class="md3-brand-block">
      <img src="{qfep_uri}" alt="Q-FEP" class="md3-qfep-lockup">
      <div class="md3-brand-meta">
        <h1 class="md3-product-title">Q-FEP \u00b7 {_html.escape(workflow_label)}</h1>
        <div class="md3-provenance-badge">Q6 \u00b7 QligFEP \u00b7 QresFEP \u00b7 Q-ABFE \u2014 <strong>qusers/Q</strong> | MD\u00b3 Group</div>
      </div>
    </div>
    <div class="md3-navbar-right">
      <div class="md3-logo-slot"><img src="{logo_uri}" alt="MD\u00b3 Group" class="md3-logo-mark"></div>
    </div>
  </header>
  <main class="md3-main-content">
    <div class="md3-eyebrow"><span class="md3-eyebrow-rule"></span><span>{_html.escape(eyebrow)}</span></div>
    <div class="md3-card">
      <h2>{_html.escape(title)}</h2>
      <div class="md3-note-rule">
        <p class="md3-body-text">Project root: <code>{_html.escape(project_root or 'N/A')}</code> \u00b7 Generated: {_html.escape(generated_at)} \u00b7 Q-FEP v{_html.escape(str(__version__))}</p>
      </div>
    </div>
    <div class="md3-kpi-grid">{kpis_html}</div>
    {body_html}
  </main>
  <footer class="md3-footer">
    <span>MD\u00b3 Group \u2014 Mechanistic Drug Design and Discovery \u00b7 University of Copenhagen</span>
    <span>Self-contained Offline HTML Report \u00b7 Zero External CDNs</span>
  </footer>
</body>
</html>
"""


def _write_optional(output_path: Optional[Union[str, Path]], text: str) -> None:
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")


_BENCHMARK_METRIC_ROWS = (
    ("MUE", "MUE (kcal/mol)", 2),
    ("RMSE", "RMSE (kcal/mol)", 2),
    ("MUE_CENTERED", "MUE centered (kcal/mol)", 2),
    ("R2", "R\u00b2", 3),
    ("PEARSON_R", "Pearson r", 3),
    ("KTAU", "Kendall \u03c4", 3),
    ("SPEARMAN", "Spearman \u03c1", 3),
    ("MCC", "MCC", 3),
    ("WITHIN_1KCAL", "\u2264 1 kcal/mol (%)", 1),
    ("WITHIN_2KCAL", "\u2264 2 kcal/mol (%)", 1),
)


def compute_benchmark_metrics_summary(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    mcc_cutoff: float = 0.0,
) -> Dict[str, Any]:
    """Compute 1,000-bootstrap 95% CIs via ``QligFEP.benchmark_metrics`` or fallback."""
    from .components.corr_plot import compute_correlation_kpis

    return compute_correlation_kpis(
        y_true,
        y_pred,
        nbootstrap=n_bootstrap,
        ci=0.95,
        rng_seed=seed,
        mcc_cutoff=mcc_cutoff,
    )


def _render_benchmark_metrics_card(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    *,
    heading: str = "Benchmark Statistics (1,000-Bootstrap 95% CI)",
) -> str:
    """Return an HTML card summarizing benchmark metrics with 95% CIs, or ``""`` if N < 2."""
    kpis = compute_benchmark_metrics_summary(y_true, y_pred)
    n = int(kpis.get("n") or 0)
    if n < 2:
        return ""
    rows_html: List[str] = []
    for key, label, dec in _BENCHMARK_METRIC_ROWS:
        entry = kpis.get(key) or {}
        mle = entry.get("mle")
        lo = entry.get("low")
        hi = entry.get("high")
        if mle is None:
            val_str = "\u2014"
            ci_str = "\u2014"
        else:
            val_str = _fmt_num(mle, dec)
            ci_str = f"[{_fmt_num(lo, dec)}, {_fmt_num(hi, dec)}]" if lo is not None and hi is not None else "\u2014"
        rows_html.append(
            "<tr>"
            f"<td>{_html.escape(label)}</td>"
            f'<td class="num">{_html.escape(val_str)}</td>'
            f'<td class="num">{_html.escape(ci_str)}</td>'
            "</tr>"
        )
    return (
        f'<div class="md3-card"><h3>{_html.escape(heading)} (N = {n})</h3>'
        '<table class="md3-report-table"><thead><tr>'
        '<th>Metric</th><th class="num">Point Estimate</th><th class="num">95% CI</th>'
        "</tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )


def _extract_workflow_pairs(
    workflow: str,
    project_data: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], List[float], List[float]]:
    """Extract standardized ``(rows, y_true, y_pred)`` pairs for CSV/HTML benchmark reporting."""
    wf = str(workflow).strip().lower()
    rows: List[Dict[str, Any]] = []
    yt: List[float] = []
    yp: List[float] = []
    if wf == "qligfep":
        for e in project_data.get("edges") or []:
            if e.get("active") is False:
                continue
            pred = e.get("ddg_ccc") if e.get("ddg_ccc") is not None else e.get("ddg_bar")
            exp = e.get("ddg_exp")
            sem = e.get("ddg_ccc_sem") if e.get("ddg_ccc") is not None else e.get("ddg_bar_sem")
            rows.append(
                {
                    "id": str(e.get("edge_id") or f"{e.get('from', '')}->{e.get('to', '')}"),
                    "calc_kcal": pred,
                    "sem_kcal": sem,
                    "exp_kcal": exp,
                    "grade": e.get("grade", ""),
                }
            )
            if pred is not None and exp is not None and math.isfinite(float(pred)) and math.isfinite(float(exp)):
                yt.append(float(exp))
                yp.append(float(pred))
    elif wf == "qresfep":
        for r in project_data.get("triage_rows") or project_data.get("triage") or project_data.get("mutations") or []:
            pred = r.get("ddg")
            exp = r.get("exp_ddg")
            rows.append(
                {
                    "id": str(r.get("mutation", "")),
                    "calc_kcal": pred,
                    "sem_kcal": r.get("ddg_sem"),
                    "exp_kcal": exp,
                    "grade": r.get("status") or r.get("grade") or "",
                }
            )
            if pred is not None and exp is not None and math.isfinite(float(pred)) and math.isfinite(float(exp)):
                yt.append(float(exp))
                yp.append(float(pred))
    elif wf in ("qabfe", "qabfe_batch"):
        for t in project_data.get("targets") or []:
            pred = t.get("dg_calc_kcal")
            exp = t.get("dg_exp_kcal")
            rows.append(
                {
                    "id": str(t.get("name", "")),
                    "calc_kcal": pred,
                    "sem_kcal": t.get("sem_kcal"),
                    "exp_kcal": exp,
                    "grade": t.get("grade", ""),
                }
            )
            if pred is not None and exp is not None and math.isfinite(float(pred)) and math.isfinite(float(exp)):
                yt.append(float(exp))
                yp.append(float(pred))
    return rows, yt, yp


def export_benchmark_csv(
    workflow: str,
    project_data: Mapping[str, Any],
    *,
    output_path: Optional[Union[str, Path]] = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> str:
    """Export per-entry predictions + 1,000-bootstrap benchmark summary CSV across all 3 workflows."""
    rows, yt, yp = _extract_workflow_pairs(workflow, project_data)
    kpis = compute_benchmark_metrics_summary(yt, yp, n_bootstrap=n_bootstrap, seed=seed)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["section", "id_or_metric", "calc_or_mle", "sem_or_ci_low", "exp_or_ci_high", "grade_or_n"])
    for r in rows:
        writer.writerow(
            [
                "item",
                r["id"],
                "" if r["calc_kcal"] is None else f"{float(r['calc_kcal']):.4f}",
                "" if r["sem_kcal"] is None else f"{float(r['sem_kcal']):.4f}",
                "" if r["exp_kcal"] is None else f"{float(r['exp_kcal']):.4f}",
                r["grade"],
            ]
        )
    for key, label, dec in _BENCHMARK_METRIC_ROWS:
        entry = kpis.get(key) or {}
        mle = entry.get("mle")
        lo = entry.get("low")
        hi = entry.get("high")
        writer.writerow(
            [
                "metric",
                key,
                "" if mle is None else f"{float(mle):.{dec}f}",
                "" if lo is None else f"{float(lo):.{dec}f}",
                "" if hi is None else f"{float(hi):.{dec}f}",
                str(kpis.get("n", 0)),
            ]
        )
    csv_text = buf.getvalue()
    _write_optional(output_path, csv_text)
    return csv_text


def generate_qligfep_report(
    project_data: Mapping[str, Any],
    *,
    title: str = "QligFEP Convergence & Cycle-Closure Report",
    theme: str = "light",
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a self-contained offline HTML report for a QligFEP project payload."""
    edges = list(project_data.get("edges") or [])
    cycles = list(project_data.get("cycles") or [])
    counts = _count_grades([str(e.get("grade", "MISSING")) for e in edges])

    kpis = "".join(
        [
            f'<div class="md3-card"><div class="md3-caption">Edges</div><div class="md3-kpi-val">{len(edges)}</div></div>',
            f'<div class="md3-card"><div class="md3-caption">Basis Cycles</div><div class="md3-kpi-val">{len(cycles)}</div></div>',
            f'<div class="md3-card"><div class="md3-caption">Good / Fair</div><div class="md3-kpi-val">{counts["GOOD"]} / {counts["FAIR"]}</div></div>',
            f'<div class="md3-card"><div class="md3-caption">Bad / Missing</div><div class="md3-kpi-val">{counts["BAD"]} / {counts["MISSING"]}</div></div>',
        ]
    )

    chart_items = [
        (
            f"{e.get('from', '')}\u2192{e.get('to', '')}",
            float(e["ddg_ccc"]) if e.get("ddg_ccc") is not None else float(e["ddg_bar"]),
            str(e.get("grade", "MISSING")),
        )
        for e in edges
        if (e.get("ddg_ccc") is not None or e.get("ddg_bar") is not None)
    ]
    svg_chart = _svg_horizontal_bar_chart(
        chart_items,
        title="Perturbation Edge \u0394\u0394G Summary",
        unit_label="kcal/mol",
    )

    rows_html = []
    for e in edges:
        ddg_bar = f"{_fmt_signed(e.get('ddg_bar'))} \u00b1 {_fmt_num(e.get('ddg_bar_sem'))}"
        ddg_ccc = f"{_fmt_signed(e.get('ddg_ccc'))} \u00b1 {_fmt_num(e.get('ddg_ccc_sem'))}"
        w_reps = f"{e.get('water_n_valid', 0)}/{e.get('water_n_expected', 0)}"
        p_reps = f"{e.get('protein_n_valid', 0)}/{e.get('protein_n_expected', 0)}"
        hyst = _fmt_num(e.get("max_hysteresis"))
        w_ccc = _fmt_num(e.get("worst_ccc"))
        badge = _grade_badge_html(str(e.get("grade", "MISSING")))
        rows_html.append(
            "<tr>"
            f"<td><strong>{_html.escape(str(e.get('from', '')))} \u2192 {_html.escape(str(e.get('to', '')))}</strong></td>"
            f'<td class="num md3-greek">{_html.escape(ddg_bar)}</td>'
            f'<td class="num md3-greek">{_html.escape(ddg_ccc)}</td>'
            f'<td class="num">{_html.escape(w_reps)}</td>'
            f'<td class="num">{_html.escape(p_reps)}</td>'
            f'<td class="num">{_html.escape(hyst)}</td>'
            f'<td class="num">{_html.escape(w_ccc)}</td>'
            f"<td>{badge}</td>"
            "</tr>"
        )

    table_html = (
        '<div class="md3-card"><h3>Edge Convergence Triage</h3>'
        '<table class="md3-report-table"><thead><tr>'
        '<th>Edge</th><th class="num md3-greek">\u0394\u0394G (BAR \u00b1 SEM)</th>'
        '<th class="num md3-greek">\u0394\u0394G (CCC \u00b1 SEM)</th>'
        '<th class="num">Water</th><th class="num">Protein</th>'
        '<th class="num">Max Hyst.</th><th class="num">Worst CCC</th><th>Status</th>'
        "</tr></thead><tbody>"
        + ("".join(rows_html) or '<tr><td colspan="8">No edges present.</td></tr>')
        + "</tbody></table></div>"
    )
    chart_card = f'<div class="md3-card"><h3>Calculated \u0394\u0394G Overview</h3>{svg_chart}</div>'
    _, yt_pairs, yp_pairs = _extract_workflow_pairs("qligfep", project_data)
    bench_card = _render_benchmark_metrics_card(yt_pairs, yp_pairs)

    html_doc = _render_report_shell(
        title=title,
        workflow_label="QligFEP",
        eyebrow="Ligand RBFE Convergence Triage",
        theme=theme,
        project_root=str(project_data.get("project_root", "")),
        kpis_html=kpis,
        body_html=bench_card + chart_card + table_html,
    )
    _write_optional(output_path, html_doc)
    return html_doc


def generate_qresfep_report(
    project_data: Mapping[str, Any],
    *,
    title: str = "QresFEP Protein Mutation Convergence Report",
    theme: str = "light",
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a self-contained offline HTML report for a QresFEP project payload."""
    rows = list(project_data.get("triage") or project_data.get("mutations") or [])
    counts = _count_grades([str(r.get("status") or r.get("grade") or "MISSING") for r in rows])

    kpis = "".join(
        [
            f'<div class="md3-card"><div class="md3-caption">Mutations</div><div class="md3-kpi-val">{len(rows)}</div></div>',
            f'<div class="md3-card"><div class="md3-caption">Good / Fair</div><div class="md3-kpi-val">{counts["GOOD"]} / {counts["FAIR"]}</div></div>',
            f'<div class="md3-card"><div class="md3-caption">Bad / Missing</div><div class="md3-kpi-val">{counts["BAD"]} / {counts["MISSING"]}</div></div>',
        ]
    )

    chart_items = [
        (
            str(r.get("mutation", "")),
            float(r["ddg"]),
            str(r.get("status") or r.get("grade") or "MISSING"),
        )
        for r in rows
        if r.get("ddg") is not None
    ]
    svg_chart = _svg_horizontal_bar_chart(
        chart_items,
        title="Mutation \u0394\u0394G Summary",
        unit_label="kcal/mol",
    )

    rows_html = []
    for r in rows:
        ddg = f"{_fmt_signed(r.get('ddg'))} \u00b1 {_fmt_num(r.get('ddg_sem'))}" if r.get("ddg") is not None else "\u2014"
        exp_val = _fmt_signed(r.get("exp_ddg"))
        hyst = _fmt_num(r.get("max_hysteresis"))
        badge = _grade_badge_html(str(r.get("status") or r.get("grade") or "MISSING"))
        rows_html.append(
            "<tr>"
            f"<td><strong>{_html.escape(str(r.get('mutation', '')))}</strong></td>"
            f'<td class="num md3-greek">{_html.escape(ddg)}</td>'
            f'<td class="num md3-greek">{_html.escape(exp_val)}</td>'
            f'<td class="num">{_html.escape(str(r.get("protein_fep1_str", "0/0")))}</td>'
            f'<td class="num">{_html.escape(str(r.get("protein_fep2_str", "0/0")))}</td>'
            f'<td class="num">{_html.escape(str(r.get("tripeptide_fep1_str", "0/0")))}</td>'
            f'<td class="num">{_html.escape(str(r.get("tripeptide_fep2_str", "0/0")))}</td>'
            f'<td class="num">{_html.escape(hyst)}</td>'
            f"<td>{badge}</td>"
            "</tr>"
        )

    table_html = (
        '<div class="md3-card"><h3>Mutation Stage Convergence</h3>'
        '<table class="md3-report-table"><thead><tr>'
        '<th>Mutation</th><th class="num md3-greek">\u0394\u0394G (BAR \u00b1 SEM)</th>'
        '<th class="num md3-greek">Exp \u0394\u0394G</th>'
        '<th class="num">Prot FEP1</th><th class="num">Prot FEP2</th>'
        '<th class="num">Trip FEP1</th><th class="num">Trip FEP2</th>'
        '<th class="num">Max Hyst.</th><th>Status</th>'
        "</tr></thead><tbody>"
        + ("".join(rows_html) or '<tr><td colspan="9">No mutations present.</td></tr>')
        + "</tbody></table></div>"
    )
    chart_card = f'<div class="md3-card"><h3>Mutation \u0394\u0394G Profile</h3>{svg_chart}</div>'
    _, yt_pairs, yp_pairs = _extract_workflow_pairs("qresfep", project_data)
    bench_card = _render_benchmark_metrics_card(yt_pairs, yp_pairs)

    html_doc = _render_report_shell(
        title=title,
        workflow_label="QresFEP",
        eyebrow="Residue Mutation FEP Diagnostics",
        theme=theme,
        project_root=str(project_data.get("project_root", "")),
        kpis_html=kpis,
        body_html=bench_card + chart_card + table_html,
    )
    _write_optional(output_path, html_doc)
    return html_doc


def generate_qabfe_report(
    project_data: Mapping[str, Any],
    *,
    title: str = "Q-ABFE Thermodynamic Cycle & Diagnostics Report",
    theme: str = "light",
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Render a self-contained offline HTML report for a QABFE single or batch payload."""
    is_batch = bool(project_data.get("targets")) and not project_data.get("components")
    if is_batch:
        targets = list(project_data.get("targets") or [])
        counts = _count_grades([str(t.get("grade", "MISSING")) for t in targets])
        kpis = "".join(
            [
                f'<div class="md3-card"><div class="md3-caption">Batch Ligands</div><div class="md3-kpi-val">{len(targets)}</div></div>',
                f'<div class="md3-card"><div class="md3-caption">Good / Fair</div><div class="md3-kpi-val">{counts["GOOD"]} / {counts["FAIR"]}</div></div>',
                f'<div class="md3-card"><div class="md3-caption">Bad / Missing</div><div class="md3-kpi-val">{counts["BAD"]} / {counts["MISSING"]}</div></div>',
            ]
        )
        chart_items = [
            (str(t.get("name", "")), float(t["dg_calc_kcal"]), str(t.get("grade", "MISSING")))
            for t in targets
            if t.get("dg_calc_kcal") is not None
        ]
        svg_chart = _svg_horizontal_bar_chart(
            chart_items,
            title="Batch \u0394G_bind\u00b0 Estimates",
            unit_label="kcal/mol",
        )
        rows_html = []
        for t in targets:
            badge = _grade_badge_html(str(t.get("grade", "MISSING")))
            rows_html.append(
                "<tr>"
                f"<td><strong>{_html.escape(str(t.get('name', '')))}</strong></td>"
                f"<td>{_html.escape(str(t.get('protocol', 'eq')))} / {_html.escape(str(t.get('mode', 'abfe')))}</td>"
                f'<td class="num md3-greek">{_html.escape(_fmt_signed(t.get("dg_calc_kcal"), 3))}</td>'
                f'<td class="num">{_html.escape(_fmt_num(t.get("sem_kcal"), 3))}</td>'
                f'<td class="num md3-greek">{_html.escape(_fmt_signed(t.get("dg_exp_kcal"), 3))}</td>'
                f'<td class="num">{t.get("n_stages_present", 0)}/{t.get("n_stages_expected", 0)}</td>'
                f"<td>{badge}</td>"
                "</tr>"
            )
        _, yt_pairs, yp_pairs = _extract_workflow_pairs("qabfe_batch", project_data)
        bench_card = _render_benchmark_metrics_card(yt_pairs, yp_pairs)
        body_html = (
            bench_card
            + f'<div class="md3-card"><h3>Batch \u0394G Summary</h3>{svg_chart}</div>'
            + '<div class="md3-card"><h3>Batch Ligand Table</h3>'
            '<table class="md3-report-table"><thead><tr>'
            '<th>Ligand</th><th>Protocol</th><th class="num md3-greek">\u0394G_calc</th>'
            '<th class="num">SEM</th><th class="num md3-greek">\u0394G_exp</th>'
            '<th class="num">Stages</th><th>QC</th></tr></thead><tbody>'
            + "".join(rows_html)
            + "</tbody></table></div>"
        )
        root_dir = str(project_data.get("batch_root") or project_data.get("project_root") or "")
    else:
        summary = project_data.get("summary") or {}
        components = list(project_data.get("components") or [])
        dg_val = summary.get("dg_bind_kcal") if summary.get("dg_bind_kcal") is not None else summary.get("dg_hyd_kcal")
        sem_val = summary.get("sem_kcal")
        overall_grade = str(project_data.get("grade") or summary.get("grade") or ("GOOD" if dg_val is not None else "MISSING"))
        kpis = "".join(
            [
                f'<div class="md3-card"><div class="md3-caption md3-greek">Total \u0394G</div><div class="md3-kpi-val md3-greek">{_html.escape(_fmt_signed(dg_val, 3))}</div></div>',
                f'<div class="md3-card"><div class="md3-caption">Cycle SEM</div><div class="md3-kpi-val">{_html.escape(_fmt_num(sem_val, 3))}</div></div>',
                f'<div class="md3-card"><div class="md3-caption">Components</div><div class="md3-kpi-val">{len(components)}</div></div>',
                f'<div class="md3-card"><div class="md3-caption">Overall QC</div><div style="margin-top:8px;">{_grade_badge_html(overall_grade)}</div></div>',
            ]
        )
        chart_items = [
            (
                str(c.get("component") or c.get("cycle_label") or ""),
                float(c["signed_dg_kcal"]),
                str(c.get("grade", "GOOD")),
            )
            for c in components
            if c.get("signed_dg_kcal") is not None
        ]
        svg_chart = _svg_horizontal_bar_chart(
            chart_items,
            title="Thermodynamic Cycle Component Contributions",
            unit_label="kcal/mol",
        )
        rows_html = []
        for c in components:
            ov = c.get("min_adjacent_overlap")
            badge = _grade_badge_html(str(c.get("grade", "GOOD")), str(c.get("qc_badge") or "") or None)
            rows_html.append(
                "<tr>"
                f"<td><code>{_html.escape(str(c.get('component', '')))}</code></td>"
                f'<td class="md3-greek">{_html.escape(str(c.get("cycle_label", "")))}</td>'
                f'<td class="num md3-greek">{_html.escape(_fmt_signed(c.get("signed_dg_kcal"), 3))}</td>'
                f'<td class="num">{_html.escape(_fmt_num(c.get("sem_kcal"), 3))}</td>'
                f'<td class="num">{_html.escape(_fmt_num(ov, 4))}</td>'
                f"<td>{badge}</td>"
                "</tr>"
            )
        body_html = (
            f'<div class="md3-card"><h3>Cycle Breakdown</h3>{svg_chart}</div>'
            '<div class="md3-card"><h3>Thermodynamic Cycle Components</h3>'
            '<table class="md3-report-table"><thead><tr>'
            '<th>Component</th><th>Cycle Term</th><th class="num md3-greek">Signed \u0394G</th>'
            '<th class="num">SEM</th><th class="num">Min O_adj</th><th>QC</th></tr></thead><tbody>'
            + ("".join(rows_html) or '<tr><td colspan="6">No cycle components parsed yet.</td></tr>')
            + "</tbody></table></div>"
        )
        root_dir = str(project_data.get("run_dir") or project_data.get("project_root") or "")

    html_doc = _render_report_shell(
        title=title,
        workflow_label="Q-ABFE",
        eyebrow="Absolute Binding & Hydration Free Energy",
        theme=theme,
        project_root=root_dir,
        kpis_html=kpis,
        body_html=body_html,
    )
    _write_optional(output_path, html_doc)
    return html_doc


def generate_convergence_report(
    workflow: str,
    project_data: Mapping[str, Any],
    *,
    title: Optional[str] = None,
    theme: str = "light",
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Dispatch offline HTML convergence report generation for ``qligfep``, ``qresfep``, or ``qabfe``."""
    wf = str(workflow).strip().lower()
    if wf == "qligfep":
        return generate_qligfep_report(
            project_data,
            title=title or "QligFEP Convergence & Cycle-Closure Report",
            theme=theme,
            output_path=output_path,
        )
    if wf == "qresfep":
        return generate_qresfep_report(
            project_data,
            title=title or "QresFEP Protein Mutation Convergence Report",
            theme=theme,
            output_path=output_path,
        )
    if wf in ("qabfe", "qabfe_batch"):
        return generate_qabfe_report(
            project_data,
            title=title or "Q-ABFE Thermodynamic Cycle & Diagnostics Report",
            theme=theme,
            output_path=output_path,
        )
    raise ValueError(f"Unsupported report workflow {workflow!r}; expected qligfep, qresfep, or qabfe")


def _figure_to_dict(fig: Any) -> Dict[str, Any]:
    if isinstance(fig, dict):
        return deepcopy(fig)
    if hasattr(fig, "to_plotly_json"):
        return deepcopy(fig.to_plotly_json())
    if hasattr(fig, "to_dict"):
        return deepcopy(fig.to_dict())
    raise TypeError(f"Expected Plotly Figure or dict, got {type(fig).__name__}")


def _remap_non_pub_color(color: Any, idx: int) -> str:
    fallback = MD3_PUBLICATION_PALETTE[idx % len(MD3_PUBLICATION_PALETTE)]
    if not isinstance(color, str) or not color.strip():
        return fallback
    upper = color.strip().upper()
    # Never carry dark-theme navy canvas or gold accents into publication figures
    if upper in ("#0B1A33", "#112A52", "#13305C", "#071226", "#D4AF5A", "#E9CF8A", "#F3EEDF"):
        return fallback
    return color


def style_publication_figure(
    fig: Any,
    *,
    font_size: int = 10,
    width: int = 720,
    height: int = 540,
) -> Dict[str, Any]:
    """Restyle a Plotly figure or spec per the MD³ Publication Figure Guide.

    Enforces ``#FFFFFF`` white background, ``Arial`` typography, dark ink ``#202B3E``,
    and the MD³ publication working palette (never navy/gold).
    """
    spec = _figure_to_dict(fig)
    layout = spec.setdefault("layout", {})
    layout["paper_bgcolor"] = MD3_PUB_BG
    layout["plot_bgcolor"] = MD3_PUB_BG
    layout["width"] = width
    layout["height"] = height
    layout["font"] = {
        "family": MD3_PUB_FONT,
        "size": int(font_size),
        "color": MD3_PUB_INK,
    }
    if isinstance(layout.get("title"), dict):
        layout["title"].setdefault("font", {})
        layout["title"]["font"] = {"family": MD3_PUB_FONT, "size": int(font_size) + 2, "color": MD3_PUB_INK}

    for axis_key in ("xaxis", "yaxis", "xaxis2", "yaxis2"):
        if axis_key in layout or axis_key in ("xaxis", "yaxis"):
            ax = layout.setdefault(axis_key, {})
            ax["showline"] = True
            ax["linecolor"] = MD3_PUB_INK
            ax["gridcolor"] = MD3_PUB_GRID
            ax["zerolinecolor"] = MD3_PUB_INK
            ax["tickfont"] = {"family": MD3_PUB_FONT, "size": max(int(font_size) - 1, 6), "color": MD3_PUB_INK}

    data = spec.get("data") or []
    for idx, trace in enumerate(data):
        if not isinstance(trace, dict):
            continue
        if isinstance(trace.get("marker"), dict):
            col = trace["marker"].get("color")
            if isinstance(col, str):
                trace["marker"]["color"] = _remap_non_pub_color(col, idx)
        if isinstance(trace.get("line"), dict):
            trace["line"]["color"] = _remap_non_pub_color(trace["line"].get("color"), idx)
    return spec


def _plotly_dict_to_vector_svg(spec: Mapping[str, Any], *, name: str) -> str:
    """Render a clean pure-Python MD³ publication SVG from a restyled Plotly figure dict."""
    layout = spec.get("layout") or {}
    width = int(layout.get("width") or 720)
    height = int(layout.get("height") or 540)
    raw_title = layout.get("title")
    title_txt = raw_title.get("text", name) if isinstance(raw_title, dict) else str(raw_title or name)

    pad_l, pad_r, pad_t, pad_b = 70, 30, 50, 55
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xs: List[float] = []
    ys: List[float] = []
    traces = spec.get("data") or []
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        for x_val, y_val in zip(tr.get("x") or [], tr.get("y") or []):
            if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
                if math.isfinite(x_val) and math.isfinite(y_val):
                    xs.append(float(x_val))
                    ys.append(float(y_val))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="font-family:Arial,Helvetica,sans-serif;" role="img" aria-label="{_html.escape(title_txt)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="{pad_l}" y="28" font-size="14" font-weight="700" fill="{MD3_PUB_INK}">{_html.escape(title_txt)}</text>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="{MD3_PUB_INK}" stroke-width="1"/>',
    ]

    if xs and ys:
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        if xmax == xmin:
            xmin -= 1.0
            xmax += 1.0
        if ymax == ymin:
            ymin -= 1.0
            ymax += 1.0

        def _tx(v: float) -> float:
            return pad_l + ((v - xmin) / (xmax - xmin)) * pw

        def _ty(v: float) -> float:
            return pad_t + ph - ((v - ymin) / (ymax - ymin)) * ph

        for idx, tr in enumerate(traces):
            if not isinstance(tr, dict):
                continue
            pts: List[Tuple[float, float]] = []
            for x_val, y_val in zip(tr.get("x") or [], tr.get("y") or []):
                if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
                    if math.isfinite(x_val) and math.isfinite(y_val):
                        pts.append((_tx(float(x_val)), _ty(float(y_val))))
            if not pts:
                continue
            color = MD3_PUBLICATION_PALETTE[idx % len(MD3_PUBLICATION_PALETTE)]
            if isinstance(tr.get("marker"), dict) and isinstance(tr["marker"].get("color"), str):
                color = tr["marker"]["color"]
            elif isinstance(tr.get("line"), dict) and isinstance(tr["line"].get("color"), str):
                color = tr["line"]["color"]

            mode = str(tr.get("mode") or "")
            if "lines" in mode or tr.get("type") == "scatter" and len(pts) > 1 and "markers" not in mode:
                d_str = " ".join(
                    ("M" if i == 0 else "L") + f"{px:.1f},{py:.1f}"
                    for i, (px, py) in enumerate(pts)
                )
                parts.append(f'<path d="{d_str}" fill="none" stroke="{color}" stroke-width="1.8"/>')
            if "markers" in mode or len(pts) == 1:
                for px, py in pts[:250]:
                    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}"/>')

        parts.append(
            f'<text x="{pad_l}" y="{height - 16}" font-size="10" fill="{MD3_PUB_INK}">x: [{xmin:.2f}, {xmax:.2f}] | y: [{ymin:.2f}, {ymax:.2f}]</text>'
        )
    else:
        parts.append(
            f'<text x="{pad_l + 16}" y="{pad_t + 36}" font-size="11" fill="{MD3_PUB_INK}">Categorical / summary figure ({len(traces)} trace(s))</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def export_publication_figure_bundle(
    figures: Mapping[str, Any],
    output_dir: Union[str, Path],
    *,
    formats: Sequence[str] = ("svg", "json"),
    dpi_scale: int = 4,
    font_size: int = 10,
) -> Dict[str, Any]:
    """Restyle and export a named dictionary of Plotly figures into an MD³ publication bundle."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, List[str]] = {}
    warnings_list: List[str] = []

    for raw_name, fig in figures.items():
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(raw_name)).strip("_") or "figure"
        pub_spec = style_publication_figure(fig, font_size=font_size)
        written: List[str] = []

        for fmt in formats:
            fmt_l = str(fmt).lower().lstrip(".")
            target = out_root / f"{safe_name}.{fmt_l}"
            if fmt_l == "json":
                target.write_text(json.dumps(pub_spec, indent=2, default=str), encoding="utf-8")
                written.append(str(target))
            elif fmt_l == "svg":
                svg_bytes = None
                if hasattr(fig, "to_image"):
                    try:
                        import plotly.graph_objects as go

                        svg_bytes = go.Figure(pub_spec).to_image(format="svg")
                    except Exception:
                        svg_bytes = None
                if svg_bytes is not None:
                    target.write_bytes(svg_bytes)
                else:
                    target.write_text(_plotly_dict_to_vector_svg(pub_spec, name=safe_name), encoding="utf-8")
                written.append(str(target))
            elif fmt_l == "png":
                if hasattr(fig, "to_image"):
                    try:
                        import plotly.graph_objects as go

                        png_bytes = go.Figure(pub_spec).to_image(format="png", scale=int(dpi_scale))
                        target.write_bytes(png_bytes)
                        written.append(str(target))
                    except Exception as exc:
                        warnings_list.append(f"PNG export skipped for {safe_name} (kaleido unavailable): {exc}")
                else:
                    warnings_list.append(f"PNG export skipped for {safe_name}: dict figure without kaleido Figure")
            elif fmt_l == "html":
                svg_inline = _plotly_dict_to_vector_svg(pub_spec, name=safe_name)
                target.write_text(
                    "<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
                    f"<title>{_html.escape(safe_name)}</title></head>"
                    "<body style=\"background:#FFFFFF;color:#202B3E;font-family:Arial,Helvetica,sans-serif;\">"
                    f"{svg_inline}</body></html>",
                    encoding="utf-8",
                )
                written.append(str(target))

        exported[safe_name] = written

    manifest = {
        "schema_version": "1",
        "palette": list(MD3_PUBLICATION_PALETTE),
        "background": MD3_PUB_BG,
        "font": MD3_PUB_FONT,
        "formats": list(formats),
        "dpi_scale": int(dpi_scale),
        "files": exported,
        "warnings": warnings_list,
    }
    manifest_path = out_root / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "output_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "files": exported,
        "warnings": warnings_list,
        "palette": list(MD3_PUBLICATION_PALETTE),
    }


def export_workflow_publication_bundle(
    workflow: str,
    project_data: Mapping[str, Any],
    output_dir: Union[str, Path],
    *,
    formats: Sequence[str] = ("svg", "json"),
    dpi_scale: int = 4,
) -> Dict[str, Any]:
    """Build workflow-specific figures for ``qligfep``, ``qresfep``, or ``qabfe`` and export bundle."""
    wf = str(workflow).strip().lower()
    figures: Dict[str, Any] = {}

    if wf == "qligfep":
        from .components.corr_plot import build_correlation_figure

        norm_nodes = []
        for n in project_data.get("nodes") or []:
            nd = dict(n)
            nd.setdefault("node_id", nd.get("id", ""))
            if nd.get("dg_exp") is None and nd.get("exp_dg") is not None:
                nd["dg_exp"] = nd["exp_dg"]
            if nd.get("dg_sem") is None and nd.get("dg_ccc_sem") is not None:
                nd["dg_sem"] = nd["dg_ccc_sem"]
            norm_nodes.append(nd)
        norm_edges = []
        for e in project_data.get("edges") or []:
            ed = dict(e)
            ed.setdefault("edge_id", f"FEP_{ed.get('from', '')}_{ed.get('to', '')}")
            norm_edges.append(ed)
        norm_payload = dict(project_data)
        norm_payload["nodes"] = norm_nodes
        norm_payload["edges"] = norm_edges

        ddg_fig, _ = build_correlation_figure(
            norm_payload,
            kind="ddg",
            estimator="BAR",
            theme="light",
        )
        dg_fig, _ = build_correlation_figure(
            norm_payload,
            kind="dg",
            estimator="CCC-BAR",
            theme="light",
        )
        figures["ddg_correlation"] = ddg_fig
        figures["dg_correlation"] = dg_fig
    elif wf == "qresfep":
        from .services.qresfep_service import build_ddg_bar_figure, build_exp_scatter_figure

        triage = list(project_data.get("triage") or project_data.get("mutations") or [])
        figures["qresfep_ddg_bar"] = build_ddg_bar_figure(triage, theme="light")
        figures["qresfep_exp_corr"] = build_exp_scatter_figure(triage, theme="light")
    elif wf in ("qabfe", "qabfe_batch"):
        from .services.qabfe_service import (
            build_batch_correlation_figure,
            build_cycle_waterfall_figure,
        )

        if project_data.get("targets") and not project_data.get("components"):
            figures["qabfe_batch_correlation"] = build_batch_correlation_figure(project_data, theme="light")
        else:
            figures["qabfe_cycle_waterfall"] = build_cycle_waterfall_figure(project_data, theme="light")
    else:
        raise ValueError(f"Unsupported workflow {workflow!r}; expected qligfep, qresfep, or qabfe")

    return export_publication_figure_bundle(
        figures,
        output_dir,
        formats=formats,
        dpi_scale=dpi_scale,
    )


__all__ = [
    "MD3_PUBLICATION_PALETTE",
    "MD3_PUB_BG",
    "MD3_PUB_FONT",
    "MD3_PUB_INK",
    "compute_benchmark_metrics_summary",
    "export_benchmark_csv",
    "export_publication_figure_bundle",
    "export_workflow_publication_bundle",
    "generate_convergence_report",
    "generate_qabfe_report",
    "generate_qligfep_report",
    "generate_qresfep_report",
    "style_publication_figure",
]
