"""Tests for Phase 6 offline HTML convergence reports, publication bundles, and docs."""

import json
import re
from pathlib import Path

import pytest

from QligFEP.gui import services as gui_services
from QligFEP.gui.reports import (
    MD3_PUBLICATION_PALETTE,
    export_publication_figure_bundle,
    export_workflow_publication_bundle,
    generate_convergence_report,
    generate_qabfe_report,
    generate_qligfep_report,
    generate_qresfep_report,
    style_publication_figure,
)
from QligFEP.gui.tabs import default_tab_registry


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _assert_no_external_urls(html_doc: str) -> None:
    stripped = html_doc.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "http://" not in stripped.lower()
    assert "https://" not in stripped.lower()
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html_doc, re.IGNORECASE)


def _assert_offline_md3_html(html_doc: str, *, theme: str = "light") -> None:
    assert html_doc.lstrip().startswith("<!DOCTYPE html>")
    assert f'data-md3-theme="{theme}"' in html_doc
    _assert_no_external_urls(html_doc)
    assert "MD\u00b3 Group" in html_doc
    assert "MD3" not in html_doc
    assert "MDcubed" not in html_doc
    assert "data:image/svg+xml;base64," in html_doc
    assert "qusers/Q" in html_doc
    assert "<svg " in html_doc


class TestOfflineConvergenceReports:
    """Self-contained offline HTML reports across QligFEP, QresFEP, and QABFE."""

    def test_qligfep_report_light_and_dark(self, tmp_path):
        payload = {
            "project_root": "/tmp/qlig_proj",
            "nodes": [
                {"id": "L1", "dg_ccc": -8.4, "dg_ccc_sem": 0.2, "exp_dg": -8.1},
                {"id": "L2", "dg_ccc": -9.6, "dg_ccc_sem": 0.3, "exp_dg": -9.3},
            ],
            "edges": [
                {
                    "edge_id": "FEP_L1_L2",
                    "from": "L1",
                    "to": "L2",
                    "ddg_bar": -1.25,
                    "ddg_bar_sem": 0.18,
                    "ddg_ccc": -1.20,
                    "ddg_ccc_sem": 0.14,
                    "ddg_exp": -1.20,
                    "water_n_valid": 5,
                    "water_n_expected": 5,
                    "protein_n_valid": 5,
                    "protein_n_expected": 5,
                    "max_hysteresis": 0.31,
                    "worst_ccc": 0.22,
                    "grade": "GOOD",
                },
                {
                    "edge_id": "FEP_L2_L3",
                    "from": "L2",
                    "to": "L3",
                    "ddg_bar": 0.85,
                    "ddg_bar_sem": 0.42,
                    "ddg_ccc": None,
                    "ddg_ccc_sem": None,
                    "water_n_valid": 3,
                    "water_n_expected": 5,
                    "protein_n_valid": 2,
                    "protein_n_expected": 5,
                    "max_hysteresis": 1.35,
                    "worst_ccc": 1.40,
                    "grade": "BAD",
                },
            ],
            "cycles": [{"cycle": ["L1", "L2", "L3"], "error": 0.22}],
        }

        out_html = tmp_path / "reports" / "qlig_report.html"
        doc = generate_convergence_report("qligfep", payload, output_path=out_html)
        assert out_html.is_file()
        _assert_offline_md3_html(doc, theme="light")
        assert "FEP" in doc or "L1" in doc
        assert "\u22121.25" in doc
        assert "\u2713 Good" in doc
        assert "\u2715 Bad" in doc

        dark_doc = generate_qligfep_report(payload, theme="dark")
        _assert_offline_md3_html(dark_doc, theme="dark")

    def test_qresfep_report_with_all_grade_badges(self, tmp_path):
        payload = {
            "project_root": "/tmp/qres_proj",
            "triage": [
                {
                    "mutation": "LEU39ALA",
                    "ddg": -0.75,
                    "ddg_sem": 0.19,
                    "exp_ddg": -0.60,
                    "protein_fep1_str": "5/5",
                    "protein_fep2_str": "5/5",
                    "tripeptide_fep1_str": "5/5",
                    "tripeptide_fep2_str": "5/5",
                    "max_hysteresis": 0.28,
                    "status": "GOOD",
                },
                {
                    "mutation": "SER44GLY",
                    "ddg": 1.15,
                    "ddg_sem": 0.35,
                    "exp_ddg": 0.90,
                    "protein_fep1_str": "4/5",
                    "protein_fep2_str": "4/5",
                    "tripeptide_fep1_str": "5/5",
                    "tripeptide_fep2_str": "5/5",
                    "max_hysteresis": 0.72,
                    "status": "FAIR",
                },
                {
                    "mutation": "ASN55GLY",
                    "ddg": None,
                    "ddg_sem": None,
                    "protein_fep1_str": "0/5",
                    "protein_fep2_str": "0/5",
                    "tripeptide_fep1_str": "0/5",
                    "tripeptide_fep2_str": "0/5",
                    "max_hysteresis": None,
                    "status": "MISSING",
                },
            ],
        }
        out_html = tmp_path / "qres_report.html"
        doc = generate_qresfep_report(payload, output_path=out_html)
        assert out_html.is_file()
        _assert_offline_md3_html(doc)
        assert "LEU39ALA" in doc
        assert "\u22120.75" in doc
        assert "\u25b2 Fair" in doc
        assert "\u25cb Missing" in doc

    def test_qabfe_single_and_batch_reports(self, tmp_path):
        single = {
            "run_dir": "/tmp/qabfe_single",
            "summary": {"dg_bind_kcal": -9.425, "sem_kcal": 0.28, "grade": "GOOD"},
            "components": [
                {
                    "component": "complex/1.restr",
                    "cycle_label": "\u0394G_restr",
                    "signed_dg_kcal": -1.45,
                    "sem_kcal": 0.08,
                    "min_adjacent_overlap": 0.145,
                    "qc_badge": "PASS",
                    "grade": "good",
                },
                {
                    "component": "complex/3.vdw",
                    "cycle_label": "\u0394G_vdW",
                    "signed_dg_kcal": -12.30,
                    "sem_kcal": 0.24,
                    "min_adjacent_overlap": 0.021,
                    "qc_badge": "LOW_OVERLAP",
                    "grade": "bad",
                },
            ],
        }
        single_doc = generate_qabfe_report(single)
        _assert_offline_md3_html(single_doc)
        assert "\u22129.425" in single_doc
        assert "LOW_OVERLAP" in single_doc

        batch = {
            "batch_root": "/tmp/qabfe_batch",
            "targets": [
                {
                    "name": "2C-B",
                    "protocol": "eq",
                    "mode": "abfe",
                    "dg_calc_kcal": -8.12,
                    "sem_kcal": 0.22,
                    "dg_exp_kcal": -7.95,
                    "n_stages_present": 5,
                    "n_stages_expected": 5,
                    "grade": "good",
                },
                {
                    "name": "2C-H",
                    "protocol": "eq",
                    "mode": "abfe",
                    "dg_calc_kcal": -9.85,
                    "sem_kcal": 0.31,
                    "dg_exp_kcal": -9.40,
                    "n_stages_present": 5,
                    "n_stages_expected": 5,
                    "grade": "fair",
                },
            ],
        }
        batch_doc = generate_convergence_report("qabfe_batch", batch, output_path=tmp_path / "batch.html")
        _assert_offline_md3_html(batch_doc)
        assert "2C-B" in batch_doc
        assert "2C-H" in batch_doc


class TestPublicationFigureBundle:
    """MD³ Publication Figure restyling and bundle export (white bg, Arial, working palette)."""

    def test_style_publication_figure_removes_navy_and_gold(self):
        dark_fig = {
            "data": [
                {"type": "scatter", "mode": "markers", "x": [1.0, 2.0], "y": [-1.0, -2.0], "marker": {"color": "#D4AF5A"}},
                {"type": "scatter", "mode": "lines", "x": [1.0, 2.0], "y": [0.0, -1.5], "line": {"color": "#0B1A33"}},
            ],
            "layout": {
                "title": {"text": "Dark Figure"},
                "paper_bgcolor": "#0B1A33",
                "plot_bgcolor": "#112A52",
                "font": {"family": "Trebuchet MS", "color": "#F3EEDF"},
            },
        }
        pub = style_publication_figure(dark_fig, font_size=9)
        assert pub["layout"]["paper_bgcolor"] == "#FFFFFF"
        assert pub["layout"]["plot_bgcolor"] == "#FFFFFF"
        assert "Arial" in pub["layout"]["font"]["family"]
        assert pub["layout"]["font"]["color"] == "#202B3E"
        assert pub["data"][0]["marker"]["color"] == MD3_PUBLICATION_PALETTE[0]
        assert pub["data"][1]["line"]["color"] == MD3_PUBLICATION_PALETTE[1]

    def test_export_publication_figure_bundle_writes_svg_json_html_and_manifest(self, tmp_path):
        fig = {
            "data": [{"type": "scatter", "mode": "lines+markers", "x": [0.0, 0.5, 1.0], "y": [0.0, -1.1, -2.4]}],
            "layout": {"title": {"text": "Forward vs Reverse"}},
        }
        out = export_publication_figure_bundle(
            {"dg_profile": fig},
            tmp_path / "pub_bundle",
            formats=("svg", "json", "html"),
        )
        manifest = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
        assert manifest["background"] == "#FFFFFF"
        assert manifest["palette"] == list(MD3_PUBLICATION_PALETTE)
        svg_path = Path(tmp_path / "pub_bundle" / "dg_profile.svg")
        assert svg_path.is_file()
        svg_txt = svg_path.read_text(encoding="utf-8")
        assert "<svg " in svg_txt
        assert "#FFFFFF" in svg_txt
        assert "#0B1A33" not in svg_txt
        assert "#D4AF5A" not in svg_txt

        html_path = Path(tmp_path / "pub_bundle" / "dg_profile.html")
        html_txt = html_path.read_text(encoding="utf-8")
        _assert_no_external_urls(html_txt)

    def test_export_workflow_publication_bundles_all_three_workflows(self, tmp_path):
        qlig_res = export_workflow_publication_bundle(
            "qligfep",
            {
                "nodes": [
                    {"node_id": "L1", "dg_ccc": -8.0, "dg_sem": 0.2, "dg_exp": -8.1},
                    {"node_id": "L2", "dg_ccc": -9.2, "dg_sem": 0.2, "dg_exp": -9.0},
                ],
                "edges": [
                    {
                        "edge_id": "FEP_L1_L2",
                        "from": "L1",
                        "to": "L2",
                        "ddg_bar": -1.2,
                        "ddg_bar_sem": 0.2,
                        "ddg_exp": -0.9,
                        "grade": "GOOD",
                    }
                ],
            },
            tmp_path / "bundle_qlig",
            formats=("svg", "json"),
        )
        assert "ddg_correlation" in qlig_res["files"]

        qres_res = export_workflow_publication_bundle(
            "qresfep",
            {
                "triage": [
                    {"mutation": "LEU39ALA", "ddg": -0.8, "ddg_sem": 0.15, "exp_ddg": -0.7, "status": "GOOD"}
                ]
            },
            tmp_path / "bundle_qres",
            formats=("svg", "json"),
        )
        assert "qresfep_ddg_bar" in qres_res["files"]

        qabfe_res = export_workflow_publication_bundle(
            "qabfe",
            {
                "summary": {"dg_bind_kcal": -9.1},
                "components": [
                    {"component": "complex/1.restr", "cycle_label": "dG_restr", "signed_dg_kcal": -1.2, "sem_kcal": 0.05}
                ],
            },
            tmp_path / "bundle_qabfe",
            formats=("svg", "json"),
        )
        assert "qabfe_cycle_waterfall" in qabfe_res["files"]


class TestWiringAndUserDocs:
    """Verify full 4-tab registry wiring, service exports, and docs/qfep_gui.md."""

    def test_services_and_tab_registry_wired_without_dash(self):
        assert hasattr(gui_services, "load_qligfep_project")
        assert hasattr(gui_services, "load_qresfep_project")
        assert hasattr(gui_services, "load_qabfe_run")
        assert hasattr(gui_services, "load_qabfe_batch")

        registry = default_tab_registry()
        assert list(registry.keys()) == ["qligfep", "qresfep", "qabfe", "cluster"]

    def test_user_docs_cover_install_tunnel_and_controlmaster(self):
        doc_path = _repo_root() / "docs" / "qfep_gui.md"
        assert doc_path.is_file()
        txt = doc_path.read_text(encoding="utf-8")
        assert 'pip install -e ".[gui]"' in txt
        assert "qfep-gui" in txt
        assert "ssh -N -L 8050:localhost:8050" in txt
        assert "ControlMaster" in txt
        assert "ControlPath" in txt
        assert "MD\u00b3" in txt
