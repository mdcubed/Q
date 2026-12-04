"""Q-FEP GUI v2.0 redesign: similarity-scored maps, intermediate designer, reset view & smart HPC dispatch."""

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from QligFEP.gui.components.graph_view import (
    build_cytoscape_elements,
    build_cytoscape_stylesheet,
    build_graph_toolbar,
    build_network_fallback_figure,
    build_reset_layout,
    format_similarity_label,
    reset_network_figure,
)
from QligFEP.gui.components.mol_viewer import build_resettable_viewer_header, reset_mol_viewer_spec
from QligFEP.gui.hpc import (
    DirectSlurmBackend,
    OfflineBundleBackend,
    SSHSlurmBackend,
    SSHSlurmConfig,
    detect_execution_environment,
    dispatch_bundle_submission,
    get_hpc_backend,
)
from QligFEP.gui.hpc import direct_slurm as direct_mod
from QligFEP.gui.services.qligfep_service import (
    build_perturbation_network,
    build_qligfep_setup_plan,
    compute_network_metrics,
    compute_pair_similarity,
    design_intermediate_compounds,
    export_qligfep_bundle,
    insert_intermediate_into_network,
    mutate_network_edge,
    suggest_cycle_closure_edges,
    validate_custom_intermediate,
)
from QligFEP.gui.tabs.qligfep_tab import (
    apply_setup_map_action,
    build_qligfep_tab,
    resolve_md_settings,
)

try:
    import rdkit  # noqa: F401

    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False

needs_rdkit = pytest.mark.skipif(not HAS_RDKIT, reason="RDKit not installed")

LIGANDS = [
    {"name": "tol", "smiles": "Cc1ccccc1"},
    {"name": "pho", "smiles": "Oc1ccccc1"},
    {"name": "chl", "smiles": "Clc1ccccc1"},
    {"name": "eth", "smiles": "CCc1ccccc1"},
]
LIG_A = "CC(C)Oc1ccc(cc1)C(=O)Nc1ccccn1"
LIG_B = "c1ccc(cc1)C(=O)Nc1ccc(Cl)cn1"


def _edge(net, a, b):
    return next(e for e in net["edges"] if {e["from"], e["to"]} == {a, b})


# ---------------------------------------------------------------------------
# Similarity scoring
# ---------------------------------------------------------------------------


@needs_rdkit
def test_compute_pair_similarity_lomap_formula_and_grades():
    sim = compute_pair_similarity("Cc1ccccc1", "Oc1ccccc1")
    assert sim["mcs_atoms"] == 6
    assert sim["n_unmatched"] == 2
    assert sim["same_charge"] is True
    assert sim["score"] == pytest.approx(0.8187, abs=1e-3)
    assert sim["grade"] == "GOOD" and sim["color"] == "#028E99"

    identical = compute_pair_similarity("c1ccccc1O", "Oc1ccccc1")
    assert identical["score"] == 1.0 and identical["n_unmatched"] == 0

    # Charge change: 0.6 penalty on top of the exponential heavy-atom term
    charged = compute_pair_similarity("CCc1ccccc1", "[O-]C(=O)c1ccccc1")
    assert charged["same_charge"] is False
    import math

    assert charged["score"] == pytest.approx(round(math.exp(-0.1 * charged["n_unmatched"]) * 0.6, 4), abs=1e-4)
    assert charged["grade"] in ("FAIR", "BAD")

    bad = compute_pair_similarity("c1ccccc1", "CCCCCCCCCCCCCCCC(=O)O")
    assert bad["grade"] == "BAD" and bad["color"] == "#C13536"

    invalid = compute_pair_similarity("not_a_smiles(", "C")
    assert invalid["valid"] is False and invalid["score"] == 0.0


@needs_rdkit
def test_build_network_attaches_edge_similarity_and_metrics():
    net = build_perturbation_network(LIGANDS, method="mcs", cycle_closure=True)
    assert len(net["edges"]) >= 3
    for e in net["edges"]:
        for key in ("similarity", "mcs_atoms", "n_unmatched", "same_charge", "sim_color", "sim_grade"):
            assert key in e
        assert 0.0 < e["similarity"] <= 1.0
    m = net["network_metrics"]
    assert set(("n_nodes", "n_edges", "n_cycles", "n_components", "min_similarity", "avg_similarity")) <= set(m)
    assert m["n_nodes"] == 4 and m["n_components"] == 1
    assert m["n_cycles"] == m["n_edges"] - m["n_nodes"] + 1
    assert m["min_similarity"] == pytest.approx(min(e["similarity"] for e in net["edges"]), abs=1e-3)


@needs_rdkit
def test_live_edge_add_remove_updates_similarity_and_cycles():
    net = build_perturbation_network(LIGANDS, cycle_closure=False)
    assert net["network_metrics"]["n_cycles"] == 0
    missing = next(
        (a["name"], b["name"])
        for i, a in enumerate(LIGANDS)
        for b in LIGANDS[i + 1 :]
        if not any({e["from"], e["to"]} == {a["name"], b["name"]} for e in net["edges"])
    )
    added = mutate_network_edge(net, "add", missing[0], missing[1])
    new_edge = _edge(added, *missing)
    expected = compute_pair_similarity(
        next(l["smiles"] for l in LIGANDS if l["name"] == missing[0]),
        next(l["smiles"] for l in LIGANDS if l["name"] == missing[1]),
    )
    assert new_edge["similarity"] == expected["score"]
    assert new_edge["mcs_atoms"] == expected["mcs_atoms"]
    assert added["network_metrics"]["n_cycles"] == 1
    assert added["network_metrics"]["n_edges"] == net["network_metrics"]["n_edges"] + 1

    removed = mutate_network_edge(added, "delete", missing[0], missing[1])
    assert removed["network_metrics"]["n_cycles"] == 0
    assert len(removed["edges"]) == len(net["edges"])

    with pytest.raises(ValueError):
        mutate_network_edge(net, "add", "tol", "tol")
    with pytest.raises(ValueError):
        mutate_network_edge(net, "add", "tol", "ghost")


@needs_rdkit
def test_suggest_cycle_closure_edges_and_close_cycles_action():
    tree = build_perturbation_network(LIGANDS, cycle_closure=False)
    sugg = suggest_cycle_closure_edges(tree, max_suggestions=2)
    assert 1 <= len(sugg) <= 2
    for s in sugg:
        assert set(("from", "to", "similarity", "mcs_atoms")) <= set(s)
        assert not any({e["from"], e["to"]} == {s["from"], s["to"]} for e in tree["edges"])

    closed, msg = apply_setup_map_action(tree, "close_cycles")
    assert closed["network_metrics"]["n_cycles"] >= 1
    assert "cycle-closure" in msg

    # Disconnected map: connecting components is the top priority
    split = {"nodes": [{"id": l["name"], "smiles": l["smiles"]} for l in LIGANDS], "edges": [{"from": "tol", "to": "eth"}, {"from": "pho", "to": "chl"}]}
    assert compute_network_metrics(split)["n_components"] == 2
    first = suggest_cycle_closure_edges(split, max_suggestions=1)[0]
    assert "components" in first["reason"]


# ---------------------------------------------------------------------------
# Intermediate designer
# ---------------------------------------------------------------------------


@needs_rdkit
def test_design_intermediate_compounds_valid_bridges():
    from rdkit import Chem

    cands = design_intermediate_compounds(LIG_A, LIG_B, name_a="L1", name_b="L2", max_candidates=4)
    assert 1 <= len(cands) <= 4
    can_a = Chem.MolToSmiles(Chem.MolFromSmiles(LIG_A))
    can_b = Chem.MolToSmiles(Chem.MolFromSmiles(LIG_B))
    smiles_seen = set()
    for c in cands:
        for key in ("name", "smiles", "depiction_uri", "sim_to_a", "sim_to_b", "direct_sim", "min_leg_sim", "sim_gain", "rationale"):
            assert key in c
        mol = Chem.MolFromSmiles(c["smiles"])
        assert mol is not None
        Chem.SanitizeMol(mol)
        assert c["smiles"] not in (can_a, can_b)
        assert c["smiles"] not in smiles_seen
        smiles_seen.add(c["smiles"])
        assert c["depiction_uri"].startswith("data:image/svg+xml;base64,")
        assert c["min_leg_sim"] == pytest.approx(min(c["sim_to_a"], c["sim_to_b"]), abs=1e-4)
    assert [c["min_leg_sim"] for c in cands] == sorted((c["min_leg_sim"] for c in cands), reverse=True)
    assert cands[0]["sim_gain"] > 0.0  # best bridge beats the direct perturbation on its weakest leg
    assert design_intermediate_compounds("C", "C") == []
    assert design_intermediate_compounds("bogus(", LIG_B) == []


@needs_rdkit
def test_validate_custom_intermediate():
    ok = validate_custom_intermediate("CCOc1ccccc1", "Cc1ccccc1", "CCCc1ccccc1", name="int_x")
    assert ok["valid"] is True and ok["error"] == ""
    assert ok["canonical_smiles"] == "CCOc1ccccc1"
    assert ok["depiction_uri"].startswith("data:image/svg+xml;base64,")
    assert ok["min_leg_sim"] == pytest.approx(min(ok["sim_to_a"], ok["sim_to_b"]), abs=1e-4)
    assert ok["sim_gain"] == pytest.approx(ok["min_leg_sim"] - ok["direct_sim"], abs=1e-4)

    bad = validate_custom_intermediate("C1CC(", "C", "CC")
    assert bad["valid"] is False and "Invalid SMILES" in bad["error"]
    assert validate_custom_intermediate("", "C", "CC")["valid"] is False
    assert "fragments" in validate_custom_intermediate("CC.O", "C", "CC")["error"]


@needs_rdkit
def test_insert_intermediate_closes_three_cycle_or_replaces_edge():
    net = mutate_network_edge(
        {"nodes": [{"id": "L1", "smiles": LIG_A, "formal_charge": 0}, {"id": "L2", "smiles": LIG_B, "formal_charge": 0}], "edges": []},
        "add",
        "L1",
        "L2",
    )
    assert net["network_metrics"]["n_cycles"] == 0
    int_smi = design_intermediate_compounds(LIG_A, LIG_B, name_a="L1", name_b="L2", max_candidates=1)[0]["smiles"]

    kept = insert_intermediate_into_network(net, name="int1", smiles=int_smi, source_a="L1", target_b="L2", keep_direct_edge=True)
    node = next(n for n in kept["nodes"] if n["id"] == "int1")
    assert node["is_intermediate"] is True
    assert node["depiction_uri"].startswith("data:image/svg+xml;base64,")
    assert node["formal_charge"] == 0
    assert kept["network_metrics"]["n_cycles"] == 1  # 3-membered cycle L1-int1-L2
    assert kept["network_metrics"]["n_edges"] == 3
    assert kept["network_metrics"]["n_intermediates"] == 1
    assert _edge(kept, "L1", "int1")["similarity"] is not None
    assert _edge(kept, "int1", "L2")["mcs_atoms"] > 0
    assert all(n.get("depiction_uri") for n in kept["nodes"])

    replaced = insert_intermediate_into_network(net, name="int1", smiles=int_smi, source_a="L1", target_b="L2", keep_direct_edge=False)
    assert replaced["network_metrics"]["n_cycles"] == 0
    assert not any({e["from"], e["to"]} == {"L1", "L2"} for e in replaced["edges"])

    with pytest.raises(ValueError):
        insert_intermediate_into_network(kept, name="int1", smiles=int_smi, source_a="L1", target_b="L2")
    with pytest.raises(ValueError):
        insert_intermediate_into_network(net, name="int2", smiles="C1CC(", source_a="L1", target_b="L2")

    # Tab-level action auto-names & uniquifies
    net2, msg = apply_setup_map_action(kept, "insert", source="L1", target="L2", int_smiles=int_smi, keep_direct=True)
    assert "Inserted int_L1_L2" in msg
    assert net2["network_metrics"]["n_intermediates"] == 2


# ---------------------------------------------------------------------------
# Graph view: setup styling, toolbar & reset view
# ---------------------------------------------------------------------------


@needs_rdkit
def test_setup_mode_elements_and_stylesheet():
    net = build_perturbation_network(LIGANDS[:2], cycle_closure=False)
    net = insert_intermediate_into_network(net, name="int_t", smiles="CCOc1ccccc1", source_a="tol", target_b="pho")
    elems = build_cytoscape_elements(net, mode="setup")
    nodes = {e["data"]["id"]: e for e in elems if "source" not in e["data"]}
    edges = [e for e in elems if "source" in e["data"]]
    assert "intermediate" in nodes["int_t"]["classes"].split()
    assert nodes["int_t"]["data"]["label"].startswith("[INT] int_t")
    for e in edges:
        assert e["data"]["label"].endswith("MCS)")
        assert e["data"]["color"] in ("#028E99", "#EA6302", "#C13536")
        assert any(c.startswith("sim-") for c in e["classes"].split())
    assert format_similarity_label({"similarity": 0.823, "mcs_atoms": 14}) == "0.82 (14 MCS)"
    assert format_similarity_label({"similarity": None}) == "\u2014"

    sheet = build_cytoscape_stylesheet(theme="light", mode="setup")
    int_rule = next(r for r in sheet if r["selector"] == "node.intermediate")
    assert int_rule["style"]["border-style"] == "dashed"
    edge_rule = next(r for r in sheet if r["selector"] == "edge")
    assert edge_rule["style"]["target-arrow-shape"] == "none"
    assert next(r for r in build_cytoscape_stylesheet() if r["selector"] == "edge")["style"]["target-arrow-shape"] == "triangle"

    fig = build_network_fallback_figure(net, mode="setup")
    assert fig.layout.uirevision == "qfep-network"
    assert any("[INT] int_t" in (t.text or ()) for t in fig.data if getattr(t, "mode", "") == "markers+text")


def test_graph_toolbar_ids_and_reset_view_nonce():
    toolbar = build_graph_toolbar("qlig-setup", default_layout="cose", metrics={"n_nodes": 3, "n_edges": 3, "n_cycles": 1, "min_similarity": 0.61})
    rendered = repr(toolbar)
    for cid in ("qlig-setup-reset-view-btn", "qlig-setup-layout-select", "qlig-setup-metrics-badge"):
        assert cid in rendered
    assert "\u21ba Reset View" in rendered
    assert "Min Sim" in rendered and "0.61" in rendered

    lay1 = build_reset_layout("cose", 1)
    lay2 = build_reset_layout("cose", 2)
    assert {k: lay1[k] for k in ("name", "fit", "padding", "animate", "nonce")} == {
        "name": "cose",
        "fit": True,
        "padding": 28,
        "animate": True,
        "nonce": 1,
    }
    assert lay1 != lay2 and lay2["nonce"] == 2
    assert build_reset_layout("bogus", None)["name"] == "cose"
    assert build_reset_layout("circle", 3)["name"] == "circle"

    fig = build_network_fallback_figure(build_perturbation_network(LIGANDS[:3]), mode="setup").to_dict()
    reset = reset_network_figure(fig, 4)
    assert reset["layout"]["uirevision"] == "qfep-network-reset-4"
    assert reset["layout"]["xaxis"]["autorange"] is False

    header = repr(build_resettable_viewer_header("qlig-setup-3d"))
    assert "qlig-setup-3d-reset-view-btn" in header
    assert reset_mol_viewer_spec({"theme": "light"}, 5)["view_nonce"] == 5


# ---------------------------------------------------------------------------
# HPC: direct Slurm backend, environment detection & dispatch
# ---------------------------------------------------------------------------


def _fake_which(available):
    return lambda name: "/usr/bin/" + name if name in available else None


def test_direct_slurm_backend_submit_and_poll(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which({"sbatch", "squeue"}))
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append((cmd, kwargs.get("cwd")))
        if cmd[0] == "squeue":
            return subprocess.CompletedProcess(cmd, 0, stdout="901_1|fep_w|RUNNING|gpu|0:10|(None)\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="Submitted batch job 900\nSubmitted batch job 901\n", stderr="")

    (tmp_path / "submit_all.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    (tmp_path / "run.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    backend = DirectSlurmBackend(runner=fake_runner)
    assert backend.tier == "direct_slurm"
    assert backend.is_connected() is True and DirectSlurmBackend.is_available() is True

    res = backend.submit(tmp_path, "submit_all.sh")
    assert res.ok and res.job_ids == ["900", "901"]
    assert calls[-1] == (["bash", "submit_all.sh"], str(tmp_path))
    res_arr = backend.submit(tmp_path, "run.sh", array="1-3")
    assert res_arr.command == ["sbatch", "--array=1-3", "run.sh"]
    assert backend.submit(tmp_path, "missing.sh").ok is False

    jobs = backend.poll_status(job_ids=["901"])
    assert jobs[0].job_id == "901_1" and jobs[0].state == "RUNNING"

    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which(set()))
    assert backend.is_connected() is False


def test_get_hpc_backend_auto_detect_preserves_explicit_config(monkeypatch):
    import QligFEP.gui.hpc.direct_slurm as dm

    monkeypatch.setattr(dm.shutil, "which", _fake_which({"sbatch", "squeue"}))
    assert isinstance(get_hpc_backend(), OfflineBundleBackend)  # default unchanged
    assert isinstance(get_hpc_backend(auto_detect=True), DirectSlurmBackend)

    ok_runner = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    cfg = SSHSlurmConfig(host="cluster.example", control_path="/tmp/cm")
    assert isinstance(get_hpc_backend(cfg, runner=ok_runner, auto_detect=True), SSHSlurmBackend)

    monkeypatch.setattr(dm.shutil, "which", _fake_which(set()))
    assert isinstance(get_hpc_backend(auto_detect=True), OfflineBundleBackend)


def test_detect_execution_environment_modes(monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which({"sbatch", "squeue"}))
    env = detect_execution_environment()
    assert env["mode"] == "direct_slurm" and env["can_submit_now"] is True
    assert env["label"] == "HPC Environment Detected (Slurm Direct)"
    assert env["primary_action_label"] == "Submit Jobs to Cluster Now"

    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which(set()))
    ssh = SSHSlurmBackend(SSHSlurmConfig(host="h"), runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "", ""))
    env_ssh = detect_execution_environment(ssh)
    assert env_ssh["mode"] == "ssh_slurm" and env_ssh["can_submit_now"] is True
    assert env_ssh["label"] == "HPC SSH ControlMaster Active"
    assert env_ssh["primary_action_label"] == "Push & Submit to Cluster"

    dead = SSHSlurmBackend(SSHSlurmConfig(host="h"), runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 255, "", ""))
    for backend in (None, OfflineBundleBackend(), dead):
        env_off = detect_execution_environment(backend)
        assert env_off["mode"] == "offline" and env_off["can_submit_now"] is False
        assert env_off["label"] == "Local Workstation \u2014 Slurm Scripts Only"
        assert env_off["primary_action_label"] == "Write Slurm Wrappers & Bundle"
        assert env_off["secondary_action_label"]


def _make_bundle(root):
    for leg in ("1.water", "2.protein"):
        edir = root / leg / "FEP_a_b"
        (edir / "inputfiles").mkdir(parents=True)
        (edir / "FEP_submit.sh").write_text("#!/bin/bash\nsbatch inputfiles/runILF.sh\n", encoding="utf-8")
        (edir / "inputfiles" / "runILF.sh").write_text("#!/bin/bash\n", encoding="utf-8")
    return root


def test_dispatch_bundle_offline_writes_wrappers_and_instructions(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which(set()))
    bundle = _make_bundle(tmp_path / "bundle")
    out = dispatch_bundle_submission(bundle, submit_now=True)
    assert out["ok"] is True and out["submitted"] is False and out["mode"] == "offline"
    submit_all = bundle / "submit_all.sh"
    assert submit_all.is_file() and out["scripts"]["wrote_submit_all"] is True
    assert "FEP_submit.sh" in submit_all.read_text(encoding="utf-8")
    assert os.stat(str(submit_all)).st_mode & stat.S_IXUSR
    assert len(out["scripts"]["fep_submit"]) == 2 and len(out["scripts"]["run_scripts"]) == 2
    assert any(cmd.startswith("rsync -avz") for cmd in out["manual_commands"])
    assert "bash submit_all.sh" in out["instructions"]
    assert dispatch_bundle_submission(tmp_path / "missing")["ok"] is False


def test_dispatch_bundle_direct_submit_with_job_runner_and_sync(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which({"sbatch", "squeue"}))
    bundle = _make_bundle(tmp_path / "bundle")

    class FakeRunner:
        def __init__(self):
            self.calls = []

        def submit_subprocess(self, name, cmd, cwd=None, env=None, shell=False, metadata=None):
            self.calls.append((name, cmd, cwd, metadata))
            return "job42"

    runner = FakeRunner()
    out = dispatch_bundle_submission(bundle, runner=runner, submit_now=True)
    assert out["submitted"] is True and out["job_id"] == "job42" and out["mode"] == "direct_slurm"
    assert runner.calls[0][1] == ["bash", "submit_all.sh"] and runner.calls[0][2] == str(bundle)

    # Not submitting now -> only confirms wrappers
    out_idle = dispatch_bundle_submission(bundle, runner=runner, submit_now=False)
    assert out_idle["submitted"] is False and len(runner.calls) == 1
    assert out_idle["manual_commands"][0].endswith("bash submit_all.sh")

    # Synchronous subprocess-style runner
    sync = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="Submitted batch job 77\n", stderr="")
    out_sync = dispatch_bundle_submission(bundle, runner=sync, submit_now=True)
    assert out_sync["submitted"] is True and out_sync["job_ids"] == ["77"]


def test_dispatch_bundle_ssh_push_and_submit(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which(set()))
    bundle = _make_bundle(tmp_path / "bundle")
    seen = []

    def fake_runner(cmd, **kwargs):
        seen.append(" ".join(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="Submitted batch job 555\n", stderr="")

    backend = SSHSlurmBackend(SSHSlurmConfig(host="hpc", user="me", remote_base_dir="/proj/runs"), runner=fake_runner)
    out = dispatch_bundle_submission(bundle, backend=backend, submit_now=True)
    assert out["mode"] == "ssh_slurm" and out["submitted"] is True and out["job_ids"] == ["555"]
    assert any(s.startswith("rsync") for s in seen)
    assert any("/proj/runs/bundle" in s and "submit_all.sh" in s for s in seen)


# ---------------------------------------------------------------------------
# Setup plan flags + Mode A / Mode B tab isolation
# ---------------------------------------------------------------------------


def test_resolve_md_settings_and_plan_flags(tmp_path):
    on = resolve_md_settings(hmr=["on"], fast_nonbond=["on"], compact=["on"], fire=["on"], production=["on"])
    assert on == {"timestep": "3fs", "hmr_mass": 2.5, "fast_nonbond": True, "compact_outputs": True, "minimize": True, "production": True}
    off = resolve_md_settings(hmr=[], fast_nonbond=[], compact=[], fire=[], production=[], timestep_override="1fs")
    assert off["timestep"] == "1fs" and off["hmr_mass"] == 0.0 and off["compact_outputs"] is False

    net = {"nodes": [{"name": "A"}, {"name": "B"}], "edges": [{"from": "A", "to": "B"}]}
    plan = build_qligfep_setup_plan(tmp_path, net, cluster="ILF_SERIAL", **on)
    cmd = plan["cli_commands"][0]
    for flag in ("-ts 3fs", "--hmr-mass 2.5", "--fast-nonbond on", "--minimize", "--production", "--compact-outputs"):
        assert flag in cmd
    plan_off = build_qligfep_setup_plan(tmp_path, net, cluster="ILF_SERIAL", **off)
    assert "--hmr-mass" not in plan_off["cli_commands"][0]
    assert "--fast-nonbond off" in plan_off["cli_commands"][0]


@needs_rdkit
def test_export_bundle_with_intermediate(tmp_path):
    net = insert_intermediate_into_network(
        build_perturbation_network(LIGANDS[:2], cycle_closure=False),
        name="int_tp",
        smiles="CCOc1ccccc1",
        source_a="tol",
        target_b="pho",
    )
    out = export_qligfep_bundle(tmp_path / "b", net, {"cluster": "ILF_SERIAL"}, dry_run=True)
    mapping = json.loads(Path(out["mapping_json"]).read_text(encoding="utf-8"))
    assert all("depiction_uri" not in n for n in mapping["nodes"])
    assert any(n.get("is_intermediate") for n in mapping["nodes"])
    assert Path(out["intermediates_smi"]).read_text(encoding="utf-8").strip() == "CCOc1ccccc1 int_tp"
    # One qligfep command per leg (-s protein and -s water) for every edge (review P0).
    setup_txt = Path(out["setup_script"]).read_text(encoding="utf-8")
    assert setup_txt.count("qligfep -l1") == 2 * len(net["edges"])
    assert setup_txt.count(" -s protein ") == setup_txt.count(" -s water ") == len(net["edges"])


def test_build_qligfep_tab_mode_a_b_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which(set()))
    setup = repr(build_qligfep_tab(theme="light", mode="setup"))
    for cid in (
        "qlig-mode-a-panel",
        "qlig-setup-shell",
        "qlig-step-inputs",
        "qlig-step-map",
        "qlig-step-sim",
        "qlig-step-cluster",
        "qlig-review-card",
        "qlig-intermediate-modal",
        "qlig-setup-reset-view-btn",
        "qlig-setup-layout-select",
        "qlig-setup-metrics-badge",
        "qlig-add-edge-btn",
        "qlig-del-edge-btn",
        "qlig-close-cycles-btn",
        "qlig-suggest-int-btn",
        "qlig-int-custom-smiles",
        "qlig-insert-int-btn",
        "qlig-int-keep-direct",
        "qlig-hmr",
        "qlig-fast-nonbond",
        "qlig-compact-outputs",
        "qlig-fire-min",
        "qlig-production",
        "qlig-scratch-dir",
        "qlig-write-bundle-btn",
        "md3-toggle-switch",
        "md3-setup-shell",
        "Write Bundle",
        "Local bundle",
    ):
        assert cid in setup, cid
    for cid in (
        "qlig-mode-b-panel",
        "qlig-triage-grid",
        "qlig-corr-ddg-plot",
        "qlig-resub-write-btn",
        "qlig-mode-tabs",
        "qlig-submit-primary-btn",
        "qlig-export-bundle-btn",
        "Show Manual Submit Commands",
    ):
        assert cid not in setup, cid

    analyze = repr(build_qligfep_tab(theme="light", mode="analyze"))
    for cid in ("qlig-mode-b-panel", "qlig-summary-strip", "qlig-reset-view-btn", "qlig-layout-select", "qlig-triage-grid", "qlig-add-exp-csv-btn", "qlig-resub-write-btn", "qlig-detail-drawer"):
        assert cid in analyze, cid
    for cid in ("qlig-mode-a-panel", "qlig-insert-int-btn", "qlig-write-bundle-btn", "qlig-setup-network-store"):
        assert cid not in analyze, cid

    monkeypatch.setattr(direct_mod.shutil, "which", _fake_which({"sbatch"}))
    hpc_setup = repr(build_qligfep_tab(mode="setup"))
    assert "Submit to Slurm" in hpc_setup
    assert "Slurm (HPC)" in hpc_setup


@needs_rdkit
def test_setup_tab_preloads_existing_mapping(tmp_path):
    proj = tmp_path / "proj"
    (proj / "1.water").mkdir(parents=True)
    (proj / "2.protein").mkdir()
    (proj / "mapping.json").write_text(
        json.dumps({"nodes": [{"id": "tol", "smiles": "Cc1ccccc1"}, {"id": "pho", "smiles": "Oc1ccccc1"}], "edges": [{"from": "tol", "to": "pho"}]}),
        encoding="utf-8",
    )
    rendered = repr(build_qligfep_tab(mode="setup", project_state={"workflow": "qligfep", "path": str(proj)}))
    assert "0.82 (6 MCS)" in rendered


def _closure_dash_mods(fn):
    for cell in fn.__closure__ or ():
        contents = cell.cell_contents
        if isinstance(contents, dict) and "callback_context" in contents:
            return contents
    raise AssertionError("dash_mods closure not found")


@needs_rdkit
def test_registered_callbacks_drive_setup_map():
    """Exercise the real Dash callback: build map, then Close Cycles updates store, chips, options & expands Step 2."""
    dash = pytest.importorskip("dash")
    from QligFEP.gui.tabs import qligfep_tab as tab_mod

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    tab_mod.register_qligfep_callbacks(app)
    key = next(k for k in app.callback_map if "qlig-setup-network-store.data" in k)
    cb = app.callback_map[key]["callback"].__wrapped__
    mods = _closure_dash_mods(cb)
    real_ctx = mods["callback_context"]
    ctx = type("Ctx", (), {"triggered": [{"prop_id": "qlig-build-map-btn.n_clicks", "value": 1}]})()
    mods["callback_context"] = ctx
    try:
        smiles_text = ", ".join("{0} {1}".format(l["smiles"], l["name"]) for l in LIGANDS)
        states = [smiles_text, None, "mcs", None, None, None, None, None, None, ["on"]]
        sel = {"nodes": [], "edge": None}
        out = cb(1, 0, 0, 0, 0, 0, *(states + [None, "cose", sel, "light"]))
        net = out[0]
        assert net["network_metrics"]["n_nodes"] == 4
        assert "Map built" in repr(out[3])
        assert len(out[5]) == 4 and out[5] == out[8]
        assert out[9] is True

        tree = build_perturbation_network(LIGANDS, cycle_closure=False)
        ctx.triggered = [{"prop_id": "qlig-close-cycles-btn.n_clicks", "value": 1}]
        out2 = cb(1, 0, 0, 1, 0, 0, *(states + [tree, "cose", sel, "light"]))
        assert out2[0]["network_metrics"]["n_cycles"] >= 1
        assert "Cycles" in repr(out2[2])

        ctx.triggered = [{"prop_id": ".", "value": None}]
        assert all(v is dash.no_update for v in cb(0, 0, 0, 0, 0, 0, *(states + [tree, "cose", sel, "light"])))
    finally:
        mods["callback_context"] = real_ctx
