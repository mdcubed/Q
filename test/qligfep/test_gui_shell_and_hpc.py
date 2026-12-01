"""Unit and integration tests for Q-FEP GUI Phase 1 shell, MD³ assets, jobs, cache, and HPC adapters."""

import importlib
import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import QligFEP
from QligFEP.gui import (
    GuiDependencyError,
    get_asset_path,
    has_dash,
    load_logo_svg,
    load_theme_css,
    logo_data_uri,
    require_gui_message,
)
from QligFEP.gui.app import build_arg_parser, main_exe
from QligFEP.gui.cache import ProjectCache
from QligFEP.gui.components.mol_viewer import build_mol_viewer_spec, get_3d_palette
from QligFEP.gui.components.project_bar import detect_project_layout
from QligFEP.gui.hpc import (
    OfflineBundleBackend,
    SSHSlurmBackend,
    SSHSlurmConfig,
    get_hpc_backend,
)
from QligFEP.gui.jobs import JobRunner, JobStatus, LogRingBuffer
from QligFEP.gui.tabs.cluster_tab import (
    delete_user_profile,
    get_all_profiles,
    load_built_in_profiles,
    load_user_profiles,
    save_user_profile,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


class TestPackagingAndOptionalDash:
    """Base QligFEP and CLI help work cleanly even without [gui] installed."""

    def test_base_package_imports_without_dash(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "dash", None)
        assert has_dash() is False
        assert hasattr(QligFEP, "__version__")
        msg = require_gui_message("dash")
        assert 'pip install -e ".[gui]"' in msg

    def test_main_exe_help_works_without_dash(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "dash", None)
        with pytest.raises(SystemExit) as exc_info:
            main_exe(["--help"])
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert "qfep-gui" in out
        assert "MD\u00b3" in out

    def test_cli_module_help_subprocess_exits_zero(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(_repo_root() / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "QligFEP.gui.app", "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0
        assert "--theme" in proc.stdout
        assert "--port" in proc.stdout

    def test_main_exe_without_dash_prints_install_hint(self, monkeypatch, capsys):
        monkeypatch.setitem(sys.modules, "dash", None)
        rc = main_exe(["--port", "8055"])
        assert rc == 1
        err = capsys.readouterr().err
        assert 'pip install -e ".[gui]"' in err

    def test_arg_parser_defaults(self):
        args = build_arg_parser().parse_args([])
        assert args.host == "127.0.0.1"
        assert args.port == 8050
        assert args.theme == "light"
        assert args.debug is False

    def test_pyproject_declares_gui_extra_script_and_package_data(self):
        pyproject = (_repo_root() / "pyproject.toml").read_text(encoding="utf-8")
        assert "gui = [" in pyproject
        for pkg in (
            "dash>=2.17",
            "dash-bootstrap-components>=1.6",
            "dash-cytoscape>=1.0",
            "dash-ag-grid>=31.0",
            "dash-molstar>=1.0",
            "plotly>=5.22",
        ):
            assert pkg in pyproject
        assert 'qfep-gui = "QligFEP.gui.app:main_exe"' in pyproject
        assert "gui/assets/*" in pyproject
        assert "gui/assets/**/*" in pyproject


class TestMD3AssetsAndAccessibilityAudit:
    """Verify importlib.resources loading and strict MD³ visual/accessibility compliance."""

    def test_assets_loaded_via_importlib_resources(self):
        css = load_theme_css()
        assert len(css) > 500
        css_path = get_asset_path("md3-theme.css")
        assert css_path.is_file()

        for variant in ("blue", "dark", "solid"):
            svg = load_logo_svg(variant)
            assert "<svg " in svg
            assert "MD\u00b3 Group" in svg
            uri = logo_data_uri(variant)
            assert uri.startswith("data:image/svg+xml;base64,")

        with pytest.raises(ValueError):
            load_logo_svg("gold")

    def test_offline_zero_cdn_and_light_dark_theme_isolation(self):
        css = load_theme_css()
        assert "http://" not in css.lower()
        assert "https://" not in css.lower()

        # Extract light block before dark block to assert ZERO gold in light theme
        dark_idx = css.index('[data-md3-theme="dark"]')
        light_block = css[:dark_idx]
        dark_block = css[dark_idx:]

        for light_hex in ("#FBF9F3", "#EEF2F8", "#DCE6F5", "#FFFFFF", "#0B1A33", "#2A5A99", "#1F4478"):
            assert light_hex in light_block
        assert "#D4AF5A" not in light_block
        assert "#E9CF8A" not in light_block

        # Verify dark theme gradients, card tokens, card text (#9FB4DC), and gold accents
        assert "linear-gradient(160deg, #0B1A33 0%, #0B1A33 55%, #13305C 100%)" in dark_block
        assert "radial-gradient(circle at 88% 12%, #1B3B6E 0%, #0B1A33 45%, #071226 100%)" in dark_block
        for dark_hex in ("#112A52", "#D4AF5A", "#E9CF8A", "#F3EEDF", "#9FB4DC", "#2A4E8C"):
            assert dark_hex in dark_block
        # Footer uses #7F8DA8 while card captions explicitly use #9FB4DC
        assert "--md3-card-caption: #9FB4DC" in dark_block

    def test_ramps_elements_typography_and_colorblind_palette(self):
        css = load_theme_css()
        # 10-step light ramp
        for hx in ("#DCE6F5", "#C6D2E4", "#AFBED3", "#99A9C2", "#8395B1", "#6C81A0", "#566D8F", "#40587E", "#29446D", "#13305C"):
            assert hx in css
        # 10-step dark ramp (kept dormant in CSS)
        for hx in ("#F3EEDF", "#F2E7CC", "#F0E0B9", "#EED9A6", "#EBD293", "#E7CB85", "#E2C47A", "#DEBD6F", "#D9B665", "#D4AF5A"):
            assert hx in css
        # v3 layout & graphic elements & typography
        assert ".md3-topbar" in css
        assert "--radius-card: 8px;" in css
        assert "max-width: 1680px;" in css
        assert ".md3-ramp-strip" not in css
        assert ".md3-activity-dock" not in css
        assert ".md3-eyebrow-rule" in css
        assert "width: 56px;" in css
        assert "letter-spacing: 0.15em;" in css
        assert ".md3-note-rule" in css
        assert "padding: 4px 0 4px 22px;" in css
        assert "Trebuchet MS" in css
        assert ".md3-greek" in css
        # Colorblind-safe working palette grades (never red-vs-green)
        for grade_hex in ("#028E99", "#EA6302", "#C13536", "#8C97A9"):
            assert grade_hex in css
        assert ".md3-badge-good" in css and ".md3-badge-fair" in css and ".md3-badge-bad" in css

    def test_visible_brand_name_uses_superscript_three(self):
        app_src = (_repo_root() / "src/QligFEP/gui/app.py").read_text(encoding="utf-8")
        assert "MD3" not in app_src
        assert "MDcubed" not in app_src


class TestJobRunnerAndLogBuffer:
    """Thread-safe ring buffer, callable execution, subprocess streaming, and cancellation."""

    def test_ring_buffer_bounds_and_tail(self):
        buf = LogRingBuffer(maxlen=3)
        buf.append_many(["a\n", "b\r\n", "c", "d"])
        assert len(buf) == 3
        assert buf.lines() == ["b", "c", "d"]
        assert buf.lines(limit=2) == ["c", "d"]
        assert buf.text(limit=1) == "d"
        buf.clear()
        assert len(buf) == 0

    def test_submit_callable_success_and_failure(self):
        runner = JobRunner(max_workers=2)
        try:
            def _work():
                print("step 1 ok")
                return 42

            jid = runner.submit_callable("ok_job", _work)
            rec = runner.wait(jid, timeout=5.0)
            assert rec.status == JobStatus.COMPLETED
            assert rec.returncode == 0
            assert rec.result == 42
            assert any("step 1 ok" in line for line in runner.get_logs(jid))

            def _boom():
                print("before error")
                raise RuntimeError("broken input")

            bad_id = runner.submit_callable("fail_job", _boom)
            bad_rec = runner.wait(bad_id, timeout=5.0)
            assert bad_rec.status == JobStatus.FAILED
            assert bad_rec.returncode == 1
            assert "broken input" in (bad_rec.error or "")
        finally:
            runner.shutdown()

    def test_submit_subprocess_and_cancel(self, tmp_path):
        runner = JobRunner(max_workers=2)
        try:
            jid = runner.submit_subprocess(
                "echo_sub",
                [sys.executable, "-c", "import sys; print('out-msg'); print('err-msg', file=sys.stderr)"],
                cwd=tmp_path,
            )
            rec = runner.wait(jid, timeout=5.0)
            assert rec.status == JobStatus.COMPLETED
            logs = runner.get_logs(jid)
            assert any("out-msg" in l for l in logs)
            assert any("err-msg" in l for l in logs)

            slow_id = runner.submit_subprocess(
                "slow_sub",
                [sys.executable, "-c", "import time; time.sleep(30)"],
            )
            # Wait briefly for process handle registration
            deadline = time.time() + 3.0
            cancelled = False
            while time.time() < deadline:
                if runner.cancel(slow_id):
                    cancelled = True
                    break
                time.sleep(0.05)
            assert cancelled is True
            slow_rec = runner.wait(slow_id, timeout=5.0)
            assert slow_rec.status == JobStatus.CANCELLED
        finally:
            runner.shutdown()


class TestProjectCache:
    """Mtime-keyed .qfep_gui_cache/ persistence and invalidation."""

    def test_cache_hit_and_mtime_invalidation(self, tmp_path):
        src_file = tmp_path / "qfep.out"
        src_file.write_text("dG = -1.23\n", encoding="utf-8")

        cache = ProjectCache(tmp_path)
        calls = {"n": 0}

        def _compute():
            calls["n"] += 1
            return {"dG": -1.23, "calls": calls["n"]}

        first = cache.get_or_compute("edge_1", [src_file], _compute)
        assert first == {"dG": -1.23, "calls": 1}
        assert cache.stats()["entries"] == 1

        # Second read hits disk cache without calling compute_fn
        second = cache.get_or_compute("edge_1", [src_file], _compute)
        assert second == {"dG": -1.23, "calls": 1}
        assert calls["n"] == 1

        # Updating file size/mtime invalidates cached entry cleanly
        src_file.write_text("dG = -2.34 (updated)\n", encoding="utf-8")
        os.utime(src_file, ns=(src_file.stat().st_atime_ns, src_file.stat().st_mtime_ns + 1_000_000))
        third = cache.get_or_compute("edge_1", [src_file], _compute)
        assert third == {"dG": -1.23, "calls": 2}
        assert calls["n"] == 2

        assert cache.invalidate("edge_1") == 1
        assert cache.stats()["entries"] == 0


class TestHPCBackends:
    """Tier 1 OfflineBundleBackend and Tier 2 mocked SSHSlurmBackend."""

    def test_offline_backend_workflow(self, tmp_path):
        bundle = tmp_path / "bundle"
        bundle.mkdir()
        (bundle / "submit_all.sh").write_text("#!/bin/bash\nsbatch run.sh\n", encoding="utf-8")
        (bundle / "qfep.out").write_text("# Part 6: BAR\n", encoding="utf-8")
        (bundle / "traj.dcd").write_bytes(b"DCD")

        backend = OfflineBundleBackend()
        assert backend.tier == "offline"
        assert backend.is_connected() is True
        assert backend.is_remote_connected() is False

        push_res = backend.push_bundle(bundle)
        assert push_res.ok is True
        assert "submit_all.sh" in push_res.files_transferred

        sub_res = backend.submit(bundle, script_name="submit_all.sh", array="1-3")
        assert sub_res.ok is True
        assert sub_res.command == ["sbatch", "--array=1-3", "submit_all.sh"]
        assert (bundle / ".offline_submit_plan.json").is_file()

        resub_path = backend.write_resubmit_script(bundle, "#!/bin/bash\nsbatch --array=2 run.sh\n")
        assert resub_path.is_file()
        assert bool(resub_path.stat().st_mode & stat.S_IXUSR)

        pull_no_dcd = backend.pull_results(None, bundle, include_trajectories=False)
        assert "qfep.out" in pull_no_dcd.files_transferred
        assert "traj.dcd" not in pull_no_dcd.files_transferred

        pull_with_dcd = backend.pull_results(None, bundle, include_trajectories=True)
        assert "traj.dcd" in pull_with_dcd.files_transferred

    def test_ssh_slurm_backend_with_mock_runner(self, tmp_path):
        calls = []

        def fake_runner(cmd, **kwargs):
            calls.append(cmd)
            joined = " ".join(cmd)
            if "-O check" in joined:
                return subprocess.CompletedProcess(cmd, 0, stdout="Master running\n", stderr="")
            if "rsync" in cmd[0]:
                return subprocess.CompletedProcess(cmd, 0, stdout="sent 123 bytes\n", stderr="")
            if "sbatch" in joined or "submit_all.sh" in joined:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="Submitted batch job 100001\nSubmitted water: 1.elec=100002\n",
                    stderr="",
                )
            if "squeue" in joined:
                return subprocess.CompletedProcess(
                    cmd,
                    0,
                    stdout="100001_1|qabfe_wa|RUNNING|cpu_jobs|1:23|(None)\n100002_[1-5]|qabfe_wa|PENDING|cpu_jobs|0:00|(Dependency)\n",
                    stderr="",
                )
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

        cfg = SSHSlurmConfig(
            host="hpc.example.edu",
            user="alice",
            remote_base_dir="/scratch/alice/runs",
            control_path="/tmp/cm-test",
        )
        backend = get_hpc_backend(cfg, runner=fake_runner)
        assert isinstance(backend, SSHSlurmBackend)
        assert backend.tier == "ssh_slurm"

        push_res = backend.push_bundle(tmp_path)
        assert push_res.ok is True
        assert "--exclude" in push_res.command
        assert "*.dcd" in push_res.command
        assert "BatchMode=yes" in " ".join(push_res.command)

        sub_res = backend.submit("/remote/run1", script_name="resubmit_selected.sh", array="2,4")
        assert sub_res.ok is True
        assert sub_res.job_ids == ["100001", "100002"]
        assert "--array=2,4" in " ".join(sub_res.command)

        jobs = backend.poll_status(job_ids=["100001", "100002"])
        assert len(jobs) == 2
        assert jobs[0].job_id == "100001_1"
        assert jobs[0].state == "RUNNING"
        assert jobs[1].job_id == "100002_[1-5]"
        assert jobs[1].reason == "(Dependency)"

        pull_res = backend.pull_results("/remote/run1", tmp_path / "pulled", include_trajectories=False)
        assert pull_res.ok is True
        assert "--exclude" in pull_res.command
        assert "*.dcd" in pull_res.command

    def test_get_hpc_backend_falls_back_to_offline_when_socket_down(self):
        def failing_runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="No ControlMaster")

        cfg = SSHSlurmConfig(host="hpc.example.edu", control_path="/tmp/missing")
        backend = get_hpc_backend(cfg, runner=failing_runner)
        assert isinstance(backend, OfflineBundleBackend)


class TestComponentsAndClusterTab:
    """Project directory detection, 3D viewer spec, and ~/.qgui/clusters.json management."""

    def test_detect_project_layout_variants(self, tmp_path):
        assert detect_project_layout(None)["workflow"] == "unknown"
        assert detect_project_layout(tmp_path / "does_not_exist")["exists"] is False

        qlig_dir = tmp_path / "qlig"
        (qlig_dir / "1.water").mkdir(parents=True)
        (qlig_dir / "2.protein").mkdir(parents=True)
        assert detect_project_layout(qlig_dir)["workflow"] == "qligfep"

        qres_dir = tmp_path / "qres"
        (qres_dir / "protein").mkdir(parents=True)
        (qres_dir / "tripeptide").mkdir(parents=True)
        assert detect_project_layout(qres_dir)["workflow"] == "qresfep"

        qabfe_dir = tmp_path / "qabfe"
        qabfe_dir.mkdir()
        (qabfe_dir / "run_manifest.json").write_text("{}", encoding="utf-8")
        assert detect_project_layout(qabfe_dir)["workflow"] == "qabfe"

        manifest_dir = tmp_path / "with_manifest"
        manifest_dir.mkdir()
        (manifest_dir / "qfep_project.json").write_text(json.dumps({"workflow": "qligfep"}), encoding="utf-8")
        detected = detect_project_layout(manifest_dir)
        assert detected["has_manifest"] is True
        assert detected["workflow"] == "qligfep"

    def test_mol_viewer_spec_and_theme_palettes(self, tmp_path):
        light = get_3d_palette("light")
        dark = get_3d_palette("dark")
        assert light["background"] == "#FBF9F3"
        assert dark["background"] == "#0B1A33"
        assert dark["receptor"] == "#F3EEDF"
        assert dark["ligand"] == "#D4AF5A"

        spec = build_mol_viewer_spec(
            theme="dark",
            receptor_path=tmp_path / "rec.pdb",
            ligand_paths=[tmp_path / "lig.pdb"],
            sphere_center=(1.0, 2.0, 3.0),
            sphere_radius=25.0,
            restraint_atoms=[10, 11, 12],
            boresch_anchors={"p": [1, 2, 3], "l": [10, 11, 12]},
        )
        assert spec["theme"] == "dark"
        assert spec["sphere_radius"] == 25.0
        assert spec["palette"]["ligand"] == "#D4AF5A"

    def test_cluster_profiles_builtin_and_user_persistence(self, tmp_path):
        builtins = load_built_in_profiles()
        for expected in ("CSB", "SNELLIUS", "ILF", "ILF_SERIAL", "LOCAL"):
            assert expected in builtins
            # Must be cleanly JSON-serializable
            json.dumps(builtins[expected])

        clusters_json = tmp_path / ".qgui" / "clusters.json"
        assert load_user_profiles(clusters_json) == {}

        save_user_profile(
            "MY_CUSTOM_CLUSTER",
            {"NODES": "1", "NTASKS": "4", "TIME": "0-04:00:00", "ACCOUNT": "proj123", "USE_MPI": True},
            path=clusters_json,
        )
        save_user_profile(
            "ILF_SERIAL",
            {"NODES": "1", "NTASKS": "1", "ACCOUNT": "custom_acct", "USE_MPI": False},
            path=clusters_json,
        )

        merged = get_all_profiles(user_path=clusters_json)
        assert merged["MY_CUSTOM_CLUSTER"]["_source"] == "user"
        assert merged["ILF_SERIAL"]["_source"] == "override"
        assert merged["ILF_SERIAL"]["ACCOUNT"] == "custom_acct"

        assert delete_user_profile("MY_CUSTOM_CLUSTER", path=clusters_json) is True
        assert delete_user_profile("MISSING", path=clusters_json) is False
        assert "MY_CUSTOM_CLUSTER" not in load_user_profiles(clusters_json)


class TestMockedDashAppShell:
    """Exercise create_app() layout & callback wiring via lightweight Dash test doubles."""

    def test_create_app_with_mocked_dash_and_tab_registry(self, monkeypatch, tmp_path):
        class _DummyComponent:
            def __init__(self, *args, **kwargs):
                self.children = kwargs.get("children", args[0] if args else None)
                for k, v in kwargs.items():
                    setattr(self, k, v)

        class _DummyModule:
            def __getattr__(self, name):
                return _DummyComponent

        class _DummyDash:
            def __init__(self, name, **kwargs):
                self.name = name
                self.kwargs = kwargs
                self.index_string = ""
                self.layout = None
                self.callbacks = []

            def callback(self, *args, **kwargs):
                def _decorator(fn):
                    self.callbacks.append((args, kwargs, fn))
                    return fn
                return _decorator

        fake_dash = MagicMock()
        fake_dash.Dash = _DummyDash
        fake_dash.html = _DummyModule()
        fake_dash.dcc = _DummyModule()
        fake_dash.Input = lambda cid, prop: ("Input", cid, prop)
        fake_dash.Output = lambda cid, prop: ("Output", cid, prop)
        fake_dash.State = lambda cid, prop: ("State", cid, prop)
        fake_dash.callback_context = MagicMock(triggered=[])

        monkeypatch.setitem(sys.modules, "dash", fake_dash)
        monkeypatch.setitem(sys.modules, "dash_bootstrap_components", None)
        monkeypatch.setitem(sys.modules, "dash_molstar", None)

        app_mod = importlib.import_module("QligFEP.gui.app")
        app = app_mod.create_app(project_dir=tmp_path, theme="light")

        assert app.layout.id == "md3-root"
        assert getattr(app.layout, "data-md3-theme") == "light"
        assert "QligFEP" in app.qfep_tab_registry["qligfep"].label
        assert list(app.qfep_tab_registry.keys()) == ["qligfep", "qresfep", "qabfe"]
        assert "--md3-bg: #FBF9F3" in app.index_string
        assert "data:image/svg+xml;base64," in app.index_string
        assert len(app.callbacks) >= 15

        # Mode switch callback switches to setup on method card click
        mode_cb = app.callbacks[0][2]
        fake_dash.callback_context.triggered = [{"prop_id": "md3-method-card-qligfep.n_clicks", "value": 1}]
        assert mode_cb(1, 0, 0, {}, "analyze") == "setup"
