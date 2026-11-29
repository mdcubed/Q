"""Direct (on-cluster) Slurm backend + smart HPC-vs-local execution environment dispatch.

When the Q-FEP GUI runs *on* an HPC login node (``sbatch`` / ``squeue`` on ``PATH``),
:class:`DirectSlurmBackend` submits bundles locally without any SSH hop.  On a laptop /
workstation the GUI falls back to the opt-in SSH ControlMaster tier or to the zero-network
offline tier which only writes Slurm wrappers and prints copy-paste instructions.

Python 3.6 compatible (no ``from __future__ import annotations``, no PEP 585/604 syntax).
"""

import os
import shlex
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .base import HPCBackend, RemoteJobStatus, SubmitResult, TransferResult
from .offline import OfflineBundleBackend, _copy_tree_merge

ORCHESTRATOR_SCRIPTS = ("submit_all.sh", "FEP_submit.sh")

MODE_LABELS = {
    "direct_slurm": {
        "label": "HPC Environment Detected (Slurm Direct)",
        "primary_action_label": "Submit Jobs to Cluster Now",
        "secondary_action_label": "Write Slurm Wrappers Only",
        "description": "sbatch/squeue found on PATH: jobs are submitted directly from this node.",
    },
    "ssh_slurm": {
        "label": "HPC SSH ControlMaster Active",
        "primary_action_label": "Push & Submit to Cluster",
        "secondary_action_label": "Write Bundle Only",
        "description": "Active OpenSSH ControlMaster socket: bundle is rsynced and submitted remotely.",
    },
    "offline": {
        "label": "Local Workstation \u2014 Slurm Scripts Only",
        "primary_action_label": "Write Slurm Wrappers & Bundle",
        "secondary_action_label": "Show Manual Submit Commands",
        "description": "No scheduler detected: Slurm wrappers are written for manual copy & submission.",
    },
}


def _which(binary: str) -> Optional[str]:
    """Resolve ``binary`` on ``PATH`` (looked up at call time so tests can monkeypatch)."""
    return shutil.which(binary)


def _parse_job_ids(stdout: str) -> List[str]:
    from .ssh_slurm import _parse_submitted_job_ids

    return _parse_submitted_job_ids(stdout or "")


def _parse_squeue_lines(stdout: str) -> List[RemoteJobStatus]:
    statuses = []  # type: List[RemoteJobStatus]
    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        cols = [c.strip() for c in line.split("|")]
        while len(cols) < 6:
            cols.append("")
        statuses.append(
            RemoteJobStatus(
                job_id=cols[0],
                name=cols[1],
                state=cols[2],
                partition=cols[3],
                elapsed=cols[4],
                reason=cols[5],
                raw=line,
            )
        )
    return statuses


class DirectSlurmBackend(HPCBackend):
    """Submit and poll Slurm jobs directly on the current (login) node via local binaries."""

    tier = "direct_slurm"

    def __init__(
        self,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
        sbatch_binary: str = "sbatch",
        squeue_binary: str = "squeue",
        timeout_s: int = 120,
        user: Optional[str] = None,
    ) -> None:
        self._runner = runner or subprocess.run
        self.sbatch_binary = sbatch_binary
        self.squeue_binary = squeue_binary
        self.timeout_s = timeout_s
        self.user = user

    # ------------------------------------------------------------------ detection
    @staticmethod
    def detect(sbatch_binary: str = "sbatch", squeue_binary: str = "squeue") -> Dict[str, Optional[str]]:
        """Return resolved ``sbatch`` / ``squeue`` paths (``None`` when missing)."""
        return {"sbatch": _which(sbatch_binary), "squeue": _which(squeue_binary)}

    @classmethod
    def is_available(cls, sbatch_binary: str = "sbatch") -> bool:
        """True when ``sbatch`` is on ``PATH`` (i.e. the GUI runs on an HPC node)."""
        return _which(sbatch_binary) is not None

    def is_connected(self) -> bool:
        """Direct mode is usable when ``sbatch`` is resolvable locally."""
        return _which(self.sbatch_binary) is not None

    @staticmethod
    def is_remote_connected() -> bool:
        """Direct mode never uses a remote SSH connection."""
        return False

    # ------------------------------------------------------------------ helpers
    def _run(self, cmd: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
        return self._runner(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=self.timeout_s,
            check=False,
        )

    def build_submit_command(self, script_name: str = "submit_all.sh", array: Optional[str] = None) -> List[str]:
        """Return the local command used for submission (``bash`` for orchestrators, else ``sbatch``)."""
        base = os.path.basename(script_name)
        if base in ORCHESTRATOR_SCRIPTS and array is None:
            return ["bash", script_name]
        cmd = [self.sbatch_binary]
        if array:
            cmd.append("--array={0}".format(array))
        cmd.append(script_name)
        return cmd

    # ------------------------------------------------------------------ HPCBackend API
    def push_bundle(self, local_dir: Union[Path, str], remote_dir: Optional[str] = None) -> TransferResult:
        """Bundles are already on the cluster filesystem; optionally copy into ``remote_dir``."""
        src = Path(local_dir)
        if not src.exists():
            return TransferResult(ok=False, returncode=1, stderr="Local bundle directory does not exist: {0}".format(src))
        if remote_dir and Path(remote_dir).resolve() != src.resolve():
            copied = _copy_tree_merge(src, Path(remote_dir))
            return TransferResult(ok=True, stdout="Copied bundle to {0}".format(remote_dir), files_transferred=copied)
        files = sorted(str(p.relative_to(src)) for p in src.rglob("*") if p.is_file())
        return TransferResult(ok=True, stdout="Bundle ready on cluster filesystem at {0}".format(src), files_transferred=files)

    def submit(
        self,
        workdir: Union[Path, str],
        script_name: str = "submit_all.sh",
        array: Optional[str] = None,
    ) -> SubmitResult:
        """Run ``bash submit_all.sh`` / ``bash FEP_submit.sh`` or ``sbatch [--array] script`` locally."""
        root = Path(workdir)
        script_path = root / script_name
        if not script_path.exists():
            return SubmitResult(
                ok=False,
                returncode=1,
                stderr="Submission script not found: {0}".format(script_path),
                script_path=str(script_path),
            )
        cmd = self.build_submit_command(script_name, array=array)
        try:
            proc = self._run(cmd, cwd=str(root))
        except Exception as exc:  # pragma: no cover - defensive (missing bash, timeout)
            return SubmitResult(ok=False, returncode=127, stderr=str(exc), command=cmd, script_path=str(script_path))
        stdout = proc.stdout or ""
        return SubmitResult(
            ok=proc.returncode == 0,
            job_ids=_parse_job_ids(stdout),
            returncode=proc.returncode,
            stdout=stdout,
            stderr=proc.stderr or "",
            command=cmd,
            script_path=str(script_path),
            metadata={"mode": "direct_slurm", "workdir": str(root)},
        )

    def poll_status(
        self,
        job_ids: Optional[Sequence[str]] = None,
        user: Optional[str] = None,
    ) -> List[RemoteJobStatus]:
        """Query local ``squeue -h -o '%i|%j|%T|%P|%M|%R'``."""
        cmd = [self.squeue_binary, "-h", "-o", "%i|%j|%T|%P|%M|%R"]
        if job_ids:
            cmd.extend(["-j", ",".join(str(j) for j in job_ids)])
        else:
            who = user or self.user or os.environ.get("USER")
            if who:
                cmd.extend(["-u", str(who)])
        try:
            proc = self._run(cmd)
        except Exception:
            return []
        if proc.returncode != 0:
            return []
        return _parse_squeue_lines(proc.stdout or "")

    def pull_results(
        self,
        remote_dir: Optional[str],
        local_dir: Union[Path, str],
        include_trajectories: bool = False,
    ) -> TransferResult:
        """Results live on the shared filesystem; scan ``remote_dir`` (or ``local_dir``) directly."""
        target = Path(remote_dir) if remote_dir else Path(local_dir)
        return OfflineBundleBackend().pull_results(None, target, include_trajectories=include_trajectories)

    def write_resubmit_script(
        self,
        workdir: Union[Path, str],
        content: str,
        filename: str = "resubmit_selected.sh",
    ) -> Path:
        """Write an executable targeted resubmission script in ``workdir``."""
        return OfflineBundleBackend().write_resubmit_script(workdir, content, filename=filename)


# ---------------------------------------------------------------------------
# Execution environment detection
# ---------------------------------------------------------------------------


def _backend_ssh_usable(hpc_backend: Optional[HPCBackend]) -> bool:
    if hpc_backend is None or getattr(hpc_backend, "tier", "") != "ssh_slurm":
        return False
    try:
        return bool(hpc_backend.is_connected())
    except Exception:
        return False


def detect_execution_environment(hpc_backend: Optional[HPCBackend] = None) -> Dict[str, Any]:
    """Classify where the GUI runs: ``direct_slurm`` | ``ssh_slurm`` | ``offline``.

    Returns ``{"mode", "can_submit_now", "label", "primary_action_label",
    "secondary_action_label", "description", "sbatch_path"}``.
    """
    sbatch_path = _which("sbatch")
    if sbatch_path is not None or getattr(hpc_backend, "tier", "") == "direct_slurm":
        mode = "direct_slurm"
        can_submit = sbatch_path is not None or bool(getattr(hpc_backend, "is_connected", lambda: False)())
    elif _backend_ssh_usable(hpc_backend):
        mode = "ssh_slurm"
        can_submit = True
    else:
        mode = "offline"
        can_submit = False
    info = dict(MODE_LABELS[mode])
    info.update({"mode": mode, "can_submit_now": bool(can_submit), "sbatch_path": sbatch_path or ""})
    return info


# ---------------------------------------------------------------------------
# Bundle wrapper confirmation + submission dispatch
# ---------------------------------------------------------------------------


def _make_executable(path: Path) -> None:
    try:
        os.chmod(str(path), os.stat(str(path)).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def _collect_bundle_scripts(root: Path) -> Dict[str, List[str]]:
    fep_submit = sorted(str(p.relative_to(root)) for p in root.rglob("FEP_submit.sh") if p.is_file())
    run_scripts = sorted(
        str(p.relative_to(root))
        for p in root.rglob("run*.sh")
        if p.is_file() and p.name not in ("run_all.sh",)
    )
    return {"fep_submit": fep_submit, "run_scripts": run_scripts}


def _write_submit_all(root: Path, fep_submit: Sequence[str]) -> Path:
    """Write a robust ``submit_all.sh`` looping over every ``FEP_submit.sh`` in the bundle."""
    lines = [
        "#!/bin/bash",
        "# Generated by Q-FEP GUI: submits every FEP_submit.sh found in this bundle.",
        "set -uo pipefail",
        'cd "$(dirname "$0")"',
    ]
    if fep_submit:
        for rel in fep_submit:
            parent = str(Path(rel).parent)
            lines.append('(cd {0} && bash FEP_submit.sh)'.format(shlex.quote(parent)))
    else:
        lines.extend(
            [
                "found=0",
                "while IFS= read -r -d '' script; do",
                '  found=1; (cd "$(dirname "$script")" && bash FEP_submit.sh)',
                "done < <(find . -name FEP_submit.sh -print0 | sort -z)",
                '[ "$found" = 1 ] || echo "No FEP_submit.sh found (run the qligfep setup commands first)."',
            ]
        )
    path = root / "submit_all.sh"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _manual_commands(root: Path, mode: str, backend: Optional[HPCBackend]) -> List[str]:
    quoted = shlex.quote(str(root))
    if mode == "direct_slurm":
        return ["cd {0} && bash submit_all.sh".format(quoted), "squeue -u $USER"]
    cfg = getattr(backend, "config", None)
    host = cfg.target_host() if cfg is not None and hasattr(cfg, "target_host") else "<user>@<cluster>"
    base = getattr(cfg, "remote_base_dir", "") if cfg is not None else ""
    remote_dir = "{0}/{1}".format(base.rstrip("/"), root.name) if base else "<remote_dir>/{0}".format(root.name)
    return [
        "rsync -avz --exclude '*.dcd' {0}/ {1}:{2}/".format(quoted, host, shlex.quote(remote_dir)),
        "ssh {0} 'cd {1} && bash submit_all.sh'".format(host, shlex.quote(remote_dir)),
        "ssh {0} 'squeue -u $USER'".format(host),
    ]


def dispatch_bundle_submission(
    bundle_dir: Union[str, Path],
    *,
    backend: Optional[HPCBackend] = None,
    runner: Optional[Any] = None,
    submit_now: bool = False,
) -> Dict[str, Any]:
    """Confirm Slurm wrappers in ``bundle_dir`` and either submit now or return manual instructions.

    ``runner`` may be a :class:`QligFEP.gui.jobs.JobRunner` (non-blocking, log-streamed
    submission) or a ``subprocess.run``-compatible callable (synchronous direct submission).
    """
    root = Path(bundle_dir)
    env = detect_execution_environment(backend)
    result = {
        "ok": False,
        "mode": env["mode"],
        "label": env["label"],
        "can_submit_now": env["can_submit_now"],
        "submitted": False,
        "job_id": None,
        "job_ids": [],
        "command": [],
        "scripts": {},
        "manual_commands": [],
        "instructions": "",
        "message": "",
    }  # type: Dict[str, Any]
    if not root.is_dir():
        result["message"] = "Bundle directory does not exist: {0}".format(root)
        return result

    scripts = _collect_bundle_scripts(root)
    submit_all = root / "submit_all.sh"
    wrote_submit_all = False
    if not submit_all.is_file():
        _write_submit_all(root, scripts["fep_submit"])
        wrote_submit_all = True
    for rel in [str(submit_all.relative_to(root))] + scripts["fep_submit"] + scripts["run_scripts"]:
        _make_executable(root / rel)
    scripts["submit_all"] = "submit_all.sh"
    scripts["wrote_submit_all"] = wrote_submit_all
    result["scripts"] = scripts
    needs_setup = not scripts["fep_submit"] and (root / "setup_qligfep.sh").is_file()
    scripts["needs_setup"] = needs_setup
    manual = _manual_commands(root, env["mode"], backend)
    if needs_setup:
        setup_cmd = "cd {0} && bash setup_qligfep.sh   # generate FEP_* inputs + FEP_submit.sh first".format(
            shlex.quote(str(root))
        )
        manual = [setup_cmd] + manual
    result["manual_commands"] = manual
    result["instructions"] = "\n".join(
        ["# {0}".format(env["label"]), "# Submit this bundle manually:"] + result["manual_commands"]
    )

    has_job_runner = runner is not None and hasattr(runner, "submit_subprocess")
    if not (submit_now and env["can_submit_now"]):
        result["ok"] = True
        result["message"] = "Slurm wrappers ready ({0} FEP_submit.sh, {1} run*.sh). {2}".format(
            len(scripts["fep_submit"]),
            len(scripts["run_scripts"]),
            "Copy the commands below to submit." if not env["can_submit_now"] else "Ready to submit.",
        )
        return result

    if env["mode"] == "direct_slurm":
        cmd = (
            ["bash", "-c", "bash setup_qligfep.sh && bash submit_all.sh"]
            if needs_setup
            else ["bash", "submit_all.sh"]
        )
        result["command"] = cmd
        if has_job_runner:
            job_id = runner.submit_subprocess(
                "Slurm submit: {0}".format(root.name),
                cmd,
                cwd=str(root),
                metadata={"kind": "slurm_submit", "bundle": str(root), "mode": "direct_slurm"},
            )
            result.update({"ok": True, "submitted": True, "job_id": job_id})
            result["message"] = "Submitting {0} via local sbatch (job log streaming: {1}).".format(root.name, job_id)
            return result
        direct = backend if getattr(backend, "tier", "") == "direct_slurm" else DirectSlurmBackend(
            runner=runner if callable(runner) else None
        )
        if not needs_setup:
            sub = direct.submit(root, "submit_all.sh")
        else:
            proc = direct._run(cmd, cwd=str(root))
            sub = SubmitResult(
                ok=proc.returncode == 0,
                job_ids=_parse_job_ids(proc.stdout or ""),
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                command=cmd,
                script_path=str(root / "submit_all.sh"),
            )
        result.update(
            {
                "ok": sub.ok,
                "submitted": sub.ok,
                "job_ids": sub.job_ids,
                "stdout": sub.stdout,
                "stderr": sub.stderr,
                "message": (
                    "Submitted {0} Slurm job(s): {1}".format(len(sub.job_ids), ", ".join(sub.job_ids))
                    if sub.ok
                    else "Submission failed (rc={0}): {1}".format(sub.returncode, sub.stderr.strip())
                ),
            }
        )
        return result

    # ssh_slurm: push + remote submit
    def _push_and_submit() -> Dict[str, Any]:
        push = backend.push_bundle(root)
        print(push.stdout or "")
        if not push.ok:
            raise RuntimeError("rsync failed: " + (push.stderr or "").strip())
        cfg = getattr(backend, "config", None)
        base = getattr(cfg, "remote_base_dir", "") if cfg is not None else ""
        remote_dir = "{0}/{1}".format(base.rstrip("/"), root.name) if base else root.name
        sub = backend.submit(remote_dir, "submit_all.sh")
        print(sub.stdout or "")
        if not sub.ok:
            raise RuntimeError("remote submission failed: " + (sub.stderr or "").strip())
        return {"job_ids": sub.job_ids, "remote_dir": remote_dir}

    result["command"] = ["rsync", "ssh", "bash submit_all.sh"]
    if has_job_runner:
        job_id = runner.submit_callable(
            "Push & submit: {0}".format(root.name),
            _push_and_submit,
            metadata={"kind": "slurm_submit", "bundle": str(root), "mode": "ssh_slurm"},
        )
        result.update({"ok": True, "submitted": True, "job_id": job_id})
        result["message"] = "Pushing {0} and submitting over SSH (job log streaming: {1}).".format(root.name, job_id)
        return result
    try:
        out = _push_and_submit()
    except Exception as exc:
        result["message"] = str(exc)
        return result
    result.update({"ok": True, "submitted": True, "job_ids": out["job_ids"]})
    result["message"] = "Submitted {0} Slurm job(s) on {1}".format(len(out["job_ids"]), out["remote_dir"])
    return result


__all__ = [
    "DirectSlurmBackend",
    "MODE_LABELS",
    "detect_execution_environment",
    "dispatch_bundle_submission",
]
