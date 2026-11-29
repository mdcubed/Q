"""Tier 2 opt-in SSH / Slurm adapter built on OpenSSH ControlMaster + rsync."""

import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .base import HPCBackend, RemoteJobStatus, SubmitResult, TransferResult
from .offline import OfflineBundleBackend

_SUBMITTED_BATCH_RE = re.compile(r"Submitted batch job\s+(\d+)")
_JID_KV_RE = re.compile(r"(?:[123]\.[a-z]+|jid_[a-z]+|job_id|jobid)=(\d+)", re.IGNORECASE)


class SSHSlurmConfig:
    """Configuration for an existing OpenSSH ``ControlMaster`` connection."""

    def __init__(
        self,
        host: str,
        remote_base_dir: str = "",
        user: Optional[str] = None,
        control_path: Optional[str] = None,
        ssh_binary: str = "ssh",
        rsync_binary: str = "rsync",
        sbatch_binary: str = "sbatch",
        squeue_binary: str = "squeue",
        timeout_s: int = 30,
    ) -> None:
        self.host = host
        self.remote_base_dir = remote_base_dir
        self.user = user
        self.control_path = control_path
        self.ssh_binary = ssh_binary
        self.rsync_binary = rsync_binary
        self.sbatch_binary = sbatch_binary
        self.squeue_binary = squeue_binary
        self.timeout_s = timeout_s

    def target_host(self) -> str:
        """Return ``user@host`` when ``user`` is specified, else ``host``."""
        if self.user and "@" not in self.host:
            return f"{self.user}@{self.host}"
        return self.host


class SSHSlurmBackend(HPCBackend):
    """Tier 2 opt-in HPC adapter using native ``ssh -O check``, ``rsync``, ``sbatch``, ``squeue``."""

    tier = "ssh_slurm"

    def __init__(
        self,
        config: SSHSlurmConfig,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        self.config = config
        self._runner = runner or subprocess.run

    def _ssh_base_args(self) -> List[str]:
        args = [self.config.ssh_binary, "-o", "BatchMode=yes"]
        if self.config.control_path:
            args.extend(["-o", f"ControlPath={self.config.control_path}"])
        return args

    def _run(self, cmd: List[str]) -> subprocess.CompletedProcess:
        return self._runner(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=self.config.timeout_s,
            check=False,
        )

    def check_connection(self) -> bool:
        """Verify an active OpenSSH ControlMaster socket via ``ssh -O check``."""
        cmd = [*self._ssh_base_args(), "-O", "check", self.config.target_host()]
        try:
            proc = self._run(cmd)
        except Exception:
            return False
        return proc.returncode == 0

    def is_connected(self) -> bool:
        """Alias for ``check_connection()``."""
        return self.check_connection()

    def _resolve_remote_dir(self, local_dir: Path, remote_dir: Optional[str]) -> str:
        if remote_dir:
            return remote_dir
        if self.config.remote_base_dir:
            return f"{self.config.remote_base_dir.rstrip('/')}/{local_dir.name}"
        return local_dir.name

    def _ssh_transport_string(self) -> str:
        parts = [self.config.ssh_binary, "-o", "BatchMode=yes"]
        if self.config.control_path:
            parts.extend(["-o", f"ControlPath={self.config.control_path}"])
        return " ".join(shlex.quote(p) for p in parts)

    def push_bundle(self, local_dir: Union[Path, str], remote_dir: Optional[str] = None) -> TransferResult:
        """Sync a prepared local bundle directory to the remote cluster via ``rsync -avz``."""
        src = Path(local_dir)
        dest_dir = self._resolve_remote_dir(src, remote_dir)
        remote_target = f"{self.config.target_host()}:{dest_dir.rstrip('/')}/"
        cmd = [
            self.config.rsync_binary,
            "-avz",
            "--exclude",
            "*.dcd",
            "--exclude",
            "*.xtc",
            "--exclude",
            "*.trr",
            "-e",
            self._ssh_transport_string(),
            f"{str(src).rstrip('/')}/",
            remote_target,
        ]
        proc = self._run(cmd)
        return TransferResult(
            ok=proc.returncode == 0,
            returncode=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            command=cmd,
        )

    def submit(
        self,
        workdir: Union[Path, str],
        script_name: str = "submit_all.sh",
        array: Optional[str] = None,
    ) -> SubmitResult:
        """Execute ``sbatch`` (or orchestrator ``bash``) on the remote cluster over SSH."""
        quoted_dir = shlex.quote(str(workdir))
        quoted_script = shlex.quote(script_name)
        if script_name.endswith("submit_all.sh") and array is None:
            remote_cmd = f"cd {quoted_dir} && bash {quoted_script}"
        else:
            array_flag = f" --array={shlex.quote(array)}" if array else ""
            remote_cmd = f"cd {quoted_dir} && {shlex.quote(self.config.sbatch_binary)}{array_flag} {quoted_script}"

        cmd = [*self._ssh_base_args(), self.config.target_host(), remote_cmd]
        proc = self._run(cmd)
        stdout = proc.stdout or ""
        job_ids = _parse_submitted_job_ids(stdout)
        return SubmitResult(
            ok=proc.returncode == 0,
            job_ids=job_ids,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=proc.stderr or "",
            command=cmd,
            script_path=f"{str(workdir).rstrip('/')}/{script_name}",
        )

    def poll_status(
        self,
        job_ids: Optional[Sequence[str]] = None,
        user: Optional[str] = None,
    ) -> List[RemoteJobStatus]:
        """Poll ``squeue`` over SSH and return parsed ``RemoteJobStatus`` records."""
        parts = [self.config.squeue_binary, "-h", "-o", "%i|%j|%T|%P|%M|%R"]
        if job_ids:
            parts.extend(["-j", ",".join(str(j) for j in job_ids)])
        elif user or self.config.user:
            parts.extend(["-u", str(user or self.config.user)])

        remote_cmd = " ".join(shlex.quote(p) for p in parts)
        cmd = [*self._ssh_base_args(), self.config.target_host(), remote_cmd]
        proc = self._run(cmd)
        if proc.returncode != 0:
            return []

        statuses = []  # type: List[RemoteJobStatus]
        for raw_line in (proc.stdout or "").splitlines():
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

    def pull_results(
        self,
        remote_dir: Optional[str],
        local_dir: Union[Path, str],
        include_trajectories: bool = False,
    ) -> TransferResult:
        """Pull lightweight result files via ``rsync``, skipping ``*.dcd`` by default."""
        dst = Path(local_dir)
        dst.mkdir(parents=True, exist_ok=True)
        src_dir = remote_dir or self.config.remote_base_dir
        if not src_dir:
            return TransferResult(
                ok=False,
                returncode=1,
                stderr="remote_dir must be specified when remote_base_dir is empty",
            )

        cmd = [
            self.config.rsync_binary,
            "-avz",
            "-e",
            self._ssh_transport_string(),
            "--include",
            "*/",
            "--include",
            "qfep.out",
            "--include",
            "slurm*.out",
            "--include",
            "*.boresch",
            "--include",
            "*.fhe",
            "--include",
            "abfe_results.*",
            "--include",
            "neq_*.log",
            "--include",
            "run_manifest.json",
            "--include",
            "qfep_project.json",
        ]
        if include_trajectories:
            cmd.extend(["--include", "*.dcd"])
        else:
            cmd.extend(["--exclude", "*.dcd"])
        cmd.extend(["--exclude", "*", f"{self.config.target_host()}:{src_dir.rstrip('/')}/", f"{str(dst).rstrip('/')}/"])

        proc = self._run(cmd)
        return TransferResult(
            ok=proc.returncode == 0,
            returncode=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            command=cmd,
        )


def _parse_submitted_job_ids(stdout: str) -> List[str]:
    """Extract Slurm JobIDs from standard ``sbatch`` and ``submit_all.sh`` output."""
    found = []  # type: List[str]
    for match in _SUBMITTED_BATCH_RE.finditer(stdout):
        found.append(match.group(1))
    for match in _JID_KV_RE.finditer(stdout):
        jid = match.group(1)
        if jid not in found:
            found.append(jid)
    return found


def get_hpc_backend(
    config: Optional[Union[SSHSlurmConfig, Dict[str, Any]]] = None,
    runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    *,
    auto_detect: bool = False,
) -> HPCBackend:
    """Return Tier 2 ``SSHSlurmBackend`` if configured and connected, else Tier 1 offline.

    An explicit ``config`` always takes precedence. With ``auto_detect=True`` and no usable
    SSH config, a ``DirectSlurmBackend`` is returned when ``sbatch`` is on ``PATH`` (i.e. the
    GUI runs on an HPC login node).
    """

    def _fallback() -> HPCBackend:
        if auto_detect:
            from .direct_slurm import DirectSlurmBackend

            if DirectSlurmBackend.is_available():
                return DirectSlurmBackend(runner=runner)
        return OfflineBundleBackend()

    if config is None:
        return _fallback()
    cfg = config if isinstance(config, SSHSlurmConfig) else SSHSlurmConfig(**config)
    if not cfg.host:
        return _fallback()
    backend = SSHSlurmBackend(cfg, runner=runner)
    if backend.check_connection():
        return backend
    return _fallback()


__all__ = ["SSHSlurmBackend", "SSHSlurmConfig", "get_hpc_backend"]
