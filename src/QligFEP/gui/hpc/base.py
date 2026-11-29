"""Abstract HPC backend interface for Q-FEP GUI (Tier 1 offline & Tier 2 SSH/Slurm)."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union


class RemoteJobStatus:
    """Normalized Slurm/scheduler job state returned by ``HPCBackend.poll_status``."""

    def __init__(
        self,
        job_id: str,
        name: str,
        state: str,
        partition: str = "",
        elapsed: str = "",
        reason: str = "",
        raw: str = "",
    ) -> None:
        self.job_id = job_id
        self.name = name
        self.state = state
        self.partition = partition
        self.elapsed = elapsed
        self.reason = reason
        self.raw = raw


class TransferResult:
    """Outcome of a bundle push or lightweight result pull operation."""

    def __init__(
        self,
        ok: bool,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        command: Optional[List[str]] = None,
        files_transferred: Optional[List[str]] = None,
    ) -> None:
        self.ok = ok
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.command = list(command or [])
        self.files_transferred = list(files_transferred or [])


class SubmitResult:
    """Outcome of submitting a cluster bundle or resubmission script."""

    def __init__(
        self,
        ok: bool,
        job_ids: Optional[List[str]] = None,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        command: Optional[List[str]] = None,
        script_path: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.ok = ok
        self.job_ids = list(job_ids or [])
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.command = list(command or [])
        self.script_path = script_path
        self.metadata = dict(metadata or {})


class HPCBackend(ABC):
    """Abstract interface separating local offline bundles from opt-in SSH/Slurm sync."""

    tier = "offline"

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True when the backend is ready to execute operations."""

    @abstractmethod
    def push_bundle(self, local_dir: Union[Path, str], remote_dir: Optional[str] = None) -> TransferResult:
        """Push a prepared simulation bundle or resubmission script."""

    @abstractmethod
    def submit(
        self,
        workdir: Union[Path, str],
        script_name: str = "submit_all.sh",
        array: Optional[str] = None,
    ) -> SubmitResult:
        """Submit a prepared cluster script (or generate local offline launch plan)."""

    @abstractmethod
    def poll_status(
        self,
        job_ids: Optional[Sequence[str]] = None,
        user: Optional[str] = None,
    ) -> List[RemoteJobStatus]:
        """Query scheduler status for active jobs."""

    @abstractmethod
    def pull_results(
        self,
        remote_dir: Optional[str],
        local_dir: Union[Path, str],
        include_trajectories: bool = False,
    ) -> TransferResult:
        """Pull lightweight simulation outputs (skipping ``*.dcd`` by default)."""


__all__ = ["HPCBackend", "RemoteJobStatus", "SubmitResult", "TransferResult"]
