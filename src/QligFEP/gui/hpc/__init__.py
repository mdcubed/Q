"""Two-tier HPC transport adapters (Tier 1 offline default, Tier 2 opt-in SSH/Slurm)."""

from .base import HPCBackend, RemoteJobStatus, SubmitResult, TransferResult
from .offline import LIGHTWEIGHT_RESULT_PATTERNS, OfflineBundleBackend
from .ssh_slurm import SSHSlurmBackend, SSHSlurmConfig, get_hpc_backend

__all__ = [
    "HPCBackend",
    "LIGHTWEIGHT_RESULT_PATTERNS",
    "OfflineBundleBackend",
    "RemoteJobStatus",
    "SSHSlurmBackend",
    "SSHSlurmConfig",
    "SubmitResult",
    "TransferResult",
    "get_hpc_backend",
]
