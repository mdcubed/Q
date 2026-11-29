"""HPC transport adapters: offline bundles, opt-in SSH/Slurm, and direct on-cluster Slurm."""

from .base import HPCBackend, RemoteJobStatus, SubmitResult, TransferResult
from .direct_slurm import (
    MODE_LABELS,
    DirectSlurmBackend,
    detect_execution_environment,
    dispatch_bundle_submission,
)
from .offline import LIGHTWEIGHT_RESULT_PATTERNS, OfflineBundleBackend
from .ssh_slurm import SSHSlurmBackend, SSHSlurmConfig, get_hpc_backend

__all__ = [
    "DirectSlurmBackend",
    "HPCBackend",
    "LIGHTWEIGHT_RESULT_PATTERNS",
    "MODE_LABELS",
    "OfflineBundleBackend",
    "RemoteJobStatus",
    "SSHSlurmBackend",
    "SSHSlurmConfig",
    "SubmitResult",
    "TransferResult",
    "detect_execution_environment",
    "dispatch_bundle_submission",
    "get_hpc_backend",
]
