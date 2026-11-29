"""Tier 1 offline cluster bundle backend (zero SSH or network assumptions)."""

import json
import os
import shutil
from pathlib import Path
from typing import List, Optional, Sequence, Set, Union

from .base import HPCBackend, RemoteJobStatus, SubmitResult, TransferResult

LIGHTWEIGHT_RESULT_PATTERNS = (
    "qfep.out",
    "slurm*.out",
    "*.boresch",
    "*.fhe",
    "abfe_results.*",
    "neq_*.log",
    "run_manifest.json",
    "qfep_project.json",
)


def _copy_tree_merge(src: Path, dst: Path) -> List[str]:
    """Copy ``src`` directory tree into ``dst`` compatibly on Python 3.6+."""
    copied = []  # type: List[str]
    for path in src.rglob("*"):
        rel = path.relative_to(src)
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(target))
            copied.append(str(rel))
    return sorted(copied)


class OfflineBundleBackend(HPCBackend):
    """Default zero-network backend for cluster bundle inspection and script writing."""

    tier = "offline"

    def is_connected(self) -> bool:
        """Tier 1 offline mode is always available locally without remote SSH."""
        return True

    @staticmethod
    def is_remote_connected() -> bool:
        """Always False in Tier 1 offline mode."""
        return False

    def push_bundle(self, local_dir: Union[Path, str], remote_dir: Optional[str] = None) -> TransferResult:
        """Validate a local bundle directory (and copy locally only if ``remote_dir`` is given)."""
        src = Path(local_dir)
        if not src.exists():
            return TransferResult(
                ok=False,
                returncode=1,
                stderr=f"Local bundle directory does not exist: {src}",
            )

        if remote_dir:
            dst = Path(remote_dir)
            copied = _copy_tree_merge(src, dst)
            return TransferResult(
                ok=True,
                returncode=0,
                stdout=f"Copied local bundle to {dst}",
                files_transferred=copied,
            )

        files = [str(p.relative_to(src)) for p in src.rglob("*") if p.is_file()]
        return TransferResult(
            ok=True,
            returncode=0,
            stdout=f"Offline bundle ready at {src}",
            files_transferred=sorted(files),
        )

    def submit(
        self,
        workdir: Union[Path, str],
        script_name: str = "submit_all.sh",
        array: Optional[str] = None,
    ) -> SubmitResult:
        """Record an offline submission plan without calling ``sbatch``."""
        root = Path(workdir)
        script_path = root / script_name
        if not script_path.exists():
            return SubmitResult(
                ok=False,
                returncode=1,
                stderr=f"Submission script not found: {script_path}",
                script_path=str(script_path),
            )

        cmd = ["sbatch"]
        if array:
            cmd.append(f"--array={array}")
        cmd.append(script_name)

        plan_path = root / ".offline_submit_plan.json"
        plan_payload = {
            "mode": "offline",
            "workdir": str(root),
            "script": script_name,
            "recommended_command": " ".join(cmd),
        }
        plan_path.write_text(json.dumps(plan_payload, indent=2), encoding="utf-8")

        return SubmitResult(
            ok=True,
            job_ids=[],
            returncode=0,
            stdout=f"Offline mode: copy {root} to your HPC cluster and run `{plan_payload['recommended_command']}`.",
            command=cmd,
            script_path=str(script_path),
            metadata=plan_payload,
        )

    def write_resubmit_script(
        self,
        workdir: Union[Path, str],
        content: str,
        filename: str = "resubmit_selected.sh",
    ) -> Path:
        """Write an executable targeted resubmission script in ``workdir``."""
        root = Path(workdir)
        root.mkdir(parents=True, exist_ok=True)
        out_path = root / filename
        out_path.write_text(content, encoding="utf-8")
        os.chmod(str(out_path), 0o755)
        return out_path

    def poll_status(
        self,
        job_ids: Optional[Sequence[str]] = None,
        user: Optional[str] = None,
    ) -> List[RemoteJobStatus]:
        """Offline mode does not query a remote scheduler."""
        return []

    def pull_results(
        self,
        remote_dir: Optional[str],
        local_dir: Union[Path, str],
        include_trajectories: bool = False,
    ) -> TransferResult:
        """Scan local directory for lightweight Q-FEP output files."""
        target = Path(local_dir)
        if not target.exists():
            return TransferResult(
                ok=False,
                returncode=1,
                stderr=f"Local results directory does not exist: {target}",
            )

        matched = set()  # type: Set[str]
        for pattern in LIGHTWEIGHT_RESULT_PATTERNS:
            for path in target.rglob(pattern):
                if path.is_file():
                    matched.add(str(path.relative_to(target)))
        if include_trajectories:
            for path in target.rglob("*.dcd"):
                if path.is_file():
                    matched.add(str(path.relative_to(target)))

        return TransferResult(
            ok=True,
            returncode=0,
            stdout=f"Found {len(matched)} local result files in {target}",
            files_transferred=sorted(matched),
        )


__all__ = ["LIGHTWEIGHT_RESULT_PATTERNS", "OfflineBundleBackend"]
