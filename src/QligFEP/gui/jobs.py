"""Non-blocking background job runner and live log ring buffer for Q-FEP GUI."""

import contextlib
import io
import os
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union


class JobStatus:
    """Normalized background job states."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class LogRingBuffer:
    """Thread-safe bounded ring buffer for streaming job log lines."""

    def __init__(self, maxlen: int = 2000) -> None:
        if maxlen <= 0:
            raise ValueError("maxlen must be > 0")
        self._buf = deque(maxlen=maxlen)  # type: deque
        self._lock = threading.Lock()

    def append(self, line: str) -> None:
        """Append one log line, stripping trailing newlines."""
        cleaned = line.rstrip("\r\n")
        with self._lock:
            self._buf.append(cleaned)

    def append_many(self, lines: Sequence[str]) -> None:
        """Append multiple log lines atomically."""
        with self._lock:
            for line in lines:
                self._buf.append(line.rstrip("\r\n"))

    def lines(self, limit: Optional[int] = None) -> List[str]:
        """Return buffered lines (optionally limited to the most recent ``limit``)."""
        with self._lock:
            data = list(self._buf)
        if limit is not None and limit >= 0:
            return data[-limit:] if limit > 0 else []
        return data

    def text(self, limit: Optional[int] = None) -> str:
        """Return buffered lines joined with newlines."""
        return "\n".join(self.lines(limit=limit))

    def clear(self) -> None:
        """Clear all buffered lines."""
        with self._lock:
            self._buf.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)


class _RingBufferWriter(io.TextIOBase):
    """Stream adapter that flushes complete lines into one or more LogRingBuffers."""

    def __init__(self, *buffers: LogRingBuffer, prefix: str = "") -> None:
        self._buffers = buffers
        self._prefix = prefix
        self._partial = ""
        self._lock = threading.Lock()

    def write(self, s: str) -> int:
        if not s:
            return 0
        with self._lock:
            self._partial += s
            while "\n" in self._partial:
                line, self._partial = self._partial.split("\n", 1)
                formatted = f"{self._prefix}{line}" if self._prefix else line
                for buf in self._buffers:
                    buf.append(formatted)
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if self._partial:
                formatted = f"{self._prefix}{self._partial}" if self._prefix else self._partial
                for buf in self._buffers:
                    buf.append(formatted)
                self._partial = ""


class JobRecord:
    """Metadata and execution outcome for a background GUI job."""

    def __init__(
        self,
        job_id: str,
        name: str,
        kind: str,
        command: str,
        status: str = JobStatus.PENDING,
        created_at: Optional[float] = None,
        started_at: Optional[float] = None,
        finished_at: Optional[float] = None,
        returncode: Optional[int] = None,
        cwd: Optional[str] = None,
        error: Optional[str] = None,
        result: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.job_id = job_id
        self.name = name
        self.kind = kind
        self.command = command
        self.status = status
        self.created_at = time.time() if created_at is None else created_at
        self.started_at = started_at
        self.finished_at = finished_at
        self.returncode = returncode
        self.cwd = cwd
        self.error = error
        self.result = result
        self.metadata = dict(metadata or {})

    def copy(self) -> "JobRecord":
        """Return a shallow snapshot copy of this JobRecord."""
        return JobRecord(
            job_id=self.job_id,
            name=self.name,
            kind=self.kind,
            command=self.command,
            status=self.status,
            created_at=self.created_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            returncode=self.returncode,
            cwd=self.cwd,
            error=self.error,
            result=self.result,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-safe summary dictionary (excluding arbitrary return objects)."""
        return {
            "job_id": self.job_id,
            "name": self.name,
            "kind": self.kind,
            "command": self.command,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "cwd": self.cwd,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


class JobRunner:
    """Non-blocking background job manager with per-job and global log ring buffers."""

    def __init__(self, max_workers: int = 2, max_log_lines: int = 2000) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="qfep-gui-job")
        self._max_log_lines = max_log_lines
        self._lock = threading.Lock()
        self._jobs = {}  # type: Dict[str, JobRecord]
        self._futures = {}  # type: Dict[str, Future]
        self._procs = {}  # type: Dict[str, subprocess.Popen]
        self._job_logs = {}  # type: Dict[str, LogRingBuffer]
        self._global_logs = LogRingBuffer(maxlen=max_log_lines)

    def submit_callable(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> str:
        """Schedule a Python callable in the background worker pool."""
        job_id = uuid.uuid4().hex[:10]
        record = JobRecord(
            job_id=job_id,
            name=name,
            kind="callable",
            command=getattr(fn, "__qualname__", repr(fn)),
            metadata=dict(metadata or {}),
        )
        job_buf = LogRingBuffer(maxlen=self._max_log_lines)
        with self._lock:
            self._jobs[job_id] = record
            self._job_logs[job_id] = job_buf

        def _run() -> Any:
            self._mark_running(job_id)
            writer = _RingBufferWriter(job_buf, self._global_logs, prefix=f"[{name}] ")
            try:
                with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                    result = fn(*args, **kwargs)
                writer.flush()
            except Exception as exc:
                writer.flush()
                self._append_log(job_id, f"[ERROR] {type(exc).__name__}: {exc}")
                self._mark_finished(job_id, JobStatus.FAILED, returncode=1, error=str(exc))
                raise
            self._mark_finished(job_id, JobStatus.COMPLETED, returncode=0, result=result)
            return result

        future = self._executor.submit(_run)
        with self._lock:
            self._futures[job_id] = future
        return job_id

    def submit_subprocess(
        self,
        name: str,
        cmd: Union[Sequence[str], str],
        cwd: Optional[Union[str, Path]] = None,
        env: Optional[Dict[str, str]] = None,
        shell: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Schedule a subprocess and stream combined stdout/stderr into the log buffer."""
        job_id = uuid.uuid4().hex[:10]
        cmd_str = cmd if isinstance(cmd, str) else " ".join(str(x) for x in cmd)
        cwd_str = str(cwd) if cwd is not None else None
        record = JobRecord(
            job_id=job_id,
            name=name,
            kind="subprocess",
            command=cmd_str,
            cwd=cwd_str,
            metadata=dict(metadata or {}),
        )
        job_buf = LogRingBuffer(maxlen=self._max_log_lines)
        with self._lock:
            self._jobs[job_id] = record
            self._job_logs[job_id] = job_buf

        def _run_proc() -> int:
            self._mark_running(job_id)
            merged_env = os.environ.copy()
            if env:
                merged_env.update(env)
            try:
                proc = subprocess.Popen(
                    cmd if (shell or isinstance(cmd, str)) else [str(x) for x in cmd],
                    cwd=cwd_str,
                    env=merged_env,
                    shell=shell,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1,
                )
            except Exception as exc:
                self._append_log(job_id, f"[ERROR] Failed to start process: {exc}")
                self._mark_finished(job_id, JobStatus.FAILED, returncode=127, error=str(exc))
                return 127

            with self._lock:
                self._procs[job_id] = proc

            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log(job_id, line)
                proc.stdout.close()

            rc = proc.wait()
            with self._lock:
                self._procs.pop(job_id, None)
                current_status = self._jobs[job_id].status

            if current_status == JobStatus.CANCELLED:
                self._mark_finished(job_id, JobStatus.CANCELLED, returncode=rc)
            elif rc == 0:
                self._mark_finished(job_id, JobStatus.COMPLETED, returncode=0)
            else:
                self._mark_finished(
                    job_id,
                    JobStatus.FAILED,
                    returncode=rc,
                    error=f"Process exited with code {rc}",
                )
            return rc

        future = self._executor.submit(_run_proc)
        with self._lock:
            self._futures[job_id] = future
        return job_id

    def cancel(self, job_id: str) -> bool:
        """Attempt to cancel a pending or running job."""
        with self._lock:
            record = self._jobs.get(job_id)
            future = self._futures.get(job_id)
            proc = self._procs.get(job_id)
            if record is None:
                return False
            if record.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                return False

        if future is not None and future.cancel():
            self._mark_finished(job_id, JobStatus.CANCELLED, error="Cancelled before execution")
            self._append_log(job_id, "[CANCELLED] Pending job cancelled")
            return True

        if proc is not None and proc.poll() is None:
            with self._lock:
                self._jobs[job_id].status = JobStatus.CANCELLED
            proc.terminate()
            self._append_log(job_id, "[CANCELLED] Sent SIGTERM to subprocess")
            return True

        return False

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        """Return a snapshot of ``JobRecord`` or None if unknown."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            return rec.copy()

    def list_jobs(self) -> List[JobRecord]:
        """Return all tracked jobs ordered newest first."""
        with self._lock:
            records = [r.copy() for r in self._jobs.values()]
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def get_logs(self, job_id: Optional[str] = None, limit: int = 200) -> List[str]:
        """Return recent log lines for one job or across the global ring buffer."""
        with self._lock:
            buf = self._global_logs if job_id is None else self._job_logs.get(job_id)
        if buf is None:
            return []
        return buf.lines(limit=limit)

    def wait(self, job_id: str, timeout: Optional[float] = None) -> JobRecord:
        """Block until the specified job completes and return its final JobRecord."""
        with self._lock:
            future = self._futures.get(job_id)
        if future is None:
            raise KeyError(f"Unknown job_id: {job_id}")
        try:
            future.result(timeout=timeout)
        except Exception:
            pass
        rec = self.get_job(job_id)
        assert rec is not None
        return rec

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the worker executor cleanly."""
        self._executor.shutdown(wait=wait)

    def _append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            job_buf = self._job_logs.get(job_id)
            rec = self._jobs.get(job_id)
            name = rec.name if rec is not None else job_id
        cleaned = line.rstrip("\r\n")
        if job_buf is not None:
            job_buf.append(cleaned)
        self._global_logs.append(f"[{name}] {cleaned}")

    def _mark_running(self, job_id: str) -> None:
        with self._lock:
            rec = self._jobs[job_id]
            rec.status = JobStatus.RUNNING
            rec.started_at = time.time()

    def _mark_finished(
        self,
        job_id: str,
        status: str,
        *,
        returncode: Optional[int] = None,
        error: Optional[str] = None,
        result: Any = None,
    ) -> None:
        with self._lock:
            rec = self._jobs[job_id]
            rec.status = status
            rec.finished_at = time.time()
            rec.returncode = returncode
            rec.error = error
            rec.result = result


__all__ = ["JobRecord", "JobRunner", "JobStatus", "LogRingBuffer"]
