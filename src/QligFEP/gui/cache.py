"""Mtime-keyed ``.qfep_gui_cache/`` parser cache for fast project loading."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union


def _fingerprint_paths(source_paths: Sequence[Union[str, Path]]) -> List[Dict[str, Any]]:
    """Collect deterministic ``(path, exists, mtime_ns, size)`` fingerprints."""
    fingerprints = []  # type: List[Dict[str, Any]]
    for raw_path in sorted(str(Path(p)) for p in source_paths):
        path = Path(raw_path)
        if not path.exists():
            fingerprints.append({"path": raw_path, "exists": False, "mtime_ns": None, "size": None})
            continue
        stat = path.stat()
        fingerprints.append(
            {
                "path": raw_path,
                "exists": True,
                "mtime_ns": int(stat.st_mtime_ns),
                "size": int(stat.st_size),
            }
        )
    return fingerprints


class ProjectCache:
    """Persistent JSON cache stored under ``<project_root>/.qfep_gui_cache/``.

    Entries are invalidated automatically whenever any tracked source file's
    ``st_mtime_ns`` or ``st_size`` changes, or when ``schema_version`` changes.
    """

    def __init__(
        self,
        project_root: Union[str, Path],
        cache_dirname: str = ".qfep_gui_cache",
        schema_version: str = "1",
    ) -> None:
        self.project_root = Path(project_root)
        self.cache_dir = self.project_root / cache_dirname
        self.schema_version = str(schema_version)

    def _entry_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        safe_prefix = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in key)[:32].strip("_")
        filename = f"{safe_prefix}_{digest}.json" if safe_prefix else f"{digest}.json"
        return self.cache_dir / filename

    def get(self, key: str, source_paths: Sequence[Union[str, Path]]) -> Any:
        """Return cached payload if present and all source file mtimes match, else None."""
        entry_path = self._entry_path(key)
        if not entry_path.is_file():
            return None

        try:
            data = json.loads(entry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if data.get("schema_version") != self.schema_version or data.get("key") != key:
            return None

        expected_fp = data.get("fingerprints")
        current_fp = _fingerprint_paths(source_paths)
        if expected_fp != current_fp:
            return None
        return data.get("payload")

    def set(self, key: str, source_paths: Sequence[Union[str, Path]], payload: Any) -> Path:
        """Atomically persist a cached payload keyed by current source file mtimes."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        entry_path = self._entry_path(key)
        envelope = {
            "schema_version": self.schema_version,
            "key": key,
            "written_at": time.time(),
            "fingerprints": _fingerprint_paths(source_paths),
            "payload": payload,
        }
        # Unique temporary file per writer so simultaneous writers never clobber each other's
        # partial output; os.replace makes the final swap atomic.
        fd, tmp_name = tempfile.mkstemp(prefix=entry_path.stem + ".", suffix=".tmp", dir=str(self.cache_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(envelope, indent=2, sort_keys=True))
            os.replace(tmp_name, str(entry_path))
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return entry_path

    def get_or_compute(
        self,
        key: str,
        source_paths: Sequence[Union[str, Path]],
        compute_fn: Callable[[], Any],
        *,
        force: bool = False,
    ) -> Any:
        """Fetch cached payload on mtime hit, otherwise compute, store, and return.

        ``force=True`` recomputes and replaces the cached entry.
        """
        cached = None if force else self.get(key, source_paths)
        if cached is not None:
            return cached
        payload = compute_fn()
        self.set(key, source_paths, payload)
        return payload

    def invalidate(self, key: Optional[str] = None) -> int:
        """Delete one cached key (or all entries if ``key is None``); return count removed."""
        if not self.cache_dir.exists():
            return 0
        if key is not None:
            target = self._entry_path(key)
            if target.exists():
                target.unlink()
                return 1
            return 0
        removed = 0
        for path in self.cache_dir.glob("*.json"):
            path.unlink()
            removed += 1
        return removed

    def stats(self) -> Dict[str, Any]:
        """Return cache directory location, entry count, and total byte size."""
        if not self.cache_dir.exists():
            return {"cache_dir": str(self.cache_dir), "entries": 0, "bytes": 0}
        files = list(self.cache_dir.glob("*.json"))
        total_bytes = sum(p.stat().st_size for p in files if p.is_file())
        return {
            "cache_dir": str(self.cache_dir),
            "entries": len(files),
            "bytes": total_bytes,
        }


__all__ = ["ProjectCache"]
