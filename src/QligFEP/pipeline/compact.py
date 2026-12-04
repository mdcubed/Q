"""Post-hoc log archiving and output compaction for completed QligFEP / QresFEP / QABFE trees."""

from __future__ import annotations

import argparse
import gzip
import re
import tarfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_FEP_STAGE_DIR_RE = re.compile(r"^FEP\d+$")
_NEQ_SWITCH_LOG_RE = re.compile(r"^neq_[01]_\d+\.log$")
_ARCHIVE_NAME_RE = re.compile(r"^(?:eq_)?logs_rep\d+\.tar\.gz$")
_NAN_TOKEN_RE = re.compile(r"\b(?:nan|NaN|NAN)\b")


@dataclass
class ReplicateCompactionOutcome:
    """Compaction result for a single replicate / switch directory."""

    directory: str
    kind: str
    status: str  # "compacted" | "skipped_incomplete" | "already_compact"
    reason: str = ""
    archives_created: int = 0
    files_removed: int = 0
    bytes_reclaimed: int = 0
    inodes_reclaimed: int = 0


@dataclass
class CompactionReport:
    """Aggregate report returned by :func:`compact_tree`."""

    root: str
    dry_run: bool
    dirs_inspected: int = 0
    dirs_compacted: int = 0
    dirs_skipped_incomplete: int = 0
    dirs_already_compact: int = 0
    archives_created: int = 0
    files_removed: int = 0
    bytes_reclaimed: int = 0
    inodes_reclaimed: int = 0
    outcomes: list[ReplicateCompactionOutcome] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["mib_reclaimed"] = round(self.bytes_reclaimed / (1024.0 * 1024.0), 3)
        return payload


def _read_tail_text(path: Path, size: int = 32768) -> str:
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            end = fh.tell()
            fh.seek(max(0, end - size))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


def _log_text_completed_normally(text: str) -> bool:
    """Return True if a Q6 log text completed normally without abort or NaN tokens."""
    if not text or not text.strip():
        return False
    if "terminated abnormally" in text or "ABNORMAL" in text:
        return False
    if _NAN_TOKEN_RE.search(text):
        return False
    return "terminated normally" in text


def _log_terminated_normally(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    return _log_text_completed_normally(_read_tail_text(path, 32768))


def _archive_has_terminated_log(archive_path: Path) -> bool:
    try:
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith(".log"):
                    continue
                fh = tf.extractfile(member)
                if fh is not None and _log_text_completed_normally(fh.read().decode("utf-8", "replace")):
                    return True
    except (tarfile.TarError, OSError):
        return False
    return False


def _energies_npz_valid(rep_dir: Path) -> bool:
    """Return True if ``rep_dir/energies.npz`` exists, reads back cleanly, and has finite arrays."""
    npz_path = rep_dir / "energies.npz"
    if not npz_path.is_file() or npz_path.stat().st_size == 0:
        return False
    try:
        import numpy as np

        with np.load(npz_path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if not keys:
                return False
            nk = np.asarray(archive["N_k"], dtype=int) if "N_k" in keys else None
            if nk is not None and (nk.size == 0 or int(nk.sum()) <= 0):
                return False
            has_array_data = False
            for k in ("EQtot", "energies", "U", "dH"):
                if k in keys:
                    arr = np.asarray(archive[k], dtype=float)
                    if arr.size == 0:
                        return False
                    if k == "EQtot" and nk is not None and arr.ndim == 3 and arr.shape[0] == len(nk):
                        for idx, nf in enumerate(nk):
                            if int(nf) <= 0 or not np.all(np.isfinite(arr[idx, : int(nf), :])):
                                return False
                    elif not np.all(np.isfinite(arr)):
                        return False
                    has_array_data = True
            win_keys = [k for k in keys if k.startswith("win_")]
            if not has_array_data and win_keys:
                for k in win_keys:
                    arr = np.asarray(archive[k], dtype=float)
                    if arr.size == 0 or not np.all(np.isfinite(arr)):
                        return False
                has_array_data = True
            if not has_array_data:
                return False
            qfep_inp = rep_dir / "qfep.inp"
            if qfep_inp.is_file() and "files" in keys:
                from ..estimators import parse_qfep_inp

                try:
                    _, _, _, qfiles = parse_qfep_inp(qfep_inp)
                except (OSError, ValueError, IndexError):
                    qfiles = []
                if qfiles and len(archive["files"]) < len(qfiles):
                    return False
            return True
    except Exception:
        return False


def _has_verified_energy_archive(rep_dir: Path) -> bool:
    """Return True only when ``energies.npz`` passes readback or non-empty ``*.fhe`` exists (C12)."""
    if _energies_npz_valid(rep_dir):
        return True
    return any(p.is_file() and p.stat().st_size > 0 for p in rep_dir.glob("*.en.fhe")) or any(
        p.is_file() and p.stat().st_size > 0 for p in rep_dir.glob("*.fhe")
    )


def _qfep_out_complete(qfep_out: Path) -> bool:
    if not qfep_out.is_file() or qfep_out.stat().st_size == 0:
        return False
    text = qfep_out.read_text(errors="replace")
    if "ERROR:" in text:
        return False
    in_part3 = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("# Part 3: Bin-averaged summary:"):
            in_part3 = True
            continue
        if re.match(r"^# Part [4-9]:", line):
            in_part3 = False
        if in_part3 and line and not line.startswith("#") and len(line.split()) >= 8:
            return True
    return False


def _stage_status_ok(rep_dir: Path) -> bool:
    status_file = rep_dir / "stage_validation.status"
    if status_file.is_file() and "status=ok" in status_file.read_text(errors="replace"):
        return True
    fbar = rep_dir / "foreign_bar.json"
    return fbar.is_file() and fbar.stat().st_size > 0


def _rep_label_from_dir(rep_dir: Path) -> str:
    if rep_dir.name.isdigit():
        return rep_dir.name
    return "1"


def _has_ancestor_result(start: Path, root: Path, filename: str) -> bool:
    cur = start.parent
    root_res = root.resolve()
    while True:
        if (cur / filename).is_file():
            return True
        if cur.resolve() == root_res or cur == cur.parent:
            return False
        cur = cur.parent


def _classify_replicate_dir(dpath: Path, root: Path) -> str | None:
    """Return directory kind if ``dpath`` looks like a leaf replicate/switch directory."""
    if not dpath.is_dir():
        return None
    if dpath.name in {"inputfiles", "snapshots", ".retry_archive", ".qfep_gui_cache"}:
        return None
    if any(dpath.glob("neq_[01]_*.log")) or any(dpath.glob("eq_logs_rep*.tar.gz")):
        return "qligfep_neq"
    if (dpath / "switch.inp").is_file() or (dpath / "switch.log").is_file() or (
        (dpath / "switch.log.gz").is_file() and any(dpath.glob("*.work"))
    ) or any(dpath.glob("*.work")):
        if any(dpath.glob("*.work")) or (dpath / "switch.log").is_file() or (dpath / "switch.log.gz").is_file():
            return "qabfe_neq_switch"
    if (dpath / "eq_prod.dcd").is_file() or (dpath / "eq_prod.log").is_file() or (
        dpath.name.isdigit() and any(dpath.glob("logs_eq_rep*.tar.gz"))
    ):
        return "qabfe_neq_eq"
    if dpath.parent.parent.name and _FEP_STAGE_DIR_RE.match(dpath.parent.parent.name):
        if any(dpath.glob("*.en.fhe")) or any(dpath.glob("*.en.boresch")) or (
            not (dpath / "qfep.inp").is_file()
            and not (dpath / "qfep.out").is_file()
            and _has_ancestor_result(dpath, root, "abfe_results.json")
        ):
            return "qabfe_eq"
        if (
            (dpath / "qfep.out").is_file()
            or (dpath / "qfep.inp").is_file()
            or (dpath / "stage_validation.status").is_file()
            or any(dpath.glob("md*.log"))
            or any(dpath.glob("eq*.log"))
            or any(dpath.glob("logs_rep*.tar.gz"))
            or any(dpath.glob("*.dcd"))
            or any(dpath.glob("*.en"))
        ):
            return "fep_eq"
    return None


def _is_fep_eq_complete(rep_dir: Path) -> tuple[bool, str]:
    plain_logs = sorted(list(rep_dir.glob("eq*.log")) + list(rep_dir.glob("md*.log")))
    for log in plain_logs:
        if not _log_terminated_normally(log):
            return False, f"incomplete log {log.name}"
    archives = sorted(rep_dir.glob("logs_rep*.tar.gz"))
    if not plain_logs and archives and not any(_archive_has_terminated_log(a) for a in archives):
        return False, "no normally terminated log in archive"
    has_summary = _qfep_out_complete(rep_dir / "qfep.out") or _stage_status_ok(rep_dir)
    if not has_summary:
        return False, "missing complete qfep.out Part 3 or stage_validation.status"
    if not plain_logs and not archives and not _stage_status_ok(rep_dir):
        return False, "no execution logs found"
    return True, ""


def _is_qabfe_eq_complete(rep_dir: Path, root: Path) -> tuple[bool, str]:
    plain_logs = sorted(list(rep_dir.glob("eq*.log")) + list(rep_dir.glob("md*.log")))
    for log in plain_logs:
        if not _log_terminated_normally(log):
            return False, f"incomplete log {log.name}"
    archives = sorted(rep_dir.glob("logs_rep*.tar.gz"))
    has_log_evidence = bool(plain_logs) or any(_archive_has_terminated_log(a) for a in archives)
    has_abfe_out = any(rep_dir.glob("*.en.fhe")) or _has_ancestor_result(rep_dir, root, "abfe_results.json")
    if not has_log_evidence and not _has_ancestor_result(rep_dir, root, "abfe_results.json"):
        return False, "no execution logs or abfe_results.json"
    if not has_abfe_out:
        return False, "missing *.en.fhe and abfe_results.json"
    return True, ""


def _is_qligfep_neq_complete(rep_dir: Path) -> tuple[bool, str]:
    eq_logs = sorted(rep_dir.glob("eq*.log"))
    for log in eq_logs:
        if not _log_terminated_normally(log):
            return False, f"incomplete equilibration log {log.name}"
    eq_archives = sorted(rep_dir.glob("eq_logs_rep*.tar.gz"))
    if not eq_logs and not any(_archive_has_terminated_log(a) for a in eq_archives):
        return False, "missing completed eq*.log or eq_logs_rep*.tar.gz"
    sw_logs = sorted(p for p in rep_dir.glob("neq_*.log") if _NEQ_SWITCH_LOG_RE.match(p.name))
    ok_sw = sum(1 for p in sw_logs if _log_terminated_normally(p))
    if ok_sw == 0:
        return False, "no completed neq_[01]_*.log switches"
    return True, ""


def _is_qabfe_neq_eq_complete(rep_dir: Path) -> tuple[bool, str]:
    eq_logs = sorted(rep_dir.glob("eq*.log"))
    for log in eq_logs:
        if not _log_terminated_normally(log):
            return False, f"incomplete eq log {log.name}"
    archives = sorted(rep_dir.glob("logs_eq_rep*.tar.gz"))
    if not eq_logs and not any(_archive_has_terminated_log(a) for a in archives):
        return False, "missing eq*.log or logs_eq_rep*.tar.gz"
    if not (rep_dir / "eq_prod.dcd").is_file() and not (rep_dir / "prod.dcd").is_file() and not (rep_dir / "snapshots").is_dir():
        return False, "missing eq_prod.dcd and snapshots/"
    return True, ""


def _is_qabfe_neq_switch_complete(rep_dir: Path) -> tuple[bool, str]:
    if not any(p.is_file() and p.stat().st_size > 0 for p in rep_dir.glob("*.work")):
        return False, "missing non-empty *.work file"
    sw_log = rep_dir / "switch.log"
    sw_gz = rep_dir / "switch.log.gz"
    if sw_log.is_file():
        if not _log_terminated_normally(sw_log):
            return False, "switch.log did not terminate normally"
    elif sw_gz.is_file():
        try:
            with gzip.open(sw_gz, "rb") as fh:
                if not _log_text_completed_normally(fh.read().decode("utf-8", "replace")):
                    return False, "switch.log.gz did not terminate normally"
        except OSError:
            return False, "unreadable switch.log.gz"
    else:
        return False, "missing switch.log / switch.log.gz"
    return True, ""


def _archive_logs_tar(rep_dir: Path, archive_name: str, logs: list[Path], dry_run: bool) -> tuple[int, int, int]:
    """Archive ``logs`` into ``archive_name`` and delete originals. Returns (archives_created, removed_count, bytes_delta)."""
    if not logs:
        return 0, 0, 0
    arc_path = rep_dir / archive_name
    if arc_path.exists():
        return 0, 0, 0
    total_src_bytes = sum(p.stat().st_size for p in logs if p.is_file())
    if dry_run:
        return 1, len(logs), total_src_bytes
    tmp_path = rep_dir / f".tmp_{archive_name}"
    with tarfile.open(tmp_path, "w:gz") as tf:
        for log in logs:
            tf.add(log, arcname=log.name)
    tmp_path.replace(arc_path)
    if not arc_path.is_file() or arc_path.stat().st_size == 0:
        raise RuntimeError(f"Archive creation failed for {arc_path}")
    arc_size = arc_path.stat().st_size
    for log in logs:
        log.unlink()
    return 1, len(logs), max(0, total_src_bytes - arc_size)


def _gzip_file(src: Path, dry_run: bool) -> tuple[int, int, int]:
    dst = src.with_name(src.name + ".gz")
    if not src.is_file() or dst.exists():
        return 0, 0, 0
    src_size = src.stat().st_size
    if dry_run:
        return 1, 1, src_size
    tmp = src.with_name(".tmp_" + src.name + ".gz")
    with src.open("rb") as f_in, gzip.open(tmp, "wb") as f_out:
        f_out.write(f_in.read())
    tmp.replace(dst)
    dst_size = dst.stat().st_size
    src.unlink()
    return 1, 1, max(0, src_size - dst_size)


def _remove_files(paths: list[Path], dry_run: bool) -> tuple[int, int]:
    removed = 0
    reclaimed = 0
    for p in paths:
        if not p.is_file():
            continue
        size = p.stat().st_size
        if not dry_run:
            p.unlink()
        removed += 1
        reclaimed += size
    return removed, reclaimed


def _compact_one_replicate(
    rep_dir: Path,
    kind: str,
    root: Path,
    *,
    dry_run: bool,
    include_re: bool,
    keep_en: bool,
) -> ReplicateCompactionOutcome:
    rep_id = _rep_label_from_dir(rep_dir)

    if kind == "fep_eq":
        ok, reason = _is_fep_eq_complete(rep_dir)
    elif kind == "qabfe_eq":
        ok, reason = _is_qabfe_eq_complete(rep_dir, root)
    elif kind == "qligfep_neq":
        ok, reason = _is_qligfep_neq_complete(rep_dir)
    elif kind == "qabfe_neq_eq":
        ok, reason = _is_qabfe_neq_eq_complete(rep_dir)
    else:
        ok, reason = _is_qabfe_neq_switch_complete(rep_dir)

    if not ok:
        return ReplicateCompactionOutcome(
            directory=str(rep_dir),
            kind=kind,
            status="skipped_incomplete",
            reason=reason,
        )

    archives_created = 0
    removed_files = 0
    bytes_reclaimed = 0
    inodes_reclaimed = 0

    if kind in {"fep_eq", "qabfe_eq"}:
        logs = sorted(list(rep_dir.glob("eq*.log")) + list(rep_dir.glob("md*.log")))
        a_cnt, r_cnt, b_cnt = _archive_logs_tar(rep_dir, f"logs_rep{rep_id}.tar.gz", logs, dry_run)
        archives_created += a_cnt
        bytes_reclaimed += b_cnt
        if a_cnt:
            inodes_reclaimed += max(0, r_cnt - a_cnt)

        to_delete: list[Path] = []
        to_delete.extend(sorted(rep_dir.glob("*.dcd")))
        if not keep_en and _has_verified_energy_archive(rep_dir):
            to_delete.extend(sorted(p for p in rep_dir.glob("*.en") if p.name.endswith(".en")))
        if include_re:
            to_delete.extend(sorted(rep_dir.glob("*.re")))
        to_delete.extend(sorted(rep_dir.glob("*.top")))
        to_delete.extend(sorted(p for p in rep_dir.glob("eq*.inp")))
        to_delete.extend(sorted(p for p in rep_dir.glob("md*.inp")))
        if kind == "qabfe_eq":
            to_delete.extend(sorted(rep_dir.glob("*.inp")))
        to_delete.extend(sorted(rep_dir.glob("*.fep")))
        # Deduplicate while preserving deterministic order
        unique_del = list(dict.fromkeys(to_delete))
        r2, b2 = _remove_files(unique_del, dry_run)
        removed_files += r2
        bytes_reclaimed += b2
        inodes_reclaimed += r2

    elif kind == "qligfep_neq":
        eq_logs = sorted(rep_dir.glob("eq*.log"))
        a_cnt, r_cnt, b_cnt = _archive_logs_tar(rep_dir, f"eq_logs_rep{rep_id}.tar.gz", eq_logs, dry_run)
        archives_created += a_cnt
        bytes_reclaimed += b_cnt
        if a_cnt:
            inodes_reclaimed += max(0, r_cnt - a_cnt)

        to_delete = []
        to_delete.extend(sorted(rep_dir.glob("*.dcd")))
        if not keep_en and _has_verified_energy_archive(rep_dir):
            to_delete.extend(sorted(p for p in rep_dir.glob("*.en") if p.name.endswith(".en")))
        if include_re:
            to_delete.extend(sorted(rep_dir.glob("*.re")))
        to_delete.extend(sorted(rep_dir.glob("*.top")))
        to_delete.extend(sorted(rep_dir.glob("eq*.inp")))
        to_delete.extend(sorted(rep_dir.glob("relax_*.inp")))
        to_delete.extend(sorted(rep_dir.glob("neq_*.inp")))
        for extra in ("switch_list.txt", "neq_launch.sh"):
            if (rep_dir / extra).is_file():
                to_delete.append(rep_dir / extra)
        unique_del = list(dict.fromkeys(to_delete))
        r2, b2 = _remove_files(unique_del, dry_run)
        removed_files += r2
        bytes_reclaimed += b2
        inodes_reclaimed += r2

    elif kind == "qabfe_neq_eq":
        eq_logs = sorted(rep_dir.glob("eq*.log"))
        a_cnt, r_cnt, b_cnt = _archive_logs_tar(rep_dir, f"logs_eq_rep{rep_id}.tar.gz", eq_logs, dry_run)
        archives_created += a_cnt
        bytes_reclaimed += b_cnt
        if a_cnt:
            inodes_reclaimed += max(0, r_cnt - a_cnt)

        to_delete = []
        if not keep_en and _has_verified_energy_archive(rep_dir):
            to_delete.extend(sorted(p for p in rep_dir.glob("*.en") if p.name.endswith(".en")))
        # Only prune intermediate eq[1-5].dcd; retain eq_prod.dcd / prod.dcd unless snapshots already exist & --include-re was given
        for dcd in sorted(rep_dir.glob("*.dcd")):
            if dcd.name not in {"eq_prod.dcd", "prod.dcd"}:
                to_delete.append(dcd)
        if include_re:
            # Keep eq_prod.re unless snapshots already exist
            has_snaps = (rep_dir / "snapshots").is_dir() and any((rep_dir / "snapshots").glob("snap_*.re"))
            for rf in sorted(rep_dir.glob("*.re")):
                if rf.name == "eq_prod.re" and not has_snaps:
                    continue
                to_delete.append(rf)
        to_delete.extend(sorted(rep_dir.glob("*.top")))
        to_delete.extend(sorted(rep_dir.glob("*.inp")))
        to_delete.extend(sorted(rep_dir.glob("*.fep")))
        unique_del = list(dict.fromkeys(to_delete))
        r2, b2 = _remove_files(unique_del, dry_run)
        removed_files += r2
        bytes_reclaimed += b2
        inodes_reclaimed += r2

    else:  # qabfe_neq_switch
        a_cnt, r_cnt, b_cnt = _gzip_file(rep_dir / "switch.log", dry_run)
        archives_created += a_cnt
        bytes_reclaimed += b_cnt
        # gzip replaces 1 file with 1 .gz file -> 0 net inode delta for switch.log
        to_delete = []
        to_delete.extend(sorted(rep_dir.glob("*.dcd")))
        if not keep_en and _has_verified_energy_archive(rep_dir):
            to_delete.extend(sorted(p for p in rep_dir.glob("*.en") if p.name.endswith(".en")))
        if include_re:
            to_delete.extend(sorted(rep_dir.glob("*.re")))
        elif (rep_dir / "start.re").is_file():
            to_delete.append(rep_dir / "start.re")
        to_delete.extend(sorted(rep_dir.glob("*.top")))
        to_delete.extend(sorted(rep_dir.glob("*.inp")))
        to_delete.extend(sorted(rep_dir.glob("*.fep")))
        unique_del = list(dict.fromkeys(to_delete))
        r2, b2 = _remove_files(unique_del, dry_run)
        removed_files += r2
        bytes_reclaimed += b2
        inodes_reclaimed += r2

    if archives_created == 0 and removed_files == 0:
        return ReplicateCompactionOutcome(
            directory=str(rep_dir),
            kind=kind,
            status="already_compact",
        )

    return ReplicateCompactionOutcome(
        directory=str(rep_dir),
        kind=kind,
        status="compacted",
        archives_created=archives_created,
        files_removed=removed_files,
        bytes_reclaimed=bytes_reclaimed,
        inodes_reclaimed=inodes_reclaimed,
    )


def compact_tree(
    root_dir: str | Path,
    *,
    dry_run: bool = False,
    include_re: bool = False,
    keep_en: bool = False,
) -> CompactionReport:
    """Safely compact completed replicate directories below ``root_dir``."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Compaction root directory not found: {root}")

    report = CompactionReport(root=str(root), dry_run=bool(dry_run))
    candidates: list[tuple[Path, str]] = []
    seen: set[Path] = set()
    for cur_dir in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        resolved = cur_dir.resolve()
        if resolved in seen:
            continue
        kind = _classify_replicate_dir(cur_dir, root)
        if kind is not None:
            seen.add(resolved)
            candidates.append((cur_dir, kind))

    for dpath, kind in candidates:
        report.dirs_inspected += 1
        out = _compact_one_replicate(
            dpath,
            kind,
            root,
            dry_run=dry_run,
            include_re=include_re,
            keep_en=keep_en,
        )
        report.outcomes.append(out)
        if out.status == "compacted":
            report.dirs_compacted += 1
        elif out.status == "skipped_incomplete":
            report.dirs_skipped_incomplete += 1
        else:
            report.dirs_already_compact += 1
        report.archives_created += out.archives_created
        report.files_removed += out.files_removed
        report.bytes_reclaimed += out.bytes_reclaimed
        report.inodes_reclaimed += out.inodes_reclaimed

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qfep_compact",
        description="Safely archive logs and remove redundant intermediate Q outputs in completed replicates.",
    )
    parser.add_argument("root_dir", type=Path, help="Root QligFEP / QresFEP / QABFE directory")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be compacted without modifying disk")
    parser.add_argument("--include-re", action="store_true", help="Also remove restart (*.re) files")
    parser.add_argument("--keep-en", action="store_true", help="Keep raw binary *.en energy files")
    return parser


def main_exe(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = compact_tree(
        args.root_dir,
        dry_run=bool(args.dry_run),
        include_re=bool(args.include_re),
        keep_en=bool(args.keep_en),
    )
    mode_tag = "[DRY RUN] " if report.dry_run else ""
    mib = report.bytes_reclaimed / (1024.0 * 1024.0)
    print(
        f"{mode_tag}qfep_compact {report.root}: "
        f"inspected={report.dirs_inspected} compacted={report.dirs_compacted} "
        f"skipped_incomplete={report.dirs_skipped_incomplete} already_compact={report.dirs_already_compact} "
        f"archives_created={report.archives_created} files_removed={report.files_removed} "
        f"reclaimed={mib:.2f} MiB ({report.bytes_reclaimed} bytes) inodes_reclaimed={report.inodes_reclaimed}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main_exe())
