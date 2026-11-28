"""Shared fixtures and engine/output helpers for test/qabfe."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOPO_DIR = ROOT / "test" / "data" / "topology"
BIN_DIR = ROOT / "src" / "q6" / "bin" / "q6"
SRC_Q6_DIR = ROOT / "src" / "q6"


def locate_qdyn(mpi: bool = False) -> Path:
    """Locate qdyn or qdynp via env vars or repo build paths, skipping if absent."""
    env_key = "QDYNP" if mpi else "QDYN"
    name = "qdynp" if mpi else "qdyn"
    candidates: list[Path] = []
    if env_val := os.environ.get(env_key):
        candidates.append(Path(env_val))
    candidates.extend([BIN_DIR / name, SRC_Q6_DIR / name])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    pytest.skip(f"{name} binary not found (checked {env_key}, {BIN_DIR / name}, {SRC_Q6_DIR / name})")


@pytest.fixture
def qdyn_bin() -> Path:
    """Path to the serial qdyn binary."""
    return locate_qdyn(mpi=False)


@pytest.fixture
def qdynp_bin() -> Path:
    """Path to the MPI qdynp binary."""
    return locate_qdyn(mpi=True)


def run_qdyn(
    workdir: Path,
    inp_name: str = "test.inp",
    *,
    mpi: bool = False,
    nprocs: int = 2,
    timeout: int = 120,
) -> str:
    """Execute qdyn or mpirun -np <nprocs> qdynp in ``workdir`` and return stdout."""
    binary = locate_qdyn(mpi=mpi)
    cmd = [str(binary), inp_name]
    if mpi:
        mpirun = shutil.which("mpirun")
        if not mpirun:
            pytest.skip("mpirun unavailable")
        cmd = [mpirun, "-n", str(nprocs), *cmd]
    proc = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout)
    log_path = workdir / ("mpi.log" if mpi else "serial.log")
    log_path.write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr
    assert "terminated normally" in proc.stdout, proc.stdout[-4000:]
    return proc.stdout


def arithmetic_topology(source: Path) -> str:
    """Convert a geometric-rule Q topology (e.g. benzene-*) to arithmetic LJ rule 2."""
    text = source.read_text()
    text = re.sub(r"1 = vdW combination rule", "2 = vdW combination rule", text)
    pattern = r"sqrt \(Aii\) ([^:]+):\n(.*?)sqrt \(Bii\) \1:\n(.*?)(?=sqrt \(Aii\)|\s+0 = No. of type-2)"

    def convert(match: re.Match[str]) -> str:
        a = np.fromstring(match[2], sep=" ")
        b = np.fromstring(match[3], sep=" ")
        radius, epsilon = np.zeros_like(a), np.zeros_like(b)
        real = (a > 0) & (b > 0)
        radius[real] = (2 * (a[real] / b[real]) ** 2) ** (1 / 6) / 2
        epsilon[real] = b[real] ** 4 / (4 * a[real] ** 2)
        return (
            f"Rmin/2 {match[1]}:\n"
            + " ".join(map(str, radius))
            + "\n"
            + f"epsilon {match[1]}:\n"
            + " ".join(map(str, epsilon))
            + "\n"
        )

    text, count = re.subn(pattern, convert, text, flags=re.S)
    assert count == 3
    return text


def read_en_records(path: Path, nstates: int = 2) -> dict[str, np.ndarray]:
    """Read full-precision float64 Q-energies from a binary Q6 ``.en`` file.

    Matches ``type(q_energies)`` in ``src/q6/nrgy.f90``:
    ``int32 state`` followed by 15 ``float64`` fields:
    ``lambda, total, q(bond,angle,torsion,improper), qx(el,vdw), qq(el,vdw),
    qp(el,vdw), qw(el,vdw), restraint``.
    """
    fields = (
        "lambda",
        "total",
        "q_bond",
        "q_angle",
        "q_torsion",
        "q_improper",
        "qx_el",
        "qx_vdw",
        "qq_el",
        "qq_vdw",
        "qp_el",
        "qp_vdw",
        "qw_el",
        "qw_vdw",
        "restraint",
    )
    raw = path.read_bytes()
    per_frame = [{f: None for f in fields} for _ in range(nstates)]
    frames: list[list[dict[str, float]]] = []
    offset = 0
    while offset + 4 <= len(raw):
        reclen = struct.unpack_from("<i", raw, offset)[0]
        if offset + 8 + reclen > len(raw):
            break
        if reclen >= 124:
            state = struct.unpack_from("<i", raw, offset + 4)[0]
            vals = struct.unpack_from("<15d", raw, offset + 8)
            if 1 <= state <= nstates:
                per_frame[state - 1] = dict(zip(fields, vals))
                if state == nstates and all(row["lambda"] is not None for row in per_frame):
                    frames.append(per_frame)
                    per_frame = [{f: None for f in fields} for _ in range(nstates)]
        offset += 8 + reclen

    assert frames, f"No complete energy frames found in {path}"
    out: dict[str, np.ndarray] = {}
    for f in fields:
        out[f] = np.array([[row[f] for row in frame] for frame in frames], dtype=float)
    return out


def parse_energy_summaries(log_text: str) -> list[dict]:
    """Parse ``Energy summary`` and ``Q-atom energies`` blocks from qdyn stdout."""
    blocks = re.split(r"={10,}\s+(?:FINAL\s+)?Energy summary(?:\s+at step\s+(\d+))?\s+={10,}", log_text)
    # re.split with 1 capturing group yields: [prefix, step1, body1, step2, body2, ...]
    summaries: list[dict] = []
    for i in range(1, len(blocks), 2):
        step_str = blocks[i]
        body = blocks[i + 1]
        entry: dict = {"step": int(step_str) if step_str is not None else None}

        if m := re.search(r"^SUM\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["total"] = float(m.group(1))
            entry["potential"] = float(m.group(2))
            entry["kinetic"] = float(m.group(3))

        if m := re.search(r"^restraints\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["restraint_total"] = float(m.group(1))
            entry["restraint_solute"] = float(m.group(6))

        if m := re.search(r"^Q-atom\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["q_el"] = float(m.group(1))
            entry["q_vdw"] = float(m.group(2))

        entry["q_qq"] = {}
        for m in re.finditer(r"^Q-Q\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["q_qq"][int(m.group(1))] = (float(m.group(3)), float(m.group(4)))

        entry["q_wat"] = {}
        for m in re.finditer(r"^Q-wat\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["q_wat"][int(m.group(1))] = (float(m.group(3)), float(m.group(4)))

        entry["q_sum"] = {}
        for m in re.finditer(r"^Q-SUM\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body, flags=re.M):
            entry["q_sum"][int(m.group(1))] = (float(m.group(3)), float(m.group(4)))

        summaries.append(entry)
    return summaries


def parse_boresch_log(path: Path) -> tuple[list[str], np.ndarray]:
    """Parse ``<ene_file>.boresch`` sidecar into comment headers and numeric array."""
    assert path.is_file(), f"Missing Boresch log file: {path}"
    headers: list[str] = []
    rows: list[list[float]] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            headers.append(line)
        else:
            rows.append([float(tok) for tok in line.split()])
    assert rows, f"Boresch log file {path} contains no numeric rows"
    data = np.asarray(rows, dtype=float)
    assert np.isfinite(data).all(), f"Non-finite values in {path}"
    return headers, data
