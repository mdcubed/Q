"""Shared binary I/O helpers for Q6 integration tests."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

EN_FIELDS = (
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


def read_en_records(en_path: Path, nstates: int = 2) -> dict[str, np.ndarray]:
    """Read Q6 binary .en records (int32 state + 15 float64 fields per state)."""
    raw = en_path.read_bytes()
    per_frame: list[dict[str, float] | None] = [None] * nstates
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
                per_frame[state - 1] = dict(zip(EN_FIELDS, vals))
                if state == nstates and all(r is not None for r in per_frame):
                    frames.append(per_frame)  # type: ignore[arg-type]
                    per_frame = [None] * nstates
        offset += 8 + reclen
    assert frames, f"No EQ records found in {en_path}"
    return {
        k: np.asarray([[frame[s][k] for s in range(nstates)] for frame in frames], dtype=float)
        for k in EN_FIELDS
    }


_read_en_records = read_en_records
