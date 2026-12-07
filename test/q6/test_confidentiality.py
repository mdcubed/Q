"""Confidentiality guard tests ensuring Q stays free of internal engine names."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_no_forbidden_engine_references_in_src_and_test() -> None:
    forbidden = ("rust" + "fep", "QFEP" + "/")
    hits: list[str] = []
    for sub in ("src", "test"):
        root = PROJECT_ROOT / sub
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in {".o", ".mod", ".pyc", ".so", ".a"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            low = text.lower()
            for tok in forbidden:
                if tok.lower() in low:
                    hits.append(f"{path.relative_to(PROJECT_ROOT)}:{tok}")
    assert hits == [], f"Forbidden internal references found: {hits}"
