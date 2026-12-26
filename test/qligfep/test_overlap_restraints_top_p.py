"""Regression tests for post-qprep top_p.pdb overlap distance restraints."""

from pathlib import Path
from unittest.mock import patch

import pytest

from QligFEP.functions import overlapping_pairs
from QligFEP.qligfep import QligFEP


def _pdb_line(
    serial: int,
    name: str,
    resname: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str = "",
    record: str = "ATOM",
) -> str:
    """Format a fixed-width PDB line, omitting columns 76-78 when element is empty."""
    name_fmt = f"{name:<4s}" if len(name) >= 4 else f" {name:<3s}"
    base = (
        f"{record:<6s}{serial:5d} {name_fmt} {resname:>3s} A{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{0.00:6.2f}"
    )
    if element:
        return f"{base}{' ' * 10}{element:>2s}\n"
    return f"{base}\n"


def _write_shifted_pair_pdbs(tmp_path: Path) -> Path:
    """Write pre-qprep lig1_lig2.pdb (4671..) and post-qprep top_p.pdb (4681..) with no col 76-78."""
    writedir = tmp_path / "FEP_ejm_31_ejm_42"
    inputdir = writedir / "inputfiles"
    inputdir.mkdir(parents=True)

    # Pre-qprep PDB has element column populated, starting at serial 4671.
    pre_lines = []
    # Post-qprep top_p.pdb has 10 extra protein atoms before LIG (no element column 76-78).
    post_lines = []
    for i in range(10):
        serial = 4671 + i
        post_lines.append(
            _pdb_line(serial, "CA", "ALA", 100 + i, float(i), 0.0, 0.0, element="")
        )

    lig_specs = [
        ("C1", 10.0, 0.0, 0.0, "C"),
        ("C2", 11.4, 0.0, 0.0, "C"),
        ("N3", 12.8, 0.0, 0.0, "N"),
        ("O4", 14.2, 0.0, 0.0, "O"),
        ("C5", 15.6, 0.0, 0.0, "C"),
        ("Cl11", 17.0, 0.0, 0.0, "Cl"),
        ("H1", 18.4, 0.0, 0.0, "H"),
        ("C7", 19.8, 0.0, 0.0, "C"),  # Element mismatch with N7 in LID
    ]
    for idx, (name, x, y, z, elem) in enumerate(lig_specs):
        pre_lines.append(_pdb_line(4671 + idx, name, "LIG", 300, x, y, z, element=elem, record="HETATM"))
        post_lines.append(_pdb_line(4681 + idx, name, "LIG", 300, x, y, z, element="", record="ATOM"))

    lid_specs = [
        ("C1", 10.0, 0.0, 0.1, "C"),
        ("C2", 11.4, 0.0, 0.1, "C"),
        ("N3", 12.8, 0.0, 0.1, "N"),
        ("O4", 14.2, 0.0, 0.1, "O"),
        ("C5", 15.6, 0.0, 0.1, "C"),
        ("Cl11", 17.0, 0.0, 0.1, "Cl"),
        ("H1", 18.4, 0.0, 0.1, "H"),
        ("N7", 19.8, 0.0, 0.1, "N"),  # Element mismatch with C7 in LIG
    ]
    for idx, (name, x, y, z, elem) in enumerate(lid_specs):
        pre_lines.append(_pdb_line(4681 + idx, name, "LID", 301, x, y, z, element=elem, record="HETATM"))
        post_lines.append(_pdb_line(4691 + idx, name, "LID", 301, x, y, z, element="", record="ATOM"))

    (inputdir / "ejm_31_ejm_42.pdb").write_text("".join(pre_lines))
    (inputdir / "top_p.pdb").write_text("".join(post_lines))
    return writedir


def test_overlapping_pairs_infers_elements_without_columns_76_78(tmp_path: Path):
    writedir = _write_shifted_pair_pdbs(tmp_path)
    top_p = writedir / "inputfiles" / "top_p.pdb"

    pairs = overlapping_pairs(str(top_p), ["LIG", "LID"])

    # Expect C1, C2, N3, O4, C5, Cl11 paired (skipping H1 and mismatched C7/N7).
    assert pairs == [
        [4681, 4691],
        [4682, 4692],
        [4683, 4693],
        [4684, 4694],
        [4685, 4695],
        [4686, 4696],
    ]


def test_set_restraints_overlap_uses_top_p_for_protein(tmp_path: Path):
    writedir = _write_shifted_pair_pdbs(tmp_path)
    obj = object.__new__(QligFEP)
    obj.lig1 = "ejm_31"
    obj.lig2 = "ejm_42"
    obj.system = "protein"

    pairs = obj.set_restraints(str(writedir), "overlap")

    assert pairs == [
        [4681, 4691],
        [4682, 4692],
        [4683, 4693],
        [4684, 4694],
        [4685, 4695],
        [4686, 4696],
    ]
    flat = {a for pair in pairs for a in pair}
    assert all(s >= 4681 for s in flat)
    assert not any(4671 <= s <= 4676 for s in flat)


def test_set_restraints_rejects_out_of_bounds_serials(tmp_path: Path):
    writedir = _write_shifted_pair_pdbs(tmp_path)
    obj = object.__new__(QligFEP)
    obj.lig1 = "ejm_31"
    obj.lig2 = "ejm_42"
    obj.system = "protein"

    with patch("QligFEP.qligfep.overlapping_pairs", return_value=[[4671, 4681]]):
        with pytest.raises(ValueError, match=r"LIG \(4681\.\.4688\) / LID \(4691\.\.4698\)"):
            obj.set_restraints(str(writedir), "overlap")
