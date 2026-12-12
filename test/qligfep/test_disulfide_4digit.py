"""Tests for 4-digit chain-prefixed disulfide residue parsing."""

import pytest

from QligFEP.pdb_utils import disulfide_search, nest_pdb
from QligFEP.qligfep import _parse_cysbond_endpoint


def _atom_line(serial: int, name: str, resname: str, chain: str, resseq: int, x: float, y: float, z: float) -> str:
    return (
        f"ATOM  {serial:5d}  {name:<3s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {name[0]:>1s}\n"
    )


def test_disulfide_search_strips_chain_for_4digit_residues():
    lines = [
        _atom_line(1, "SG", "CYS", "B", 1029, 0.000, 0.000, 0.000),
        _atom_line(2, "HG", "CYS", "B", 1029, 0.000, 0.000, 1.300),
        _atom_line(3, "SG", "CYS", "B", 1035, 2.050, 0.000, 0.000),
        _atom_line(4, "HG", "CYS", "B", 1035, 2.050, 0.000, 1.300),
    ]
    npdb = nest_pdb(lines)
    updated, cysbonds, renamed = disulfide_search(npdb)

    assert renamed is True
    assert cysbonds == [("1029:SG", "1035:SG")]
    flattened = [atom for res in updated for atom in res]
    assert all("CYX" in line for line in flattened)
    assert all(" HG " not in line for line in flattened)


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("1029:SG", (1029, "SG")),
        ("B1029:SG", (1029, "SG")),
        ("A12:SG", (12, "SG")),
        (" 42 : SG ", (42, "SG")),
    ],
)
def test_parse_cysbond_endpoint_valid(token, expected):
    assert _parse_cysbond_endpoint(token) == expected


@pytest.mark.parametrize("token", ["AB1029:SG", "foo:SG", "1029", ":SG"])
def test_parse_cysbond_endpoint_invalid(token):
    with pytest.raises(ValueError):
        _parse_cysbond_endpoint(token)
