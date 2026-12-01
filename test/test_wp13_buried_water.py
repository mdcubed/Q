"""Unit and integration tests for WP-13 buried-water diagnostic (QligFEP.pipeline.buried_water)."""

from __future__ import annotations

import csv
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

from QligFEP.pipeline import buried_water


def _write_synthetic_pdb(path: Path, n_waters: int = 5) -> None:
    """Write a minimal PDB with 1 ligand (4 heavy + 2 H + 1 pseu), 1 protein CA, and n_waters HOH."""
    lines = [
        "ATOM      1  CA  ALA A   1      20.000  20.000  20.000  1.00  0.00           C",
        "HETATM    2  C1  LIG L   2       0.000   0.000   0.000  1.00  0.00           C",
        "HETATM    3  C2  LIG L   2       1.400   0.000   0.000  1.00  0.00           C",
        "HETATM    4  N1  LIG L   2       0.000   1.400   0.000  1.00  0.00           N",
        "HETATM    5  O1  LIG L   2       0.000   0.000   1.400  1.00  0.00           O",
        "HETATM    6  H1  LIG L   2      -1.000   0.000   0.000  1.00  0.00           H",
        "HETATM    7  H2  LIG L   2       2.400   0.000   0.000  1.00  0.00           H",
        "HETATM    8 pseu LIG L   2       5.000   5.000   5.000  1.00  0.00           X",
    ]
    serial = 9
    for w_idx in range(n_waters):
        resid = 10 + w_idx
        x = 8.0 + 2.0 * w_idx
        lines.append(f"HETATM{serial:5d}  O   HOH W{resid:4d}    {x:8.3f}   0.000   0.000  1.00  0.00           O")
        serial += 1
        lines.append(f"HETATM{serial:5d}  H1  HOH W{resid:4d}    {x+0.96:8.3f}   0.000   0.000  1.00  0.00           H")
        serial += 1
        lines.append(f"HETATM{serial:5d}  H2  HOH W{resid:4d}    {x:8.3f}   0.960   0.000  1.00  0.00           H")
        serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _write_synthetic_dcd(pdb_path: Path, dcd_path: Path, water_o_xyz_per_frame: list[list[tuple[float, float, float]]]) -> None:
    """Write a DCD trajectory from per-frame water oxygen coordinates."""
    u = mda.Universe(str(pdb_path))
    n_atoms = len(u.atoms)
    base_pos = u.atoms.positions.copy()
    water_o_indices = u.select_atoms("resname HOH and name O").indices

    with mda.Writer(str(dcd_path), n_atoms=n_atoms) as writer:
        for frame_coords in water_o_xyz_per_frame:
            pos = base_pos.copy()
            for j, o_idx in enumerate(water_o_indices):
                ox, oy, oz = frame_coords[j]
                pos[o_idx] = [ox, oy, oz]
                pos[o_idx + 1] = [ox + 0.96, oy, oz]
                pos[o_idx + 2] = [ox, oy + 0.96, oz]
            u.atoms.positions = pos
            writer.write(u.atoms)


def test_count_buried_waters_synthetic_exchange_and_boundary(tmp_path: Path) -> None:
    pdb = tmp_path / "complexnotexcluded.pdb"
    dcd = tmp_path / "md_0500_0500.dcd"
    _write_synthetic_pdb(pdb, n_waters=5)

    # Ligand heavy atoms occupy (0,0,0), (1.4,0,0), (0,1.4,0), (0,0,1.4).
    # H1 is at (-1,0,0) and pseu at (5,5,5) -- placing a water near H1 at (-5.2,0,0) is 5.2 A from C1
    # (so outside 4.5 A of heavy atoms, even though 4.2 A from H1), and near pseu at (6.0,5.0,5.0) is > 4.5 A.
    frames = [
        # f0: W0 (2.5 A from C1), W1 (4.49 A from C2 -> x=5.89), W2 outside (-5.2,0,0), W3 outside (10,0,0), W4 outside (6,5,5)
        [(2.5, 0.0, 0.0), (5.89, 0.0, 0.0), (-5.2, 0.0, 0.0), (10.0, 0.0, 0.0), (6.0, 5.0, 5.0)],
        # f1: same 2 waters inside, W1 moves slightly to 4.40 A
        [(2.6, 0.0, 0.0), (5.80, 0.0, 0.0), (-5.2, 0.0, 0.0), (10.0, 0.0, 0.0), (6.0, 5.0, 5.0)],
        # f2: W3 enters pocket (0, 3.0, 0) -> 3 waters
        [(2.6, 0.0, 0.0), (5.80, 0.0, 0.0), (-5.2, 0.0, 0.0), (0.0, 3.0, 0.0), (6.0, 5.0, 5.0)],
        # f3: W1 leaves (5.92 -> 4.52 A from C2), W3 stays -> still 2 waters (W0, W3), set changed!
        [(2.6, 0.0, 0.0), (5.92, 0.0, 0.0), (-5.2, 0.0, 0.0), (0.0, 3.0, 0.0), (6.0, 5.0, 5.0)],
        # f4: W3 leaves, W1 returns (5.85 -> 4.45 A from C2) -> set changed again!
        [(2.6, 0.0, 0.0), (5.85, 0.0, 0.0), (-5.2, 0.0, 0.0), (10.0, 0.0, 0.0), (6.0, 5.0, 5.0)],
    ]
    _write_synthetic_dcd(pdb, dcd, frames)

    counts, meta = buried_water.count_buried_waters_frames(pdb, dcd, cutoff=4.5)
    assert list(counts) == [2, 2, 3, 2, 2]
    assert meta["n_ligand_heavy"] == 4
    assert meta["n_water_oxygens"] == 5
    assert meta["n_unique_waters"] == 3
    assert meta["exchange_events"] == 3  # f1->f2 (+W3), f2->f3 (-W1), f3->f4 (-W3, +W1)

    win = buried_water.analyze_window_dcd(pdb, dcd, name="FEP_a_b", leg="2.protein", replicate="1", stage="FEP1")
    assert win.lambda1 == pytest.approx(0.5)
    assert win.lambda2 == pytest.approx(0.5)
    assert win.mean_waters == pytest.approx(2.2)
    assert win.min_waters == 2
    assert win.max_waters == 3
    assert win.median_waters == pytest.approx(2.0)

    # Stride / start slicing
    counts_sub, _ = buried_water.count_buried_waters_frames(pdb, dcd, start=1, stride=2)
    assert list(counts_sub) == [2, 2]


def test_scan_and_correlate_with_windowed_convergence(tmp_path: Path) -> None:
    root = tmp_path / "4_fep"
    edge_name = "FEP_ligA_ligB"
    leg = "2.protein"

    # Replicates 1..5: 1 buried water; Replicate 6 (outlier): 4 buried waters (and 3 at lam=1 vs 5 at lam=0)
    rep_configs = [
        ("1", -5.05, "", 1, 1),
        ("2", -4.95, "", 1, 1),
        ("3", -5.00, "", 1, 1),
        ("4", -5.10, "", 1, 1),
        ("5", -4.90, "", 1, 1),
        ("6", -1.40, "outlier", 3, 5),
    ]

    conv_dir = root / "windowed_convergence"
    conv_dir.mkdir(parents=True)
    rep_csv = conv_dir / f"{edge_name}_replicates.csv"
    with rep_csv.open("w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["name", "leg", "replicate", "flags", "dG_bar", "dev_from_median", "robust_z", "hysteresis", "drift"],
        )
        w.writeheader()
        for rep, dg, flags, _nw1, _nw0 in rep_configs:
            dev = dg - (-4.975)
            rz = dev / 0.075
            w.writerow(
                {
                    "name": edge_name,
                    "leg": leg,
                    "replicate": rep,
                    "flags": flags,
                    "dG_bar": f"{dg:.4f}",
                    "dev_from_median": f"{dev:.4f}",
                    "robust_z": f"{rz:.4f}",
                    "hysteresis": "0.1000",
                    "drift": "0.0500",
                }
            )

    for rep, _dg, _flags, nw_lam1, nw_lam0 in rep_configs:
        rdir = root / leg / edge_name / "FEP1" / "298" / rep
        rdir.mkdir(parents=True)
        pdb = rdir / "complexnotexcluded.pdb"
        _write_synthetic_pdb(pdb, n_waters=5)

        for fname, nw in [("md_1000_0000.dcd", nw_lam1), ("md_0000_1000.dcd", nw_lam0)]:
            frame = [(2.5 + 0.1 * k, 0.0, 0.0) if k < nw else (12.0 + k, 0.0, 0.0) for k in range(5)]
            _write_synthetic_dcd(pdb, rdir / fname, [frame, frame])

    rc = buried_water.main([str(root)])
    assert rc == 0

    outdir = root / "buried_water"
    assert (outdir / "buried_water_windows.csv").is_file()
    assert (outdir / "buried_water_replicates.csv").is_file()
    assert (outdir / "buried_water_correlations.csv").is_file()
    assert (outdir / "buried_water_joined.csv").is_file()

    corr_rows = list(csv.DictReader((outdir / "buried_water_correlations.csv").open()))
    assert len(corr_rows) == 1
    row = corr_rows[0]
    assert int(row["n_replicates"]) == 6
    assert int(row["n_outliers"]) == 1
    assert float(row["pearson_r_dg"]) > 0.99
    assert float(row["pearson_r_abs_dev"]) > 0.99
    assert float(row["outlier_mean_waters"]) == pytest.approx(4.0)
    assert float(row["non_outlier_mean_waters"]) == pytest.approx(1.0)
    assert float(row["delta_outlier_waters"]) == pytest.approx(3.0)

    rep_rows = list(csv.DictReader((outdir / "buried_water_replicates.csv").open()))
    rep6 = [r for r in rep_rows if r["replicate"] == "6"][0]
    assert float(rep6["endpoint_delta_waters"]) == pytest.approx(-2.0)  # lam1(3) - lam0(5) = -2


def test_correlate_handles_no_correlation_cleanly() -> None:
    rep_water = [
        buried_water.ReplicateWaterStats("FEP_x", "2.protein", str(i), 2, 10, 2.0, 0.0, 2, 2, 2.0, 0, 0.0)
        for i in range(1, 5)
    ]
    conv_rows = [
        {"name": "FEP_x", "leg": "2.protein", "replicate": str(i), "flags": "", "dG_bar": -5.0 + 0.1 * i}
        for i in range(1, 5)
    ]
    summaries, joined = buried_water.correlate_with_convergence(rep_water, conv_rows)
    assert len(summaries) == 1
    assert len(joined) == 4
    assert np.isnan(summaries[0].pearson_r_dg)
    assert summaries[0].n_outliers == 0


def test_validation_errors(tmp_path: Path) -> None:
    pdb = tmp_path / "complexnotexcluded.pdb"
    dcd = tmp_path / "md_0500_0500.dcd"
    _write_synthetic_pdb(pdb, n_waters=2)
    _write_synthetic_dcd(pdb, dcd, [[(2.5, 0.0, 0.0), (10.0, 0.0, 0.0)]])

    with pytest.raises(ValueError, match="positive"):
        buried_water.count_buried_waters_frames(pdb, dcd, cutoff=0.0)
    with pytest.raises(ValueError, match="matched 0 atoms"):
        buried_water.count_buried_waters_frames(pdb, dcd, ligand_selection="resname NOPE")
