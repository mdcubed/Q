# Membrane case study: 5-HT2A in POPC

[FEP with Q](../README.md) · QligFEP: [windowed](qligfep/README.md), [NEQ²](qligfep_neq/README.md) · QresFEP: [S242A](qresfep/README.md) · [Soluble case](../soluble/README.md)

The serotonin 5-HT2A receptor is a GPCR embedded in a POPC bilayer. The system is a frame of a Desmond MD simulation of 5-HT2A bound to the phenethylamine 2C-B. It has ACE/NMA caps at the chain ends, TIP3P water and Na⁺/Cl⁻. Each branch asks one question:

| Branch | Question | Tutorial |
| --- | --- | --- |
| QligFEP | How much binding does 2C-B lose when its 4-bromo is replaced by H (2C-H)? | [windowed](qligfep/README.md), [NEQ²](qligfep_neq/README.md) |
| QresFEP | How does the receptor mutation S242A (S5.46) change receptor stability and 2C-B binding? | [S242A](qresfep/README.md) |

Do the [soluble case](../soluble/README.md) first. This page covers only what is different about a membrane system.

## Inputs (`inputs/`)

| File | What it is |
| --- | --- |
| `system.pdb.gz` | One equilibrated frame of the whole system (42,664 atoms; 2C-B bound as residue `UNK`), exported from Maestro. `gunzip -k` it first. All three membrane tutorials use this frame. |
| `ligands.sdf` | 2C-B and 2C-H, protonated (ammonium, +1), explicit hydrogens |

## Starting from an MD frame (both branches)

Start a membrane FEP from an **equilibrated MD frame**, not from a docked pose. The waters, lipids and side chains around the ligand are then already relaxed. FEP itself equilibrates only briefly, which cannot fix a wrong rotamer or a missing water. The setup keeps the supplied waters and lipids, and Q only fills the gaps.

You need **one full-system PDB of the frame you chose**: protein, membrane, water, ions and the bound ligand. Do not trim it. The setup keeps what lies within the sphere plus a margin and drops the rest. There are two common ways to get it.

### From Maestro (Desmond)

*Trajectory Player* → go to the frame → *Export Structures* → PDB, the whole system, Maestro names unchanged.

### From GROMACS

Write the frame with molecules made whole across the periodic boundary (a molecule split over the box cannot be converted):

```bash
# GROMACS 2025 was used here; GROMACS 2024 could not read some CHARMM-GUI tpr files
echo 0 | gmx trjconv -s md.tpr -f md.gro -o system.pdb -pbc mol                       # the last frame (.gro)
echo 0 | gmx trjconv -s md.tpr -f md.xtc -o system.pdb -pbc mol -dump 728000          # or a chosen time, in ps
```

The setup recognises residues by their **atoms and bonds**, not their names, so both naming schemes work as they are:

| Source | Naming | What the setup does |
| --- | --- | --- |
| Desmond / Maestro | `T3P`, `POPC`, `HIE`, `NMA`, virtual sites | drops the virtual sites; POPC → Lipid21 `POP` |
| CHARMM-GUI / CHARMM36m | `HSD`, `TIP3`, `SOD`/`CLA`, CHARMM `POPC`, ligand `LIG` | HSD → HID, TIP3 → HOH, CLA → CHL, POPC → POP, terminal patches → ACE/NME |

The conversion log lists every renaming, for example for a CHARMM-GUI system:

```text
frame_500ns.pdb: 2 CHARMM terminal patch(es) split into cap residues (1 ACE, 1 NMA (CT3))
       5  HSD -> HID
      90  POPC -> POP
     575  TIP3 -> HOH
       1  CLA -> CHL
       1  ACE -> ACE
       1  NMA -> NME
```

> [!NOTE]
> **CHARMM-GUI terminal caps.** CHARMM-GUI writes the N-terminal acetyl cap and the C-terminal methylamide *inside* the first and last residue (atoms `CAY`/`CY`/`OY` and `NT`/`CAT`). The setup splits them off into separate `ACE` and `NME` residues (`NMA` in OPLS; an amide `CT2` cap becomes `NHE`). If your system has caps but your log has no `CHARMM terminal patch(es)` line, check `1_convert/conversion_report.tsv`.

## What is specific to a membrane (both branches)

- **Lipids are converted, not removed.** Lipids and ions within radius + 5 Å of the centre are kept, and waters within radius + 2 Å. With AMBER14sb, all-atom POPC becomes the Lipid21 residue `POP`. With OPLSAAM, it is mapped onto OPLS's united-atom lipid (the lipid hydrogens are dropped).
- **The sphere is mostly protein and lipid.** Here the 25 Å sphere holds 13,600 atoms but only 329 waters, 316 of them from the MD. The cost is set by the atom count, so **the radius sets the cost**: 22 Å would be about 30 % cheaper. Keep the ligand ≥ 5 Å from the surface, and use the same radius for every leg.
- **Virtual sites.** Desmond OPLS frames carry massless sites (`pseu`: sulfur lone pairs, the Br σ-hole). They are dropped automatically, and the log reports how many.
- **Protonation and charge.** Out-of-sphere charges are neutralised (28 residues here, +6 → −2), and the 2C-B ammonium adds +1. Settle the protonation states in Maestro or CHARMM-GUI *before* the MD: the conversion reads them from the hydrogens present.

## QligFEP in a membrane protein

| Definition | In this case study |
| --- | --- |
| Legs | `2.protein`: 2C-B → 2C-H in the receptor; `1.water`: the same in a sphere of water |
| Sphere | 25 Å, centred on the ligands |
| Force field | AMBER14sb + Lipid21 (POPC) + TIP3P; ligands OpenFF 2.3 with NAGL charges |
| Ligand poses | both ligands come with their poses in `ligands.sdf`; with a raw frame, take the pose from the frame (below) |
| Waters and lipids | from the MD frame; Q fills the gaps |

**The ligand: chemistry from the SDF, pose from the frame.** A PDB carries no bond orders or charges, so the ligand's chemistry always comes from `ligands.sdf`. If your SDF ligands have no pose yet, take the coordinates from the frame:

```bash
--pose-from-system UNK=2cb     # residue UNK of the frame is ligand "2cb" of the SDF
--align-to 2cb                 # the other ligands are placed on that pose
```

The atoms are matched by bond graph, so names and atom order do not matter. If the bound molecule differs from the SDF ligand (for example a different substitution pattern), the setup stops.

## QresFEP in a membrane protein

| Definition | In this case study |
| --- | --- |
| Legs | `holo`: Ser242 → Ala with 2C-B bound; `apo`: the same without the ligand; `tripeptide`: Ala-Ser-Ala in water |
| Results | ΔΔG_bind = ΔG_holo − ΔG_apo; ΔΔG_fold = ΔG_apo − ΔG_tripeptide |
| Sphere | 25 Å, centred on the **ligand** and shared by holo and apo, so it holds the mutation, the whole ligand and the pocket |
| Force field | OPLSAAM here (POPC mapped onto OPLS's united-atom lipid); AMBER14sb works as well and keeps the all-atom Lipid21 system of the ligand FEP |
| Ligand | 2C-B as a *cofactor* (`--cofactor 2cb`), with one charge group per heavy atom; OPLS_2005 parameters from Schrödinger's `ffld_server` with OPLSAAM, OpenFF with AMBER14sb |
| Input | the same frame and SDF as the ligand FEP, plus the mutation (`S242A`, chain R) |

The [S242A tutorial](qresfep/README.md) explains each of these choices.

## Extra tool: choosing the frame

Most of the time you already have the frame you want. If not, `pick_frame` scans the second half of a trajectory and writes the frame whose ligand is closest to the mean pose:

```bash
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
qpick_frame md_reference.pdb md_aligned.xtc UNK --stride 20 -o .
# 251 frames scanned (500-1000 ns); ligand RMSD to mean pose: median 0.44 A, max 1.01 A
# wrote ./frame.pdb: frame 9720 at 972.0 ns, 0.17 A from the mean pose          (about 5 s)
```

`md_reference.pdb` is the topology frame of the trajectory (for example the first frame), `md_aligned.xtc` a whole-molecule, aligned trajectory, and `UNK` the ligand's residue name. Look at `ligand_rmsd.tsv` before using the frame. Two populations mean two binding modes, and each needs its own FEP; a drift means the pose was still changing.

## Next

Branch 1: [windowed QligFEP, 2C-B → 2C-H](qligfep/README.md). Branch 2: [QresFEP, S242A](qresfep/README.md).
