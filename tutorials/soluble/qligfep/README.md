# Windowed QligFEP in a soluble protein: benzene → toluene in T4L L99A

[Soluble case](../README.md) · [NEQ² of the same edge](../qligfep_neq/README.md) · [Membrane version](../../membrane/qligfep/README.md) · [FEP with Q](../../README.md)

*Branch 1: QligFEP · soluble protein · windowed. This is the recommended first tutorial.*

**Goal:** the relative binding free energy of toluene against benzene in the apolar L99A cavity of T4 lysozyme. A positive ΔΔG means toluene binds more weakly. The experimental value is ΔG(toluene) − ΔG(benzene) = −5.52 − (−5.19) = **−0.33 kcal/mol**: the extra methyl gains a little.

The edge is small (one methyl group), the cavity is buried and dry, and everything that can go wrong is in the setup.

```bash
cd fep_tutorial/soluble        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
```

## 1. Preparation

`inputs/` holds the two exported files ([how they were made](../README.md#preparing-a-soluble-protein-schrödinger-both-branches)). One command does the rest:

```bash
qligfep_setup --system inputs/system.pdb --ligands inputs/ligands.sdf \
    --align-to benzene --exp-key dG_exp --replicates 3 -c $C --out bnz_tol | tee bnz_tol.log   # about 1 min
```

| Option | Why |
| --- | --- |
| `--align-to benzene` | toluene has no pose; it is placed on the crystal benzene |
| `--exp-key dG_exp` | the SDF property with the experimental ΔG. It is stored in the network (`mapping.json`) so the analysis can compare with it |
| `--replicates 3` | tutorial size; production uses 10 (the default) |
| `-c $C` | your cluster profile; it decides the SLURM run scripts |

It runs where you start it. For a large system, add `--slurm` to run it as a SLURM job instead (`--dry-run` shows the job script first); the log is then `bnz_tol/qligfep_setup.<job id>.out`.

The setup works in four stages: conversion to Q names → 25 Å sphere → ligand parameters (OpenFF 2.3 + NAGL charges) → `setupFEP` writes the Q inputs.

### Read the log

Your log (`bnz_tol.log`) should look like this, apart from the time stamps:

```text
2 ligands: benzene (+0), toluene (+0); force field AMBER14sb
aligned toluene on benzene: 6/7 heavy atoms pinned, core RMSD 0.000 Å, closest receptor contact 2.92 Å
sphere centre [27.281, 6.207, 4.097] Å, radius 25.0 Å
system.pdb: 2624 atoms, 165 residues/molecules
       1  ACE -> ACE        1  NMA -> NME        1  HIS -> HID        1  removed ligand
qprep_prot: Total residues neutralized: 14
qprep_prot: Charge change: +8 -> +4
sphere: charge +4; water.pdb has 1324 waters (0 supplied kept, ..., 1326 added by qprep of which 2 removed from the ligand cavity, 1 of them buried beside it)
ligand parameters written and checked: benzene, toluene
pose overlap benzene->toluene: 6/6 core atoms within 0.95 Å, core RMSD 0.000 Å
setupFEP: 6 restraints set with `heavyatom_p` account for 50.00% of lig1 and 40.00% of lig2 ...
setupFEP: 1 1.water directories, 1 2.protein directories, all checked
```

Go through it line by line:

- **`removed ligand`**: the crystal benzene in `system.pdb` was recognised and removed. Ligands enter the calculation only through the SDF.
- **`aligned ... closest receptor contact 2.92 Å`**: the methyl fits in the cavity without a clash. A contact below 2.5 Å would be flagged.
- **Sphere charge +4**: T4L is +8 overall, and 14 charged residues near the edge or outside the sphere were neutralised. The ligands are neutral, so both end states have +4. Check that none of the neutralised residues is near the ligand: `2_sphere/qprep_prot.log` lists them.
- **All 1,324 waters were added by qprep**, because the prepared structure had none. Qprep fills the sphere before the ligands are placed, so the setup then removes the added waters that sit in the ligand's cavity: one overlapping the ligand, and one *buried beside it*, 3.3 Å from toluene's methyl carbon, in a pocket that is dry in the crystal. That second water is worth 1 kcal/mol of error ([section 4](#4-convergence-and-the-water-that-was-not-there)). In your own system, a water in the binding site that the crystal or MD does not have deserves a look.
- **6 restraints**: only the six ring carbons are shared. The setup ties each shared atom of benzene to its partner in toluene, so the two ligands move together.

### What was written

```text
bnz_tol/
├── 0_align/     ligands_aligned.sdf, alignment_report.tsv      toluene placed on benzene
├── 1_convert/   system_q.pdb, conversion_report.tsv
├── 2_sphere/    protein.pdb, water.pdb, qprep_prot.log
├── 3_ligands/   benzene.lib/.prm/.pdb, toluene.*
└── 4_fep/       mapping.json, 1.water/FEP_benzene_toluene/, 2.protein/FEP_benzene_toluene/
```

Look inside `4_fep/2.protein/FEP_benzene_toluene/inputfiles/`:

| File | What it is |
| --- | --- |
| `eq1.inp` … `eq5.inp` | minimisation, heating and equilibration at λ = 1 (pure benzene), with restraints released step by step |
| `md_1000_0000.inp` … `md_0000_1000.inp` | the 101 λ windows (100 intervals), from 100 % benzene to 100 % toluene, spaced densely near the ends |
| `FEP1.fep` | the two states: which atoms change type, charge and bonded terms between benzene and toluene |
| `qfep.inp` | how the energies are combined afterwards (kT, points skipped as equilibration) |
| `run<CLUSTER>.sh` | the Slurm array script: `#SBATCH --array=1-3`, one task per replicate, 8 MPI ranks |

The water leg (`1.water/`) is the same transformation in a sphere of pure water.

## 2. Submission (preview only)

```bash
qfep_workflow bnz_tol/4_fep -r 1 --dry-run   # smoke test: replicate 1 of both legs
qfep_workflow bnz_tol/4_fep --dry-run        # everything
```

```text
bnz_tol/4_fep/2.protein/FEP_benzene_toluene  [run<CLUSTER>.sh, 3 replicates]
  (cd bnz_tol/4_fep/2.protein/FEP_benzene_toluene && sbatch --parsable --array=1-3 inputfiles/run<CLUSTER>.sh)
bnz_tol/4_fep/1.water/FEP_benzene_toluene  [run<CLUSTER>.sh, 3 replicates]
  ...
2 directories checked, 2 job array(s) would be submitted (dry run, nothing changed), 0 failure(s)
```

For a real run:

1. Submit `-r 1`.
2. When it starts, open `2.protein/FEP_benzene_toluene/FEP1/298/1/eq1.log` … `eq5.log` (the first ~10 min). Each must end with `qdyn ... terminated normally`. Temperatures should approach 298 K without spikes.
3. Submit the rest.
4. Follow with `--status`; afterwards run `--check` (and `--retry` for crashed replicates).

**Skip the real submission and use `precomputed/`.**

## 3. Analysis

```bash
qfep_analysis windowed precomputed/4_fep --target bnz_tol --exp-key ddg_value --no-convergence
```

This one command runs four steps and prints each one (full output: [`expected/analysis.log`](expected/analysis.log)):

1. **check**: every replicate of both legs is diagnosed from its logs.
2. **stage**: links to the usable replicates are made in `precomputed/5_analysis/windowed/`.
3. **qligfep_analyze**: BAR is computed per replicate, then mean ± SEM per leg, and ΔΔG = protein − water. `--exp-key ddg_value` adds the experimental ΔΔG from `mapping.json`.
4. **summary**: the results are written to `analysis_summary.csv`.

`--no-convergence` skips the per-window convergence, which needs the raw energy files that are not shipped. Its figures are in `expected/windowed_convergence/` (section 4).

### Expected result

```text
== summary (ddG(ddGbar) kcal/mol, mean ± SEM over replicates)
  FEP_benzene_toluene          +1.65 ± 0.27
```

| Leg | Replicates 1, 2, 3 (BAR, kcal/mol) | Mean ± SEM |
| --- | --- | --- |
| protein | −3.47, −2.83, −2.79 | −3.03 ± 0.18 |
| water | −4.22, −5.09, −4.73 | −4.68 ± 0.21 |
| **ΔΔG = protein − water** | | **+1.65 ± 0.27** |
| experiment | | −0.33 |

The other estimators in `bnz_tol_FEP_results.json` agree with BAR within 0.1 kcal/mol (Zwanzig forward +1.63, overlap sampling +1.65), and `bnz_tol_fep_qc.csv` reports both legs as consistent (no crashed replicate, same stage, temperature and λ schedule).

**The calculation is internally sound and still 2 kcal/mol from experiment.** It says that toluene binds more weakly than benzene; the experiment says slightly more strongly. Section 4 shows one setup detail that is worth 1.3 kcal/mol, and what is still open.

## 4. Convergence and the water that was not there

These figures come from the same 3 + 3 replicates with their full energy files (`expected/windowed_convergence/`):

![3 replicates](expected/windowed_convergence/FEP_benzene_toluene_replicates.png)

*Per replicate: BAR ΔG with its block error, Zwanzig forward and minus reverse, and the leg mean ± SEM. The replicates of each leg agree within 0.9 kcal/mol, and none is flagged as an outlier. The only flags are single end-state windows (λ 1.000–0.999 or 0.001–0.000), where atoms appear or vanish; they add +0.4 (protein) and +0.6 (water) kcal/mol and largely cancel in ΔΔG.*

![protein leg along λ](expected/windowed_convergence/FEP_benzene_toluene_2.protein_lambda.png)

*Cumulative ΔG along λ in the protein leg. The three replicates follow the same curve; there is no replicate that samples a different state.*

**What one misplaced water does.** Qprep fills the sphere with water before the ligands are placed, so a water can end up buried in the cavity next to the ligand. The setup removes such waters (the log line `1 of them buried beside it`). To show why, the same edge was also run with that water kept: 3.3 Å from toluene's methyl carbon, in a cavity that is dry in the crystal, where it cannot leave during the FEP. Nothing in the convergence analysis flagged it: the replicates agreed just as well.

| Run (3 + 3 replicates, same seed) | Protein leg | Water leg | ΔΔG |
| --- | --- | --- | --- |
| buried water kept | −1.72 ± 0.11 | −4.68 ± 0.21 | +2.96 ± 0.23 |
| buried water removed (`precomputed/`) | −3.03 ± 0.18 | −4.68 ± 0.21 | **+1.65 ± 0.27** |
| NEQ² without it ([next tutorial](../qligfep_neq/README.md)) | −2.73 ± 0.08 | −3.70 ± 0.03 | +0.97 ± 0.10 |
| experiment | | | −0.33 |

The water leg is identical to the last digit, as it should be: the only change was in the protein sphere. The water cost toluene 1.3 kcal/mol, because the methyl group had to push against it.

What this teaches:

- **Replicates and convergence plots measure precision, not accuracy.** A systematic error in the setup moves every replicate together.
- **Check the waters near the ligand** in `2_sphere/water.pdb`, especially in buried, apolar pockets. The setup removes added waters that are buried next to a ligand, and its log says so (`N of them buried beside it`), but waters you supply (crystal or MD) are kept on purpose.
- **The remaining ~2 kcal/mol is not explained yet.** Windowed and NEQ² differ by 0.7 kcal/mol, mostly in the *water* leg, which points at the end states (how the appearing methyl group is treated) rather than at the protein. The L99A cavity is also known for slow side-chain motions (e.g. Val111) that 3 short replicates may not sample. Treat this edge as a worked example of the workflow, not as a validated benchmark.

## What to take from this tutorial

- The setup log is a checklist: conversion, removed ligand, sphere charge, waters, pose overlap, restraints.
- A small, buried, apolar change looks like the easiest case for FEP. If such an edge disagrees with experiment by more than about 1 kcal/mol, suspect the setup (pose, protonation, sphere, waters) before the method. Here one buried water was 1.3 kcal/mol of the error.
- Replicates that agree are not proof of a correct answer: they share the same setup.
- Next: run the [same edge with NEQ²](../qligfep_neq/README.md), then the [membrane edge](../../membrane/qligfep/README.md), which shows how replicates and convergence analysis catch a misleading result.
