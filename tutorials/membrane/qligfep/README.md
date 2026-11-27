# Windowed QligFEP in a membrane: 2C-B → 2C-H

[Membrane case](../README.md) · [NEQ² of the same edge](../qligfep_neq/README.md) · [FEP with Q](../../README.md)

*Branch 1: QligFEP · membrane protein · windowed. Do the [soluble windowed tutorial](../../soluble/qligfep/README.md) first.*

**Goal:** the relative binding free energy of 2C-H against 2C-B at 5-HT2A, ΔΔG = ΔG_bind(2C-H) − ΔG_bind(2C-B). The only change is the 4-bromo → H. A positive value means 2C-H binds more weakly.

**You will:** prepare the inputs from a Maestro frame, preview the submission, analyse a finished 3-replicate run, and learn from its convergence figures why 3 replicates are not enough.

```bash
cd fep_tutorial/membrane        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
gunzip -k inputs/system.pdb.gz
```

## 1. Preparation

One command converts the system to Q's force-field names, builds the 25 Å sphere, parameterises both ligands, builds the network and writes every Q input. The system is large, so here it runs as a short SLURM job (`--slurm`; 4 CPUs, about 2 min). Without `--slurm` it runs where you start it.

```bash
qligfep_setup --system inputs/system.pdb --ligands inputs/ligands.sdf \
    --replicates 3 -c $C --out 2cb_2ch --slurm --dry-run   # writes 2cb_2ch/qligfep_setup.slurm and shows the sbatch line
qligfep_setup --system inputs/system.pdb --ligands inputs/ligands.sdf \
    --replicates 3 -c $C --out 2cb_2ch --slurm             # submit it; the log is 2cb_2ch/qligfep_setup.<job id>.out
```

The defaults are a tested production protocol: AMBER14sb + Lipid21 + TIP3P, ligands parameterised with OpenFF 2.3 and NAGL charges, 100 sigmoidal λ windows, 298 K. Here `--replicates 3` replaces the production 10. Both ligands come with their poses in `ligands.sdf`, so no alignment is needed.

### Read the log

Every line below is a check. Your log (`2cb_2ch/qligfep_setup.<job id>.out`) should look like this, apart from the time stamps:

```text
2 ligands: 2cb (+1), 2ch (+1); force field AMBER14sb
sphere centre [-2.061, 2.551, 10.682] Å, radius 25.0 Å                     ← centre of the ligands
system.pdb: 42664 atoms, 8936 residues/molecules
      79  POPC -> POP          451  T3P -> HOH        1  NMA -> NME           ← every residue is converted
       1  ASP -> ASH            1  HIS -> HID         3  HIS -> HIE           ← protonation read from the H atoms
    8037  water dropped (outside sphere)                                       ← trimming is automatic
qprep_prot: Total residues neutralized: 28 ... Charge change: +6 -> -2
sphere: charge -1; water.pdb has 329 waters (316 supplied kept, ... 15 added by qprep ...)
pose overlap 2cb->2ch: 13/13 core atoms within 0.95 Å, core RMSD 0.000 Å     ← the two poses share their core
setupFEP: 13 restraints set with `heavyatom_p` account for 44.83% of lig1 ...
setupFEP: 1 1.water directories, 1 2.protein directories, all checked
```

| Check | Good here | Worry if |
| --- | --- | --- |
| Conversion | every residue converted, only distant molecules dropped | the run stops listing residues near the sphere (wrong protonation, missing atoms, unknown cofactor) |
| Sphere charge | −1 (receptor −2, ligand +1) | large, or changed by a pocket residue being neutralised |
| Waters | 316 of 329 from the MD | almost all added by qprep: the frame had no water near the pocket |
| Pose overlap | 13/13 core atoms | below 80 % (warning) or 50 % (stop): the poses are not in the same binding mode |
| Restraints | 13 core atoms (45 % of each ligand) | far fewer than the shared core |

The restraint message is printed for every edge. It is a warning, not an error: only the 13 atoms the two ligands share can be restrained, and Br/H are the atoms that change.

### What was written

```text
2cb_2ch/
├── 1_convert/   system_q.pdb, conversion_report.tsv      the system in Q names; one row per residue
├── 2_sphere/    protein.pdb, water.pdb, qprep.out        the 25 Å sphere
├── 3_ligands/   2cb.lib/.prm/.pdb, 2ch.*                 ligand parameters
└── 4_fep/       mapping.json                             the network (one edge)
    ├── 1.water/FEP_2cb_2ch/                              the ligand in a water sphere
    └── 2.protein/FEP_2cb_2ch/                            the ligand in the receptor
        └── inputfiles/   eq1–eq5.inp, md_1000_0000.inp … md_0000_1000.inp, FEP1.fep, qfep.inp, run<CLUSTER>.sh
```

Open `inputfiles/`. The equilibration `eq1`–`eq5` heats and relaxes the system at λ = 1 (pure 2C-B). The 101 files `md_XXXX_YYYY.inp` are the λ windows: `md_1000_0000` is 100 % 2C-B, `md_0000_1000` is 100 % 2C-H. `FEP1.fep` defines what changes between the two states. `run<CLUSTER>.sh` is the Slurm array script: one array task is one replicate (`#SBATCH --array=1-3`).

## 2. Submission (preview only)

```bash
qfep_workflow 2cb_2ch/4_fep -r 1 --dry-run   # the smoke test: replicate 1 of both legs
qfep_workflow 2cb_2ch/4_fep --dry-run        # everything
```

In a real project you would now:

1. Submit `-r 1` and read the equilibration logs of the protein leg (`FEP1/298/1/eq1.log` … `eq5.log`, ~10 min). Each must end with `terminated normally`. A crash in eq1–eq4 is a setup problem, so fix it before submitting more.
2. Submit the rest (`qfep_workflow 2cb_2ch/4_fep`). Replicate 1 is skipped because it is already running or done.
3. Follow progress with `--status`, and after the run use `--check` to diagnose crashed replicates and `--retry` to rerun them.

**Skip the real submission.** About 1.7 h per protein replicate and 1.0 h per water replicate is already done in `precomputed/`. You can still use the monitoring tools on it, which shows you what a finished run looks like:

```bash
qfep_workflow precomputed/4_fep --status
qfep_workflow precomputed/4_fep --check
```

```text
directory                                  usable    failed    active   not-run
precomputed/4_fep/2.protein/FEP_2cb_2ch         3         .         .         .
precomputed/4_fep/1.water/FEP_2cb_2ch           3         .         .         .

perturbation                 usable per leg             verdict        detail
FEP_2cb_2ch                  2.protein 3, 1.water 3     ready
```

## 3. Analysis

```bash
qfep_analysis windowed precomputed/4_fep --target 2cb_2ch --no-convergence
```

This one command runs four steps and prints each one (full output: [`expected/analysis.log`](expected/analysis.log)):

1. **check**: is every replicate usable?
2. **stage**: a folder of links to the usable replicates only, renumbered 1..n (`precomputed/5_analysis/windowed/`). The analysers need replicates without gaps, so never analyse the raw `4_fep` folder of a run with crashes.
3. **qligfep_analyze**: per replicate, `qfep` sums BAR over the 100 windows; the replicates are averaged per leg; ΔΔG = protein − water.
4. **summary**: `analysis_summary.csv`.

`--no-convergence` skips the per-window convergence analysis, which needs the raw energy files that are not shipped. Its figures are in `expected/` (section 4).

### Expected result

```text
== summary (ddG(ddGbar) kcal/mol, mean ± SEM over replicates)
  FEP_2cb_2ch                  +4.51 ± 0.19
```

| Leg | Replicates 1, 2, 3 (BAR, kcal/mol) | Mean ± SEM |
| --- | --- | --- |
| protein | +0.39, +0.02, +0.51 | +0.31 ± 0.15 |
| water | −4.55, −4.01, −4.05 | −4.20 ± 0.14 |
| **ΔΔG = protein − water** | | **+4.51 ± 0.19** |

The other estimators in `2cb_2ch_FEP_results.json` (Zwanzig forward `dGf`, reverse `dGr`, overlap sampling `dGos`) should agree with BAR. If forward and reverse differ by much more than 1 kcal/mol, neighbouring windows do not overlap.

## 4. Convergence: why 3 replicates are not enough

These figures come from the same 3 replicates with their full energy files (`expected/windowed_convergence/`):

![3 replicates](expected/windowed_convergence/FEP_2cb_2ch_replicates.png)

*Per replicate: BAR ΔG with its block error, Zwanzig forward and minus reverse, and the leg mean ± SEM. The three protein replicates and the three water replicates agree within about 0.5 kcal/mol. Nothing is flagged.*

The same edge run with **10 + 10 replicates** gives a different picture (`expected/full_10x10/`):

![10 replicates](expected/full_10x10/FEP_2cb_2ch_replicates.png)

| | Protein leg | Water leg | ΔΔG |
| --- | --- | --- | --- |
| 3 + 3 replicates | +0.31 ± 0.15 | −4.20 ± 0.14 | **+4.51 ± 0.19** |
| 10 + 10 replicates | −0.53 ± 0.36 | −3.82 ± 0.19 | **+3.28 ± 0.41** |
| 10 + 10 without protein replicate 6 | | | +3.59 ± 0.28 |
| NEQ², 10 + 10 ([next tutorial](../qligfep_neq/README.md)) | | | +4.24 ± 0.28 |

What this teaches:

- **The 3-replicate SEM was too optimistic.** With 10 replicates the answer moved by 1.2 kcal/mol, six times the 3-replicate SEM. Three numbers that happen to agree say little about the spread.
- **The protein leg holds the uncertainty.** Protein replicate 6 is flagged as an *outlier* (−3.31 against a median of −0.17), and replicates 8 and 10 lean the same way. The λ figure shows where it departs:

  ![protein leg along λ, 10 replicates](expected/full_10x10/FEP_2cb_2ch_2.protein_lambda.png)

  *Top: cumulative ΔG along the windows, one line per replicate. Replicate 6 drifts away over the 2C-H-like half (λ < 0.4), from the start of the data. That means it sampled a different state: inspect its structure; do not simply drop it.*
- **A flag is a reason to inspect, not to delete.** The summary reports ΔΔG with and without flagged replicates so you can see how much they matter.
- **Production rule:** 10 replicates per leg, SEM ≤ 0.5 kcal/mol, estimators that agree, and ideally a second route (NEQ², or a closed cycle of edges) that agrees within error.

How to read the three kinds of figure the convergence tool writes:

| Figure | Question it answers |
| --- | --- |
| `*_replicates.png` | Is one replicate far from the others (outlier), or are its forward and reverse estimates far apart (hysteresis)? |
| `*_<leg>_lambda.png` | Where along λ does a replicate depart? Which windows have poor overlap (end states are typical)? |
| `*_<leg>_time.png` | Does ΔG from the first part of each window differ from the last part (drift: not equilibrated)? |

On your own runs, the convergence step runs by default (leave out `--no-convergence`).

## 5. Extra tools

| Tool | When |
| --- | --- |
| `qfep_convergence windowed <staged folder>` | rerun the convergence figures, e.g. with other thresholds (`-h`) |
| `qpick_frame` | choose the starting frame from a trajectory ([membrane page](../README.md#extra-tool-choosing-the-frame)) |
| `qparams_ffld` | OPLS ligand parameters, only for the OPLS force fields |

## Checklist for your own edge

| Step | Done when |
| --- | --- |
| Inputs | full-system PDB of an equilibrated frame; SDF with the right protonation, explicit H, unique titles |
| Setup | conversion complete, sensible sphere charge, pose overlap ≥ 80 % |
| Smoke test | replicate 1 passes eq1–eq5 in the protein leg |
| Production | 10 replicates per leg; `--check` explains every failure |
| Analysis | in a staged folder; SEM ≤ 0.5; estimators agree; flagged replicates inspected |
