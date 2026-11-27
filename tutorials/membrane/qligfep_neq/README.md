# NEQ² QligFEP in a membrane: 2C-B → 2C-H by fast switching

[Membrane case](../README.md) · [Windowed version first](../qligfep/README.md) · [FEP with Q](../../README.md)

*Branch 1: QligFEP · membrane protein · NEQ².*

**Goal:** the same ΔΔG as the [windowed tutorial](../qligfep/README.md), by a different route. Do the windowed one first: this page only explains what differs.

**Why bother with a second method?** NEQ² is an independent estimate of the same number from the same inputs. When the two agree, you can trust both more. It also uses less wall time, because its switches run in parallel.

```bash
cd fep_tutorial/membrane        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
```

## How NEQ² works

```text
eq1–eq5 (MPI)  →  relax at λ=1 (2C-B) and at λ=0 (2C-H), 10 ps each
               →  5 snapshots of each end state (eq6, 2 ps apart)
               →  10 switches in parallel, 100 ps each:
                    forward  2C-B → 2C-H  from each 2C-B snapshot   (neq_1_*.log)
                    reverse  2C-H → 2C-B  from each 2C-H snapshot   (neq_0_*.log)
```

Each switch records the **work** W it needed. Because the switch is fast, W is larger than ΔG on average; the excess is dissipated. The Crooks relation connects the forward and reverse work distributions: they cross at W = ΔG. BAR on the two sets gives the estimate.

Two consequences:

- **Overlap is the convergence test.** If the forward works and the negated reverse works do not overlap, BAR has nothing to interpolate between. The rule of thumb is overlap ≥ 0.3 per leg. Longer switches give less dissipation and more overlap.
- **One bad switch costs little.** A switch that starts from a clash (a jump in work in its first steps) or crashes is one sample out of ten.

Per replicate, the total switching (10 × 50,000 steps) matches the 100 windows × 5,000 steps of the windowed protocol.

## 1. Preparation

The same command as the windowed tutorial, plus `--neq` for the switching protocol:

```bash
qligfep_setup --neq --system inputs/system.pdb --ligands inputs/ligands.sdf \
    --replicates 3 -c $C --out 2cb_2ch_neq --slurm --dry-run
```

`--neq` passes these options to `setupFEP` (`--setupfep-args` overrides them): `--neq --neq-reps 5 --neq-steps 50000 --neq-eq-steps 1000 --neq-relax-steps 5000 -L 8 --neq-schedule sigmoidal`.

| Option | Meaning |
| --- | --- |
| `--neq-reps 5` | 5 forward + 5 reverse switches per replicate |
| `--neq-steps 50000` | 100 ps per switch |
| `--neq-eq-steps 1000` | 2 ps of end-state sampling between snapshots (`eq6_*`) |
| `--neq-relax-steps 5000` | 10 ps one-time relaxation of each end state (`relax_*`) |
| `-L 8 --neq-schedule sigmoidal` | λ(t) follows a sigmoid of steepness 8, so the switch spends more time near the end states |

**The sphere, waters and ligand parameters are byte-identical to the windowed setup**, so any difference in the result comes from the protocol. `inputfiles/` now holds `relax_0/1`, `eq6_0/1` and `neq_0/1` instead of the 101 `md_*` windows.

## 2. Submission (preview only)

```bash
qfep_workflow 2cb_2ch_neq/4_fep -r 1 --dry-run
```

A job runs its 10 switches side by side (one core each) and needed 34 GB here. The measured cost is 1.2 h per protein replicate and 0.7 h per water replicate, about 30 % less wall time than windowed. `--status` and `--check` also count lost switches. A replicate that loses a switch is still usable ("switches lost (tolerated)").

## 3. Analysis

```bash
qfep_analysis neq precomputed/4_fep
```

Steps: check → stage → `qligfep_neq_analyze` (BAR on the works of each replicate, then the mean over replicates) → `neq_convergence` (the NEQ² convergence analysis, which works on the shipped data) → summary. Full output: [`expected/analysis.log`](expected/analysis.log).

### Expected result

```text
== FEP_2cb_2ch
  1.water      mean of 3 reps   -3.81 ± 0.39 | pooled BAR   -4.01 ± 0.16 | overlap 0.25 | lost 0
     rep 1      -3.03 ± 0.28  dev  +1.14  overlap  0.03  dissipation  2.11  low_overlap
     rep 2      -4.22 ± 0.16  dev  -0.05  overlap  0.24  dissipation  1.07  ok
     rep 3      -4.17 ± 0.30  dev  +0.00  overlap  0.38  dissipation  1.38  ok start_jump:rev0(3.5)
  2.protein    mean of 3 reps    0.05 ± 0.19 | pooled BAR    0.01 ± 0.31 | overlap 0.26 | lost 0
     rep 1      -0.26 ± 0.51  ...  ok
     rep 2       0.00 ± 0.44  ...  ok
     rep 3       0.41 ± 0.31  ...  ok
  ddG (protein - water) 3.86 ± 0.55 (3 pairs); without flagged reps [1]: 4.40 ± 0.18 (2 pairs)

  FEP_2cb_2ch                  +3.86 ± 0.55  (3 reps; overlap 0.26/0.25; lost switches 0/0)
```

### Reading it

- **Water replicate 1 is flagged `low_overlap`.** Its forward and reverse works barely overlap (0.03): all five forward switches needed unusually high work. BAR for that replicate is poorly determined, and it pulls the water leg up by about 1 kcal/mol.
- **Water replicate 3, reverse switch 0, has `start_jump`.** It gained 3.5 kcal/mol of work in its first 100 steps, meaning it started from a clash. This is a note, not a flag: one switch out of ten barely moves BAR.
- **Overlap 0.26 and 0.25 is below the 0.3 rule.** Three replicates do not give a converged NEQ² estimate here. With 10 replicates the same edge reached 0.40 / 0.39.
- **The flagged result is reported both ways**, +3.86 with and +4.40 without replicate 1, for comparison. Inspect before excluding anything.

![work distributions](expected/neq_convergence/FEP_2cb_2ch_works.png)

*Forward work (green) and negated reverse work (blue) per snapshot, with their histograms and the BAR estimate. In a converged leg the two histograms overlap, and the BAR estimate sits where they cross.*

![per replicate](expected/neq_convergence/FEP_2cb_2ch_replicates.png)

*Per replicate: the switch works and that replicate's BAR ΔG with a bootstrap error. Flagged replicates are red.*

## 4. Windowed versus NEQ²

| | ΔΔG (kcal/mol) |
| --- | --- |
| Windowed, 3 + 3 replicates | +4.51 ± 0.19 |
| NEQ², 3 + 3 replicates | +3.86 ± 0.55 |
| Windowed, 10 + 10 | +3.28 ± 0.41 |
| NEQ², 10 + 10 | +4.24 ± 0.28 |

With 10 replicates each, the two routes differ by 0.96 ± 0.49 kcal/mol (2σ). They agree on the sign and roughly on the size, but not within error. The windowed protein leg has outlier replicates (see its tutorial) that NEQ² does not show. On a soluble benchmark (Tyk2, 7 edges) the two agreed to about 0.5 kcal/mol RMSD. Disagreement between methods is information: it points at the leg and the replicates to inspect.

## 5. Extra tools

| Tool | When |
| --- | --- |
| `qfep_convergence neq <staged folder> --paths` | also draw the work along every switch (where does a clash start?) |
| `qpick_frame` | choose a starting frame from a trajectory |
