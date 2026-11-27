# NEQ² QligFEP in a soluble protein: benzene → toluene by fast switching

[Soluble case](../README.md) · [Windowed version first](../qligfep/README.md) · [Membrane NEQ²](../../membrane/qligfep_neq/README.md) · [FEP with Q](../../README.md)

*Branch 1: QligFEP · soluble protein · NEQ². Do the [windowed tutorial](../qligfep/README.md) first.*

**Goal:** the benzene → toluene ΔΔG of the [windowed tutorial](../qligfep/README.md), computed with non-equilibrium switching. How NEQ² works, and how to read its work distributions, is explained in the [membrane NEQ² tutorial](../../membrane/qligfep_neq/README.md#how-neq²-works); this page shows the soluble run.

```bash
cd fep_tutorial/soluble        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
```

## 1. Preparation

The same command, inputs and options as the windowed setup, plus `--neq`:

```bash
qligfep_setup --neq --system inputs/system.pdb --ligands inputs/ligands.sdf \
    --align-to benzene --exp-key dG_exp --replicates 3 -c $C --out bnz_tol_neq | tee bnz_tol_neq.log
```

`--neq` adds the switching protocol (5 + 5 switches of 100 ps per replicate). The log is the windowed one line for line, and the sphere, waters and ligand parameters are identical to the windowed setup (compare `2_sphere/water.pdb` or `3_ligands/toluene.prm`: they do not differ). Only `4_fep/*/inputfiles/` differs: `relax_0/1`, `eq6_0/1` and `neq_0/1` replace the 101 `md_*` windows, and `run<CLUSTER>.sh` runs the 10 switches side by side, so it asks for more cores and memory than the windowed script.

## 2. Submission (preview only)

```bash
qfep_workflow bnz_tol_neq/4_fep -r 1 --dry-run
```

Skip the real submission.

## 3. Analysis

```bash
qfep_analysis neq precomputed/4_fep
```

Steps: check → stage → `qligfep_neq_analyze` (BAR on the works of each replicate, then the mean over replicates) → `neq_convergence` (works on the shipped data) → summary. Full output: [`expected/analysis.log`](expected/analysis.log).

### Expected result

```text
== FEP_benzene_toluene
  1.water      mean of 3 reps   -3.70 ± 0.03 | pooled BAR   -3.69 ± 0.15 | Gaussian   -3.65 | overlap 0.28 | lost 0
     rep 1      -3.76 ± 0.23  dev  -0.07  overlap  0.04  dissipation  1.82  low_overlap
     rep 2      -3.69 ± 0.20  dev  +0.00  overlap  0.29  dissipation  0.84  ok
     rep 3      -3.65 ± 0.10  dev  +0.04  overlap  0.11  dissipation  2.41  ok start_jump:fwd4(10.4)
  2.protein    mean of 3 reps   -2.73 ± 0.08 | pooled BAR   -2.75 ± 0.14 | Gaussian   -2.47 | overlap 0.53 | lost 1
     rep 1      -2.60 ± 0.30  dev  +0.10  overlap  0.35  dissipation  0.84  ok lost_switches:1
     rep 2      -2.89 ± 0.18  dev  -0.19  overlap  0.35  dissipation  0.32  ok
     rep 3      -2.70 ± 0.22  dev  +0.00  overlap  0.43  dissipation  0.21  ok
  ddG (protein - water) 0.97 ± 0.10 (3 pairs); without flagged reps [1]: 0.87 ± 0.08 (2 pairs)

  FEP_benzene_toluene          +0.97 ± 0.10  (3 reps; overlap 0.53/0.28; lost switches 1/0)
```

### Reading it

- **The protein leg is the well-behaved one.** Overlap 0.53, little dissipated work (0.2–0.8 kcal/mol), and the three replicates within 0.3 kcal/mol. That is what a methyl group in a dry cavity should look like.
- **The water leg is not.** Its overlap is 0.28, below the 0.3 rule, and replicate 1 is flagged `low_overlap` (0.04). Water replicate 3 has a `start_jump`: forward switch 4 gained 10.4 kcal/mol of work in its first steps, so it started from a clash. More work is dissipated in water (0.8–2.4 kcal/mol per replicate) than in the cavity (0.2–0.8), so 5 + 5 switches of 100 ps are not enough for this leg: more switches, or longer ones, would be the fix in production.
- **Protein replicate 1 lost one switch** (`lost_switches:1`). `--check` names it: `neq_1_2.log`, *SHAKE failed* at step 1. The switch started from a frame in which the toluene copy, which does not interact at that end state, sat on top of a protein atom, and the first force evaluation blew up. The other nine switches of the replicate are used; one lost switch out of ten is tolerated, but more than that in one replicate means the end-state sampling needs a look.
- **The result is reported both ways**, +0.97 with and +0.87 without water replicate 1.

![work distributions](expected/neq_convergence/FEP_benzene_toluene_works.png)

*Forward work (green) and negated reverse work (blue) per snapshot, with their histograms and the BAR estimate (dashed). In the protein leg (bottom) the histograms overlap and BAR sits where they cross. In the water leg (top) they are about 3 kcal/mol apart, and one forward switch of replicate 3 is far out: BAR is bridging a gap there.*

![per replicate](expected/neq_convergence/FEP_benzene_toluene_replicates.png)

*Per replicate: the switch works and that replicate's BAR ΔG with a bootstrap error. Flagged replicates are red.*

## 4. Windowed versus NEQ²

| | Protein leg | Water leg | ΔΔG (kcal/mol) |
| --- | --- | --- | --- |
| Windowed, 3 + 3 replicates | −3.03 ± 0.18 | −4.68 ± 0.21 | +1.65 ± 0.27 |
| NEQ², 3 + 3 replicates | −2.73 ± 0.08 | −3.70 ± 0.03 | +0.97 ± 0.10 |
| experiment | | | −0.33 |

The two routes run the same end states on the same inputs. They agree on the protein leg within 0.3 kcal/mol but differ by 1 kcal/mol in **pure water**, where there is no protein to blame. The NEQ² water leg is the one with poor work overlap, so the disagreement and the diagnostics point at the same place: how the methyl group appears in water. Neither route reaches experiment yet (see [section 4 of the windowed tutorial](../qligfep/README.md#4-convergence-and-the-water-that-was-not-there), which also shows what a buried water in the cavity does to the result).

## What to take from this tutorial

- Read the overlap and the lost-switch count per leg before the ΔΔG. Here they say: trust the protein leg, question the water leg.
- A second method on the same inputs is a cheap consistency check. When two routes disagree, compare them leg by leg.
