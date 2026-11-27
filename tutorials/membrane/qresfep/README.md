# QresFEP in a membrane receptor: S242A with and without 2C-B

[Membrane case](../README.md) · [Soluble mutation first](../../soluble/qresfep/README.md) · [FEP with Q](../../README.md)

*Branch 2: QresFEP · membrane protein, with a bound ligand. Do the [soluble QresFEP tutorial](../../soluble/qresfep/README.md) first.*

**Goal:** what the receptor mutation Ser242 → Ala (S5.46) does to 5-HT2A. With a ligand in the pocket, one mutation answers two questions, so it is run in **three legs**:

| Leg | System | Gives |
| --- | --- | --- |
| holo | receptor + 2C-B | |
| apo | receptor, cavity re-solvated | ΔΔG_bind = ΔG_holo − ΔG_apo: does 2C-B bind S242A more weakly (positive) or more strongly? |
| tripeptide | capped Ala-Ser-Ala in water | ΔΔG_fold = ΔG_apo − ΔG_tripeptide: does the mutation destabilise the receptor? |

The [soluble QresFEP tutorial](../../soluble/qresfep/README.md) explains the hybrid residue and the two stages.

```bash
cd fep_tutorial/membrane        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
gunzip -k inputs/system.pdb.gz
```

## 1. Preparation

```bash
qresfep_setup --system inputs/system.pdb --ligands inputs/ligands.sdf --cofactor 2cb \
    --mutations S242A --chain R --ff OPLSAAM --ligand-params ffld \
    --replicates 3 --eq5-steps 1250000 -c $C --out S242A --dry-run   # prints every command; then run it without --dry-run (about 1 min)
```

```text
1 mutation(s) SER242ALA in chain R; force field OPLSAAM; holo/apo/tripeptide legs (ligand ligands.sdf)
SER242ALA: chain R residue 242 is SER - ok
$ python -m QligFEP.pipeline.qligfep_setup --system system.pdb --out S242A/prep --ff OPLSAAM -c SNELLIUS ... --keep-numbering --ligands ligands.sdf --stop-after ligands
$ python -m QligFEP.pipeline.ffld_params 2cb -d S242A/ligand_ffld
ligand 2cb: OPLS_2005 (ffld_server) parameters from S242A/ligand_ffld
2cb.lib: 14 charge groups (one per heavy atom)
leg(s) holo at 2fs
$ setup_resFEP ... -cof 2cb --legs protein ... -ts 2fs ... -cog <ligand centre> -n   ← validate
leg(s) apo + tripeptide at 2fs
$ setup_resFEP ... -ts 2fs ... -cog <ligand centre> ...
legs/holo/FEP_SER242ALA: ok
legs/apo/FEP_SER242ALA: ok
legs/tripeptide/FEP_SER242ALA: ok
0 problem(s).
```

Every option here is a decision:

| Option | Why |
| --- | --- |
| `--cofactor 2cb` | `ligands.sdf` has two ligands; 2C-B is the one bound in the holo leg |
| `--ff OPLSAAM` | one of the two supported force fields (the default; QresFEP-2 was published with it). The all-atom POPC is mapped onto OPLS's united-atom lipid (lipid hydrogens dropped; see `prep/1_convert/conversion_report.tsv`). With `--ff AMBER14sb` instead, the system stays the all-atom one of the ligand FEP and the ligand keeps its OpenFF parameters (leave out `--ligand-params ffld`); section 4 compares the two. |
| `--ligand-params ffld` | with OPLSAAM, the ligand gets OPLS_2005 parameters from Schrödinger's `ffld_server` (needs a Schrödinger licence) instead of OpenFF |
| one sphere for all legs | centred on the ligand (`-cog`), not on the residue. Ser242 Cβ is 7.1 Å from the ligand centre, so the mutation, the whole ligand and the pocket are all inside. Apo and holo must use the same sphere for ΔΔG_bind. |
| `--keep-numbering` (automatic) | Ser242 stays 242 in every file |

The checks after the setup (all reported `ok` or listed):

- the holo complex has **one** copy of the ligand;
- the merged parameters have `! Zero order` blocks for the hybrid residue;
- `qprep.out` reports no missing parameters;
- the ligand library has `[charge_groups]` (the `14 charge groups` line; why this matters is below);
- for OPLS force fields, the ligand's Lennard-Jones parameters are in the A/B form OPLS reads (`ligand LJ parameters converted` when they came as R\*/ε).

```text
S242A/
├── prep/          the converted system (OPLSAAM names) + ligand files
├── ligand_ffld/   2cb.lib, 2cb.prm (OPLS_2005)
├── setup/         the setup_resFEP runs
└── legs/
    ├── holo/FEP_SER242ALA/
    ├── apo/FEP_SER242ALA/
    └── tripeptide/FEP_SER242ALA/
```

## Why the ligand needs charge groups (and how to read a crash)

Q builds its non-bonded pair list per **charge group**, a small set of atoms that is switched in or out together. OPLSAAM runs with `switch_atoms on`: the 10 Å cutoff is measured between one *switch atom* per group. A ligand library without `[charge_groups]` makes the whole ligand **one** group, switched by its first atom. When that atom drifts beyond 10 Å of a neighbouring residue, all ligand–residue interactions vanish from the pair list, even for ligand atoms that touch the residue. The two then move into each other, and at the next pair-list update the full repulsion comes back at once. Usually the simulation crashes.

The setup prevents this. It writes one charge group per heavy atom, with its hydrogens, into the ligand library (the `14 charge groups` line), as the protein libraries already have, and it checks for them. Ligand FEP (QligFEP) is not affected: its ligands are Q-atoms with a 99 Å cutoff, and AMBER14sb runs with `switch_atoms off`.

This is what the problem looks like in a qdyn log, as an example of reading a crash. Q prints an energy summary every 5 steps:

```text
=======================  Energy summary at step  42145 ========================
solute            -7994.20   -962.37   ...            <- el, vdW
------------------------ Nonbonded pair list generation -----------------------
>>> WARNING: hot atom, i =      1490 Temp(i)=7778798.62
>>> WARNING: hot atom, i =      7662 Temp(i)=7991505.47
=======================  Energy summary at step  42150 ========================
solute            -7978.07     89.20   ...
```

The solute van der Waals energy jumps by +1,050 kcal/mol **exactly at a pair-list update**. Mapped through `dualtop.top`, atom 1490 is Ser159 HB3 and atom 7662 a methoxy hydrogen of 2C-B, and they were only 1.66 Å apart. Two hydrogens only get that close if they were not interacting at all.

When a run of your own crashes:

- Always smoke-test replicate 1, and read eq5, not only eq1–eq4.
- Read the energy summary just before the crash. A jump at a `Nonbonded pair list generation` line is a cutoff artifact, which no smaller time step can fix. A steady rise in temperature points at the dynamics instead.
- To find which atoms a message means, map the numbers through `dualtop.top`, not `complex.pdb`: the atom order inside a residue differs between the two.
- If the crash repeats in the same place, change one thing at a time.

## 2. Submission (preview only)

```bash
qfep_workflow S242A/legs -r 1 --dry-run
```

The cost per replicate (8 cores, 2.5 ns eq5) was about 4 h for apo, about 5 h for holo and about 2.7 h for the tripeptide. Skip the real submission.

## 3. Analysis

```bash
qfep_analysis resfep precomputed/legs --no-convergence
```

With three legs present, the analysis forms both pairs:

```text
holo − apo         → ddG_bind.csv    the mutation's effect on 2C-B binding
apo − tripeptide   → ddG_fold.csv    its effect on receptor stability
```

`analysis_summary.csv` holds both, with their SEM and the replicate count per leg. Full output: [`expected/analysis.log`](expected/analysis.log).

**Signs:** a positive ΔΔG_bind means 2C-B binds the S242A mutant more weakly; a positive ΔΔG_fold means S242A destabilises the receptor.

### Expected result

```text
== summary (kcal/mol, mean ± SEM over replicates)
  SER242ALA    ddG_bind -2.10 ± 0.92   ddG_fold +0.64 ± 0.77   (replicates: holo 3 apo 3 tripeptide 3)
```

| Leg | Replicates 1, 2, 3 (BAR, kcal/mol) | Mean ± SEM |
| --- | --- | --- |
| holo | −9.35, −8.92, −6.92 | −8.40 ± 0.75 |
| apo | −5.24, −6.83, −6.82 | −6.30 ± 0.53 |
| tripeptide | −8.06, −6.45, −6.31 | −6.94 ± 0.56 |
| **ΔΔG_bind = holo − apo** | | **−2.10 ± 0.92** |
| **ΔΔG_fold = apo − tripeptide** | | **+0.64 ± 0.77** |

`ddG_bind.csv` is written by the same analyser as `ddG_fold.csv`, so its columns keep the fold names: `dG_protein` is the holo leg, `dG_tripeptide` the apo leg, and `ddG_fold` is ΔΔG_bind. `analysis_summary.csv` has the proper names.

Taken at face value: S242A makes 2C-B bind *more strongly* by 2 kcal/mol and barely changes stability. **Both SEMs are above 0.5 kcal/mol**, and the replicates of each leg spread over 1.6–2.4 kcal/mol, so three replicates cannot support either statement. Section 4 shows what more data and a second force field say.

## 4. Convergence: 3 replicates, 10 replicates, and a second force field

These figures come from the same 3 replicates with their full energy files (`expected/windowed_convergence/`):

![3 replicates](expected/windowed_convergence/FEP_SER242ALA_replicates.png)

*Per replicate and leg: BAR ΔG with its block error, Zwanzig forward and minus reverse, and the leg mean ± SEM. Nothing is flagged, but the spread inside each leg (up to 2.4 kcal/mol in holo) is far larger than any single replicate's error bar.*

The same mutation with **10 replicates per leg** (`expected/full_10x10/`), and with the AMBER14sb QresFEP route on the same frame (10 per leg as well):

| | holo | apo | tripeptide | ΔΔG_bind | ΔΔG_fold |
| --- | --- | --- | --- | --- | --- |
| OPLSAAM, 3 replicates | −8.40 ± 0.75 | −6.30 ± 0.53 | −6.94 ± 0.56 | −2.10 ± 0.92 | +0.64 ± 0.77 |
| OPLSAAM, 10 replicates | −7.30 ± 0.64 | −5.92 ± 0.81 | −6.90 ± 0.38 | −1.38 ± 1.04 | +0.98 ± 0.90 |
| OPLSAAM, 10, without flagged (holo 8; apo 4, 8) | | | | −0.84 ± 0.48 | −0.14 ± 0.52 |
| AMBER14sb, 10 replicates | +12.46 ± 0.11 | +11.32 ± 0.29 | +10.65 ± 0.17 | **+1.15 ± 0.31** | +0.66 ± 0.33 |

The leg values of the two force fields cannot be compared with each other (they contain each force field's own energy of the hybrid residue); only the ΔΔG columns can.

![apo leg along λ, 10 replicates](expected/full_10x10/FEP_SER242ALA_apo_lambda.png)

*Cumulative ΔG along λ in the OPLSAAM apo leg, 10 replicates. Stage 1 (left of the dash-dot line) switches off the serine side-chain charges and softens its van der Waals; stage 2 switches on the alanine charges and removes the soft-core. Replicates 4 and 8 (flagged) separate from the others in stage 1, where they gain 4–6 kcal/mol less, and run parallel to them through stage 2. The difference is electrostatic: most likely their Ser242 hydroxyl had fewer or weaker hydrogen bonds when its charges were switched off. Holo replicate 8 does the same.*

What this teaches:

- **The OPLSAAM spread is physical, not numerical.** Three of the 20 apo and holo replicates sampled a different environment of the serine hydroxyl. Three replicates did not contain any of them; ten did. This is the general rule of the membrane ligand tutorial applied to a mutation: with 3 replicates the SEM describes the replicates you happened to get.
- **The two force fields disagree on the sign of ΔΔG_bind** (−1.38 or −0.84 against +1.15 kcal/mol: 2.3σ apart with all replicates, 3.5σ without the flagged ones), while they agree on ΔΔG_fold within error. In OPLSAAM, ΔΔG_bind comes almost entirely from stage 1, the stage with the bimodal replicates; in AMBER14sb it comes from stage 2. The two routes split the transformation differently, so their stages cannot be matched one to one. Which force field is right is open: no experimental ΔΔG_bind for 2C-B at S242A is used in this tutorial. On a soluble benchmark (T4L), the two force fields were equally accurate for mutations that keep the charge.
- **For a polar residue at a ligand contact, plan for 10 replicates per leg and a second route.** Report the flagged replicates and both estimates; do not average a bimodal distribution and call the SEM a precision.

## Checklist for your own mutation

| Step | Done when |
| --- | --- |
| Setup | the residue is the expected one, the sphere holds the residue and the whole ligand, the ligand library has charge groups |
| Smoke test | replicate 1 of every leg passes eq1–eq5 |
| Production | 10 replicates per leg; `--check` explains every failure |
| Analysis | in a staged folder; SEM ≤ 0.5 for each ΔΔG; flagged replicates inspected along λ |
