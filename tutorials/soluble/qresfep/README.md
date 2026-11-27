# QresFEP in a soluble protein: T4L L39A stability

[Soluble case](../README.md) · [Membrane mutation](../../membrane/qresfep/README.md) · [FEP with Q](../../README.md)

*Branch 2: QresFEP · soluble protein. The first mutation tutorial.*

**Goal:** how much the mutation Leu39 → Ala destabilises T4 lysozyme, ΔΔG_fold. Leu39 is in the hydrophobic core, and removing three of its carbons leaves a cavity. Expect a positive (destabilising) value.

```bash
cd fep_tutorial/soluble        # your copy (see the overview page)
C=SNELLIUS        # your cluster profile from src/QligFEP/settings/settings.py
```

## How QresFEP works

The mutation is run in two systems, and their difference is the stability change:

```text
ΔΔG_fold = ΔG(Leu→Ala in the folded protein) − ΔG(Leu→Ala in Ala-Leu-Ala, a capped tripeptide in water)
```

The tripeptide stands in for the unfolded state: there the residue is exposed and has no tertiary contacts.

Q builds a **hybrid residue**. One backbone carries both side chains, Leu (wild type) and Ala (mutant), each with its own parameters. Overlapping side-chain atoms are tied by distance restraints, and terms that would couple the two side chains are switched off. The transformation then runs in **two stages**:

| Stage | What changes | Windows |
| --- | --- | --- |
| FEP1 | wild-type side-chain charges off, its van der Waals softened | 25 (exponential spacing) |
| FEP2 | mutant charges on, soft-core removed | 25, starting from the end of stage 1 |

Each leg is a 25 Å sphere centred on the mutated residue: the Cβ of Leu39 (Gly mutations use HA3). Before the windows comes a final equilibration (eq5), which lets the protein adjust to the new side chain. Q's default is 0.1 ns; the precomputed runs used 2.5 ns, and the command below asks for the same (`--eq5-steps 1250000`, at 2 fs). The windows then run for 20 ps each.

## 1. Preparation

`qresfep_setup` converts the prepared PDB to Q names, checks the wild type, builds the mutant side chain (PyMOL), and writes both legs. It runs directly in about 15 s:

```bash
qresfep_setup --system inputs/2LZM_prep.pdb --mutations L39A --chain A \
    --replicates 3 --eq5-steps 1250000 -c $C --out L39A
```

```text
1 mutation(s) LEU39ALA in chain A; force field OPLSAAM; protein/tripeptide legs
LEU39ALA: chain A residue 39 is LEU - ok                      ← the wild type is checked first
... QligFEP.pipeline.qligfep_setup ... --ff OPLSAAM -c SNELLIUS --radius 25.0 --keep-numbering --stop-after convert ...
... setup_resFEP ... -w 25 -s exponential -l 1 -ts 2fs -T 298 -R 3 -t A -eqs 1250000 -clean dcd -n   ← validated first, then written
legs/protein/FEP_LEU39ALA: ok
legs/tripeptide/FEP_LEU39ALA: ok
0 problem(s).
```

Things to notice:

- **The force field is OPLSAAM here**, the force field QresFEP-2 was published with and the setup's default. AMBER14sb works as well: add `--ff AMBER14sb`, and the mutation runs in the same force field as the ligand FEP ([overview](../../README.md#branch-2-qresfep-amino-acid-mutations)).
- **`--keep-numbering`** keeps the PDB numbering, so residue 39 stays 39 in every file.
- **Read the conversion log.** In `L39A/qresfep_setup.log` you will find `1 MET dropped (outside sphere)`. In `2LZM_prep.pdb`, Met1 has no N-terminal hydrogens, so no library residue matches it. It lies 30 Å from Leu39, outside the sphere, so it is dropped rather than stopping the run. Near the mutation, a residue like that would stop the setup: fix it in Protein Preparation.
- **The mutation must lie inside the sphere, away from its outer 3 Å**, where charges are neutralised. The `-n` validation checks this. Mutations that change the charge (e.g. D→N) also need counter-ions in the tripeptide leg, which QresFEP adds.

```text
L39A/
├── prep/              conversion (1_convert/system_q.pdb, conversion_report.tsv)
├── setup/             the setup_resFEP run
├── legs/
│   ├── protein/FEP_LEU39ALA/       inputfiles/: L2A.lib (the hybrid residue), FEP1.fep, FEP2.fep, eq1–5, md_1_* and md_2_*
│   └── tripeptide/FEP_LEU39ALA/
├── qresfep_setup.log, manifest.json
```

## 2. Submission (preview only)

```bash
qfep_workflow L39A/legs -r 1 --dry-run
```

A replicate takes about 3 h in *either* leg. The tripeptide leg is not cheaper, because both are 25 Å spheres of mostly water. **In the smoke test, read eq5**: eq1–eq4 passing does not mean eq5 will. The stage-2 runs continue from stage 1, so the two stages cannot be split.

Look at the finished run instead:

```bash
qfep_workflow precomputed/legs --check
```

```text
directory                                usable    failed    active   not-run
precomputed/legs/protein/FEP_LEU39ALA         3         .         .         .
    warning, replicates 2-3: excluded atoms above 400 K (max ~1721 K); results usable, but new runs should thermostat or freeze the excluded atoms (excluded_thermostat)
precomputed/legs/tripeptide/FEP_LEU39ALA      3         .         .         .
```

**About this warning.** Protein replicates 2 and 3 were run with an older Q engine, in which the excluded atoms outside the sphere could heat up during long runs (here to about 1,700 K). Such runs often crash; these two finished, and their results are usable. Current Q couples the excluded atoms to their own heat bath (the `[MD]` keyword `excluded_thermostat`, default `separate`) and reports their temperature as `T_excl`, so your own runs will not show this warning. `--check` reads it from the logs.

## 3. Analysis

```bash
qfep_analysis resfep precomputed/legs --no-convergence
```

Steps: check → stage (`precomputed/analysis/`) → `qresfep_analyze` for each pair of legs it finds (here protein − tripeptide → `ddG_fold.csv`) → summary. Output: [`expected/analysis.log`](expected/analysis.log).

### Expected result

| Leg | ΔG (Leu → Ala), kcal/mol | Replicates |
| --- | --- | --- |
| protein | −5.02 ± 0.40 | −4.72, −5.80, −4.53 |
| tripeptide | −7.14 ± 0.46 | −7.88, −6.28, −7.24 |
| **ΔΔG_fold** | **+2.12 ± 0.61** | |

```text
  LEU39ALA     ddG_fold +2.12 ± 0.61   (replicates: protein 3 tripeptide 3)
```

The leg ΔG values on their own mean nothing physical: they include the force-field energy of turning one side chain into another. Only their difference is meaningful. The protein leg costs 2.1 kcal/mol more than the tripeptide leg, so the folded state loses that much stability. Losing a buried leucine is destabilising, as expected.

**The SEM of 0.61 kcal/mol is above the 0.5 target.** Three replicates are a demonstration; production uses 10.

### Convergence (`expected/windowed_convergence/`, from the full energy files)

![replicates](expected/windowed_convergence/FEP_LEU39ALA_replicates.png)

*Per replicate and leg: BAR ΔG, Zwanzig forward and minus reverse, and the leg mean. Forward and reverse agree within 0.4 kcal/mol in every replicate, so the windows overlap well. The spread between replicates (about 1 kcal/mol in both legs) is what limits the precision.*

![protein leg along λ](expected/windowed_convergence/FEP_LEU39ALA_protein_lambda.png)

*Cumulative ΔG along the 50 windows of the protein leg. The dash-dot line marks the boundary between stage 1 and stage 2. Replicate 2 (−5.80) follows the others through stage 1 and most of stage 2, and separates only in the last windows (λ < 0.1), where the soft-core is removed. The middle panel shows the same thing window by window. That makes it a van der Waals (packing) difference: how the cavity left by Leu39 is filled in that replicate. It is not an electrostatic difference. The bottom panel shows small hysteresis everywhere, so the windows overlap well.*

With only 3 replicates no replicate can be flagged as an outlier (the test needs at least 4), so judge the spread by eye.

## Extra tools

| Tool | When |
| --- | --- |
| `qfep_convergence windowed <staged folder>` | rerun the convergence figures |
| `qparams_ffld` | OPLS ligand parameters, when a ligand sits in the sphere ([membrane mutation](../../membrane/qresfep/README.md)) |
