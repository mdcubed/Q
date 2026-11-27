# Free-energy perturbation with Q

[Q](../README.md) · [Soluble: T4 lysozyme](soluble/README.md) · [Membrane: 5-HT2A](membrane/README.md)

These tutorials teach relative free-energy calculations with the Q engine and QligFEP. They start from a structure exported from Schrödinger or GROMACS and end with a free energy you can defend.

**You can follow every step without submitting a job.** Each tutorial ships the output of a finished run with 3 replicates. You prepare the inputs yourself and preview the submission. Then you analyse the precomputed results, using the same commands you will later use on your own runs.

## Two branches: QligFEP and QresFEP

Q has two kinds of relative free-energy calculation. Pick the branch by what you change. Then pick the case study by where your protein lives.

```text
What do you change?
├── the LIGAND (A → B, same pocket) ......... Branch 1: QligFEP   → ΔΔG_bind between two ligands
│     ├── windowed λ ladder (reference protocol)        qligfep/
│     └── non-equilibrium switching, NEQ² (faster)       qligfep_neq/
└── one AMINO ACID of the protein ........... Branch 2: QresFEP   → ΔΔG_fold and/or ΔΔG_bind of a mutation
                                                         qresfep/
Where does the protein live?
├── in water ............ soluble/    T4 lysozyme (crystal structure → Protein Preparation)
└── in a membrane ....... membrane/   5-HT2A in a POPC bilayer (frame of an MD simulation)
```

| | **Branch 1: QligFEP** (ligand → ligand) | | **Branch 2: QresFEP** (mutation) |
| --- | --- | --- | --- |
| | windowed | NEQ² | |
| **Soluble protein** (T4L) | [benzene → toluene in L99A](soluble/qligfep/README.md) | [same edge, NEQ²](soluble/qligfep_neq/README.md) | [L39A: folding stability](soluble/qresfep/README.md) |
| **Membrane protein** (5-HT2A) | [2C-B → 2C-H](membrane/qligfep/README.md) | [same edge, NEQ²](membrane/qligfep_neq/README.md) | [S242A: stability and 2C-B binding](membrane/qresfep/README.md) |

**Suggested order.** Read the concepts below. Then do the soluble windowed QligFEP tutorial, followed by the membrane one. NEQ² and QresFEP build on a windowed tutorial. Do the soluble QresFEP tutorial before the membrane one.

## Concepts in one page

### The thermodynamic cycle

Binding free energies are not computed directly. Ligand A is *alchemically* turned into ligand B twice: once bound to the protein and once free in water. Both paths are unphysical, but the cycle closes, so their difference is the physical quantity:

```text
                 ΔG_bind(A)
   A + protein ──────────────► A·protein
       │                           │
       │ ΔG_water(A→B)             │ ΔG_protein(A→B)
       ▼                           ▼
   B + protein ──────────────► B·protein
                 ΔG_bind(B)

   ΔΔG_bind(A→B) = ΔG_bind(B) − ΔG_bind(A) = ΔG_protein(A→B) − ΔG_water(A→B)
```

Each simulated path is called a **leg**. **Sign convention used throughout:** a positive ΔΔG means B binds *more weakly* than A.

A mutation uses the same idea, with a residue changed instead of the ligand:

| Quantity | Legs | Positive means |
| --- | --- | --- |
| ΔΔG_fold (stability) | folded protein − capped tripeptide Ala-X-Ala in water (stands in for the unfolded state) | the mutation destabilises the protein |
| ΔΔG_bind (ligand binding) | holo (protein + ligand) − apo (protein alone) | the ligand binds the mutant more weakly |

### λ: how A becomes B

Q keeps both end states in one topology and simulates a mixed potential, U(λ) = λ·U_A + (1 − λ)·U_B. λ = 1 is pure A and λ = 0 is pure B. The methods differ in how they move along λ:

- **Windowed (QligFEP).** λ is split into a ladder of 100 windows, packed more densely near the end states. Each window is simulated at equilibrium. Neighbouring windows are combined with the Bennett acceptance ratio (**BAR**), and the free energy is the sum along the ladder.
- **NEQ² (non-equilibrium switching).** The two end states are equilibrated. Short, fast **switches** then drive λ from A to B (forward) and from B to A (reverse). Each replicate runs 5 + 5 switches of 100 ps. The **work** done in each switch is recorded. Crooks' theorem links the forward and reverse work distributions to ΔG. **The two distributions must overlap** (overlap ≥ 0.3); otherwise BAR is extrapolating.
- **QresFEP (mutations).** A *hybrid* residue carries the wild-type and the mutant side chain on one backbone. Stage 1 switches off the wild-type side-chain charges and softens its van der Waals interactions. Stage 2 switches on the mutant. Each stage has 25 windows, and the two stages are summed.

### The simulated system: a sphere, not a box

Q simulates a **25 Å sphere** around the region that changes, with spherical boundary conditions (SBC); there is no periodic box. Atoms outside the sphere are **excluded**: they are kept but held fixed. Ionisable residues outside the sphere or in its outer 3 Å are neutralised. Because of the sphere:

- the cost grows with the number of atoms inside it, roughly as r³;
- the perturbed region must sit well inside it (ligand ≥ 5 Å from the surface, mutated residue not in the outer 3 Å);
- the setup reports the sphere's net charge. Read it: an unexpected value usually means a protonation problem.

### Replicates and error bars

Each leg is run as independent **replicates**, with different random seeds. The result is the mean over replicates ± its standard error (**SEM**). Production runs use **10 replicates per leg** and aim for SEM ≤ 0.5 kcal/mol. **The tutorials use 3.** That is enough to learn the workflow, but not enough for a reliable number; the membrane tutorials show what changes between 3 and 10.

## Branch 1: QligFEP, ligand → ligand

**Question:** how much better or worse does ligand B bind than ligand A? **Result:** ΔΔG_bind = ΔG_protein − ΔG_water.

| | Soluble protein ([T4L](soluble/README.md#qligfep-in-a-soluble-protein)) | Membrane protein ([5-HT2A](membrane/README.md#qligfep-in-a-membrane-protein)) |
| --- | --- | --- |
| Legs | `2.protein` (ligand bound), `1.water` (ligand in a water sphere) | the same |
| Sphere | 25 Å, centred on the ligands | 25 Å, centred on the ligands |
| Force field | AMBER14sb + TIP3P; ligands OpenFF 2.3 with NAGL charges | the same, plus Lipid21 for POPC |
| Starting structure | crystal structure after Protein Preparation | an equilibrated frame of an MD simulation |
| Ligand poses | one ligand in its crystal pose, the others placed on it (`--align-to`) | taken from the frame (`--pose-from-system`), or all poses in the SDF |
| Waters | Q fills the sphere; any waters you supply are kept | the MD waters and lipids are kept; Q fills the gaps |
| Methods | windowed and NEQ² | windowed and NEQ² |

Windowed is the reference protocol. NEQ² estimates the same ΔΔG from the same inputs by a different route. Running both is a cheap consistency check.

## Branch 2: QresFEP, amino-acid mutations

**Question:** what does a point mutation do to the protein's stability and, with a ligand bound, to its binding?

| | Soluble protein ([T4L](soluble/README.md#qresfep-in-a-soluble-protein)) | Membrane protein ([5-HT2A](membrane/README.md#qresfep-in-a-membrane-protein)) |
| --- | --- | --- |
| Legs | `protein` (folded) and `tripeptide` (Ala-X-Ala in water) | `holo` (receptor + ligand), `apo` (receptor), `tripeptide` |
| Results | ΔΔG_fold = protein − tripeptide | ΔΔG_bind = holo − apo, and ΔΔG_fold = apo − tripeptide |
| Sphere | 25 Å, centred on the mutated residue (Cβ; HA3 for Gly) | 25 Å, centred on the **ligand**, the same sphere for holo and apo |
| Force field | OPLS-AA/M (`OPLSAAM`) or AMBER14sb; the tutorial uses OPLSAAM | OPLSAAM (POPC mapped onto OPLS's united-atom lipid) or AMBER14sb (all-atom Lipid21, as in the ligand FEP); the tutorial uses OPLSAAM and compares with AMBER14sb |
| Ligand | none | a *cofactor*, with charge groups: OPLS_2005 parameters from Schrödinger's `ffld_server` with OPLSAAM, OpenFF with AMBER14sb |
| Starting structure | crystal structure after Protein Preparation | the same MD frame as the ligand FEP |

**Both force fields are supported for mutations** (`--ff OPLSAAM` or `--ff AMBER14sb`). OPLSAAM is the force field QresFEP-2 was published with, and the setup's default. AMBER14sb is the force field of the ligand FEP, so with it one system serves both branches. On a T4L benchmark of 20 mutations the two were comparably accurate against experiment.

## The tools

Every step is one QligFEP console script; each answers `-h` with all its options:

| Step | Ligand FEP (windowed / NEQ²) | Mutation FEP |
| --- | --- | --- |
| Preparation | `qligfep_setup` (`--neq` for NEQ²) | `qresfep_setup` |
| Submission, monitoring, crash diagnosis | `qfep_workflow` (`--status`, `--check`, `--retry`) | `qfep_workflow` |
| Analysis | `qfep_analysis windowed` / `qfep_analysis neq` | `qfep_analysis resfep` |
| Convergence figures | `qfep_convergence windowed` / `qfep_convergence neq` | `qfep_convergence windowed` |
| Extra | `qpick_frame` (choose an MD frame), `qparams_ffld` (OPLS ligand parameters) | `qparams_ffld` |

They drive Q's own tools (`qprep_prot`, `qparams`, `setupFEP`, `setup_resFEP`, `qligfep_analyze`, `qligfep_neq_analyze`, `qresfep_analyze`) and check every step, so you rarely call those directly. The implementations are in `src/QligFEP/pipeline/`.

## Before you start

1. Install QligFEP and the Q engine as described in the [main README](../README.md), and activate the environment.
2. Add your cluster to `src/QligFEP/settings/settings.py` if it is not there yet (copy one of the profiles). Every setup command takes it as `-c <CLUSTER>`; the tutorials use the variable `C` for it. The run scripts are written for SLURM.
3. For the structure preparation of the soluble case, Schrödinger Maestro (Protein Preparation). For OPLS ligand parameters (`--ligand-params ffld`, membrane QresFEP), a Schrödinger installation with `ffld_server` (`$SCHRODINGER`).
4. **Work on a copy, never inside the repository.** The analyses write their output next to the data:

```bash
mkdir -p fep_tutorial && cp -r Q/tutorials/soluble Q/tutorials/membrane fep_tutorial/
```

## How each tutorial is laid out

```text
<case>/<method>/
├── README.md        the tutorial: preparation → submission → analysis → reading the results
├── precomputed/     a finished run with 3 replicates (energies and logs, no trajectories)
└── expected/        what the analysis prints and writes, and the convergence figures, to compare with yours
```

Run the preparation commands: they take seconds to minutes. Submission is shown with `--dry-run` and then skipped. The analysis runs on `precomputed/` exactly as it would on your own finished run.

**About `precomputed/`.** To keep the repository small, the runs were trimmed. Trajectories, restart files and the raw per-step energy files (`*.en`) were removed, and long logs were cut to the parts the tools read. Every analysis command still works on them. The one exception is the per-window convergence analysis of windowed runs, which needs the `*.en` files. Its figures are therefore provided in `expected/windowed_convergence/`, and the tutorials pass `--no-convergence`. The runs were made with a cluster profile called `ILF`, so their run scripts are named `runILF.sh`; yours will be `run<CLUSTER>.sh`.

## What a real run costs

Measured with 8 MPI ranks per job (AMD EPYC 7443), 25 Å sphere, per replicate and leg:

| Method | Protein / holo leg | Water / tripeptide leg | 10 + 10 replicates |
| --- | --- | --- | --- |
| Windowed QligFEP (membrane) | 1.7 h | 1.0 h | ~27 job-hours |
| NEQ² QligFEP (membrane) | 1.2 h | 0.7 h | ~19 job-hours (10 cores, 34 GB per job) |
| QresFEP | 3–5 h | 3–4 h | ~70 job-hours per mutation with two legs |

Always submit replicate 1 alone first, as a **smoke test**, and read its equilibration logs before submitting the rest.

## Glossary

| Term | Meaning |
| --- | --- |
| leg | one simulated transformation, e.g. A → B in the protein; a ΔΔG is the difference of two legs |
| edge | one pair of ligands A → B |
| λ, window | the coupling parameter between the end states; a window is one simulation at fixed λ |
| BAR | Bennett acceptance ratio: the estimator that combines neighbouring windows, or forward and reverse switches |
| Zwanzig (forward / reverse) | simpler one-directional estimators; when they disagree with each other (*hysteresis*), the windows overlap poorly |
| overlap | how much the energy (or work) distributions of two states share; low overlap means an unreliable estimate |
| replicate, SEM | an independent repeat with a new seed; the standard error of the mean over replicates |
| sphere, SBC, excluded atoms | the simulated region, its boundary conditions, and the fixed atoms outside it |
| eq1–eq5 | the equilibration steps before the FEP (minimisation, heating, restraints released); eq5 is the longest |
| smoke test | running replicate 1 alone first, to catch setup errors cheaply |
| `--check`, `--stage` | diagnose every replicate; build a folder of links to the usable replicates only (analyse there, never in the raw run folder) |
| outlier, flag | a replicate far from the others; a reason to inspect it, not to delete it |
| hybrid residue | the QresFEP residue that carries both wild-type and mutant side chains |
| soft-core | a modified van der Waals potential that lets atoms appear or vanish without infinite energies |
| SHAKE | the constraint algorithm for bonds to hydrogen; "SHAKE failed" means the dynamics blew up |

## Further reading

- `<tool> -h` for every option, and the module docstrings in `src/QligFEP/pipeline/` for what each check means.
- [Tyk2](Tyk2/README.md): the Tyk2 series (windowed and NEQ²), set up with Q's own tools step by step.
- QligFEP: Jespers *et al.*, *J. Cheminform.* 2019, 11, 26. QresFEP-2: Koenekoop *et al.*, *Commun. Chem.* 2025.
