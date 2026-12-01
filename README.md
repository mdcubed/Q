<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qfep-overlap-lockup-dark.svg">
    <img src="docs/assets/qfep-overlap-lockup-light.svg" alt="Q-FEP — Free Energy Perturbation Suite" width="360">
  </picture>
</p>

# Q

qusers/Q (unified `mdcubed/Q` `ucph` development branch) is the repository for the Q molecular dynamics engine and accompanying free energy workflows: **Q engine (`q6`)**, **QligFEP**, **QresFEP**, **QABFE**, and **Q-FEP GUI**.

In this README, **Q repository** refers to the complete repository, while **Q engine** refers to the CPU molecular dynamics and free energy engine in `src/q6`.

## Components

| Component | Purpose | Status | Implementation Path |
| --- | --- | --- | --- |
| **Q engine** | CPU molecular dynamics and free energy engine for FEP, EVB, LIE, and ABFE (`qdyn`/`qdynp`, sparse LINCS, SETTLE, FIRE, excluded-atom thermostat, `nb_fast`, HMR) | Available | [`src/q6`](src/q6) |
| **QligFEP** | Automated ligand relative binding free energy (windowed & NEQ²) workflows | Available | [`src/QligFEP/qligfep.py`](src/QligFEP/qligfep.py) |
| **QresFEP** | Protein residue mutation free energy workflows (folding stability & binding) | Available | [`src/QligFEP/qresfep.py`](src/QligFEP/qresfep.py) |
| **QABFE** | Absolute binding & hydration free energy workflows (Equilibrium MBAR/BAR & NEQ-TI) | Available | [`src/QligFEP/qabfe`](src/QligFEP/qabfe) |
| **Q-FEP GUI** | Offline-first Plotly Dash + MD³ workbench uniting QligFEP, QresFEP, QABFE, and Cluster Profiles | Available (optional `[gui]` extra on `feat/qfep-gui` → `ucph`) | [`src/QligFEP/gui`](src/QligFEP/gui) |
| **Q-GPU** | GPU implementation of the Q engine | Integration pending | [`src/core`](src/core) and [`src/Qgpu`](src/Qgpu) |

All Python workflows and the optional GUI are distributed together in the `QligFEP` package.

## Choose a workflow

- Use the **Q engine** (`src/q6`) to run MD, FEP, EVB, LIE, or ABFE calculations directly.
- Use **QligFEP** to compute relative binding free energies ($\Delta\Delta G_{\text{bind}}$) between congeneric ligands (windowed BAR/MBAR/CCC or NEQ² switching).
- Use **QresFEP** to compute amino-acid mutation effects on folding stability ($\Delta\Delta G_{\text{fold}}$) and ligand binding ($\Delta\Delta G_{\text{bind}}$).
- Use **QABFE** to compute standard-state absolute binding ($\Delta G^\circ_{\text{bind}}$) or hydration ($\Delta G_{\text{hyd}}$) free energies via double-decoupling with Boresch restraints and `coion` / `pb` charge corrections.
- Use **Q-FEP GUI** (`qfep-gui`) to prepare setups interactively, inspect convergence/overlap diagnostics, generate `resubmit_selected.sh`, and export offline HTML & MD³ publication figures.

### All Ways to Launch FEP Jobs

| Workflow | Entrypoint(s) | Protocol & Estimator | Recommended Compute Profile | Tutorial |
| --- | --- | --- | --- | --- |
| **QligFEP (Windowed RBFE)** | `qligfep_setup` / `setupFEP` / `qligfep` | Dual-topology λ-ladder; BAR / CCC | `ILF` (8-rank MPI, `2fs`) or `ILF_SERIAL` (`3fs` HMR, `hmr_mass=2.5`) | [`tutorials/README.md`](tutorials/README.md) |
| **QligFEP (NEQ² RBFE)** | `qligfep_setup --neq` / `setupFEP --neq` | End-state Eq + fast λ-switches; Crooks/BAR | `ILF` / `ILF_SERIAL` + serial `qdyn` switches | [`tutorials/soluble/qligfep_neq/README.md`](tutorials/soluble/qligfep_neq/README.md) |
| **QresFEP (Mutation FEP)** | `qresfep_setup` / `setup_resFEP` / `qresfep` | 2-stage hybrid residue (`FEP1`/`FEP2`, `OPLSAAM` default; also `AMBER14sb`, `OFF230_ff14SB`, `OFF300rc1`) | `ILF` (`2fs`) or `ILF_SERIAL` (`--timestep 3fs --hmr-mass 2.5`) | [`tutorials/soluble/qresfep/README.md`](tutorials/soluble/qresfep/README.md) |
| **QABFE (Equilibrium)** | `qabfe --protocol eq` + `qabfe_analyze` | Staged double-decoupling + Boresch restraints; MBAR/BAR | `ILF_SERIAL` (`--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double`) | [`tutorials/qabfe/README.md`](tutorials/qabfe/README.md) |
| **QABFE (NEQ-TI)** | `qabfe --protocol neq` + `qabfe_analyze --protocol neq` | End-state Eq + `[neq_abfe]` switches; Crooks/BAR | `ILF_SERIAL` (`3fs` HMR) | [`tutorials/qabfe/README.md`](tutorials/qabfe/README.md) |
| **Q-FEP GUI** | `qfep-gui` (`pip install -e ".[gui]"`) | Interactive Mode A Setup/Export + Mode B Triage & Resubmit | Local browser (`127.0.0.1:8050`) or HPC SSH tunnel + Tier 2 `ControlMaster` | [`tutorials/gui/README.md`](tutorials/gui/README.md) |

## Table of contents

- [⚙️ Installation](#️-installation)
  - [Linux](#linux)
  - [macOS](#macos)
  - [Optional Q-FEP GUI extras](#optional-q-fep-gui-extras)
  - [PyMOL for QresFEP mutant preparation](#pymol-for-qresfep-mutant-preparation)
  - [Compiling Q for HPC (MPI & CPU-optimized builds)](#compiling-q-for-hpc-mpi--cpu-optimized-builds)
  - [Compiling Q for local use (non-MPI)](#compiling-q-for-local-use-non-mpi)
  - [Setting up HPC configurations](#setting-up-hpc-configurations)
- [Q engine executables](#q-engine-executables)
- [⌨️ Python command-line tools](#️-python-command-line-tools)
- [Tutorials](#tutorials)
  - [Protein thermostability with QresFEP](#protein-thermostability-with-qresfep)
  - [Non-equilibrium FEP (NEQ²)](#non-equilibrium-fep-neq2)
- [📚 Technical Documentation](#-technical-documentation)
- [📊 Benchmarking](#-benchmarking)
- [📚 Citations](#-citations)
- [⏩ Q-GPU](#-q-gpu)
  - [Note to the current version](#note-to-the-current-version)
  - [Testing](#testing)

## ⚙️ Installation

We recommend `micromamba`, the lightweight version of `mamba`. Follow the
[micromamba installation instructions](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html),
then create the project environment:

### Linux
```bash
micromamba create -n qligfep_new python=3.11
micromamba activate qligfep_new
micromamba install gfortran=11.3.0 openff-toolkit=0.17.1 "openff-utilities>=0.1.12" openff-forcefields=2026.01.0 openmm=8.1.1 openff-nagl=0.5.4 openff-nagl-models=2025.9.0 lomap2 kartograf=1.0.1 michellab::fkcombu konnektor -c conda-forge --yes
```

After activating the environment, [clone the repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository), enter the `Q` directory with `cd Q/`, and install the `QligFEP` Python package. This package contains both the QligFEP and QresFEP workflows:
```bash
python -m pip install -e .
```

The `qprep` Fortran binary will be automatically compiled during installation.

<details>
<summary>To install everything in one line...</summary>

```bash
micromamba create -n qligfep_new python=3.11 gfortran=11.3.0 openff-toolkit=0.17.1 "openff-utilities>=0.1.12" openff-forcefields=2026.01.0 openmm=8.1.1 openff-nagl=0.5.4 openff-nagl-models=2025.9.0 lomap2 kartograf=1.0.1 michellab::fkcombu konnektor -c conda-forge --yes && micromamba activate qligfep_new && python -m pip install -e .
```
</details>

### macOS

As on Linux, [clone the repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository), enter the `Q` directory with `cd Q/`, create the environment, and install QligFEP:

``` bash
micromamba create -n qligfep_new python=3.11 gfortran=11.3.0 openff-toolkit=0.17.1 "openff-utilities>=0.1.12" openff-forcefields=2026.01.0 openmm=8.1.1 openff-nagl=0.5.4 openff-nagl-models=2025.9.0 lomap2 kartograf=1.0.1 davidararipe::kcombu_bss konnektor -c conda-forge --yes
micromamba activate qligfep_new
python -m pip install joblib scipy tqdm
python -m pip install -e .
```

The `qprep` Fortran binary will be automatically compiled during installation.

<details>
<summary>To install everything in one line...</summary>

```bash
micromamba create -n qligfep_new python=3.11 gfortran=11.3.0 openff-toolkit=0.17.1 "openff-utilities>=0.1.12" openff-forcefields=2026.01.0 openmm=8.1.1 openff-nagl=0.5.4 openff-nagl-models=2025.9.0 lomap2 kartograf=1.0.1 davidararipe::kcombu_bss konnektor -c conda-forge --yes && micromamba activate qligfep_new && python -m pip install joblib scipy tqdm && python -m pip install -e .
```
</details>

### Optional Q-FEP GUI extras

Base Q / QligFEP / QresFEP / QABFE CLI tools do not require GUI packages. To install the Plotly Dash workbench extras (`dash>=2.17`, `dash-bootstrap-components>=1.6`, `dash-cytoscape>=1.0`, `dash-ag-grid>=31.0`, `dash-molstar>=1.0`, `plotly>=5.22`), use Python `>= 3.10` and run:

```bash
python -m pip install -e ".[gui]"
qfep-gui --help
```

See [`docs/qfep_gui.md`](docs/qfep_gui.md) and [`tutorials/gui/README.md`](tutorials/gui/README.md) for local and HPC SSH tunnel usage.

### PyMOL for QresFEP mutant preparation

`setup_resFEP` runs PyMOL's mutagenesis wizard to place each mutant side chain
on the wild-type backbone. Install PyMOL in the project environment:

```bash
micromamba install -n qligfep_new -c conda-forge pymol-open-source
```

`setup_resFEP` calls the `pymol` executable directly, so you do not need a
separate Python environment or the PyMOL Python package. If you already have
mutant residue PDBs, pass their directory with `setup_resFEP --mutant-pdbs` and
omit this dependency.

### Compiling Q for HPC (MPI & CPU-optimized builds)

> [!IMPORTANT]
> The QligFEP, QresFEP, and QABFE cluster workflows generate Slurm submission
> scripts. Base package installation compiles `qprep`; to run dynamics on HPC,
> compile `qdyn` (used by `ILF_SERIAL` and NEQ switches), `qdynp` (`ILF` MPI),
> `qfep`, and `qcalc` inside `src/q6`.

On homogeneous HPC nodes, build native SIMD binaries (`COMP=gcc_native`):

```bash
cd src/q6
make all COMP=gcc_native
make mpi COMP=gcc_native
```

On heterogeneous x86_64 clusters (such as ILFGrid mixing AMD EPYC and Intel Sapphire Rapids nodes), build portable AVX2 (`MARCH=x86-64-v3`) binaries to avoid `SIGILL` across nodes:

```bash
cd src/q6
# Portable GCC native build (AVX2 + FMA)
make all COMP=gcc_native MARCH=x86-64-v3
make mpi COMP=gcc_native MARCH=x86-64-v3

# ILFGrid preset (GCC 13.2.0, defaults MARCH=x86-64-v3)
make all COMP=ilfgrid_spr
make mpi COMP=ilfgrid_spr
```

Add `OMP=1` (`make qdyn COMP=gcc_native OMP=1`) only for standalone multi-threaded equilibrations; leave `OMP` unset (`OMP_NUM_THREADS=1`) for embarrassingly parallel 1-core-per-window `ILF_SERIAL` FEP/ABFE arrays. See [`docs/q6_cpu_optimization.md`](docs/q6_cpu_optimization.md) for full details.

### Compiling Q for local use (non-MPI)

For your convenience, our base environment installation includes `gfortran=11.3.0`, which enables you to compile Q locally without MPI support. This is useful for testing purposes. To compile it, navigate to the `src/q6` folder in the Q repository and run:
```bash
cd src/q6
make all COMP=gcc_native
```

> [!TIP]
> For native SIMD optimization (`COMP=gcc_native`, `COMP=ifx`, `OMP=1`), Hydrogen Mass Repartitioning (`hmr_mass`), and HPC ensemble execution (`ILF` 8-rank MPI vs `ILF_SERIAL` 1-core serial + `3fs` HMR), see [`docs/q6_cpu_optimization.md`](docs/q6_cpu_optimization.md).

## Setting up HPC configurations

Cluster profiles are defined in
[`src/QligFEP/settings/settings.py`](/src/QligFEP/settings/settings.py). The file
contains profiles used for QligFEP and QresFEP calculations on several HPC
systems. To add another system, follow the existing format. This example defines
a profile named `MY_HPC`:

```python
MY_HPC = {
    "NODES": "1",  # We recommend not to change this
    "NTASKS": "8",  # Number tasks (processes). Check the preprint for guidance on this value
    "TIME": "0-06:00:00",  # time for job execution; formatted as d-hh:mm:ss
        "MODULES": nljoin(
        [
            "module purge",  # Clear all loaded modules
            "module load OpenMPI/4.1.4-GCC-11.3.0",  # Load the MPI module used for compiling Q
        ]
    ),
    **Q_PATHS, # Keep this line as is; it passes the paths to Q executables
}

CLUSTER_DICT = {
    "CSB": CSB,
    # ...
    "MY_HPC": MY_HPC, # Make sure to add your HPC configuration here to use it on the CLI
}
```

Pass the profile name, such as `MY_HPC`, to a QligFEP, QresFEP, or QABFE setup command
with `--cluster` (or customize/save `SCRATCH_DIR`, `COMPACT_OUTPUTS`, and `ARCHIVE_LOGS`
per cluster inside `qfep-gui` → **Cluster Profiles**). On ILFGrid, `ILF` and `ILF_SERIAL`
enable `"SCRATCH_DIR": "/scratch"`, `"ARCHIVE_LOGS": True`, and `"COMPACT_OUTPUTS": True` by
default, and **all 7 setup CLIs** (`setupFEP`, `qligfep`, `setup_resFEP`, `qresfep`, `qabfe`,
`qligfep_setup`, `qresfep_setup`) accept `--compact-outputs` / `--no-compact-outputs` and
`--scratch-dir <dir>` (`off` disables staging) for any upstream HPC profile (`SNELLIUS`, `CSB`, `TETRA`, etc.).

## Q engine executables

Building the Q engine places these Fortran executables in `src/q6/bin/q6`:

- `qprep` prepares and solvates molecular topologies.
- `qdyn` runs serial molecular dynamics calculations.
- `qdynp` runs MPI-parallel molecular dynamics calculations.
- `qfep` analyzes FEP energy files.
- `qcalc` analyzes Q trajectories and molecular properties.

While the executables can be used directly, QligFEP and QresFEP users do not need to do
this. The workflows obtain the Q engine paths from
[`src/QligFEP/settings/settings.py`](src/QligFEP/settings/settings.py), use them
during preparation, and include them in generated run and submission scripts.

## ⌨️ Python command-line tools

Installing the QligFEP Python package adds the commands below to the active
Python environment.

### Structure and parameter preparation

The package provides these shared preparation tools:

- `qcog` calculates the center of geometry of each structure in a PDB or SDF
  file.
- `pdb2amber` converts a PDB file for use with Q's AMBER force field.
- `qprep_prot` solvates a protein and prepares its spherical Q topology. It
  preserves crystallographic waters by default; pass `--strip-crystal-waters`
  to remove them. The command also records the sphere charge and the
  input-PDB-to-Q residue mapping in `prep.json` for downstream workflows such as
  QresFEP.
- `qparams` generates ligand and cofactor parameters (v2 SMIRNOFF → Q converter via `Interchange`; defaults to `openff-2.3.0.offxml`, or pass `-ff openff_unconstrained-3.0.0-rc1.offxml` for Rosemary and `-pcof -pff <FF>` for cofactors).

### Force Fields

Built-in force fields are managed by the central registry ([`src/QligFEP/forcefields/registry.py`](src/QligFEP/forcefields/registry.py)):

- **Current defaults:** `AMBER14sb` (`TIP3P_JC`) for **QligFEP**, **QABFE**, `qprep_prot`, membrane, and DNA workflows; `OPLSAAM` (`TIP3P_OPLS`) for **QresFEP**; `OPLS2015` for **QLIE**.
- **Candidate OpenFF force fields (opt-in):** **`OFF230_ff14SB`** (Sage 2.3.0 + ff14SB + TIP3P) and **`OFF300rc1`** (Rosemary 3.0.0-rc1 + OPC3; POPC `experimental`) are registered with `status="candidate"` and can be selected explicitly via `-FF` / `--forcefield` / `--ff` until cluster validation and the default switch complete.
- **Setup-time OpenFF environment:** [`envs/openff.yml`](envs/openff.yml) (`openff_q` conda-forge environment) or `pip install -e ".[openff]"` provides the setup-time OpenFF stack (`qparams`); compute nodes running `qprep`/`qdyn`/`qfep` never import `openff`.

See [`docs/forcefields.md`](docs/forcefields.md) and [`src/QligFEP/FF/README.md`](src/QligFEP/FF/README.md) for the full force-field matrix, conversion conventions, water models, and parity verification workflow.

### QligFEP

- `qlomap` uses LoMap to generate a ligand perturbation mapping in JSON format.
- `qkonnektor` uses Konnektor to generate a ligand perturbation network.
- `qmapfep` generates and displays a perturbation mapping so that you can add or
  remove edges interactively.
- `qligfep` generates the input files for one ligand perturbation.
- `setupFEP` prepares a complete ligand FEP series, including its protein and
  water systems. Pass `--neq` for NEQ², `--minimize` for FIRE minimization before `eq1`,
  `--production` to emit `energies.csv` and prune large intermediates, and
  `--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double` for 3 fs HMR acceleration.
- `qligfep_analyze` analyzes windowed ligand FEP results. Optionally, pass `--qc` to write
  replicate and cycle-closure diagnostic CSVs.
- `qligfep_neq_analyze` analyzes NEQ² switching-work results.
- `qligfep_fhe_analyze` runs exact BAR/MBAR analysis directly on Q foreign-Hamiltonian `.fhe` sidecars.

### QresFEP

- `qresfep` generates one protein or reference-peptide leg for an amino-acid
  mutation (supports `-ts 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double`).
- `setup_resFEP` validates and prepares a mutation series, including one
  mutation-centered sphere and both thermodynamic-cycle legs per mutation.
- `qresfep_analyze` combines the protein and reference-peptide legs into
  mutation-induced folding/binding free energy changes.

### QABFE

- `qabfe` sets up double-decoupling equilibrium (`--protocol eq`, default) or
  non-equilibrium (`--protocol neq`) absolute binding (`--mode abfe`) or hydration
  (`--mode hydration`) free energy calculations, automatic Boresch restraints,
  `--charge-mode coion|pb|auto|none`, `--softcore-method beutler|gapsys`,
  `--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double`, and
  `--compact-outputs` / `--no-compact-outputs` + `--scratch-dir`.
- `qabfe_analyze` aggregates replicate `.fhe` / `.boresch` (Eq MBAR/BAR) or `.work`
  (NEQ Crooks/BAR) data with analytical Boresch standard-state, symmetry, and charge
  corrections (`--json`, `--protocol eq|neq`).

### Q-FEP GUI

- `qfep-gui` launches the MD³ Plotly Dash workbench (`--host`, `--port`, `--project`,
  `--theme light|dark`; requires `pip install -e ".[gui]"`). Features an interactive
  folder browser (`Browse…` with **Demo Data** & **Tutorials** bookmarks), non-blocking
  progress/ETA loading with a bottom Activity Dock, auto-tab workflow switching, and a
  lightweight 6-dataset demo pack (`gui_demo_data/`, `~34 MB` across Eq/NEQ QligFEP, QresFEP, and QABFE).

### Workflow tools

These commands wrap the tools above into one command per step, check each step,
and are what the tutorials use (`src/QligFEP/pipeline`):

- `qligfep_setup` prepares a ligand FEP series (windowed, or NEQ² with `--neq`)
  from one full-system PDB (Maestro, Desmond, GROMACS or CHARMM-GUI naming,
  recognised by bond graph) and a ligand SDF: name conversion, sphere, ligand
  parameters, network and `setupFEP`, with a report of every step (accepts
  `--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double`, `--minimize`, `--production`).
- `qresfep_setup` prepares QresFEP mutation legs from the same inputs:
  protein/tripeptide, or holo/apo/tripeptide with a bound ligand.
- `qfep_workflow` submits the prepared FEP directories, reports their state
  (`--status`), diagnoses every replicate from its logs (`--check`, supporting both
  plain logs and compacted `logs_rep*.tar.gz` archives), builds a folder of the
  usable replicates for the analysers (`--stage`) and resubmits failed replicates
  (`--retry`, optionally `--reseed`).
- `qfep_analysis windowed|neq|resfep` runs check, stage, the analyser and the
  convergence analysis in one go and writes a summary table.
- `qfep_convergence windowed|neq` draws per-replicate and per-window
  convergence figures and flags outlier or unconverged replicates.
- `qfep_compact <root_dir> [--dry-run] [--include-re] [--keep-en]` safely compacts
  already-completed QligFEP/QresFEP/QABFE directories (`logs_rep*.tar.gz` archives,
  pruning `*.dcd`/`*.en`/redundant `*.re` while never touching incomplete replicates).
- `qparams_ffld` writes OPLS_2005 ligand parameters from Schrödinger's
  `ffld_server`; `qpick_frame` picks the MD frame closest to the mean ligand pose.

Run any Python command with `--help` to see its required inputs and available
protocol settings.

## Tutorials

The [FEP with Q tutorials](tutorials/README.md) cover relative binding/stability FEP (soluble T4 lysozyme and membrane 5-HT2A), absolute binding/hydration FEP (**QABFE**), and the **Q-FEP GUI**. The soluble/membrane RBFE tutorials ship a finished 3-replicate run so all analysis steps work without submitting jobs.

| | Ligand FEP (QligFEP), windowed | Ligand FEP, NEQ² | Mutation (QresFEP) |
| --- | --- | --- | --- |
| Soluble | [benzene → toluene in T4L L99A](tutorials/soluble/qligfep/README.md) | [same edge](tutorials/soluble/qligfep_neq/README.md) | [T4L L39A stability](tutorials/soluble/qresfep/README.md) |
| Membrane | [2C-B → 2C-H at 5-HT2A](tutorials/membrane/qligfep/README.md) | [same edge](tutorials/membrane/qligfep_neq/README.md) | [S242A: stability and 2C-B binding](tutorials/membrane/qresfep/README.md) |

- [Tyk2 series](tutorials/Tyk2/README.md) ([NEQ²](tutorials/Tyk2/neq2/README.md)) — step-by-step setup with Q's underlying CLI tools.
- [**QABFE Tutorial**](tutorials/qabfe/README.md) — Hydration, Equilibrium ABFE (`coion` vs `pb`, `3fs` HMR + `ILF_SERIAL`), and NEQ-TI ABFE.
- [**Q-FEP GUI Tutorial**](tutorials/gui/README.md) — Local & SSH-tunneled `qfep-gui`, `ControlMaster` sync, triage, `resubmit_selected.sh`, and MD³ publication export.

### Protein thermostability with QresFEP

The QresFEP implementation in this repository currently provides the protein
thermostability protocol. It calculates a mutation-induced change in folding
free energy from two simulations: the mutation in the folded protein and the
same mutation in a capped reference peptide. It subtracts the reference-peptide
free energy from the protein free energy:

```text
ddG_fold = dG_protein - dG_tripeptide
```

The integrated QresFEP-2 workflow provides the following features:

- Packaged OPLS-AA/M residue libraries and parameters.
- A hybrid topology with a shared backbone and separate wild-type and mutant
  side chains.
- Two consecutive FEP stages, with stage 2 starting from the final coordinates
  of stage 1.
- Mutation-centered spherical systems and a `prep.json` manifest that preserves
  the mapping between the input PDB and Q topology.
- AXA, GXG, single-residue, and native-neighbor reference peptide models.
- Charge-matched reference spheres for charge-changing mutations.
- Explicit controls for lambda windows, production steps, equilibration length,
  Q's `separate_scaling` option, trajectories, cleanup, and random seeds.
- A `--manuscript-settings` preset for the fixed protocol and seed vector used
  by the in-preparation charge-changing campaign.
- Validation of qdyn and qfep output before cleanup, with the standard EXPRESS
  LOG footer in each SLURM output file.

For a mutation list, `setup_resFEP` can generate mutant coordinates with PyMOL,
prepare one sphere per mutation, and write both thermodynamic-cycle legs:

```bash
setup_resFEP -i protein.pdb -M mutations.txt -mc A -FF OPLSAAM -r 25 \
    -c SNELLIUS -w 25 -s exponential -T 298 -R 10
```

After the cluster jobs finish, combine both legs with:

```bash
qresfep_analyze -p protein -t tripeptide -T 298
```

With a bound ligand passed as a cofactor (`-cof`), the same machinery gives the
mutation's effect on binding (holo − apo), and `-FF AMBER14sb` runs mutations in
the AMBER14sb force field of the ligand FEP. See the
[soluble QresFEP tutorial](/tutorials/soluble/qresfep/README.md) for a stability
calculation and the [membrane QresFEP tutorial](/tutorials/membrane/qresfep/README.md)
for a mutation next to a bound ligand.

<a id="non-equilibrium-fep-neq2"></a>

### Non-equilibrium FEP (NEQ²)

Alongside the standard windowed protocol, QligFEP supports the
**non-equilibrium NEQ²** workflow. NEQ² changes λ continuously from one end state
to the other over many short, independent switching trajectories. It recovers
ΔΔG with the Bennett Acceptance Ratio over the forward and reverse work
distributions. The independent switching trajectories can run concurrently on
a cluster.

To set up a non-equilibrium calculation, pass `--neq` to `setupFEP`. Analyze the
switching work with `qligfep_neq_analyze`. The serial `qdyn` engine selects
non-equilibrium mode when its input contains a `[lambda_scaling]` section. The
`make all` command builds this engine with the other Q binaries in `src/q6`.
See the [NEQ² tutorials](/tutorials/soluble/qligfep_neq/README.md) and the
[Tyk2 NEQ² tutorial](/tutorials/Tyk2/neq2/README.md) for the complete
workflow.

# 📚 Technical Documentation

- [Force-Field Reference (`docs/forcefields.md`)](docs/forcefields.md)
- [Physics, Implementation, Parity & Caveats (`docs/physics_and_implementation.md`)](docs/physics_and_implementation.md)
- [Q6 CPU Optimization & Cross-HPC Build Guide (`docs/q6_cpu_optimization.md`)](docs/q6_cpu_optimization.md)
- [Q6 / FEP Roadmap RFC (`docs/q6_roadmap_rfc.md`)](docs/q6_roadmap_rfc.md)
- [Q-FEP GUI User Guide (`docs/qfep_gui.md`)](docs/qfep_gui.md)
- [QABFE Walkthrough (`tutorials/qabfe/README.md`)](tutorials/qabfe/README.md)
- [Q-FEP GUI Walkthrough (`tutorials/gui/README.md`)](tutorials/gui/README.md)

# 📊 Benchmarking

Use the [QligFEP benchmarking repository](https://github.com/qusers/qligfepv2-BenchmarkExperiments)
to reproduce the published performance results.

# 📚 Citations

To cite the latest version of QligFEP, cite:
```bibtex
@article{araripe2026qligfepv2,
  author  = {Alencar Araripe, David and Díaz-Holguín, Alejandro and Poso, Antti and van Westen, Gerard J. P. and Åqvist, Johan and Gutiérrez-de-Terán, Hugo and Jespers, Willem},
  title   = {Doing More with Less: Accurate and Scalable Ligand Free Energy Calculations by Focusing on the Binding Site},
  journal = {Journal of Chemical Information and Modeling},
  year    = {2026},
  volume  = {66},
  number  = {6},
  pages   = {3164--3172},
  doi     = {10.1021/acs.jcim.5c02932},
  url     = {https://doi.org/10.1021/acs.jcim.5c02932},
}
```
**Other relevant references:**

- [Q](https://doi.org/10.1016/S1093-3263(98)80006-5)
- [QligFEP](https://doi.org/10.1186/s13321-019-0348-5)
- [QresFEP](https://doi.org/10.1021/acs.jctc.9b00538)
- [QresFEP-2](https://doi.org/10.1038/s42004-025-01771-0)

# ⏩ Q-GPU

**Q-GPU** is an adaptation of **Q** version 5.06 to run on GPUs.

## Note to the current version
The Qprep tool from **Q** is needed for the preparation of molecular topology files required by the MD engine Qdyn. Currently, Qprep is provided as fortran code, which is compiled upon installation. The workflow for a **Q-GPU** free energy simulation consists then in:

- An initial topology preparation stage that runs on a regular CPU  
- MD sampling using Qdyn, which runs on a CUDA-based GPU  
- The FEP analysis tool (qfep) provided in python (running both in GPU or CPU)  

> ⚠️ Integration with the QligFEP workflow is currently under active development and not yet available. For now, we only provide instructions to run our test cases. A publication describing Q-GPU and its performance is in preparation. Please refrain from using this version until the publication is out.

## Testing ##
**Q-GPU** includes various tests that compare the output of the original fortran code with the C/CUDA code. They are situated in the test folder and include:

1. interactions  
2. physical-properties  

The first folder includes test cases for the different type of interactions in **Q**, that is water-water (w-w), solute-solute (p-p) and Qatom-Qatom (q-q) interactions, and any mixture thereof. These tests run a single point energy calculation and are compared with the output from Q5.07.

To compile the code and run the tests, you must checkout the GPU feature branch and build the components individually in their respective folders.

**Prerequisites:**
*   Installation of QligFEP environment as described above.
*   A CUDA compiler (Tested on CUDA/10.1.243)

**Steps:**

1.  **Checkout the feature branch:**
    ```bash
    git checkout feature/qgpu
    ```

2.  **Build the test suite (q6):**
    Navigate to the `q6` folder and build:
    ```bash
    cd src/q6
    make test
    ```

3.  **Build the QGPU engine (core):**
    Navigate to the `core` folder and build:
    ```bash
    cd ../core
    make
    ```

4.  **Run the tests:**
    Once compiled, you can run the test scripts.
    ```bash
    python runTEST.py -a gpu -t 100
    ```
