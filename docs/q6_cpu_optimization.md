<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/qfep-overlap-dark.svg">
    <img src="assets/qfep-overlap-blue.svg" alt="Q6 — Q-FEP Engine" width="110">
  </picture>
</p>

# Q6 CPU Optimization & Cross-HPC Build Guide

This document describes the portable Fortran CPU optimizations in Q6 (`src/q6`), how to build optimized binaries across HPC clusters, the `[MD]` input keywords, and recommended execution patterns for FEP/ABFE ensembles and single-trajectory equilibrations.

For derivations, force-field/alchemical invariants, and audit gate results, see [`docs/physics_and_implementation.md`](physics_and_implementation.md) and [`docs/q6_roadmap_rfc.md`](q6_roadmap_rfc.md).

---

## 1. Cross-HPC Portability

All new optimization modules—`src/q6/hmr.f90`, `src/q6/nb_fast.f90`, and `src/q6/cell_list.f90`—are written in **100% portable standard Fortran 90/2003** with no architecture-specific intrinsics or assembly.

The flat Structure-of-Arrays (SoA) / Compressed Sparse Row (CSR) data layouts and fixed-length chunked loops (`NB_CHUNK = 64`) allow modern Fortran compilers to auto-vectorize cleanly onto whatever SIMD instruction set the target CPU provides:

- **Intel Xeon (Sapphire Rapids / Emerald Rapids / Ice Lake / Skylake-X):** AVX-512
- **AMD EPYC (Zen 4 / Zen 5):** AVX-512 (`-march=znver4` / `znver5`)
- **Older x86_64 (Haswell / Broadwell / Zen 2 / Zen 3):** AVX2 + FMA (`-march=x86-64-v3`)
- **ARM64 HPC (Grace / Graviton / A64FX):** NEON / SVE (`-march=native`)

### Build Recipes (`src/q6`)

All commands below are run from `src/q6/`:

| Scenario | Command |
|---|---|
| **Homogeneous HPC (recommended default)** | `make qdyn COMP=gcc_native` (or `make all COMP=gcc_native`) |
| **Heterogeneous login vs. compute nodes (generic AVX2)** | `make qdyn COMP=gcc_native MARCH=x86-64-v3` |
| **Heterogeneous build targeting Intel Sapphire Rapids** | `make qdyn COMP=gcc_native MARCH=sapphirerapids` |
| **Heterogeneous build targeting AMD EPYC Zen 4** | `make qdyn COMP=gcc_native MARCH=znver4` |
| **Custom GCC module with non-system `libgfortran` rpath** | `make qdyn COMP=gcc_native FC=/path/to/gfortran EXTRA_FLIBS=-Wl,-rpath,/path/to/gcc/lib64` |
| **Intel oneAPI (`ifx`)** | `make qdyn COMP=ifx` (or with `OMP=1`: `make qdyn COMP=ifx OMP=1`) |
| **OpenMP-threaded `qdyn` (2–8 threads)** | `make qdyn COMP=gcc_native OMP=1` |
| **MPI-parallel `qdynp`** | `make mpi COMP=gcc_native` (using loaded `mpif90` matching `FC`) |
| **ILFGrid heterogeneous cluster default (GCC 13.2.0, `x86-64-v3`)** | `make qdyn COMP=ilfgrid_spr` |
| **ILFGrid strict Sapphire Rapids override (AVX-512, `n04fl` only)** | `make qdyn COMP=ilfgrid_spr MARCH=sapphirerapids MTUNE=sapphirerapids` |

#### Key Makefile Variables for `COMP=ilfgrid_spr`, `COMP=gcc_native`, and `COMP=ifx`

- `FC`: Fortran compiler executable (defaults to `/opt/software/gcc/13.2.0/bin/gfortran` for `ilfgrid_spr`, `gfortran` for `gcc_native`, and `ifx` for `ifx` when not overridden).
- `MARCH` / `MTUNE`:
  - `COMP=ilfgrid_spr` defaults to **`MARCH ?= x86-64-v3`**, **`MTUNE ?= generic`** (`AUD-039`) so a single shared binary runs without `SIGILL` (`0` AVX-512 `zmm` instructions) across ILFGrid's heterogeneous `cpu_jobs` nodes (`n01fl`/`n03fl` AMD EPYC 7443 Zen 3 AVX2 + `n04fl` Intel Xeon Gold 6442Y SPR).
  - `COMP=gcc_native` defaults to `MARCH ?= native` (`-march=$(MARCH) -mtune=$(MARCH)`).
- `EXTRA_FLIBS`: Extra linker flags appended to `FLIBS` (default: empty; useful for `-Wl,-rpath,...` when using GCC modules installed outside `/usr/lib64`).
- `OMP=1`: Adds `-fopenmp` (`gcc_native`, `ilfgrid_spr`) or `-qopenmp` (`ifx`) to enable OpenMP parallelization inside `nb_fast.f90`.
- `gcc_native` compiles with `-O3 -march=$(MARCH) -mtune=$(MARCH) -flto -fno-math-errno -fno-trapping-math` and links dynamically (no `-static-libgfortran`).

---

## 2. Exact `[MD]` Input Keywords Reference

All six optimization keywords are parsed inside the `[MD]` section of the `qdyn` input file (before `[cut-offs]`):

| Keyword | Type | Accepted Values | Default | Behavior & Notes |
|---|---|---|---|---|
| `fast_nonbond` | logical | `on` / `off` (`.true.` / `.false.`) | `on` (`.true.`) | Enables vectorized SoA/CSR nonbonded & compact LRF Taylor kernels (`nb_fast.f90`) for spherical systems (`nonbond_pp_fast`, `nonbond_pw_fast`, `nonbond_ww_spc_fast`, `lrf_taylor_fast`), dispatched under both `VDW_GEOMETRIC` (`OPLS`) and `VDW_ARITHMETIC` (`AMBER14sb`/`Lipid21`/`OpenFF`) when `SOLVENT_SPC` (`nonbon2_ww` fallback for `SOLVENT_3ATOM`). Set `off` to fall back to legacy kernels. |
| `nb_precision` | string | `mixed` \| `double` (case-insensitive) | `double` (engine & templates) | Controls working precision of the fast classical nonbonded kernels when `fast_nonbond` is `on` (both `VDW_GEOMETRIC` and `VDW_ARITHMETIC`). `double` (default) uses full FP64 arithmetic (`< 1e-9` kcal/mol step-0 parity); `mixed` (opt-in only) evaluates `PP`/`PW`/`WW` pair distances/forces in FP32 with FP64 accumulation (`<= 0.02` kcal/mol). |
| `hmr_mass` | real(8) | `>= 0.0` (amu) | `0.0` (disabled) | Target mass (amu) for Hydrogen Mass Repartitioning (`hmr.f90`). **Recommended production HMR:** **`2.5` amu with `stepsize 3.0` (`--timestep 3fs`, `non_bond 16`)**. (`4.0` fs with `3.024` amu exceeds Q6's hardcoded `LINCS` `1.0d-6` tolerance on protein/membrane systems with `constrain_solute off`.) |
| `hmr_qatoms` | logical | `on` / `off` (`.true.` / `.false.`) | `off` (`.false.`, enabled by `3fs`/`4fs` CLI presets) | Opt-in extension allowing `apply_hmr` to repartition non-redefined Q-atom H-bonds (skipping redefined `[bonds]` `qbnd`). Requires `hmr_mass > 0.0`. |
| `verlet_skin` | real(8) | `>= 0.0` (Å) | `0.0` (disabled — **recommended**) | Adds a Verlet buffer skin (Å) and displacement trigger (`verlet_check_rebuild`) for classical spherical lists. **Keep `0.0`** in FEP/ABFE production (`AUD-009`), using explicit `non_bond` cadence (e.g., `16` at `3.0 fs`). |
| `lrf_mts` | integer | `>= 1` (steps) | `1` (every step) | Multiple-Time-Step (MTS) stride for Local Reaction Field (LRF) force/energy evaluation. Keep `1` for production FEP/ABFE. |

### Precision, Force-Field & Alchemical Safety Guarantees

- **Q-atoms always remain strictly FP64:** All alchemical / FEP nonbonded routines (`nonbond_qq`, `nonbond_qq_lib_charges`, `nonbond_qp`, `nonbond_qp_box`, `nonbond_qp_qvdw`, `nonbond_qp_qvdw_box`, `nonbond_qw_spc`, `nonbond_qw_spc_box`, `nonbond_qw_3atom`, `nonbond_qw_3atom_box`, `nonbon2_qp`, `nonbon2_qw_softcore`) execute exclusively in double precision (`real(8)`) regardless of `fast_nonbond` or `nb_precision`.
- **`VDW_ARITHMETIC` (`AMBER14sb` / `Lipid21` / `OpenFF`) behavior (`PERF-2` / WP-01):** Since `PERF-2` (`39092251`), `nb_fast.f90` (`nonbond_pp_fast`, `nonbond_pw_fast`, `nonbond_ww_spc_fast` for `SOLVENT_SPC`, plus `lrf_taylor_fast` and `cell_list`) dispatches under **both** `case(VDW_GEOMETRIC)` and `case(VDW_ARITHMETIC)`. Consequently, `nb_precision mixed` applies to `PP`/`PW`/`WW` on `VDW_ARITHMETIC` as well (Gate A3-short predated `PERF-2`, when `mixed` was still a no-op on `VDW_ARITHMETIC`). As of WP-01, the engine and all Python templates default `nb_precision` to **`double`** across all force fields; `mixed` is opt-in only. Legacy `OPLS` inputs that omitted `nb_precision` previously defaulted to `mixed` and now require explicit `nb_precision mixed` to reproduce older `mixed` runs.
- **HMR invariants:** `apply_hmr` (`src/q6/hmr.f90`) skips solvent waters (`atom > nat_solute`), skips Q-atoms by default (or skips redefined `qbnd` bonds when `hmr_qatoms on`), refuses to drop any heavy atom below `1.0` amu, and strictly conserves total solute mass (`total_mass_before == total_mass_after`).
- **`3.0 fs` vs. `4.0 fs` HMR (`AUD-040`):** `4.0 fs` (`hmr_mass = 3.024`) passes simple water-box NVE tests (`ala_wat`, `test1/dc1`), but hits `LINCS failed` in `eq5` (`4/4` membrane/complex smoke tests) because `init_lincs` (`md.f90`) hardcodes `accuracy_tolerance = 1.0d-6` and `constrain_solute off` leaves heavy–heavy bonds unconstrained. Use **`3.0 fs` (`hmr_mass = 2.5`, `hmr_qatoms = on`, `non_bond = 16`, `eq1..eq4` ramping `0.1/1.0/2.0/2.0 fs`)** for production protein and membrane runs (`6/6` smoke tests green at `4.39–10.68 ns/day`).
- **Note on `fast/double` vs `fast/mixed`:** On CPUs with high FP64 AVX-512 throughput (such as Intel Sapphire Rapids), `nb_precision double` can be slightly faster than `mixed` at 1–2 fs due to avoiding FP64↔FP32 coordinate/force conversions while preserving bit-tight FP64 accuracy (`--nb-precision double` is the default across CLI presets).

---

## 3. Algorithmic Summary

### `src/q6/hmr.f90` — Hydrogen Mass Repartitioning (HMR)
- Classical configurational free-energy differences ($\Delta G$) are invariant to atomic masses (kinetic partition function contributions cancel across alchemical states).
- Repartitioning solute hydrogen masses (`hmr_mass = 2.5` amu for `3.0 fs` production with `hmr_qatoms on`, or `3.024` amu for `4.0 fs` simplified water-box benchmarks) slows fast X–H bending/stretching modes under SHAKE/LINCS + SETTLE.

### `src/q6/nb_fast.f90` — Vectorized SoA/CSR Nonbonded & LRF Kernels
- **Precomputed SoA/CSR pair buffers:** Converts legacy pairlist structs into contiguous flat arrays (`pp_i/j/a/b/q`, `pw_i/j/a/b/q`, and CSR `ww_start/end/j` for water–water pairs, eliminating sentinel branching).
- **Chunked SIMD loops (`NB_CHUNK = 64`):** Processes pairs in register-friendly 64-element blocks so compilers generate masked/unmasked SIMD vector code without loop-carried dependencies.
- **Selective `calc_energy` skip:** On steps where energies are not written (`do_calc_energy = .false.`), skips potential energy scalar reductions in the inner nonbonded loops.
- **Compact `lrf_taylor_fast`:** Evaluates LRF Taylor expansions over a packed list of active charge-group atoms.
- **Optional OpenMP (`OMP=1`):** Parallelizes pair loops with thread-local force accumulation to avoid atomic contention.

### `src/q6/cell_list.f90` — O(N) Linked-Cell Pairlist & Symmetric LRF Accumulation
- **O(N) linked-cell grid (`cell_grid_t`):** Replaces $O(N^2)$ pairlist scanning with spatial hashing (`MAX_CELLS_PER_DIM = 128`) and cell-ordered packed coordinates (`px`, `py`, `pz`).
- **Symmetric 20-component FP64 LRF accumulator (`lrf_sym_t`):** Accumulates only the 20 unique components of the symmetric 0th–3rd order LRF tensors ($\phi_0$, $\phi_1[3]$, $\phi_2[6]$, $\phi_3[10]$) in FP64 using a contiguous SoA active-water cache, then unpacks into the full 40-element `lrf_type` record.
- **Verlet buffer skin (`verlet_check_rebuild`):** Tracks maximum atomic displacement since the last pairlist build when `verlet_skin > 0.0`.

---

## 4. HPC Ensemble Execution Guide

### Embarrassingly Parallel FEP / ABFE / NEQ Arrays (Recommended: Serial 1-Core-per-Window / `ILF_SERIAL`)
FEP, ABFE, and NEQ workflows naturally decompose into dozens to hundreds of independent $\lambda$-windows / replicas. Running **serial `qdyn` (built without `OMP=1`) at 1 core per window**—configured on ILFGrid via the **`ILF_SERIAL`** cluster profile (`USE_MPI = False`, `--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double`)—achieves near-100% parallel efficiency with zero threading or MPI communication overhead (versus 8-rank `qdynp` under `ILF` with `--cpus-per-task=2`):

```bash
# Example SLURM array / GNU parallel / srun packing
export OMP_NUM_THREADS=1
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores /path/to/qdyn md_window.inp > md_window.log
```

### Long Single-Trajectory Equilibrations (Optional: `OMP=1`)
For a single long equilibration or production run where wall-clock time matters more than aggregate throughput across windows, build a separate OpenMP binary (`make qdyn COMP=gcc_native OMP=1`) and run with **2–8 threads**:

```bash
export OMP_NUM_THREADS=4
export OMP_PROC_BIND=close
export OMP_PLACES=cores
/path/to/qdyn_omp equil.inp > equil.log
```

### Node-Local Scratch Staging (`/scratch` / `$TMPDIR`) & Output Compaction (`ILF` / Any HPC)
On ILFGrid, both `ILF` and `ILF_SERIAL` in `src/QligFEP/settings/settings.py` enable `"SCRATCH_DIR": "/scratch"`, `"ARCHIVE_LOGS": True`, and `"COMPACT_OUTPUTS": True` by default—and you can opt any upstream cluster profile (`SNELLIUS`, `CSB`, `TETRA`, `MY_HPC`, etc.) in or override defaults explicitly across all 7 setup CLIs (`setupFEP`, `qligfep`, `setup_resFEP`, `qresfep`, `qabfe`, `qligfep_setup`, `qresfep_setup`), all 5 Slurm script generators, and the `Q-FEP GUI`:

- **Zero shared-storage metadata storms:** All 5 Slurm runners (`QligFEP` Eq & NEQ², `QresFEP`, `QABFE` Eq & NEQ-TI) stage each replicate/array task into node-local `$SCRATCH_DIR/$USER` (falling back cleanly to `${TMPDIR:-/tmp}/$USER` if unavailable), keeping heavy trajectory/energy I/O off `/projects/...`.
- **CLI & GUI per-run overrides:** Pass `--compact-outputs` / `--no-compact-outputs` and `--scratch-dir <dir>` (`off` disables scratch staging) on any of the 7 CLI setup commands, toggle them in GUI Mode A (`QligFEP`, `QresFEP`, `QABFE`), or save default `SCRATCH_DIR` / `COMPACT_OUTPUTS` / `ARCHIVE_LOGS` settings per cluster in `qfep-gui` → **Cluster Profiles** (`~/.qgui/clusters.json`).
- **Validated compaction on exit:** Once `qdyn`/`qdynp` completes cleanly, logs are packed into `logs_rep<N>.tar.gz` (`eq_logs_rep<N>.tar.gz` / `switch.log.gz` for NEQ), analysis files (`qfep.out`, `energies.csv`, `qfep.inp`, `neq_*.log`, `foreign_bar.*`, `*.en.fhe`, `*.en.boresch`, `*.work`, final restart `.re`, `eq5.done`) are preserved, and bulky `*.dcd`, `*.en`, intermediate `*.re`, `*.top`, `*.inp`, and `*.fep` files are pruned before syncing back. On any non-zero failure, full diagnostic logs + `EXPRESS LOG` footer are synced back first.
- **Archive-aware diagnostics & post-hoc cleanup:** `qfep_workflow --check` inspects both plain logs and `logs_rep*.tar.gz` / `eq_logs_rep*.tar.gz` archives transparently. To reclaim space/inodes in existing completed campaigns, run:

```bash
qfep_compact /path/to/campaign --dry-run          # preview reclaimable bytes & inodes
qfep_compact /path/to/campaign                    # compact verified completed replicates
qfep_compact /path/to/campaign --include-re --keep-en
```

*(Incomplete or failed replicates are never modified by `qfep_compact`.)*

---

## 5. Testing & Benchmarks

### Running Unit, Parity, and Benchmark Suites

```bash
# 1. Fortran constraint unit tests (from src/q6/)
make test-settle COMP=gcc_native
make test-lincs  COMP=gcc_native

# 2. Python parity, NVE conservation, LRF/skin, and thermostat tests (from repo root)
pytest test/q6/test_perf_opt.py

# 3. Benchmark harness (from repo root)
python3 test/q6/bench_perf.py \
  --opt src/q6/qdyn \
  --baseline /path/to/qdyn_baseline \
  --omp-bin /path/to/qdyn_omp
```

### Verified Parity & Conservation Summary (`pytest test/q6/test_perf_opt.py`, 8/8 passing)

- **Step-0 energy parity (`fast_nonbond=on`, `nb_precision=double` vs. legacy `fast_nonbond=off`):** `< 1e-9` kcal/mol across all energy terms (`pp_el`, `pp_vdw`, `ww_el`, `ww_vdw`, `pw_el`, `pw_vdw`, `lrf`, `potential`, `total`) with and without LRF and `verlet_skin`; step-100 agreement `<= 0.01` kcal/mol.
- **Step-0 energy parity (`fast_nonbond=on`, `nb_precision=mixed` vs. legacy):** `<= 0.02` kcal/mol across all energy terms.
- **NVE conservation:** Verified over 20 ps at `dt = 2.0` fs and `dt = 4.0` fs with `hmr_mass = 3.024`.
- **Constraint unit tests:** `test-settle` 512/512 passed; `test-lincs` 215/215 passed.
- **ABFE / NEQ / RFEP validation gates & `3.0 fs` production HMR:** Gate A1 Eq (`<= 1.51e-10` kcal/mol) & NEQ (`6.35e-09` kcal/mol), Gate A3-short (`5.83e-09` kcal/mol), Gate A4 LRF (`|dE_LRF| = 0.00`), and `6/6` `3.0 fs` HMR (`hmr_mass = 2.5`, `hmr_qatoms = on`) protein/membrane smoke runs (`4.39–10.68 ns/day` on `ILF_SERIAL`); see [`docs/physics_and_implementation.md`](physics_and_implementation.md#5-performance-benchmarks-portability--audit-soundness).

### Measured Speedup on ILFGrid (Intel Xeon Gold 6442Y Sapphire Rapids, GCC 13.2.0)

10,000-step wall times measured via `test/q6/bench_perf.py` against the GCC 8.5.0 `-O3` baseline:

| Configuration | System | dt (fs) | Steps | Wall (s) | ms/step | ns/day | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline GCC 8.5 | ala_wat | 1.0 | 10000 | 26.094 | 2.609 | 33.11 | 1.00x |
| ilfgrid_spr (fast_nonbond=off) | ala_wat | 1.0 | 10000 | 16.262 | 1.626 | 53.13 | 1.60x |
| ilfgrid_spr (fast/double) | ala_wat | 1.0 | 10000 | 10.715 | 1.072 | 80.63 | 2.44x |
| ilfgrid_spr (fast/mixed) | ala_wat | 1.0 | 10000 | 11.238 | 1.124 | 76.88 | 2.32x |
| ilfgrid_spr (fast/mixed + HMR 4 fs) | ala_wat | 4.0 | 10000 | 12.829 | 1.283 | 269.38 | 8.14x |
| ilfgrid_spr OMP=1 (fast/mixed + HMR 4 fs) | ala_wat | 4.0 | 10000 | 12.585 | 1.259 | 274.61 | 8.29x |
| ilfgrid_spr OMP=2 (fast/mixed + HMR 4 fs) | ala_wat | 4.0 | 10000 | 10.363 | 1.036 | 333.49 | 10.07x |
| ilfgrid_spr OMP=4 (fast/mixed + HMR 4 fs) | ala_wat | 4.0 | 10000 | 9.669 | 0.967 | 357.43 | 10.79x |
| ilfgrid_spr OMP=8 (fast/mixed + HMR 4 fs) | ala_wat | 4.0 | 10000 | 9.580 | 0.958 | 360.75 | 10.89x |
| Baseline GCC 8.5 | test1/dc1 | 2.0 | 10000 | 85.999 | 8.600 | 20.09 | 1.00x |
| ilfgrid_spr (fast_nonbond=off) | test1/dc1 | 2.0 | 10000 | 63.275 | 6.327 | 27.31 | 1.36x |
| ilfgrid_spr (fast/double) | test1/dc1 | 2.0 | 10000 | 50.863 | 5.086 | 33.97 | 1.69x |
| ilfgrid_spr (fast/mixed) | test1/dc1 | 2.0 | 10000 | 52.941 | 5.294 | 32.64 | 1.62x |
| ilfgrid_spr (fast/mixed + HMR 4 fs) | test1/dc1 | 4.0 | 10000 | 48.834 | 4.883 | 70.77 | 3.52x |
| ilfgrid_spr OMP=1 (fast/mixed + HMR 4 fs) | test1/dc1 | 4.0 | 10000 | 48.652 | 4.865 | 71.03 | 3.54x |
| ilfgrid_spr OMP=2 (fast/mixed + HMR 4 fs) | test1/dc1 | 4.0 | 10000 | 46.781 | 4.678 | 73.88 | 3.68x |
| ilfgrid_spr OMP=4 (fast/mixed + HMR 4 fs) | test1/dc1 | 4.0 | 10000 | 45.549 | 4.555 | 75.87 | 3.78x |
| ilfgrid_spr OMP=8 (fast/mixed + HMR 4 fs) | test1/dc1 | 4.0 | 10000 | 44.368 | 4.437 | 77.89 | 3.88x |

### `nb_precision double` vs `mixed` Speed Impact (WP-01, `x86-64-v3`)

Serial 1000-step median timings (3 repeats, `COMP=ilfgrid_spr`, `MARCH=x86-64-v3`, `fast_nonbond on`, `nice +5`) comparing the WP-01 `double` default against opt-in `mixed` on ILFGrid Sapphire Rapids (`n04fl`, Xeon 6442Y) and AMD EPYC 7443 (`n01fl`, AVX2):

| Node Class | System | dt | `double` (ms/step) | `mixed` (ms/step) | `mixed` Speed Gain |
|---|---|---|---:|---:|---:|
| SPR (`n04fl`) | OPLS `test1/dc1` | `2 fs` | `3.164` | `2.805` | `+11.35%` |
| SPR (`n04fl`) | OPLS `test1/dc1` | `3 fs HMR` | `3.567` | `3.222` | `+9.67%` |
| SPR (`n04fl`) | T4L water (AMBER14sb) | `2 fs` | `7.305` | `6.639` | `+9.12%` |
| SPR (`n04fl`) | T4L water (AMBER14sb) | `3 fs HMR` | `8.452` | `7.770` | `+8.07%` |
| SPR (`n04fl`) | T4L protein (AMBER14sb) | `2 fs` | `12.351` | `11.894` | `+3.70%` |
| SPR (`n04fl`) | T4L protein (AMBER14sb) | `3 fs HMR` | `13.314` | `12.986` | `+2.46%` |
| EPYC (`n01fl`) | OPLS `test1/dc1` | `2 fs` | `3.457` | `3.267` | `+5.50%` |
| EPYC (`n01fl`) | OPLS `test1/dc1` | `3 fs HMR` | `3.946` | `3.785` | `+4.08%` |
| EPYC (`n01fl`) | T4L water (AMBER14sb) | `2 fs` | `8.511` | `8.144` | `+4.31%` |
| EPYC (`n01fl`) | T4L water (AMBER14sb) | `3 fs HMR` | `10.125` | `9.594` | `+5.24%` |
| EPYC (`n01fl`) | T4L protein (AMBER14sb) | `2 fs` | `14.400` | `13.815` | `+4.06%` |
| EPYC (`n01fl`) | T4L protein (AMBER14sb) | `3 fs HMR` | `15.432` | `15.176` | `+1.66%` |

Because `mixed` is at most `+11.35%` faster across all tested systems and node classes (below the `15%` opt-in threshold), `nb_precision double` remains the default everywhere.
