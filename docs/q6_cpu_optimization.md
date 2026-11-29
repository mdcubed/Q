# Q6 CPU Optimization & Cross-HPC Build Guide

This document describes the portable Fortran CPU optimizations in Q6 (`src/q6`), how to build optimized binaries across HPC clusters, the `[MD]` input keywords, and recommended execution patterns for FEP/ABFE ensembles and single-trajectory equilibrations.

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
| **ILFGrid Sapphire Rapids preset (GCC 13.2.0)** | `make qdyn COMP=ilfgrid_spr` |

#### Key Makefile Variables for `COMP=gcc_native` and `COMP=ifx`

- `FC`: Fortran compiler executable (defaults to `gfortran` for `gcc_native` and `ifx` for `ifx` when not overridden via environment or command line).
- `MARCH` (`gcc_native` only): Target microarchitecture passed to `-march=$(MARCH) -mtune=$(MARCH)` (default: `native`).
- `EXTRA_FLIBS`: Extra linker flags appended to `FLIBS` (default: empty; useful for `-Wl,-rpath,...` when using GCC modules installed outside `/usr/lib64`).
- `OMP=1`: Adds `-fopenmp` (`gcc_native`, `ilfgrid_spr`) or `-qopenmp` (`ifx`) to enable OpenMP parallelization inside `nb_fast.f90`.
- `gcc_native` compiles with `-O3 -march=$(MARCH) -mtune=$(MARCH) -flto -fno-math-errno -fno-trapping-math` and links dynamically (no `-static-libgfortran`).

---

## 2. Exact `[MD]` Input Keywords Reference

All five optimization keywords are parsed inside the `[MD]` section of the `qdyn` input file (before `[cut-offs]`):

| Keyword | Type | Accepted Values | Default | Behavior & Notes |
|---|---|---|---|---|
| `fast_nonbond` | logical | `on` / `off` (`.true.` / `.false.`) | `on` (`.true.`) | Enables vectorized SoA/CSR nonbonded & compact LRF Taylor kernels (`nb_fast.f90`) for spherical geometric-VdW systems (`nonbond_pp_fast`, `nonbond_pw_fast`, `nonbond_ww_spc_fast`, `lrf_taylor_fast`). Set `off` to fall back to legacy FP64 kernels. |
| `nb_precision` | string | `mixed` \| `double` (case-insensitive) | `mixed` | Controls working precision of the fast classical nonbonded kernels when `fast_nonbond` is `on`. `double` uses full FP64 arithmetic and matches legacy FP64 energies to `< 1e-9` kcal/mol at step 0. `mixed` evaluates pair forces in FP32 with FP64 energy/force accumulation (step-0 agreement `<= 0.02` kcal/mol). |
| `hmr_mass` | real(8) | `>= 0.0` (amu) | `0.0` (disabled) | Target mass (amu) for Hydrogen Mass Repartitioning (`hmr.f90`). When `> 0.0` (typically `3.024` amu for a `4.0` fs timestep with SHAKE/LINCS + SETTLE), redistributes mass from bonded solute heavy atoms to solute hydrogens (`0 < m < 2.0` amu). |
| `verlet_skin` | real(8) | `>= 0.0` (Å) | `0.0` (disabled) | Adds a Verlet buffer skin (Å) around nonbonded cutoffs and uses displacement checks (`verlet_check_rebuild`) to trigger pairlist rebuilds dynamically rather than strictly every `NBcycle` steps. |
| `lrf_mts` | integer | `>= 1` (steps) | `1` (every step) | Multiple-Time-Step (MTS) stride for Local Reaction Field (LRF) force/energy evaluation. When `> 1`, LRF is evaluated every `lrf_mts` steps and cached LRF forces/energy are reused on intermediate steps. |

### Precision & Alchemical Safety Guarantees

- **Q-atoms always remain strictly FP64:** All alchemical / FEP nonbonded routines (`nonbond_qq`, `nonbond_qq_lib_charges`, `nonbond_qp`, `nonbond_qp_box`, `nonbond_qp_qvdw`, `nonbond_qp_qvdw_box`, `nonbond_qw_spc`, `nonbond_qw_spc_box`, `nonbond_qw_3atom`, `nonbond_qw_3atom_box`) execute exclusively in double precision (`real(8)`) regardless of `fast_nonbond` or `nb_precision`.
- **HMR never modifies Q-atoms or solvent waters:** `apply_hmr` (`src/q6/hmr.f90`) skips solvent waters (`atom > nat_solute`), skips any bond involving a Q-atom (`iqatom(ia) /= 0 .or. iqatom(ja) /= 0`), refuses to reduce any heavy atom below `1.0` amu, and strictly conserves total solute mass (`total_mass_before == total_mass_after`).
- **Note on `fast/double` vs `fast/mixed`:** On CPUs with high FP64 AVX-512 throughput (such as Intel Sapphire Rapids), `nb_precision double` can be slightly faster than `mixed` at 1–2 fs due to avoiding FP64↔FP32 coordinate/force conversions while preserving bit-tight FP64 accuracy. Benchmark both on your target hardware.

---

## 3. Algorithmic Summary

### `src/q6/hmr.f90` — Hydrogen Mass Repartitioning (HMR)
- Classical configurational free-energy differences ($\Delta G$) are invariant to atomic masses (kinetic partition function contributions cancel across alchemical states).
- Repartitioning solute hydrogen masses to `hmr_mass = 3.024` amu slows fast X–H bending/torsional modes, enabling stable `4.0` fs integration (`stepsize 4.0`) with SHAKE/LINCS + SETTLE (2× timestep speedup over 2 fs, 4× over 1 fs).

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

### Embarrassingly Parallel FEP / ABFE / NEQ Arrays (Recommended: Serial 1-Core-per-Window)
FEP, ABFE, and NEQ workflows naturally decompose into dozens to hundreds of independent $\lambda$-windows / replicas. Running **serial `qdyn` (built without `OMP=1`) at 1 core per window** achieves near-100% parallel efficiency with zero threading overhead:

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

### Scratch I/O (`$TMPDIR`)
Stage topology, restart, and trajectory outputs on node-local NVMe/SSD scratch (`$TMPDIR`) during the run and copy back only final logs/restarts/energy files to shared Lustre/GPFS storage to avoid metadata bottlenecks during large ensemble arrays.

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
