# Technical Changelog & Developer Overview: `perf/q6-cpu-opt`

**Target Upstream Branch:** `qusers/Q` (`dev` branch, post-ABFE merge)  
**Branch Head (prior to this doc commit):** `8acc4a90` (branched from `ilfgrid`)  
**Total Code + Test + Doc Diff (`ilfgrid..8acc4a90`):** `11 files changed, 4760 insertions(+), 962 deletions(-)`

---

## 1. Commit-by-Commit History (`ilfgrid..8acc4a90`)

| Commit | Summary | Key Files |
|---|---|---|
| `9bbc1499` | Add `COMP=ilfgrid_spr` / `COMP=gcc_native` build profiles and standalone HMR module (`hmr.f90`); wire `prep_sim` startup hook + exact FP64 HMR masses in `maxwell`, solute temperature, and `stop_cm_translation`. | `src/q6/hmr.f90` (+130), `src/q6/makefile`, `src/q6/md.f90` (+31/-8) |
| `00335b26` | Add automated parity/NVE pytest suite (`test_perf_opt.py`) and Markdown benchmark harness (`bench_perf.py`). | `test/q6/test_perf_opt.py` (+428), `test/q6/bench_perf.py` (+406) |
| `1311dbba` | Add O(N) linked-cell pairlists, symmetric 20-component FP64 SoA LRF accumulation, `verlet_skin`, and `lrf_mts`. | `src/q6/cell_list.f90` (+403), `src/q6/md.f90` (+1165/-893), `src/q6/makefile` |
| `f9031257` | Align `verlet_skin` parity assertions with Q6 pairlist cutoff semantics. | `test/q6/test_perf_opt.py` (+33/-16) |
| `60e56bc3` | Add vectorized SoA/CSR nonbonded & compact LRF Taylor kernels (`nb_fast.f90`), `fast_nonbond`, `nb_precision`, `do_calc_energy` skip, and optional OpenMP (`OMP=1`). | `src/q6/nb_fast.f90` (+2124), `src/q6/md.f90` (+112/-25), `src/q6/makefile` |
| `2c74b630` | Merge `perf/nb-fast-avx512` into `perf/q6-cpu-opt`. | `src/q6/makefile`, `src/q6/md.f90` |
| `7d12fde5` | Merge `perf/cell-list-lrf` into `perf/q6-cpu-opt`. | `src/q6/makefile`, `src/q6/md.f90` |
| `9fbe27d9` | Merge `perf/tests-bench` into `perf/q6-cpu-opt`. | — |
| `46d6288c` | Omit trajectory file in `[files]` when trajectory interval is 0 in `dc1` benchmark. | `test/q6/bench_perf.py` (+7/-1) |
| `8acc4a90` | Polish portable `COMP=gcc_native` (`FC`, `MARCH`, `EXTRA_FLIBS`, `OMP=1`), add `COMP=ifx`, update `what:`, add `docs/q6_cpu_optimization.md`, `docs/q6_roadmap_rfc.md`, and README pointers. | `src/q6/makefile`, `docs/*`, `test/q6/readme.md`, `README.md` |

---

## 2. File-by-File Technical Summary

### `src/q6/hmr.f90` (+130 lines, new)
- Implements Hydrogen Mass Repartitioning (`apply_hmr`, `hmr_cleanup`, `hmr_mass`, `hmr_active`, `hmr_atom_mass`) controlled by `[MD] hmr_mass` (default `0.0_8`, disabled).
- Repartitions mass from bonded solute heavy atoms (`mass > 2.0` amu) to solute hydrogens (`0 < mass < 2.0` amu) while strictly conserving total solute mass (`total_mass_before == total_mass_after`).
- Safety guards: skips solvent waters (`atom > nat_solute`), skips any bond involving Q-atoms (`iqatom(ia) /= 0 .or. iqatom(ja) /= 0`), and refuses to drop any heavy-atom mass below `1.0` amu.
- Enables stable `4.0` fs integration (`hmr_mass = 3.024`) with SHAKE/LINCS + SETTLE without altering configurational free energies ($\Delta G$).

### `src/q6/cell_list.f90` (+403 lines, new)
- **`cell_grid_t` (`cell_grid_build`, `cell_grid_query_bounds`, `cell_grid_free`):** O(N) spatial linked-cell grid (`MAX_CELLS_PER_DIM = 128`) with cell-ordered packed coordinates (`px`, `py`, `pz`, `pidx`), eliminating $O(N^2)$ pairlist construction scaling.
- **`lrf_sym_t` (`lrf_sym_prepare`, `lrf_accum_atom`, `lrf_accum_water_pair`, `lrf_accum_solute_water_lrf`, `lrf_unpack_add`, `lrf_sym_free`):** Accumulates only the 20 unique components of the symmetric 0th–3rd order LRF tensors in FP64 (`sym(20, ncgp)`) using a contiguous SoA active-water cache, then unpacks into `lrf_type`.
- **`verlet_check_rebuild`:** Displacement-based pairlist rebuild trigger when `[MD] verlet_skin > 0.0`.

### `src/q6/nb_fast.f90` (+2124 lines, new)
- Flat precomputed SoA buffers for solute–solute (`pp_i/j/a/b/q` + `_sp`) and solute–solvent (`pw_i/j/a/b/q` + `_sp`), and flat CSR buffers (`ww_start`, `ww_end`, `ww_j`) for water–water pairs (eliminating sentinel branching in `nbww`).
- Chunked SIMD loops (`NB_CHUNK = 64`) in standard Fortran 90/2003 (auto-vectorizing to AVX-512, AVX2, or ARM NEON/SVE) for:
  - `nonbond_pp_fast` (solute–solute, spherical geometric VdW)
  - `nonbond_pw_fast` (solute–solvent, spherical geometric VdW)
  - `nonbond_ww_spc_fast` (SPC water–water, spherical geometric VdW)
  - `lrf_taylor_fast` (compact active-atom LRF Taylor evaluation)
- Supports both `double` (full FP64) and `mixed` (FP32 pair forces + FP64 accumulation) precision, selective energy-reduction skip when `do_calc_energy = .false.`, and optional OpenMP (`#ifdef _OPENMP`) with thread-local force accumulation.

### `src/q6/md.f90` (1859 lines changed across 1859+/-)
- Parses `[MD]` keywords: `fast_nonbond` (default `.true.`), `nb_precision` (default `'mixed'`; accepts `'mixed'` | `'double'`), `hmr_mass` (default `0.0_8`), `verlet_skin` (default `0.0_8`), `lrf_mts` (default `1`), and broadcasts all five in `init_nodes` for MPI (`qdynp`).
- Hooks `apply_hmr` in `prep_sim` before `init_constraints` and uses exact FP64 HMR masses in `maxwell`, solute temperature, and `stop_cm_translation`.
- Dispatches classical spherical geometric-VdW PP/PW/WW/LRF loops to `nb_fast` when `fast_nonbond = .true.`; **all Q-atom routines (`nonbond_qq*`, `nonbond_qp*`, `nonbond_qw_*`) remain untouched and strictly FP64**.
- Preserves bonded forces on excluded atoms (consistent with commit `344d17cc`, where excluded atoms remain actively integrated under positional restraints).

### `src/q6/makefile` (124 lines changed)
- Adds `hmr.o`, `nb_fast.o`, `cell_list.o` to `qdyn`, `qdum`, `qdynp`, `md.o`, `md_dum.o`, `md_mpi.o` (and `hmr.o` to `qdyn_test`).
- Adds portable `COMP=gcc_native` (`FC ?= gfortran` via `origin`, `MARCH ?= native`, `EXTRA_FLIBS ?=`, `-O3 -march=$(MARCH) -mtune=$(MARCH) -flto -fno-math-errno -fno-trapping-math`, optional `OMP=1` -> `-fopenmp`, no `-static-libgfortran`).
- Adds `COMP=ifx` (Intel oneAPI Fortran: `-O3 -xHost -ipo`, optional `OMP=1` -> `-qopenmp`) alongside legacy `ifort`.
- Retains `COMP=ilfgrid_spr` (ILFGrid GCC 13.2.0 Sapphire Rapids preset) and leaves legacy `COMP=gcc` untouched.
- Updates `what:` help target to document `gcc_native`, `ifx`, `amd`, `ilfgrid_spr`, and `OMP=1`.

### `test/q6/test_perf_opt.py` (+445 lines) & `test/q6/bench_perf.py` (+412 lines)
- `test_perf_opt.py`: 5 pytest tests covering step-0/100-step double & mixed energy parity, 20 ps NVE energy conservation at 2 fs and 4 fs HMR (`hmr_mass=3.024`), LRF + `verlet_skin` pairlist parity, and `excluded_thermostat` compatibility.
- `bench_perf.py`: Automated 10,000-step benchmark harness across `ala_wat` and `test1/dc1` emitting a GitHub-flavored Markdown table.

---

## 3. Backward-Compatibility Defaults & Design Rationale

- **`fast_nonbond = .true.` (on by default):** Drop-in speedup with exact FP64 (`nb_precision = double`) or `< 0.02 kcal/mol` step-0 mixed (`nb_precision = mixed`) parity; setting `fast_nonbond off` restores legacy kernels bit-for-bit.
- **`hmr_mass = 0.0`, `verlet_skin = 0.0`, `lrf_mts = 1` (opt-in by default):** Zero change to timestep, pairlist cadence, or LRF evaluation cadence for existing input files.
- **No external dependencies or ISA intrinsics:** Standard Fortran 90/2003 ensures portability across Intel, AMD, and ARM HPC clusters.

---

## 4. Verification & Benchmark Results

### Build & Test Matrix (ILFGrid Xeon Gold 6442Y, GCC 13.2.0)
- **Serial `src/q6/qdyn` (`COMP=gcc_native` & `COMP=ilfgrid_spr`):** Built cleanly (pure serial, no `libgomp`, dynamically linked to GCC 13.2.0 `libgfortran.so.5`).
- **OpenMP (`/tmp/qdyn_spr_omp`, `OMP=1`):** Built cleanly with `libgomp.so.1`, verified at 1/2/4/8 threads.
- **MPI (`/tmp/q6_mpi_check/bin/q6/qdynp`):** Built cleanly with GCC 13.2.0 + OpenMPI 4.1.0 (`libmpi.so.40`, `libmpi_usempif08.so.40`).
- **Unit & Integration Tests:**
  - `make test-settle`: **512/512 passed**
  - `make test-lincs`: **215/215 passed**
  - `pytest test/q6/test_perf_opt.py`: **5/5 passed** (64.68 s on `COMP=gcc_native`)
  - Combined `pytest` (`test_perf_opt.py` + `test_excluded_thermostat.py` etc.): **8/8 passed** (103.5 s on `COMP=ilfgrid_spr`)
  - Step-0 parity: `< 1e-9 kcal/mol` (`double` vs. legacy), `<= 0.02 kcal/mol` (`mixed` vs. legacy).

### Measured Speedup Table (`bench_perf.py`, 10,000 steps vs. GCC 8.5.0 `-O3` Baseline)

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

---

## 5. 2-File Additive Merge Map Against `feat/qabfe`

Read-only `git merge-tree --write-tree perf/q6-cpu-opt feat/qabfe` confirms zero conflicts outside these 2 files:

1. **`src/q6/makefile` (3 hunks):** Purely additive object/dependency lists combining `hmr.o`, `nb_fast.o`, `cell_list.o` with `boresch.o`, `neq_abfe.o`, `qsoftcore.o`, `boundary_corrections.o`, `test_softcore.o` in `qdyn`/`qdum`/`qdynp`, `md.o`, `md_dum.o`, and `md_mpi.o`.
2. **`src/q6/md.f90` (7 hunks):**
   - `use` statements (~L30): keep both module sets.
   - `deallocate` block 1 (~L722): keep both `nb_fast_deallocate()` and `sc_pair_*`.
   - `deallocate` block 2 (~L747): keep both `d_lrf_cache` and `rstboresch`.
   - `[MD]` input parsing (~L3772): keep both CPU-opt and ABFE/softcore/Boresch options.
   - MD loop `pot_energy` call (~L6680): ensure `do_calc_energy` stays `.true.` whenever `.fhe` or NEQ `.work` outputs are evaluated (verified by Gate A1).
   - `VDW_GEOMETRIC` nonbond dispatch (~L16561): keep both `fast_nonbond` and `qvdw_flag`/softcore branches.
   - SPC/water nonbond dispatch (~L16585): keep both `fast_nonbond` and softcore/ABFE branches.
