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
- Safety guards: skips solvent waters (`atom > nat_solute`), skips Q-atom bonds by default (`[MD] hmr_qatoms off`; when `[MD] hmr_qatoms on` is enabled, as introduced in `AUD-040`, non-redefined Q-atom H-bonds are repartitioned while `[bonds]` overrides `qbnd` that change connectivity across states remain skipped), and refuses to drop any heavy-atom mass below `1.0` amu.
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
- Parses `[MD]` keywords: `fast_nonbond` (default `.true.`), `nb_precision` (default `'double'` as of WP-01; accepts `'mixed'` | `'double'`), `hmr_mass` (default `0.0_8`), `verlet_skin` (default `0.0_8`), `lrf_mts` (default `1`), and broadcasts all five in `init_nodes` for MPI (`qdynp`).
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

> **Note on `nb_precision double` default (WP-01):** All `HMR 4 fs` rows in the table above were measured under the pre-WP-01 `fast/mixed` default (`ilfgrid_spr` native AVX-512, where `fast/double` at 1–2 fs was slightly faster than `fast/mixed`: `1.072` vs. `1.124 ms/step` on `ala_wat` and `5.086` vs. `5.294 ms/step` on `test1/dc1`). WP-01 subsequently restored `nb_precision double` as the default across all force fields and templates, and `AUD-039` switched portable cluster builds to `MARCH=x86-64-v3`. On portable `x86-64-v3` (WP-01 step 3b, 1000-step serial medians; full table in `docs/q6_cpu_optimization.md` § *`nb_precision double` vs `mixed` Speed Impact (WP-01, `x86-64-v3`)*), `nb_precision double` adds `1.7%–12.8%` per step (`mixed` is `+1.66%` to `+11.35%` faster) relative to opt-in `mixed`:
>
> | Node Class | System | dt | `double` (ms/step) | `mixed` (ms/step) | `mixed` Gain vs. `double` |
> |---|---|---|---:|---:|---:|
> | SPR (`n04fl`, Xeon 6442Y) | OPLS `test1/dc1` | `2 fs` / `3 fs HMR` | `3.164` / `3.567` | `2.805` / `3.222` | `+11.35%` / `+9.67%` |
> | SPR (`n04fl`, Xeon 6442Y) | T4L water (AMBER14sb) | `2 fs` / `3 fs HMR` | `7.305` / `8.452` | `6.639` / `7.770` | `+9.12%` / `+8.07%` |
> | SPR (`n04fl`, Xeon 6442Y) | T4L protein (AMBER14sb) | `2 fs` / `3 fs HMR` | `12.351` / `13.314` | `11.894` / `12.986` | `+3.70%` / `+2.46%` |
> | EPYC (`n01fl`, AVX2) | OPLS `test1/dc1` | `2 fs` / `3 fs HMR` | `3.457` / `3.946` | `3.267` / `3.785` | `+5.50%` / `+4.08%` |
> | EPYC (`n01fl`, AVX2) | T4L water (AMBER14sb) | `2 fs` / `3 fs HMR` | `8.511` / `10.125` | `8.144` / `9.594` | `+4.31%` / `+5.24%` |
> | EPYC (`n01fl`, AVX2) | T4L protein (AMBER14sb) | `2 fs` / `3 fs HMR` | `14.400` / `15.432` | `13.815` / `15.176` | `+4.06%` / `+1.66%` |
>
> Accordingly, default `nb_precision double` 4 fs throughput on portable `x86-64-v3` binaries is ~`2%–11%` lower than the `fast/mixed + HMR 4 fs` rows above (well below the `15%` opt-in threshold for `mixed`).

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


## 8. Integration Branch (`integration/qabfe-cpu-opt` / `ucph`) & Audit Fixes (`AUD-001`–`AUD-041`)

1. **Integration & Unified `ucph` Branch:**
   - Merged `perf/q6-cpu-opt` (`667d6ff1`) and `feat/qabfe` (`a52a105b`) into `integration/qabfe-cpu-opt` (`895a3688`), then wired `--timestep`, `--hmr-mass`, `--hmr-qatoms`, `--fast-nonbond`, and `--nb-precision` flags (`b2fa28fa`, `0ca216ab`).
   - Created/updated the unified `ucph` branch pointing to `integration/qabfe-cpu-opt` HEAD on both ILFGrid and `origin` (`github.com/mdcubed/Q`).

2. **Phase 3–5 Audit Summary (`AUD-001`–`AUD-041`: 36 Fixed, 5 Verified/Deferred):**
   - **Q6 Engine (`ccc18fe3`, `495657a2`, `8083d350`, `41c39b9b`):**
     - `AUD-006` (`VDW_ARITHMETIC`): Preserved/documented — `ifort` arithmetic combining-rule path kept intact; `nb_fast` keeps exact bitwise/double parity on standard geometric rules.
     - `AUD-007`–`AUD-034` (`ccc18fe3`, `src/q6/md.f90`, `qatom.f90`, `makefile`): Fixed paired-interaction / HMR / nonbond / Boresch edge cases and added regression coverage in `test/q6/test_audit_interactions.py`.
     - `AUD-039` (`41c39b9b`): Switched portable ILF build target to `-march=x86-64-v3` (`0` AVX-512 `zmm` instructions per `objdump`) so one binary runs reliably across heterogeneous SLURM nodes (AVX2 and AVX-512) without `SIGILL`.
     - `AUD-040` (`41c39b9b`): Added opt-in `[MD] hmr_qatoms` so HMR can optionally repartition Q-atom hydrogens alongside solvent/protein hydrogens.
   - **QABFE (`592911ce`, `e20c5e34`, `20614ca3`, `0ca216ab`):**
     - `AUD-002`–`AUD-005`, `AUD-019`–`AUD-022`, `AUD-032` (`592911ce`): Resolved setup, anchor, APBS charge correction, NEQ work/reversal, and analysis issues (`test/qabfe/test_audit_qabfe_fixes.py`).
     - `AUD-036` (`e20c5e34`): Respected `USE_MPI=False` for `ILF_SERIAL` in both `setup` and `neq`.
     - `AUD-040` (`20614ca3`, `0ca216ab`): Added `eq1..eq4` dt ramping (`0.1 / 1.0 / 2.0 / 2.0 fs`), `hmr_qatoms=on`, and `--timestep 3fs` (`hmr_mass=2.5`, `non_bond=16`, `eq5` `3.0 fs`).
   - **QligFEP / QresFEP & Cluster Profiles (`364f34af`, `e2612147`, `20614ca3`, `b79e3355`, `f4595e4e`, `bc2e39f2`):**
     - `364f34af`: Resolved Part C HMR/CPU-opt, softcore, SLURM template, `analyze_FEP.py`, and `analyze_fhe.py` audit issues (`test/qligfep/test_audit_rfep_fixes.py`).
     - `AUD-037` / `AUD-038` (`e2612147`): Allowed hybrid dualtop charges in `QresFEP` and resolved `workdir` at runtime.
     - `AUD-041` (`20614ca3`, `b79e3355`): Sourced `/etc/profile.d/2-modulepath.sh` before `/etc/profile.d/modules.sh` in ILF batch profiles.
     - `f4595e4e` & `bc2e39f2`: Added `--timestep 3fs` HMR + `hmr_qatoms` + `eq1..eq4` ramping across `QligFEP`/`QresFEP`, matching `QresFEP` `3fs`/`4fs` default `eq5` to `0.1 ns` (`33333`/`25000` steps).

3. **Batch 4 Regression & Gate Verification (`41c39b9b`):**
   - Fortran regression suite: 6/6 targets + `test/q6/test_audit_interactions.py` (17/17 passing); `test/qabfe/` (55 passing).
   - Gate A1 Eq: `fhe_row1_max=0.0`, `fhe_all_max=9.30e-11`, `en_frame1_max=0.0`, `en_all_max=1.51e-10`, `boresch_max=1.00e-10`.
   - Gate A1 NEQ: `step50_abs_dw=8.34e-12`, `final_abs_dw=6.35e-09`.
   - Gate A4 (5-HT2A/POPC membrane LRF `fast_off` vs `fast_on_double`): `LRF=57.82 vs 57.82`, `ΔSUM=0.00`, `|dE_LRF|=0.00`.
   - Cluster `srun` smoke verified across heterogeneous AVX2/AVX-512 `<hpc-node>` targets (`zmm_count=0`).

---

## 9. Plan 2 Engine Updates (WP-01+)

### WP-01: Restore FP64 (`nb_precision double`) Default Across All Force Fields
- **Engine (`src/q6/md.f90`):** Changed module defaults `nb_precision = 'double'`, `nb_mixed_precision = .false.` and parser default `prm_get_string_by_key('nb_precision', nb_precision, 'double')`. `MPI_Bcast(nb_mixed_precision, ...)` broadcasts the precision flag to all ranks.
- **Python templates (`templates/production.py`, `templates/equilibration.py`, `templates/neq.py`, `qabfe/setup.py`):** Emit `nb_precision double` explicitly even when `fast_nonbond` is `None` (only omitting `nb_precision` when `fast_nonbond == "off"`).
- **Backward-compatibility note for `OPLS` (`VDW_GEOMETRIC`) users:** `OPLS` inputs without an explicit `nb_precision` key previously defaulted to `nb_precision mixed` (FP32 pair math for `PP`/`PW`/`WW`). As of WP-01, inputs lacking `nb_precision` now default to `double` (`nb_precision mixed` is opt-in only). Reproducing older `mixed` `OPLS` runs requires adding `nb_precision mixed` explicitly in `[MD]`. Also note that `Gate A3-short` in `docs/physics_and_implementation.md` predates `PERF-2` (`39092251`), which wired `VDW_ARITHMETIC` into `nb_fast`.
- **Measured `double` vs. `mixed` speed impact (WP-01 step 3b, `MARCH=x86-64-v3`):** Serial 1000-step medians on ILFGrid SPR (`n04fl`) and EPYC (`n01fl`) show opt-in `mixed` is `+1.66%` to `+11.35%` faster than default `double` (SPR: `test1/dc1` `3.164` vs. `2.805 ms/step` at `2 fs`, `3.567` vs. `3.222 ms/step` at `3 fs HMR`; T4L water `7.305` vs. `6.639` / `8.452` vs. `7.770 ms/step`; T4L protein `12.351` vs. `11.894` / `13.314` vs. `12.986 ms/step`; EPYC: `+1.66%` to `+5.50%`). See Section 4 above and `docs/q6_cpu_optimization.md` § *`nb_precision double` vs `mixed` Speed Impact*.

### WP-02: Vectorized `qw_spc2_kernel` (`nonbon2_qw_spc2`) & Build Flags
- **Build flags (`src/q6/makefile`):** Added `-fopenmp-simd` to `COMP=gcc_native` and `COMP=ilfgrid_spr`, fixed `gcc_native` `MTUNE ?= $(if $(filter x86-64-v%,$(MARCH)),generic,$(MARCH))` (with `-mcpu=native` on `arm64`/`aarch64` when `MARCH=native`), and added `EXTRA_FFLAGS` passthrough (`ifx`/`ifort` builds untested locally on macOS arm64).
- **A3 flag-safety check (`WP-01` `qdyn` with vs. without `-fopenmp-simd` on Apple M3 GCC 16.2):**
  - `test_perf_opt.py` + `test_wp3_wp4_perf.py`: 18/18 passed with `-fopenmp-simd`.
  - Bitwise `.en` comparison (`energy 1`): step-0 (`dt=0.0`) bitwise identical (`0.000e+00`) for all cases; 50-step `double` `max|dE| = 0.000e+00` (`benzene-water`), `7.105e-15` kcal/mol (`ala_wat25` geometric), `3.553e-15` kcal/mol (`ala_wat25` arithmetic) (`<= 1e-12`); 50-step opt-in `mixed` `max|dE| = 1.150e-07..1.827e-07` kcal/mol (~1 FP32 ULP from activating the 16 `!$omp simd` directives in `nb_fast.f90`).
- **Kernel (`src/q6/nb_fast.f90::qw_spc2_kernel`, `src/q6/md.f90::nonbon2_qw_spc2`):** Dispatched in `VDW_ARITHMETIC` branch of `pot_energy_nonbonds` when `fast_nonbond .and. solvent_type == SOLVENT_SPC .and. qvdw_flag .and. nstates == 2` (after `lambda_dependent_softcore()`). Processes listed waters in L1-resident SoA blocks (`QW2_BLK = 256`), loops Q-atoms over the resident block with `!$omp simd` reductions, scatters water forces once per block, and omits water-H LJ (exact for `SOLVENT_SPC`).
- **Tests (`test/q6/test_amber14sb_fast_paths.py`):** Builds T4L `water` and `protein` legs via `qprep` from repo files; verifies 10-step full-precision `.en` parity (`<= 1e-9` steps 0–2, `<= 1e-6` step 10), direct step-0 force parity via `-DQ_DEBUG_FORCES` (`max|dF| < 1e-10`), and 2-rank MPI (`qdynp`) parity.
- **Serial T4L 1000-step timing (Apple M3 arm64 NEON, GCC 16.2, `dt=2.0 fs`, `fast_nonbond on`, `nb_precision double`, median of 3):**
  - T4L water leg: `4.969 -> 4.197 ms/step` (`1.184x`).
  - T4L protein leg: `10.755 -> 10.368 ms/step` (`1.037x`).

### WP-03: Vectorized Standard-Softcore `qp_std2_kernel` (`nonbon2_qp_std2`)
- **Kernel & Table (`src/q6/nb_fast.f90::qp_std2_kernel`, `src/q6/md.f90::build_qp_soa_table`, `nonbon2_qp_std2`):** Extended WP5's `qp_soa_*` table (`qp_soa_sc`) and dirty flag (`qp_soa_dirty`) to standard softcore (`SC_STANDARD`) when `fast_nonbond .and. ivdw_rule == VDW_ARITHMETIC .and. nstates == 2 .and. qvdw_flag`. Accumulates protein-atom forces over L1-resident SoA blocks (`QP2_BLK = 256`) with `!$omp simd` reductions while leaving all other Q-P paths (non-standard softcore, `nstates /= 2`, `1-4`/`LJcod == 2` pairs) on legacy `nonbon2_qp`.
- **Verification (`test/q6/test_amber14sb_fast_paths.py::test_wp03_qp_std2_parity_and_forces`):** Step-0 `EQ(:)%qp` and `-DQ_DEBUG_FORCES` force parity `<= 1e-12` relative vs. `fast_nonbond off`, plus 20-step standard-softcore `[lambda_scaling]` NEQ Gate A1 work parity (`<= 1e-6`).
- **Serial T4L 1000-step timing (Apple M3 arm64 NEON, GCC 16.2, `dt=2.0 fs`, `fast_nonbond on`, `nb_precision double`, median of 3, paired against WP-01 baseline):**
  - T4L water leg: `4.913 -> 4.095 ms/step` (`1.200x`).
  - T4L protein leg (`WP-01 -> WP-03`): `10.619 -> 9.628 ms/step` (`1.103x`; vs. `10.368 ms/step` at WP-02).

### WP-10 Step 2: Charge-Group-Neutral Verlet Cutoff Mask (`verlet_skin > 0`)
- **Engine (`src/q6/nb_fast.f90`, `src/q6/md.f90`):** When `.not. use_PBC .and. verlet_skin > 0.0_8`, spherical classical builders cache pairs out to `R_c + verlet_skin` while kernels evaluate the exact `R_c` Hamiltonian without altering forces/energies or breaking charge-group neutrality:
  - `WW` (`nonbond_ww_spc_fast`, `nonbond_ww_spc`, `nonbon2_ww`, `nonbond_3atomsolvent`): masks water–water pairs on `r_OO^2 <= Rcww^2`.
  - `PP`/`PW` (`build_verlet_grp_index`, `update_verlet_cgp_masks`, `nonbond_pair_chunk_dp/sp`, `nonbond_pp`, `nonbon2_pp`, `nonbond_pw`, `nonbon2_pw`): evaluates exact Q6 charge-group inclusion (`iuse_switch_atom` `0` or `1`) into `pp_verlet_mask`/`pw_verlet_mask` (avoiding the `+107.6 kcal/mol` monopole shift observed when splitting boundary water/charge groups atom-by-atom).
  - `LRF` (`nbpplis2_lrf`, `nbpplist_lrf`, `nbpwlis2_lrf`, `nbpwlist_lrf`, `nbwwlist_lrf`): partitions direct vs. LRF at true `R_c^2` rather than `(R_c + verlet_skin)^2`, eliminating any dead zone between `R_c` and `R_c + verlet_skin`.
- **Tests:** Fixed `[cut_offs]` typo to `[cut-offs]` in `test/q6/test_perf_opt.py`; added `test_wp10_verlet_cutoff_mask_eliminates_staleness` (`test_perf_opt.py`) and `test_wp10_verlet_cutoff_mask_arithmetic_and_mpi` (`test_amber14sb_fast_paths.py`). Step-0 `verlet_skin 1.5` vs `0.0` parity: `max|dF| = 3.55e-14`, `max|dE| = 0.00e+00`, and 26-step NVE (`non_bond=25, verlet_skin=1.5`) matches zero-staleness (`non_bond=1, verlet_skin=0.0`) within printed precision (`0.00 kcal/mol`).

### WP-12: FP64 Charge Storage, `f10.6` Topology Output & `MPI_REAL8` Broadcasts
- **Precision upgrades:** Upgraded atomic/library/Q-atom/solvent charge arrays and scalars from FP32 (`real` / `real(4)`) to FP64 (`real(8)` / `real(dp)`):
  - `src/q6/prep.f90`: `lib_entry_type%crg_lib`, `oldreadlib`/`readlib` accumulators (`qtot`, `qgrp`, `qtot_grp`, `crg_lib`).
  - `src/q6/topo.f90`: `crg(:)`, `topo_reallocate` scratch (`r8temp`), `topo_save` `crgtot`, and `.top` charges output format widened from `10(f7.4,1x)` to `10(f10.6,1x)` (`topo_load` free-format `fmt=*` remains backward-compatible with legacy `f7.4` topologies).
  - `src/q6/qatom.f90`: `qcrg(:,:)`.
  - `src/q6/nb_fast.f90`: `nb_fast_build_{pp,pw,ww,lrf}` `crg`, `crg_ow`, `crg_hw` arguments.
  - `src/q6/md.f90`: `crg_ow`, `crg_hw`, `mu_w`, `crg1..3` in `nonbond_qw_3atom`/`nonbond_3atomsolvent`, `crg_hw = -crg_ow/2.0_8`, and `init_nodes` `MPI_Bcast` types (`crg_ow`, `crg_hw`, `crg`, `qcrg`) upgraded from `MPI_REAL`/`MPI_REAL4` to `MPI_REAL8`.
- **Tests (`test/q6/test_wp12_charge_precision.py`):** Verified `qprep` preserves 6-decimal `AMBER14sb` + Lipid21 `POP` charges in `10(f10.6,1x)` with total charge error `< 1e-12 e` (vs `> 5e-3 e` under legacy `f7.4` truncation), legacy `f7.4` `.top` files load cleanly in `qdyn`, and 2-rank `qdynp` (`MPI_REAL8` broadcasts) matches serial `qdyn` `<= 1e-12` at step 0 and `<= 1e-10` over 5 steps.

### WP-11: Exact Final-Step Binary Energy Output (`[intervals] energy_final`)
- **Engine (`src/q6/md.f90`):** Added `[intervals] energy_final` (`logical`, default `.false.`, broadcast via `MPI_Bcast` in `init_nodes`). When `energy_final on`, `[files] energy` and unit `11` (`md.en`, plus `.boresch`/`.fhe` if active) remain valid even with `energy 0`, and `md_run` writes the exact post-loop `final.re` energy record (`call put_ene(11, EQ, OFFD)`) right after the final `make_pair_lists` + `pot_energy` evaluation.
- **Tests (`test/q6/test_wp11_energy_final.py`):** Verified `[intervals] energy_final on` (both with `energy 5` and `energy 0`, serial `qdyn` and 2-rank `qdynp`) writes the exact final-step `.en` record matching a 0-step `stepsize=0.0` probe on `final.re` to `<= 1e-12` across all `EN_FIELDS`.

### WP-09e: `[MD]` LINCS Parameters, Failure Diagnostics, Tolerance Guard & HMR 4.0 amu Floor
- **LINCS configurability & MPI (`src/q6/md.f90`, `src/q6/lincs.f90`, `src/q6/lincs_mpi.f90`):** Exposed `[MD] lincs_order` (`8`), `lincs_iter` (`2`), `lincs_max_iter` (`8`, defaulting to `max(8, lincs_iter)` if omitted), and `lincs_tol` (`1.0d-6`), validated and broadcast via `MPI_Bcast` in `init_nodes`, and wired into `init_lincs` -> `setup_lincs` (`lincs_mpi.f90::setup_lincs_mpi` already propagates these via `root_data`).
- **Diagnostics & tolerance guard (`src/q6/md.f90`, `src/q6/lincs.f90`):** Added `lincs_constraint_atoms` and `format_lincs_failure` (`Initial LINCS projection failed`, `LINCS failed for constraint`, `MPI LINCS failed at constraint`) printing offending `(atoms ia [type res:id] - ja [type res:id])`, and updated the post-step abort guard to `if (lincs_error > max(1.0d-4, lincs_tol))`.
- **HMR heavy-atom floor (`src/q6/hmr.f90`):** Raised minimum surviving heavy-atom mass from `1.0_8` to `4.0_8` amu (keeping `-CH3` at `5.96 amu` and `-NH3+` at `7.96 amu` intact for `hmr_mass=3.024`).
- **Tests (`test/q6/test_wp09e_lincs_keys.py`):** Verified defaults, explicit overrides, 2-rank MPI parity, `LINCS failed` atom/residue diagnostics, `max(1e-4, lincs_tol)` guard, and `4.0 amu` HMR floor (`hmr_mass=3.024` vs `4.0`).

### 2026-12-01 Physics & Performance Audit Follow-ups (WP-A1, WP-A4, WP-A6)
- **WP-A1 — LRF + Verlet Partition Consistency (`F1`), General-Solvent Guard (`F5`), & Mask Speedup (`PERF-A`) (`src/q6/md.f90`, `test/q6/test_audit_f1_f5_verlet.py`):**
  - **F1 (Option A):** Under `use_LRF`, direct pairlists in all 5 spherical LRF builders (`nbpplis2_lrf`, `nbpplist_lrf`, `nbpwlis2_lrf`, `nbpwlist_lrf`, `nbwwlist_lrf`) are now built at true `R_c` (`Rcpp`/`Rcpw`/`Rcww`, aligned with `iuse_switch_atom`) and frozen between rebuilds, skipping per-step `build_verlet_grp_index`/`update_verlet_cgp_masks` and setting `use_verlet_mask`/`use_rcut`/`apply_rcut` to `.false.`. Eliminates dropped/double-counted boundary charge-group interactions between rebuilds (`0.0000` diff vs. `verlet_skin=0` before displacement-triggered early rebuilds; `ala_wat25` 200-step NVE `max|dE|` reduced `128.97 -> 114.72 kcal/mol`; `lrf=off` behavior unchanged).
  - **F5:** Guarded `verlet_skin > 0 .and. .not. use_PBC .and. natom > nat_solute .and. solvent_type == SOLVENT_GENERAL` in `topology` with `die('verlet_skin > 0 requires 3-site solvent (SPC/3ATOM)')`.
  - **PERF-A:** Parallelized non-LRF `update_verlet_cgp_masks` with `!$omp parallel do schedule(dynamic, 64)` over disjoint `pp_grp`/`pw_grp` mask slices plus a conservative bounding-sphere fast-path (`bound_eps = 1.0e-7_8`) for `iuse_switch_atom == 0` (byte-identical `final.re` for `OMP=4` vs. `OMP=1`).
  - **Measured timing (`COMP=gcc_native OMP=1`, macOS arm64):**
    - T4L protein leg (7,072 atoms, `switch_atom=0`, AMBER14sb, 300 steps): PERF-A (`lrf=off, skin=1.5, non_bond=25`) `OMP=4` `7.277 -> 6.606 ms/step` (`-9.2%`), `OMP=8` `6.280 -> 5.621 ms/step` (`-10.5%`); F1 LRF mask-skip bonus (`lrf=on, skin=1.5, non_bond=12`) `OMP=1` `19.242 -> 14.755 ms/step` (`-23.3%`), `OMP=4` `10.305 -> 8.197 ms/step` (`-20.5%`), `OMP=8` `9.012 -> 6.894 ms/step` (`-23.5%`).
    - `ala_wat25` (6,314 atoms, `switch_atom=1`, 500 steps): PERF-A (`lrf=off, skin=1.5`) `OMP=4` `3.115 -> 2.885 ms/step` (`-7.4%`), `OMP=8` `3.022 -> 2.799 ms/step` (`-7.4%`).
    - T4L water leg (25 Å sphere, AMBER14sb, 500 steps): F1 LRF mask-skip bonus (`lrf=on, skin=1.5, non_bond=12`) `OMP=1` `10.152 -> 9.211 ms/step` (`-9.3%`), `OMP=4` `3.671 -> 3.358 ms/step` (`-8.5%`).
- **WP-A4 — Per-Heavy-Atom Uniform 4.0 amu HMR Floor (`F4`) (`src/q6/hmr.f90`, `test/q6/test_audit_f4_hmr.py`):** Refactored `apply_hmr` into a three-pass per-heavy-atom algorithm so capped groups (e.g., `-CH3` at `hmr_mass=4.0`) repartition all bonded H atoms uniformly (`C = 4.0000 amu`, all 3 H bitwise-identical `3.6780..3.6783 amu`, total mass conserved to `<= 1e-12`) and log capped heavy-atom/bond counts and effective H mass. Uncapped systems at `hmr_mass=3.024` remain bitwise-identical (`0` diffs in 64-bit `hmr_atom_mass` and 32-bit `winv`) to `fe64c831`.
- **WP-A6 — `nb_precision double` Cost Documentation (`PERF-B`) & Fast Direct SFC Solver (`PERF-C`):** Cross-referenced WP-01 step 3b `double` vs. `mixed` ms/step measurements next to the Section 4 speedup table above, and accelerated `analysis_qc.solve_cycle_closure_sfc` via single-factorization pinned weighted Laplacian solve (`_sfc_direct_solve`, `71.8x` speedup on a 100-node network with `<= 1.6e-9` parity vs. reference `"sweep"` mode).
