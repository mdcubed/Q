# Q6 & FEP Physics, Numerical Architecture, and Implementation Reference

**Scope:** Unified `mdcubed/Q` `ucph` engine (`src/q6`, synced with `qusers/Q` `dev` `74f4739c` + `perf/q6-cpu-opt` + `feat/qabfe`) and Python free-energy workflows (`src/QligFEP`, `QligFEP`, `QresFEP`, `QABFE`).  
**Companion Documents:** [`docs/q6_cpu_optimization.md`](q6_cpu_optimization.md) · [`docs/q6_roadmap_rfc.md`](q6_roadmap_rfc.md) · [`docs/q6_cpu_opt_changelog_for_devs.md`](q6_cpu_opt_changelog_for_devs.md)

---

## 1. Spherical Boundary Conditions (SBC) & Excluded-Atom Thermostat

### 1.1 Droplet Model, Restraint Shells, and Outer Neutralization
Q's flagship free-energy geometry uses **Spherical Boundary Conditions (SBC)** centered on the binding pocket or solute rather than a periodic box:

- **Mobile interior (`0 <= r < rexcl_i`) & solvent boundary (`SCAAS`):** Water molecules inside the simulation sphere (`sphere_radius`, typically `25.0 Å`) are confined by radial half-harmonic boundary restraints and rotational dipole-polarization restraints (`polarization_force 20.0`, `watpol`) mimicking bulk dielectric reaction at the vacuum interface without periodic-image artifacts.
- **Restrained outer shell & excluded region (`r > rexcl_o`):** Atoms beyond the exclusion radius are excluded from the nonbonded cutoff spheres around the mobile region (`nat_pro - nexats` active vs. excluded atoms) and held under strong positional restraints (`rexcl_i .. rexcl_o`).
- **Outer `3 Å` ionizable neutralization rule:** In standard Q protein sphere protocols (`QligFEP`, `QresFEP`, `QABFE`), titratable residues lying within the outer shell (`r >= radius - neutralization_offset`, typically `22.0 Å` for a `25.0 Å` sphere) are assigned neutral protonation states (`ASH`/`GLH`/`LYN`/`HID`/`HIE`) rather than unscreened formal charges near the boundary, preventing boundary charge artifacts and unphysical ion drift.

### 1.2 Excluded-Atom Thermostat (`excluded_thermostat`) & Temperature Groups
Upstream commits `b746b594` and `344d17cc` (integrated into `ucph`) fixed a subtle heating bug in SBC runs where restrained excluded atoms were coupled to the mobile free-atom Berendsen scale factor:

- **`[MD] thermostat`** (`src/q6/md.f90`): accepts `'berendsen'` (default, preserving legacy behavior) or `'csvr'` (Bussi–Donadio–Parrinello 2007 canonical stochastic velocity rescaling with a dedicated `random_seed`-seeded deterministic PRNG stream and exact per-group $\chi^2(N_{\text{dof}})$ sampling).
- **`[MD] excluded_thermostat`** (`src/q6/md.f90`): accepts `'separate'`, `'none'`, or `'legacy'`.
  - `'separate'` (default for `thermostat csvr`, PBC, or `thermostat berendsen` with `stepsize <= 2.0 fs`): partitions temperatures into mobile `T_free` (via `Ndegfree`), total `T_tot` (via `Ndegf`), and an independent excluded-atom bath `T_excl` (over `Ndegf - Ndegfree` degrees of freedom) with its own scaling factor `Tscale_excl`, eliminating artificial overheating of restrained outer-shell atoms.
  - `'none'` (default for `thermostat berendsen` in spherical boundary with `stepsize > 2.0 fs`): leaves excluded atoms unscaled (symplectic integration under positional restraints) to prevent discrete-time 1-step-lagged Berendsen parametric resonance (`omega * dt > pi / 4`) on non-collisional high-frequency excluded modes such as aromatic rings under HMR; setting `excluded_thermostat separate` explicitly under Berendsen at `stepsize > 2.0 fs` is still honored with a warning. Under `thermostat csvr`, velocities are rescaled without 1-step lag so `'separate'` remains safe at `stepsize > 2.0 fs`.
  - Bonded interactions involving excluded atoms remain evaluated (`344d17cc`) so excluded-shell restraints and local internal geometry remain physically consistent while mobile solute/solvent baths remain decoupled (`T_solute`, `T_solvent`, or combined `T_free`).

---

## 2. Nonbonded Engine, LRF & Precision Model (`nb_fast.f90`, `cell_list.f90`, `md.f90`)

### 2.1 Interaction Decomposition & Pairwise Evaluation
`pot_energy_nonbonds` (`src/q6/md.f90`) decomposes classical and alchemical nonbonded forces into six distinct pair classes:

| Class | Meaning | Vectorized Path (`VDW_GEOMETRIC`) | Scalar Fallback / `VDW_ARITHMETIC` |
|---|---|---|---|
| `PP` | Classical solute–solute | `nonbond_pp_fast` (SoA) | `nonbond_pp` / `nonbon2_pp` |
| `PW` | Classical solute–solvent | `nonbond_pw_fast` (SoA) | `nonbond_pw` / `nonbon2_pw` |
| `WW` | Solvent–solvent (SPC/TIP3P) | `nonbond_ww_spc_fast` (CSR) | `nonbond_ww_spc` / `nonbon2_ww` |
| `QQ` | Q-atom–Q-atom | *Always strictly FP64* | `nonbond_qq` / `nonbond_qq_lib_charges` |
| `QP` | Q-atom–classical solute | *Always strictly FP64* | `nonbond_qp*` / `nonbon2_qp` (softcore) |
| `QW` | Q-atom–solvent water | *Always strictly FP64* | `nonbond_qw_*` / `nonbon2_qw_softcore` |

### 2.2 SoA / CSR Buffers & Chunked SIMD (`nb_fast.f90`)
Written in standard Fortran 90/2003 with zero assembly or intrinsics (`NB_CHUNK = 64`):

- **SoA pair tables (`PP` & `PW`):** Pair indices and pre-combined interaction constants (`pp_i/j/a/b/q`, `pw_i/j/a/b/q` and FP32 mirrors `*_sp`) are materialized into contiguous flat arrays during `make_pair_lists`.
- **CSR water–water topology (`WW`):** Replaces legacy sentinel-encoded `nbww` loops with compressed sparse row bounds (`ww_start`, `ww_end`, `ww_j`) and precomputed `SPC`/`TIP3P` oxygen LJ (`ww_A_OO`, `ww_B_OO`) and charge products (`ww_qOO`, `ww_qOH`, `ww_qHH`), removing branch mispredictions and enabling 64-wide SIMD vectorization across AVX2, AVX-512, and ARM NEON/SVE.
- **Energy reduction skip (`do_calc_energy`):** On dynamics steps where energies are not written (`do_calc_energy = .false.`), inner SIMD loops skip scalar potential-energy reductions. An explicit guard (`md.f90`) keeps `do_calc_energy = .true.` whenever foreign Hamiltonian `.fhe` output or NEQ `.work` evaluation requires exact potential energies (verified by Gate A1).
- **Thread-local OpenMP (`OMP=1`):** Parallelizes pair chunks with private force arrays `d_omp(3*natom, nthreads)` to eliminate atomic contention.

### 2.3 $O(N)$ Linked-Cell Pairlists & Symmetric 20-Component LRF (`cell_list.f90`)
- **`cell_grid_t`:** Replaces $O(N^2)$ pairlist scanning in `make_pair_lists` with a 3D spatial hash (`MAX_CELLS_PER_DIM = 128`) and cell-ordered packed coordinates (`px`, `py`, `pz`, `pidx`) guaranteeing exact 27-neighbor cell completeness.
- **`lrf_sym_t` (Symmetric FP64 LRF Tensor Accumulator):** Long-range electrostatic interactions beyond the charge-group cutoff use a 3rd-order Local Reaction Field (LRF) Taylor expansion. Because the 2nd- and 3rd-order derivative tensors ($\phi_2[3\times 3]$, $\phi_3[3\times 3\times 3]$) are symmetric under index permutation, `lrf_sym_t` accumulates only the **20 unique independent components** in FP64 ($\phi_0$, $\phi_1[3]$, $\phi_2[6]$, $\phi_3[10]$ inside `sym(20, ncgp)`) over a contiguous SoA active-water cache (`wx1..wq3`), then unpacks them into the 40-element `lrf_type` record (`lrf_unpack_add`).
- **`[MD] lrf_mts` & `lrf_taylor_fast`:** `lrf_taylor_fast` evaluates forces over a packed list of active charge-group atoms; `[MD] lrf_mts` (default `1`) allows multiple-time-step reuse of cached LRF forces (`d_lrf_cache`) and energy (`E_lrf_cached`) between full LRF updates.

### 2.4 Precision Model, `VDW_GEOMETRIC` vs. `VDW_ARITHMETIC`, and `verlet_skin`
- **`[MD] nb_precision` (`double` default vs. `mixed` opt-in):** When `fast_nonbond = on` (default) under either `VDW_GEOMETRIC` (`OPLS`) or `VDW_ARITHMETIC` (`AMBER14sb`/`Lipid21`/`OpenFF`), `nb_precision double` (the unconditional engine and template default since WP-01) executes in FP64 (`real(8)`) arithmetic (using Q6's FP32-stored atomic charges `crg` and inverse masses `winv`), matching legacy FP64-arithmetic kernels to `< 1e-9 kcal/mol`; opt-in `nb_precision mixed` evaluates `PP`/`PW`/`WW` pair distances/forces in FP32 (`real(sp)`) with FP64 energy/force accumulation (`<= 0.02 kcal/mol` step-0 agreement). On high-FP64-throughput CPUs (AVX-512 Sapphire Rapids), `double` is often as fast as or faster than `mixed` while retaining FP64 arithmetic parity.
- **Q-atom FP64 arithmetic invariant:** All alchemical routines (`nonbond_qq*`, `nonbond_qp*`, `nonbond_qw*`, `nonbon2_qp`, `nonbon2_qw_softcore`) execute exclusively in FP64 (`real(8)`) arithmetic (with FP32-stored topology charges `crg` / `qcrg` and inverse masses `winv`) regardless of `fast_nonbond` or `nb_precision`.
- **`VDW_ARITHMETIC` (`AMBER14sb`) dispatch (`PERF-2` / WP-01):** In `pot_energy_nonbonds` (`src/q6/md.f90`), `PERF-2` (`39092251`) extended `nb_fast` dispatch (`nonbond_pp_fast`, `nonbond_pw_fast`, `nonbond_ww_spc_fast` for `SOLVENT_SPC`) to `case(VDW_ARITHMETIC)` alongside `cell_list` pairlist building and `lrf_taylor_fast` (`eval_lrf_taylor`). Because `nb_precision mixed` now affects `PP`/`PW`/`WW` on `VDW_ARITHMETIC` too (unlike Gate A3-short, which predated `PERF-2`), WP-01 restored `nb_precision = 'double'` (`nb_mixed_precision = .false.`) as the engine and template default for all force fields (`mixed` is opt-in only). Legacy `OPLS` inputs without `nb_precision` require explicit `nb_precision mixed` to reproduce pre-WP-01 `mixed` runs.
- **`[MD] verlet_skin = 0.0` guidance (`AUD-009`, deferred P0 item):** `verlet_check_rebuild` dynamically checks displacement only on classical spherical builders; `nbqp`/`nbqw`, PBC builders, and atom-cutoff LRF lists still rebuild on the `non_bond` stride (`NBcycle`). Production FEP/ABFE runs should keep **`verlet_skin = 0.0`** (pairing `non_bond = 16` with `3 fs` HMR rather than `25` at `2 fs`).

---

## 3. Constraints, Minimization & Hydrogen Mass Repartitioning (HMR)

### 3.1 Sparse LINCS, Analytical SETTLE, FIRE, and Constraint Keys
- **Analytical SETTLE (`src/q6/settle.f90`):** Exact closed-form Miyamoto–Kollman (1992) rigid-body constraint solver for 3-site `HOH` waters (`setup_settle`, `settle_positions`), preserving unconstrained center of mass and detecting geometric failure cleanly without `NaN` propagation.
- **Sparse LINCS (`src/q6/lincs.f90`, `src/q6/lincs_mpi.f90`):** Hess et al. (1997) bond constraint solver storing the constraint coupling graph in $O(K + C)$ sparse CSR structure and inverting via a truncated Neumann series plus rotational projection correction (`expansion_order = 8`, `rotation_iterations = 2`, `accuracy_tolerance = 1.0d-6`, `maximum_rotation_iterations = 8` in `init_lincs`, `md.f90` L3313–3314).
- **Solver-neutral `[MD]` keys (`md.f90` L3843+):** `constrain_solvent`, `constrain_solute`, and `constrain_hydrogens` paired with `constraint_algorithm` (`SETTLE`/`LINCS`/`SHAKE`); legacy `shake_*` keys remain supported aliases preserving legacy defaults.
- **FIRE minimizer (`src/q6/md.f90`, CLI `--minimize`):** Bitzek et al. (2006) Fast Inertial Relaxation Engine (`min_method = MIN_FIRE`, default when `minimize on`) with temporary hydrogen-bond constraint hardening (`fire_constrain_hydrogens`) so polar hydrogens lacking LJ cores (`HW`, `HO`, crystallographic waters) cannot walk into bare acceptor Coulomb wells during minimization before handing back the user's MD constraint set.

### 3.2 HMR Statistical Mechanics & Kernel Rules (`src/q6/hmr.f90`)
- **Free-energy invariance:** In canonical classical statistical mechanics at temperature $T$, the Helmholtz free energy separates cleanly into configurational ($Z_r(\lambda)$) and kinetic ($Z_p(\{m_i\})$) partition integrals:
  $$F(\lambda) = -k_B T \ln Z_r(\lambda) - k_B T \ln Z_p(\{m_i\})$$
  Because repartitioning masses within molecules leaves the potential energy surface $U(\mathbf{r}; \lambda)$ unchanged and the kinetic term cancels identically across thermodynamic cycle endpoints/legs at fixed $T$, equilibrium $\Delta G$ and $\Delta\Delta G$ are **rigorously invariant** to HMR.
- **Implementation invariants (`apply_hmr` in `src/q6/hmr.f90`):**
  1. **Mass conservation:** Each solute hydrogen ($m_0 < 2.0\text{ amu}$, or $< 3.0\text{ amu}$ bonded to heavy atom $\ge 8.0\text{ amu}$ when `hmr_qatoms` is enabled) is raised to `hmr_mass`, subtracting $\Delta m = \text{hmr\_mass} - m_0$ from its bonded heavy atom so `total_mass_before == total_mass_after` across `1:nat_solute`.
  2. **Heavy-atom floor:** Skips any bond where reducing the heavy atom would drop its mass below `1.0` amu (`hmr_atom_mass(iheavy) - delta_m < 1.0_8`), and skips zero-mass `DUM` atoms.
  3. **Water exclusion:** Skips solvent waters (`ia > nat_solute .or. ja > nat_solute`), which remain rigid under analytical SETTLE.
  4. **Opt-in Q-atom HMR (`hmr_qatoms`):** Default `.false.` (`off`) in Q6 so standalone users keep Q-atoms untouched; when `hmr_qatoms on` (set automatically by `3fs`/`4fs` `QligFEP`/`QresFEP`/`QABFE` presets), repartitions non-redefined Q-atom H-bonds (`is_redefined_qbond` skips `[bonds]` overrides `qbnd` that change connectivity across alchemical states).
  5. Exact FP64 `hmr_atom_mass` is propagated into `maxwell`, solute temperature calculation, and `stop_cm_translation`.

### 3.3 Empirical `3.0 fs` vs. `4.0 fs` Stability Boundary (`AUD-040`)
- **Why `4.0 fs` failed in protein/membrane validation (4 fs HMR smoke tests):** At `stepsize = 4.0 fs` with `hmr_mass = 3.024`, diagnostic runs hit `LINCS failed` in `eq5` (`4/4` failures across water-sphere and 5-HT2A membrane complex benchmarks). Root causes:
  1. `init_lincs` (`md.f90:3314`) hardcodes a tight tolerance **`accuracy_tolerance = 1.0d-6`** (2 orders of magnitude tighter than GROMACS default `1e-4`), which frequently fails rotational convergence on large `4.0 fs` steps.
  2. Standard Q protocols set `constrain_hydrogens on` + **`constrain_solute off`**, leaving heavy–heavy ring/aliphatic vibrations unconstrained near the `~10 fs` Verlet Nyquist stability threshold when using a `4.0 fs` step, whereas `eq1..eq4` must also ramp smoothly (`0.1 / 1.0 / 2.0 / 2.0 fs`) before jumping to `eq5`.
- **Validated `3.0 fs` HMR production preset:** Using **`--timestep 3fs`** (`stepsize = 3.0 fs`, **`hmr_mass = 2.5`**, **`hmr_qatoms on`**, `fast_nonbond on`, `nb_precision double`, `non_bond = 16`, and `eq1..eq4` ramping `0.1 / 1.0 / 2.0 / 2.0 fs` before `eq5 = 3.0 fs`) eliminates all LINCS failures (`6/6` smoke tests passed across T4L-benzene water, water-sphere ABFE, 5-HT2A membrane complex, Tyk2 RBFE, and T4L mutation benchmarks) while delivering **`4.39–10.68 ns/day`** single-core throughput.

---

## 4. Alchemical Protocols & Estimators (`QligFEP`, `QresFEP`, `QABFE`)

### 4.1 `QligFEP` (Dual-Topology RBFE & NEQ²)
- **Windowed Equilibrium RBFE:** Runs dual-topology ligand transformations in `1.water` and `2.protein` spheres using `qfep` BAR, Overlap Sampling (OS), and Zwanzig estimators (`read_qfep_profiles`). Supports `--production` (compressing disk output to `energies.csv` + `qfep.out`) and full machine-readable provenance stamping (`src/QligFEP/provenance.py`). Graph analysis (`analysis_qc.py`, `Q-FEP GUI`) evaluates Cycle-Closure Errors (CCE) and Weighted Least Squares / MLE node free energies ($\Delta G_{\text{MLE}}$).
- **NEQ² Switching (`--neq`, `analyze_neq.py`):** Evaluates bidirectional forward (`neq_1_*.log`) and reverse (`neq_0_*.log`) nonequilibrium work $W$, solving Crooks / BAR free energies (`bar_delta_f`) alongside KDE phase-space work overlap (`work_overlap`, target overlap `>= 0.3`; note `QABFE` NEQ also tracks Hahn & Then (2009) asymmetry $A$ and $O$ with `0.15` default alert floor).

### 4.2 `QresFEP` (Two-Stage Residue Mutation FEP & `AMBER14sb` Caveat)
- **Stage Decomposition:** Mutates protein side chains in `holo`/`apo`/`tripeptide` (`A/G/X/Z` flanked) via two sequential stages (`FEP1`, `FEP2`): decoupling wild-type charges (`FEP1`) then mutating vdW/dummy parameters and recharging mutant side chains (`FEP2`). For mutations starting from glycine (`from_gly`), stages execute in swapped direction (`reverse_direction = True` in `analyze_resfep.py` `_stage_direction`, as in `start="0.5"` split protocols).
- **Cofactor support:** Co-parameterized cofactors/ligands retain `[charge_groups]` definitions under `switch_atoms on`.
- **`AMBER14sb` `CA`/`HA` Softcore Caveat (`AUD-014`):** In `AMBER14sb`, backbone `CA`/`HA` partial charges vary per residue (unlike `OPLSAAM` where only glycine `CA` differs). Because `QresFEP` freezes backbone atom types (`DUM` forbidden on shared `CA`), `AMBER14sb` mutations must run with `standard` softcore (`softcore_use_max_potential on`, default in `QresFEP`), and charge-changing mutations raise `MutationError` under nonlinear `beutler`/`gapsys` until `QresFEP` emits `perstate_born_correction` and separate backbone softcore handling (`src/QligFEP/qresfep.py` L1312–1370).

### 4.3 `QABFE` (Equilibrium & NEQ-TI Absolute Binding Free Energy)
- **Thermodynamic Cycle (`src/QligFEP/qabfe/restraint_math.py`):**
  $$\Delta G_{\text{bind}}^0 = \Delta G_{\text{decouple,solv}} - \Delta G_{\text{decouple,complex}} - \Delta G_{\text{restr,bound}} + \Delta G_{\text{restr,on,bulk}} + \Delta G_{\text{sym}} + \Delta G_{\text{charge}}$$
  where hydration free energy is $\Delta G_{\text{hyd}} = -\Delta G_{\text{decouple,solv}}$, $\Delta G_{\text{sym}} = -k_B T \ln(\sigma_{\text{lig}}/\sigma_{\text{bound}}) \le 0$, and the Boresch (2003) Eq. 14 standard-state release term ($V^0 = 1660.539\text{ Å}^3$) is:
  $$\Delta G_{\text{restr,on,bulk}} = -k_B T \ln\!\left[\frac{\pi r_0^2 \sin\theta_{A0} \sin\theta_{B0} (k_B T)^3}{V^0 \sqrt{K_r K_{\theta A} K_{\theta B} K_{\phi A} K_{\phi B} K_{\phi C}}}\right] > 0$$
  crosschecked against 1D numerical quadrature (`numerical_dg_restr`).
- **6-DOF Boresch Restraints (`src/q6/boresch.f90`, `src/QligFEP/qabfe/anchors.py`):**
  - Uses IUPAC right-handed dihedrals $\phi \in (-\pi, \pi]$ with Blondel–Karplus (1996) singularity-free analytical gradients (`eval_dihedral`) and collinearity guard (`COLLINEAR_TOL = 1e-12`).
  - Automatic anchor selection (`anchors.py`) enforces `min_sigma_collinear = 10.0 * sigma_theta` during selection, while trajectory/runtime diagnostics (`analysis.py`) flag `collinear_risk` whenever $\theta_A$ or $\theta_B$ approaches **$< 20^\circ$ or $> 160^\circ$**.
- **Softcore Pair Potentials (`src/q6/qsoftcore.f90`):**
  - **Beutler (1994):** $R_{\text{LJ}}^6 = \alpha_{\text{LJ}} \sigma^6 (1 - w)^2$, $R_C = \sqrt{\alpha_C}(1 - w)$, evaluated in `eval_beutler_lj` / `eval_beutler_coulomb`.
  - **Gapsys (2012):** Cubic-polynomial core-softened LJ/Coulomb around $R_{\text{LJ}} = \alpha_{\text{LJ}}\left(\frac{26}{7}\sigma^6 (1-w)\right)^{1/6}$ (`GAPSYS_ALPHA_LJ_DEFAULT = 0.85`), $R_Q = \alpha_Q (1 + \sigma_Q |q_i q_j|)(1-w)^{1/6}$ (`GAPSYS_ALPHA_Q_ANGSTROM_DEFAULT = 3.0 Å`, using bare elementary charges without $\sqrt{k_e}$ scaling), finite at exact overlap ($r = 0$, $E_{\text{LJ}} = 91 c_{12} R^{-12} - 28 c_6 R^{-6}$).
  - Exact target-$\lambda$ foreign Hamiltonian evaluation (`foreign_hamiltonian_mode = CORRECTION` default, `DIRECT` oracle, `VALIDATE`) supports MBAR/BAR across nonlinear softcores (`eval_nonlin_softcore` / `evaluate_foreign_correction_work`).
- **Charged-Ligand Corrections (`src/q6/boundary_corrections.f90`, `charge_correction.py`):**
  - **`coion` mode (recommended):** Co-alchemically neutralizes ligand charge inside the sphere using a counter-ion placed $\ge 10\text{ Å}$ from ligand/solute inside the sphere boundary (`select_coion_water` with OPLS or Joung–Cheatham TIP3P ion parameters).
  - **`pb` mode + `perstate_born_correction`:** Solves 3D APBS Poisson–Boltzmann (`pb`) reaction-field finite-size/net-charge corrections and evaluates exact analytical per-state Born self-energy inside `qdyn` ($E_{\text{Born}} = -c\, q_{\text{sphere}}^2$, $c = k_e(1 - 1/\varepsilon)/(2R)$ in `boundary_corrections.f90`), carried identically through foreign work and NEQ work sums (`md.f90` L1959–1962 requires `charge_correction off` when `perstate_born_correction on`).
- **Equilibrium Stage Scheduling (`src/QligFEP/qabfe/setup.py`):** Uses 7 restraint $\lambda$ windows (`0.0..1.0`), 11 linear electrostatic windows, and a **tail-dense 21-window vdW schedule** (`0.0, 0.1, ..., 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99, 1.0`), with cross-stage final-prod coordinate chaining (`prev_final_re`, fixed in `AUD-002`) so `2.elec` inherits `1.restr` equilibrated coordinates and `3.vdw` inherits `2.elec`.
- **NEQ-TI Switching (`src/q6/neq_abfe.f90`, `md.f90` L19681–19742, `qabfe/neq.py`):** Evaluates coupled or multi-channel piecewise-linear ramps (`restr`, `elec`, `vdw`). On each step $n$, `neq_abfe_step_work` evaluates $\Delta W_n = U_Q(\mathbf{x}_n, \lambda_{n+1}) - U_Q(\mathbf{x}_n, \lambda_n)$ with `neq_q_only_eval = .true.`, skipping lambda-independent `PP`/`PW`/`WW`/`LRF`, classical bonded, and SCAAS boundary terms for ~2× speedup with bit-identical discrete work. Forward (`reverse = .false.`) and reverse (`reverse = .true.`) protocols traverse $u$ and $1 - u$ symmetrically and write `# Q_NEQ_ABFE_WORK_V1` + `# FINAL_WORK`.

---

## 5. Performance Benchmarks, Portability & Audit Soundness

### 5.1 CPU Vectorization, HMR Speedups & Heterogeneous Portability (`AUD-039`, `AUD-041`)
- **Microbenchmark Speedups (`test/q6/bench_perf.py`, Xeon Gold 6442Y SPR vs. GCC 8.5.0 `-O3` baseline):**
  - `ala_wat` (1 fs -> 4 fs HMR): `2.44x` (`fast/double`, `80.63 ns/day`), `8.14x` (`fast/mixed + HMR 4 fs`, `269.38 ns/day`), up to **`10.89x`** (`OMP=8`, `360.75 ns/day`).
  - `test1/dc1` (2 fs -> 4 fs HMR): `1.69x` (`fast/double`, `33.97 ns/day`), `3.52x` (`fast/mixed + HMR 4 fs`, `70.77 ns/day`), up to **`3.88x`** (`OMP=8`, `77.89 ns/day`).
- **Validated `3.0 fs` HMR Production Throughput (`ILF_SERIAL` 1 core/window, portable `x86-64-v3` binary):**
  - `t4l_benzene_water`: **`10.68 ns/day`**
  - Water-sphere ABFE benchmark: **`10.01 ns/day`**
  - 5-HT2A/POPC membrane complex benchmark: **`6.85 ns/day`**
  - 5-HT2A/POPC membrane complex benchmark (co-scheduled): **`4.39 ns/day`**
- **Portable `COMP=ilfgrid_spr` ISA (`AUD-039`):** Because ILFGrid's `cpu_jobs` partition mixes AMD EPYC 7443 (Zen 3, AVX2 only) with Intel Xeon Gold 6442Y (Sapphire Rapids, AVX-512), `COMP=ilfgrid_spr` defaults to **`MARCH ?= x86-64-v3`**, **`MTUNE ?= generic`** (`0` AVX-512 `zmm` instructions per `objdump`, 0 `SIGILL` across all 3 node classes).
- **`ILF_SERIAL` vs. `ILF` Cluster Profiles (`settings.py`, `AUD-036`, `AUD-041`):** `ILF` launches 8 MPI ranks (`qdynp`) with `--cpus-per-task=2` (accounting for HT counting under `CR_CPU_MEMORY`), whereas **`ILF_SERIAL`** (`USE_MPI = False`) packs serial `qdyn` 1 task/window for embarrassingly parallel FEP/ABFE arrays. Both source `/etc/profile.d/2-modulepath.sh` before `/etc/profile.d/modules.sh` prior to `module purge`.

### 5.2 Numerical Parity Gates & Audit Summary (`AUD-001`–`AUD-041`)
| Verification Gate | System / Comparison | Measured Parity Result |
|---|---|---|
| **Constraint unit tests** | `test-settle` / `test-lincs` | **512/512** (`SETTLE`), **215/215** (`LINCS`) passed |
| **`test/q6/test_perf_opt.py`** | Double/mixed parity, 20 ps NVE, LRF + skin, excluded thermostat | **8/8** passed (`< 1e-9` step-0 double; `<= 0.02` step-0 mixed) |
| **Gate A1 (Eq)** | `fast_nonbond=on, double` vs. `off` (ABFE window) | `fhe_row1_max = 0.0`, `fhe_all_max = 9.30e-11`, `en_frame1_max = 0.0`, **`en_all_max = 1.51e-10`**, `boresch_max = 1.00e-10` kcal/mol |
| **Gate A1 (NEQ)** | `fast_nonbond=on, double` vs. `off` (NEQ switch `.work`) | `step50_abs_dw = 8.34e-12`, **`final_abs_dw = 6.35e-09` kcal/mol** |
| **Gate A3-short** | `+1` 5-HT2A POPC (`AMBER14sb`, 500 steps) | `fast_double` vs. `ref_off`: **`.en = 5.83e-09`**, `.en.fhe = 2.87e-09` kcal/mol; `mixed == double` bitwise *(predates `PERF-2`, before `VDW_ARITHMETIC` was wired to `nb_fast`)* |
| **Gate A4 (Membrane LRF)** | Complete 5-HT2A/POPC membrane complex step-0 LRF energy | **`\|dE_LRF\| = 0.00`** (`LRF = 57.82 vs 57.82`, `ΔSUM = 0.00`) |
| **Code & Workflow Audit** | `AUD-001`–`AUD-041` (`b2fa28fa..8c7517b5`) | **36 Fixed** (`4` P0, `18` P1, `11` P2, `3` P3), **5 Verified/Deferred** (`AUD-006`, `009`, `014`, `023`, `033`), **0 Dismissed** |
