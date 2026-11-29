# RFC: Q6 / Qgpu Upstream Architecture & Performance Roadmap

**Status:** Active Engineering Roadmap (`mdcubed/Q` `ucph` branch & `qusers/Q` `dev` upstream candidates)  
**Scope:** Post-ABFE & Q6 CPU-opt evolution of the Fortran engine (`src/q6`), CUDA engine (`src/core` / `Qgpu`), Python free-energy pipelines (`src/QligFEP`), Q-FEP GUI, build/CI infrastructure, and Spherical Boundary Conditions (SBC) physics.  
**Companion Documents:** [`docs/physics_and_implementation.md`](physics_and_implementation.md) · [`docs/q6_cpu_optimization.md`](q6_cpu_optimization.md)

---

## 1. Prioritized P0 / P1 / P2 Engine & Workflow Improvements

The Q6 CPU optimization suite (`hmr.f90`, `nb_fast.f90`, `cell_list.f90`), ABFE engine (`boresch.f90`, `qsoftcore.f90`, `boundary_corrections.f90`, `neq_abfe.f90`), upstream `dev` features (sparse `lincs.f90`, `settle.f90`, FIRE minimization, `excluded_thermostat`), and `3.0 fs` HMR presets are now unified on `ucph` (`8c7517b5`, `36` audit fixes landed). The following prioritized backlog tracks the remaining deferred findings and next high-ROI engineering upgrades:

### P0 — High-Impact Core Performance & Timestep Unlocks

- **P0.1 Extend `nb_fast.f90` SIMD / Mixed-Precision Kernels to `VDW_ARITHMETIC` (`AUD-006`)**  
  Currently `nonbond_pp_fast`, `nonbond_pw_fast`, and `nonbond_ww_spc_fast` dispatch only inside `case(VDW_GEOMETRIC)` (`OPLS`), while `AMBER14sb` / `Lipid21` / `OpenFF` (`case(VDW_ARITHMETIC)`, Lorentz–Berthelot rule 2) run legacy scalar FP64 `nonbon2_{pp,pw,ww}`.  
  - *Design:* Precompute combined $(A_{ij}, B_{ij})$ inside SoA pair buffers (`pp_a`, `pp_b`, `pw_a`, `pw_b`, CSR `ww_*`) during `make_pair_lists` using rule-2 combining, letting `nonbond_{pp,pw,ww_spc}_fast` execute identically across both geometric and arithmetic force fields (unlocking `nb_fast` speedups and `mixed` precision on `AMBER14sb` membrane/protein spheres).

- **P0.2 Unlock `4.0 fs` HMR via Configurable `[MD]` LINCS Controls (`AUD-040`)**  
  `4.0 fs` HMR (`hmr_mass = 3.024`) hits `LINCS failed` in `eq5` on protein/membrane systems (`4/4` failures) because `init_lincs` (`src/q6/md.f90:3314`) hardcodes `accuracy_tolerance = 1.0d-6` and standard setups leave heavy–heavy solute bonds unconstrained (`constrain_solute off`).  
  - *Design:* Expose `[MD] lincs_tol` (default preserving `1.0d-6` or opt-in `1.0d-4`), `lincs_order` (default `8` / `4`), `lincs_iter` (default `2`), and optional `constrain_solute` / angle-constraint tuning with NVE energy-conservation gates on membrane and water-sphere ABFE benchmarks before promoting `4.0 fs` as production default over validated `3.0 fs` (`hmr_mass = 2.5`).

- **P0.3 Unify `verlet_skin` Across Q-Atom, PBC, and Atom-Cutoff LRF Builders (`AUD-009`)**  
  `verlet_check_rebuild` dynamically guards classical spherical builds when `verlet_skin > 0.0_8`, but Q-atom builders (`nbqplist*`, `nbqwlist*`), PBC `*_box` builders, and atom-cutoff LRF lists still rely on fixed `non_bond` intervals.  
  - *Design:* Propagate uniform buffered cutoffs `(rcut + verlet_skin)^2` and unified rebuild flags across `PP`/`PW`/`WW`/`QQ`/`QP`/`QW` (SBC and PBC) so `verlet_skin > 0.0` safely eliminates fixed-stride neighbor-list misses without special-casing `0.0`.

### P1 — Alchemical Generality, Driver Integration, GPU Parity & Tooling

- **P1.1 Fix `QresFEP` `AMBER14sb` `CA`/`HA` Charge Interpolation Under Nonlinear Softcore (`AUD-014`)**  
  In `AMBER14sb`, per-residue backbone `CA`/`HA` partial charges change across mutations while `QresFEP` forbids dummy `DUM` types on shared backbone atoms (`src/QligFEP/qresfep.py`).  
  - *Design:* Wire `perstate_born_correction` support into `QresFEP` setups and reconcile backbone `CA`/`HA` charge-interpolation schedules cleanly under nonlinear `beutler`/`gapsys` softcore (including charge-changing residue mutations).

- **P1.2 Audit & Reconcile `QligFEP` Dummy-State `[softcore]` Offset Behavior**  
  Verify and document edge-by-edge whether dummy states use real-state LJ references vs. zero-LJ dummy parameters consistently across `standard` (max-potential linear offset) and nonlinear `beutler`/`gapsys` softcores in `QligFEP`.

- **P1.3 Unified 1-Command `qabfe_setup` Pipeline & `qfep_workflow` Integration**  
  Unify protein/membrane preparation, ligand parameterization (`openff2Q`/`qparams`), anchor generation, `qabfe` setup, SLURM array submission, and `qabfe_analyze` into a single resumable project driver compatible with `qfep_workflow` manifest conventions.

- **P1.4 `Qgpu` ABFE Parity, Small-Sphere GPU Utilization, Unified Python API & Binary I/O**  
  1. **Port ABFE & HMR features to `src/core` (`Qgpu`):** Bring Boresch restraints, Beutler/Gapsys softcore, `perstate_born_correction`, and HMR to `Qgpu` with shared golden-reference parity tests against `src/q6` (`< 1e-6` kcal/mol step-0 FP64 agreement) and a single validated input keyword schema.  
  2. **Solve Small-Sphere GPU Utilization (`2,000–15,000` atoms):**
     - *Immediate:* NVIDIA MPS packing (8–32 $\lambda$-windows/replicas concurrently per GPU).  
     - *Near-Term:* CUDA Graphs (`cudaGraphExec_t`) per pairlist rebuild interval to eliminate 30–60% host kernel-launch overhead on small droplets.  
     - *Medium-Term:* Batched multi-replica GPU kernels (`gridDim.z = B`) enabling zero-copy GPU HREX.  
  3. **Unified C-ABI & Python API (`persistent-qdyn` + `qgpu_support_python_api`):** Converge CPU (`iso_c_binding`) and GPU behind one Python engine protocol (`step(n)`, `get_energies()`, `get_positions()`, `set_lambda(...)`, `apply_restraints(...)`).  
  4. **CMake Build System, Automated CI & Binary I/O:** Add a top-level `CMakeLists.txt` (keeping `src/q6/makefile`), GitHub Actions CI (`test-settle`, `test-lincs`, `test-lincs-mpi`, `pytest`), and optional compressed `.xtc` / HDF5 trajectory & energy writers alongside legacy `.dcd`/`.en`.

### P2 — Next-Horizon SBC Physics & Q-FEP GUI Tier 3

1. **Adaptive Sphere Radius $R(\lambda)$:** Allow mobile solvent-shell boundaries to adapt smoothly to bulky ligands/conformational rearrangements with exact boundary energy accounting.
2. **Binding-Pocket GCMC:** Couple Grand Canonical Monte Carlo water insertion/deletion moves inside SBC droplets to resolve buried-water displacement thermodynamics.
3. **ML/MM on Q-Atoms:** Couple neural-network potentials (ANI/MACE/AIMNet2) on Q-atoms via the C-ABI/Python hook while retaining SIMD/GPU classical treatment for protein and water sphere.
4. **Q-FEP GUI Tier 3 Extensions:** Add live SLURM queue telemetry (`squeue`/`sacct` polling), automated convergence alert rules, and interactive batch campaign dashboards inside `QligFEP.gui`.
