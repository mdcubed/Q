# RFC: Q6 / Qgpu Upstream Architecture & Performance Roadmap

**Status:** Draft RFC for `qusers/Q` (`dev` branch) maintainers  
**Scope:** Post-ABFE-merge evolution of the Fortran engine (`src/q6`), CUDA engine (`src/core` / `Qgpu`), Python bindings, build/CI infrastructure, and Spherical Boundary Conditions (SBC) physics.

---

## 1. ABFE Feature Parity Across `src/q6` and `src/core` (`Qgpu`)

The Q6 CPU optimization work (`hmr.f90`, `nb_fast.f90`, `cell_list.f90`) and Absolute Binding Free Energy (ABFE) extensions (Boresch orientational restraints, softcore VdW/electrostatics, boundary corrections, non-equilibrium ABFE switching) currently live on separate Fortran paths, while `src/core` (`Qgpu`) lacks full ABFE parity.

### Proposed Milestones
1. **Unify CPU optimizations + ABFE in `src/q6`:** Merge `perf/q6-cpu-opt` and `feat/qabfe` cleanly (conflicts are confined to additive `makefile` dependencies and 7 localized dispatch/deallocation/input hunks in `md.f90`), ensuring `fast_nonbond` and `hmr_mass` interoperate with Boresch restraints, softcore pairs, and NEQ-ABFE while keeping all Q-atom interactions strictly FP64.
2. **Bring `src/core` (`Qgpu`) to ABFE parity:** Port Boresch restraints, softcore potentials, boundary corrections, and HMR support into `src/core` with shared golden-reference parity tests against `src/q6` (`< 1e-6` kcal/mol step-0 agreement for FP64 paths).
3. **Shared input schema validation:** Maintain a single authoritative `[MD]` / `[restraints]` / `[softcore]` keyword specification tested across both `qdyn` and `qgpu`.

---

## 2. Solving Small-Sphere GPU Utilization (`Qgpu`)

Spherical Boundary Condition (SBC) droplets in Q typically contain **2,000–15,000 atoms**—far smaller than typical 50,000–200,000-atom PME boxes. Running a single small SBC sphere on a modern datacenter GPU (A100/H100/L40S) leaves >80% of streaming multiprocessors (SMs) idle and becomes dominated by kernel-launch latency.

### Proposed Solutions (Ordered by Effort vs. Impact)
1. **NVIDIA MPS (Multi-Process Service) Packing (Immediate):** Run 8–32 independent $\lambda$-windows / replicas concurrently on one GPU via MPS, matching the natural parallelism of FEP/ABFE/NEQ workflows without kernel rewrites.
2. **CUDA Graphs for the MD Inner Loop (Near-Term):** Capture the sequence of bonded, nonbonded, LRF, thermostat, and constraint kernels into a single reusable `cudaGraphExec_t` per pairlist rebuild interval, eliminating per-step host launch overhead (often 30–60% of wall time for <5k-atom spheres).
3. **Batched Multi-Replica GPU Kernels (Medium-Term):** Co-simulate $B$ replicas (e.g., all $\lambda$-windows of one perturbation or an ensemble of NEQ trajectories) inside a single fused GPU launch with replica index as the outer grid dimension (`gridDim.z = B`), saturating SMs and enabling zero-copy GPU-resident Hamiltonian Replica Exchange (HREX).

---

## 3. Unifying `persistent-qdyn`, `qgpu_support_python_api`, Build/CI, and Trajectory I/O

Modern free-energy workflows (adaptive $\lambda$-scheduling, HREX, active learning, automated equilibration diagnostics) benefit from driving Q engines directly from Python without repeated process startup and disk round-trips.

### Proposed Milestones
1. **Unified Engine C-ABI & Python API:** Converge the `persistent-qdyn` Fortran library interface (`iso_c_binding`) and `qgpu_support_python_api` behind a single Python engine protocol (`step(n)`, `get_energies()`, `get_positions()`, `set_lambda(...)`, `apply_restraints(...)`) so `QligFEP` / `QresFEP` / ABFE drivers can switch seamlessly between CPU (`qdyn`) and GPU (`qgpu`).
2. **CMake Build System & GitHub Actions CI:**
   - Provide a unified top-level `CMakeLists.txt` covering `src/q6` (serial, OpenMP, MPI), `src/core` (CUDA), and Python extension modules, while keeping the legacy `src/q6/makefile` working during transition.
   - Run automated CI on PRs: Fortran unit tests (`test-settle`, `test-lincs`, `test-lincs-mpi`), `pytest test/q6/test_perf_opt.py`, and regression benchmarks.
3. **Modern Binary I/O (XTC / HDF5):** Add optional compressed `.xtc` (via `xdrfile`) and HDF5/NetCDF energy & trajectory writers alongside legacy `.dcd`/`.en` formats to cut storage footprint by 5–10× and eliminate Fortran unformatted endianness/record-marker fragility.

---

## 4. Next-Horizon SBC Physics

Once the unified CPU/GPU engine and Python API are in place, Q's Spherical Boundary Conditions offer unique physical advantages over periodic boxes for localized binding-site free-energy calculations:

1. **Adaptive Sphere Radius $R(\lambda)$:** Allow the solvent sphere radius or mobile-shell boundary to adapt smoothly to bulky ligand perturbations or conformational changes while maintaining exact boundary-correction energy accounting.
2. **Grand Canonical Monte Carlo (GCMC) in the Binding Pocket:** Couple short GCMC water insertion/deletion moves inside the active site with SBC MD/FEP to resolve buried-water displacement thermodynamics that limit standard FEP/ABFE accuracy.
3. **ML/MM on Q-Atoms:** Leverage the existing Q-atom / classical-environment partitioning (and the persistent Python/C-ABI hook) to evaluate intramolecular and short-range Q-atom forces with neural network potentials (ANI/MACE/AIMNet2) while retaining fast classical SIMD/GPU treatment for the surrounding protein and SBC water sphere.
