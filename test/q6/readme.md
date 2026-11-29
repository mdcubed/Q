Description of Q tests
======================

## Test 1 -- Ligand in water plain MD. ##

This ligand has pubchem cid 2203539:  
<https://pubchem.ncbi.nlm.nih.gov/compound/2203539>

And its canonical SMILES is: 
C1=CC(=CN=C1)CN2C(=O)C3=C(C2=O)C=C(C=C3)C(=O)NC4=CC(=CC(=C4)C(=O)O)C(=O)O


## Test 2 -- Same as test 1 but smoother ##

This test is the  same as in test 2, that is,  the 2203539 ligand, but
in this case a smoother  equilibration protocol is used where heating,
relaxation, and final equilibration steps are decoupled.


## Test 3 -- A general FEP example ##

The idea is to have a FEP test here. 
Nothing here yet, but, perhaps Johan's sodium could go here.


## Test 4 -- A check for a soft-pair failure ##

An error was reported by Matt Mills on using soft-pairs.
Here we try to reproduce the error.


## Test 5 -- DiHydroFolateReductase (DHFR) ##

The CHARMM-AMBER benchmark molecule.  DHFR has now become the standard
benchmark for  explicit solvent molecular dynamics in  the majority of
equations  of motion  solvers.  As  of  March 2018  John Chodera  from
OpenMM claims that  506 ns/day are done in this  test, and Ross Walker
from  AMBER claims 517.12  ns/day. The  big difference  is in  the GPU
cards they use. Chodera says the benchmark is using a GTX-1080Ti ($699
list price) and Ross Walker reports using a Titan V100 $8000.


## Test 6 -- DNA and RNA using CHARMM36 ##

Simple MD  in Spherical Boundary  Conditions to test the  stability of
DNA and RNA with respect to Arnott's fiber models.

## CPU Optimization Verification & Benchmarks (`test_perf_opt.py`, `bench_perf.py`) ##

- **`test_perf_opt.py`** (`pytest test/q6/test_perf_opt.py`): Validates the Q6 CPU
  optimizations (`hmr.f90`, `nb_fast.f90`, `cell_list.f90`) against legacy FP64
  kernels—checking step-0 and step-100 energy parity (`fast_nonbond`,
  `nb_precision=double|mixed`), 20 ps NVE energy conservation at 2 fs and 4 fs
  with `hmr_mass=3.024`, LRF + `verlet_skin` pairlist parity, and
  `excluded_thermostat` compatibility.
- **`bench_perf.py`** (`python3 test/q6/bench_perf.py --opt src/q6/qdyn [--baseline ...] [--omp-bin ...]`):
  Benchmarks 10,000-step wall time, ms/step, ns/day, and speedup across
  `ala_wat` and `test1/dc1` for baseline, `fast_nonbond=off`, `fast/double`,
  `fast/mixed`, `fast/mixed + HMR 4 fs`, and optional OpenMP thread counts
  (1, 2, 4, 8), printing a GitHub-flavored Markdown summary table.
