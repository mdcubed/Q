# QABFE Tutorial — Absolute Binding & Hydration Free Energy

[Q](../../README.md) · [All Tutorials](../README.md) · [Q-FEP GUI](../gui/README.md) · [Physics & Implementation](../../docs/physics_and_implementation.md)

**QABFE** (`src/QligFEP/qabfe`) computes standard-state absolute binding free energies ($\Delta G^\circ_{\text{bind}}$, $C^\circ = 1\text{ M}$) and hydration free energies ($\Delta G_{\text{hyd}}$) in Q6 Spherical Boundary Conditions (SBC), using either:

- **Equilibrium staged decoupling (`--protocol eq`, default):** MBAR / BAR over decoupled restraining, electrostatic, and soft-core van der Waals stages (`water/{1.elec,2.vdw}`, `complex/{1.restr,2.elec,3.vdw}`).
- **Non-equilibrium fast switching (`--protocol neq`):** End-state equilibrium sampling (`water_coupled_eq`, `water_decoupled_eq`, `holo_eq`, `decoupled_eq`) followed by bidirectional `[neq_abfe]` forward/reverse switches and Crooks / BAR work estimation (`qabfe_analyze --protocol neq`).

All CLI flags below match `qabfe` and `qabfe_analyze` in `src/QligFEP/CLI/qabfe_cli.py`.

---

## 1. Double-Decoupling Thermodynamic Cycle & Sign Convention

For a protein–ligand complex in a 25 Å water sphere with 6-DOF Boresch orientational/translational restraints $(r, \theta_A, \theta_B, \phi_A, \phi_B, \phi_C)$:

```text
   Apo(solv) + Lig(solv, 1 M)  ────────── ΔG°_bind ──────────►  Complex(solv)
             │                                                       ▲
             │ +ΔG_water_decouple                                    │ −ΔG_complex_restr
             ▼                                                       │  (turn OFF complex 1.restr)
   Apo(solv) + Lig(vac, 1 M)                                    Complex(solv, restrained)
             │                                                       ▲
             │ +ΔG_restr_on_bulk (> 0)                               │ −ΔG_complex_decouple
             ▼                                                       │  (couple 2.elec + 3.vdw)
   Apo(solv) + Lig(vac, restrained) ─────────────────────────────────┘
```

Summing the legs plus rotational symmetry and net-charge corrections gives the exact convention implemented in `src/QligFEP/qabfe/analysis.py` and `src/QligFEP/qabfe/restraint_math.py`:

$$\Delta G^\circ_{\text{bind}} = \Delta G_{\text{water,decouple}} - \Delta G_{\text{complex,decouple}} - \Delta G_{\text{complex,restr}} + \Delta G_{\text{restr,bulk}} + \Delta G_{\text{sym}} + \Delta G_{\text{charge}}$$

where:
- $\Delta G_{\text{water,decouple}} = \Delta G(\text{water/1.elec}) + \Delta G(\text{water/2.vdw}) > 0$ for polar ligands.
- $\Delta G_{\text{complex,decouple}} = \Delta G(\text{complex/2.elec}) + \Delta G(\text{complex/3.vdw})$.
- $\Delta G_{\text{complex,restr}}$ is the free-energy cost of turning **ON** Boresch restraints in the bound complex (`complex/1.restr`).
- $\Delta G_{\text{restr,bulk}} > 0$ is Boresch (2003) Eq. 14 analytical standard-state release correction ($V^\circ = 1660.539\text{ \AA}^3$), cross-checked with 1D quadrature (`numerical_dg_restr`).
- $\Delta G_{\text{sym}} = -k_B T \ln(\sigma_{\text{lig}}) \le 0$ corrects symmetry broken by specific ligand anchor atoms.
- $\Delta G_{\text{charge}}$ corrects finite-sphere / boundary electrostatics when ligand net charge $q_{\text{lig}} \ne 0$.
- For **`--mode hydration`**: $\Delta G_{\text{hyd}} = -\Delta G_{\text{water,decouple}} + \Delta G_{\text{charge,water}}$.

---

## 2. Input Preparation & Pre-Flight Checks

Before invoking `qabfe`, prepare your ligand parameters and receptor structure:

1. **Ligand structure & parameters (`qparams`):**
   Provide an SDF/MOL/PDB structure (`--ligand`). If `.pdb`, `.lib`, and `.prm` share the same stem (or are passed explicitly via `--ligand-pdb`, `--ligand-lib`, `--ligand-prm`), `qabfe` uses them directly:
   ```bash
   qparams -i ligand.sdf -lff OpenFF -p 4
   ```
2. **Protein / complex PDB (`--protein`):**
   Prepare with `pdb2amber` (for AMBER14sb) or export an equilibrated MD frame containing the bound ligand (matching `--lig-resname`, default `LIG`) and optional lipids/waters:
   ```bash
   pdb2amber -i complex_raw.pdb -o complex_amber.pdb
   ```
   - **Disulfide bonds (`--cysbond`):** Defaults to `auto` (detects SG–SG bonds between `1.8–2.5 Å`). Pass `none` or explicit pairs such as `--cysbond 81_160,246_250` if your system has non-standard `CYX` numbering.
   - **Pre-solvated membrane / water sphere (`--water`):** When simulating a membrane receptor (e.g., 5-HT2A in POPC) or keeping an equilibrated water droplet, pass `--water water.pdb` (with `HOH` residue names, not `T3P`) so `qabfe` preserves your membrane lipids and explicit waters instead of re-solvating with `HOH` bulk density.
   - **Sphere centering:** By default, `qabfe` centers the 25 Å sphere (`--sphere-radius 25.0`) on the ligand center of geometry (`--center X Y Z` overrides). Keep `lig` heavy atoms well inside the inner 20 Å region (avoiding the outer 3 Å neutralized boundary shell).

---

## 3. Walkthrough A — Hydration Free Energy (`--mode hydration`)

Hydration mode requires only a ligand (`--protein` is omitted) and creates `water/1.elec` and `water/2.vdw`:

```bash
# Quick dry-run / smoke check first
qabfe \
  --protocol eq \
  --mode hydration \
  --ligand ligand.sdf \
  --lig-resname LIG \
  --charge-mode none \
  -c ILF_SERIAL \
  --timestep 3fs \
  --hmr-mass 2.5 \
  --fast-nonbond on \
  --nb-precision double \
  --prod-steps 33333 \
  --smoke \
  --dry-run \
  --skip-pb \
  -o hyd_smoke
```

Remove `--smoke --dry-run --skip-pb` (and set `--charge-mode coion` for charged ligands) for a production hydration setup:

```bash
qabfe \
  --protocol eq \
  --mode hydration \
  --ligand ligand.sdf \
  --lig-resname LIG \
  --charge-mode auto \
  -c ILF_SERIAL \
  -r 5 \
  --timestep 3fs \
  --hmr-mass 2.5 \
  --fast-nonbond on \
  --nb-precision double \
  --prod-steps 33333 \
  -o hyd_prod
```

Submit and analyze once complete:

```bash
cd hyd_prod && bash submit_all.sh
qabfe_analyze hyd_prod --protocol eq
```

---

## 4. Walkthrough B — Equilibrium Protein–Ligand ABFE (`--mode abfe --protocol eq`)

### Charged vs. Neutral Ligands (`--charge-mode`)

- **Neutral ligands ($q_{\text{lig}} = 0$):** `--charge-mode auto` resolves to `none`.
- **Charged ligands ($q_{\text{lig}} \ne 0$, e.g., $+1$ amines at GPCRs):**
  - **`--charge-mode coion` (recommended default for `auto` when $q \ne 0$):** Places a compensating explicit co-ion water (`CWT` neutralizing counter-charge) inside the water sphere and includes the corresponding analytical Born outer-sphere term so both legs remain charge-matched without APBS grid dependence.
  - **`--charge-mode pb`:** Solves Poisson–Boltzmann electrostatic charging free-energy corrections via APBS (`--apbs-bin`; requires external `apbs` executable).

### `2fs` Baseline vs. `3fs` HMR + `ILF_SERIAL`

| Preset | Flags | Window Length & Cost |
| --- | --- | --- |
| **`2fs` Baseline (`ILF` MPI)** | `-c ILF --timestep 2fs --hmr-mass 0.0 --prod-steps 50000` | `50,000 × 2.0 fs = 100 ps/win`, `non_bond 25`, 8 ranks/task |
| **`3fs` HMR + `ILF_SERIAL` (Recommended)** | `-c ILF_SERIAL --timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double --prod-steps 33333` | `33,333 × 3.0 fs = 100 ps/win`, `non_bond 16`, `hmr_qatoms on`, 1 core/task (`4.38–10.67 ns/day`) |

*(Note: Q6 runs strict `LINCS tol = 1e-6` with `constrain_solute off`. At `4.0 fs` (`hmr_mass=3.024`), realistic protein/membrane/ligand spheres exceed the Verlet/LINCS stability limit, whereas `3.0 fs` with `hmr_mass=2.5` and `0.1/1.0/2.0/2.0 fs` `eq1..eq4` ramping is verified stable across soluble and membrane targets.)*

### Setup, Anchor Inspection, Submission, and Analysis

1. **Run a compact `--smoke` setup first** (3 restraining, 3 electrostatic, 5 vdW windows; 2 replicates):
   ```bash
   qabfe \
     --protocol eq \
     --mode abfe \
     --ligand ligand.sdf \
     --ligand-pdb ligand.pdb \
     --ligand-lib ligand.lib \
     --ligand-prm ligand.prm \
     --protein complex_amber.pdb \
     --lig-resname UNK \
     --charge-mode coion \
     --softcore-method beutler \
     -c ILF_SERIAL \
     -r 5 \
     --timestep 3fs \
     --hmr-mass 2.5 \
     --fast-nonbond on \
     --nb-precision double \
     --prod-steps 33333 \
     --smoke \
     -o abfe_smoke
   ```
2. **Inspect Boresch anchor selection before launching full production:**
   Check `abfe_smoke/boresch_params.json` and the `boresch_diagnostics` block inside `abfe_smoke/run_manifest.json`:
   - `iA, iB, iC` (protein backbone `CA/C/N` serials) and `ia, ib, ic` (rigid ligand heavy-atom serials).
   - Equilibrium `r0` (`3.0–12.0 Å`) and angles `thA0_deg`, `thB0_deg` (`45–135°`, well away from the `< 20°` or `> 160°` collinear singularities).
   - If using a pre-equilibrated trajectory to pick low-RMSF anchors, pass `--trajectory eq_traj.dcd` (or multi-model `.pdb`).
3. **Generate full production setup** (omit `--smoke`; default schedule is 7 restraining + 11 electrostatic + 21 tail-dense vdW windows; override with `--n-restr-windows`, `--n-elec-windows`, `--n-vdw-windows` if needed):
   ```bash
   qabfe \
     --protocol eq \
     --mode abfe \
     --ligand ligand.sdf \
     --protein complex_amber.pdb \
     --lig-resname UNK \
     --charge-mode coion \
     -c ILF_SERIAL \
     -r 5 \
     --timestep 3fs \
     --hmr-mass 2.5 \
     --fast-nonbond on \
     --nb-precision double \
     --prod-steps 33333 \
     -o abfe_prod
   ```
   *(On `ILF`/`ILF_SERIAL`, runs automatically stage onto `/scratch/$USER` and pack/compact logs on validated completion; on any cluster profile you can override per run with `--compact-outputs` / `--no-compact-outputs` and `--scratch-dir <dir>` or `off`.)*
4. **Submit the Slurm dependency chain:**
   `submit_all.sh` chains `water/1.elec → water/2.vdw` and `complex/1.restr → complex/2.elec → complex/3.vdw` using `--dependency=afterok:...`:
   ```bash
   cd abfe_prod && bash submit_all.sh
   ```
5. **Analyze with `qabfe_analyze`:**
   ```bash
   qabfe_analyze abfe_prod --protocol eq --skip 0 --stride 1
   # Machine-readable JSON output + written files:
   qabfe_analyze abfe_prod --protocol eq --json > summary.json
   ```
   This writes `abfe_results.json`, `abfe_results.csv`, and `abfe_summary.txt` containing:
   - Per-stage MBAR/BAR $\Delta G \pm \text{SEM}$ (`water/1.elec`, `water/2.vdw`, `complex/1.restr`, `complex/2.elec`, `complex/3.vdw`).
   - Adjacent window overlap check: flag `LOW_OVERLAP` whenever $\min O_{i,i+1} < 0.03$.
   - Boresch collinearity check: flag `COLLINEAR_RISK` if $\theta_A$ or $\theta_B$ enters `< 20°` or `> 160°` (or `< 4σ` from collinearity) in `*.boresch`.
   - Replicate hysteresis (`HIGH_HYSTERESIS` when replicate spread $> 2.0\text{ kcal/mol}$, SEM $> 0.5\text{ kcal/mol}$, or half-split hysteresis $> 1.0\text{ kcal/mol}$).
   - Analytical `dg_restr_on_bulk_kcal`, `dg_sym_kcal`, and `dg_charge_kcal` -> final `dG_bind_kcal ± sem_kcal`.

---

## 5. Walkthrough C — Non-Equilibrium ABFE (`--protocol neq`)

NEQ-TI runs end-state equilibrium sampling (`eq_prod_steps` per end state) followed by snapshot extraction (`run_extract_snapshots.sh`) and short bidirectional `[neq_abfe]` switches (`n_switches` forward + reverse per replicate):

```bash
qabfe \
  --protocol neq \
  --mode abfe \
  --ligand ligand.sdf \
  --protein complex_amber.pdb \
  --lig-resname UNK \
  --charge-mode coion \
  -c ILF_SERIAL \
  -r 5 \
  --timestep 3fs \
  --hmr-mass 2.5 \
  --fast-nonbond on \
  --nb-precision double \
  --eq-prod-steps 166667 \
  --n-switches 100 \
  --switch-steps 166667 \
  --work-interval 100 \
  -o abfe_neq_prod
```

Submit the end-state → extract → switch dependency chain via `bash submit_all.sh`, then analyze with Crooks / BAR and Hahn–Then overlap diagnostics:

```bash
qabfe_analyze abfe_neq_prod --protocol neq --n-boot 200
```

`qabfe_analyze --protocol neq` reads `# Q_NEQ_ABFE_WORK_V1` `.work` files and writes `neq_abfe_results.json` and `neq_abfe_summary.txt`, reporting:
- Bidirectional Crooks / BAR $\Delta G \pm \text{SEM}$ (asymptotic + bootstrap), Jarzynski forward/reverse, and CGI estimates.
- Crooks slope ratio ($\text{slope}/\beta$, ideal `1.0`; flags `CROOKS_SLOPE_DEVIATION` if $|\text{slope}/\beta - 1| > 0.25$).
- Hahn–Then overlap (`overlap_O`, `hahn_then_A`, dissipative work `W_diss`) and `EXTEND_SWITCHING_TIME` recommendations when switching work overlap is insufficient.

---

## 6. Troubleshooting

| Symptom / Issue | Cause & Resolution |
| --- | --- |
| `apbs: No such file or directory` during `--charge-mode pb` | Pass `--apbs-bin /path/to/apbs`, pass `--skip-pb` during dry-run/offline prep, or switch to `--charge-mode coion` (recommended default for charged ligands). |
| `LINCS failed` / `SETTLE failed` at `4fs` | Use the verified Arm 2 preset: `--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double` (do not force `4fs` on solvated protein/membrane spheres). |
| `SIGILL` on heterogeneous SLURM nodes | Recompile `src/q6` with portable AVX2: `make all COMP=ilfgrid_spr` / `make mpi COMP=ilfgrid_spr` (`MARCH=x86-64-v3`). |
| `module: command not found` on Slurm compute nodes | Use the updated `ILF` / `ILF_SERIAL` profiles in `src/QligFEP/settings/settings.py` (which source `/etc/profile.d/2-modulepath.sh` and `modules.sh`). |
| `LOW_OVERLAP` ($\min O_{i,i+1} < 0.03$) in `2.vdw` / `3.vdw` | Increase `--n-vdw-windows` (or retain the default tail-dense 21-window vdW schedule) or extend problematic replicates via `qfep-gui` (`resubmit_selected.sh`). |
| `COLLINEAR_RISK` in `complex/1.restr` | Re-select Boresch anchors from a short apo/holo MD trajectory via `--trajectory eq.dcd` so $\theta_A, \theta_B$ stay away from `< 20°` and `> 160°`. |
