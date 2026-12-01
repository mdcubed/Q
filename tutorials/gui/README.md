<p align="center">
  <img src="../../docs/assets/qfep-overlap-lockup-blue.svg" alt="Q-FEP GUI — Interactive MD³ Workbench" width="320">
</p>

# Q-FEP GUI v3.0 Tutorial — Interactive MD³ Workbench

[Q](../../README.md) · [All Tutorials](../README.md) · [Q-ABFE Walkthrough](../qabfe/README.md) · [GUI Reference](../../docs/qfep_gui.md)

**Q-FEP GUI** (`qfep-gui`) is an offline-first Plotly Dash + MD³ workbench uniting **`QligFEP`**, **`QresFEP`**, **`Q-ABFE`**, and **Settings → Cluster Profiles** (`CLUSTER_DICT` + `~/.qgui/clusters.json`). It works locally, directly on HPC login/compute nodes via `DirectSlurmBackend`, over firewalled SSH tunnels (`SSHSlurmBackend`), and in zero-network offline bundle mode (`OfflineBundleBackend`).

### GUI v3.0 Design Highlights
- **Focused Starting Page & Single `56 px` Top Bar:** Starts cleanly with **New Project**, **Open Project**, **Recent Projects**, and **Try a Demo** pills. Inside any project, a single `56 px` white top bar provides the **Project Switcher**, segmented **`Setup | Results`** switch, **`Jobs`** panel drawer (`2 px` progress line), **Settings (`⚙`)**, and **Help (`?`)**.
- **Big Method Icon Chooser:** Select **QligFEP**, **QresFEP**, or **Q-ABFE** (custom offline SVG marks) to enter its **Setup** stepper directly, then toggle **Setup | Results** from the top bar at any time.
- **Calm Light-Only MD³ Workbench & Unified Templates:** Shared **Setup** stepper + sticky **`Review & Write`** panel across all three workflows, shared **Results** template (`Summary Strip` · `65/35` map/chart & AG Grid table · experimental correlation · `520 px` slide-over Detail Drawer), and one **Export Figure** dialog (`SVG` / `PDF` / `PNG`, `85 / 114 / 174 mm`, `300 / 600 DPI`).

---

## 1. Installation & Offline-First Design

Install base `QligFEP` plus the optional `[gui]` dependency group in a **Python `>= 3.10`** environment from the repository root:

```bash
python -m pip install -e ".[gui]"
qfep-gui --help
```

This installs `dash>=2.17`, `dash-bootstrap-components>=1.6`, `dash-cytoscape>=1.0`, `dash-ag-grid>=31.0`, `dash-molstar>=1.0`, and `plotly>=5.22`.

- **Zero external CDNs:** All CSS (`md3-theme.css`), MD³ SVG marks, and scripts are packaged via `importlib.resources` inside `src/QligFEP/gui/assets/`. No internet access or external font CDN is required.
- **Base CLI tools stay lightweight:** Running `qligfep_setup`, `qresfep_setup`, `qabfe`, or `qfep_analysis` never imports `dash` or requires `[gui]`.

---

## 2. Launching Locally & via HPC SSH Port-Forwarding

### Local Launch

Start the Dash server on `http://127.0.0.1:8050`:

```bash
qfep-gui --project /path/to/fep_project --host 127.0.0.1 --port 8050
```

- `--project <dir>`: Auto-loads `qfep_project.json` or auto-detects `QligFEP` (`1.water` + `2.protein` / `4_fep/`), `QresFEP` (`protein` + `tripeptide` / `legs/`), and `Q-ABFE` (`run_manifest.json`, `water` + `complex`, or batch parent directories).

### Directory Browser, Background Jobs & Demo Pack

Click **Open Project** on Home (or **Project Switcher → Open Folder** in the top bar):
- **Bookmarks & Workflow Badges:** Jump straight to **Demo Data**, **Tutorials**, **Current Workspace**, or **Home**, filter folders live, walk breadcrumbs, and preview detected workflows before loading.
- **Non-Blocking Load & Jobs Drawer:** Selecting a folder parses energies/logs asynchronously via `JobRunner` while a subtle `2 px` top-bar progress line tracks progress cleanly. Click **Jobs** in the top bar at any time to inspect running tasks and `[CLI]` commands.
- **6-Dataset Demo Pack (`gui_demo_data/`, `~34 MB`):** Click a **Try a Demo** pill on Home (or **Demo Data** inside the browser) to explore lightweight real ILF Grid benchmarks (`01_qligfep_windowed_tyk2`, `02_qligfep_windowed_5ht2a_2cb_2ch`, `03_qligfep_neq_tyk2`, `04_qresfep_t4l`, `05_qabfe_eq_batch`, and `06_qabfe_neq`).

### HPC Cluster Launch via SSH Tunnel

Run the GUI directly on an HPC login node (e.g. `<hpc-login-node>`) without copying large trajectories to your laptop:

1. Open an SSH port-forwarding tunnel from your workstation:
   ```bash
   ssh -N -L 8050:localhost:8050 <user>@<hpc-login-node>
   ```
2. On the cluster, launch `qfep-gui` bound to `127.0.0.1`:
   ```bash
   qfep-gui --host 127.0.0.1 --port 8050 --project /projects/.../my_campaign
   ```
3. Open `http://127.0.0.1:8050` in your local browser.

---

## 3. Tier 1 Offline Bundle Mode vs. Tier 2 OpenSSH `ControlMaster`

### Tier 1 — Offline Cluster Bundle Mode (Default)

Works everywhere with zero SSH configuration:
- **Setup:** Prepares inputs, writes `qfep_project.json`, `setup_*.sh`, and `submit_all.sh` ready to copy to any HPC system (identical to CLI output).
- **Results:** Parses local or pulled-back directories (cached under `.qfep_gui_cache/` keyed by file `st_mtime_ns` and size) and writes targeted `resubmit_selected.sh` scripts.

### Tier 2 — OpenSSH `ControlMaster` Sync (Opt-In)

When running `qfep-gui` locally against a cluster behind 2FA or a bastion jump host:

1. Add a persistent control socket entry to `~/.ssh/config`:
   ```sshconfig
   Host ilfgrid
       HostName hpc.example.edu
       User <your_username>
       ControlMaster auto
       ControlPath ~/.ssh/cm-%r@%h:%p
       ControlPersist 8h
   ```
2. Open the authenticated multiplexed connection once per session:
   ```bash
   ssh -fN ilfgrid
   ssh -O check ilfgrid
   ```
3. When `ssh -O check` exits `0` under `BatchMode=yes`, `SSHSlurmBackend` enables push, `sbatch`, live `squeue` polling, and filtered `rsync` pull (`qfep.out`, `slurm*.out`, `*.boresch`, `*.fhe`, `abfe_results.*`, `neq_*.log`, `run_manifest.json`, `qfep_project.json`).
   - **Why trajectories are skipped:** `.dcd`, `.xtc`, and `.trr` files routinely reach tens of GB per edge and are never needed for `BAR`, `MBAR`, `Crooks`, or `Boresch` energy/coordinate analysis, so Tier 2 excludes them by default to keep sync interactive.

---

## 4. Guided Walkthrough Across All Workflows

### `QligFEP` (Ligand RBFE — Eq & NEQ²)
- **Setup:** 4-step collapsible stepper (`① Ligands and protein` with aligned 2D overview + `~160 px` 3D sphere placeholder until PDB load, `② Perturbation map` with `480 px` interactive editor, `Add Edge`, `Remove`, `Close Cycles`, and **Suggest Intermediate** modal, `③ Simulation` with folded `HMR 3.0 fs` / `Fast Nonbonded` / `Compact Outputs` / `Scratch Dir`, `④ Cluster & output`) plus sticky **`Review & Write`** card.
- **Results:** Above-the-fold `65/35` **Perturbation Map** (`↺ Reset`) + AG Grid **Perturbations** table, Summary Strip (`CCC-BAR` / `NEQ-BAR` / `BAR`, non-zero QC pills, experimental stats, `Restore All`), experimental `ΔΔG` & `ΔG` correlation scatter (`qfep` template), and `520 px` slide-over **Edge Drawer** (`Convergence`, `Windows`, `Replicates`, `Notes`) with reversible **Exclude / Restore** and **Resubmit**.

### `QresFEP` (Protein Residue Mutation FEP)
- **Setup:** 5-step stepper (`① Structure and chain` w/ `Parse PDB` & sphere placeholder, `② Mutations` w/ Alanine Scan generator, `③ Sphere boundary` w/ `-cog` check, `④ Simulation` w/ folded `HMR`, `Compact Outputs`, and `Scratch Dir`, `⑤ Cluster & output`) + sticky **`Review & Write`**.
- **Results:** Temperature & Estimator in the Summary Strip, `ΔΔG` by residue bar chart paired with AG Grid triage table, experimental correlation scatter (add CSV from empty-state button or **Project Switcher → Experimental Data**), and slide-over **Mutation Drawer** (`Convergence` 4-panel Protein/Tripeptide `FEP1`/`FEP2` + `Structure` 3D receptor `ΔΔG` heatmap).

### `Q-ABFE` (Absolute Binding & Hydration Free Energy)
- **Setup:** 4-step stepper (`① Ligand, protein and sphere`, `② Boresch anchors` w/ collinearity margins $20^\circ < \theta < 160^\circ$ & `↺ Reset 3D View`, `③ Simulation` w/ folded `3fs` HMR, `HMR on Q-atoms`, `Fast Nonbonded`, `--compact-outputs`, `④ Cluster & output`) + sticky **`Review & Write`**.
- **Results:**
  - **Batch:** `ΔG_bind` bar chart, AG Grid **Targets** table, Experimental Correlation (or **Add CSV** CTA), and slide-over Target Drawer (**Cycle**, **Overlap** $O_{ij}$, **Convergence**, **Boresch** diagnostics).
  - **Single Run:** Drawer tabs (**Cycle**, **Overlap**, **Convergence**, **Boresch**) render directly in the main column under the Summary Strip (`Recompute estimators` in the strip **`⋯`** menu).

### `Settings (⚙)` → Cluster Profiles
- Open from the **`⚙`** icon in the top bar to inspect built-in `CLUSTER_DICT` presets (`ILF`, `ILF_SERIAL`, `SNELLIUS`, `CSB`, `LOCAL`, etc.) and edit or persist `SCRATCH_DIR`, `COMPACT_OUTPUTS`, and `ARCHIVE_LOGS` to `~/.qgui/clusters.json`.

---

## 5. Convergence Grades, `resubmit_selected.sh`, and MD³ Exports

### Colorblind-Safe Convergence Encoding

Across all tables, maps, and badges, convergence quality pairs **hue + symbol + line style** (never red-vs-green):

| Grade | Symbol & Border | Hex Color | Meaning |
| --- | --- | --- | --- |
| **● Good** | `●` solid | `#028E99` (Teal) | Converged ($O_{\text{adj}} \ge 0.03$, hysteresis and SEM within thresholds) |
| **▲ Fair** | `▲` dashed | `#EA6302` (Amber) | Moderate hysteresis, low overlap warning, or `EXTEND_SWITCHING_TIME` |
| **✕ Bad** | `✕` dotted | `#C13536` (Crimson) | Failed/missing replicates, incomplete windows, or `COLLINEAR_RISK` |
| **○ Missing** | `○` thin-dashed | `#8C97A9` (Slate) | Not yet finished or empty directory |

### Targeted Resubmission (`resubmit_selected.sh`)

Every Results view integrates `QligFEP.resubmit.build_resubmit_script` to generate `resubmit_selected.sh` for selected edges, mutations, or ABFE stages without re-running healthy tasks:
- **`failed`:** Emits `sbatch --array=<failed_or_missing_only>` (or local bash loop) by checking `slurm*.out` footers and output files.
- **`extend_reps`:** Appends fresh random seeds (`seeds=(...)`) to `run*.sh` and submits only the new array indices.
- **`extend_md`:** Extends production `steps` (or resamples $\lambda$-windows / `--time`) in `md_*.inp` and queues the selected targets.

### Standalone Offline HTML Reports & MD³ Publication Figures

Use `QligFEP.gui.reports` (or **Project Switcher → Export Report** / card **`⤓`** **Export Figure** dialog) to export archival reports and clean publication figures (`#FFFFFF` background, `Arial` typography, MD³ publication palette):

```python
from QligFEP.gui.reports import (
    export_workflow_publication_bundle,
    generate_convergence_report,
)

# Standalone zero-CDN HTML report with inline MD³ CSS & embedded SVG charts
generate_convergence_report(
    workflow="qabfe",
    data_or_path="abfe_prod",
    output_path="abfe_prod/abfe_report.html",
)

# Clean MD³ publication-ready SVG/JSON figure bundle
export_workflow_publication_bundle(
    workflow="qabfe",
    data_or_path="abfe_prod",
    output_dir="abfe_prod/pub_figures",
)
```
