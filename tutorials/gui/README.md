<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/qfep-overlap-lockup-dark.svg">
    <img src="../../docs/assets/qfep-overlap-lockup-blue.svg" alt="Q-FEP GUI — Interactive MD³ Workbench" width="320">
  </picture>
</p>

# Q-FEP GUI v2.0 Tutorial — Interactive MD³ Workbench

[Q](../../README.md) · [All Tutorials](../README.md) · [Q-ABFE Walkthrough](../qabfe/README.md) · [GUI Reference](../../docs/qfep_gui.md)

**Q-FEP GUI** (`qfep-gui`) is an offline-first Plotly Dash + MD³ visual identity workbench uniting **`QligFEP`**, **`QresFEP`**, **`Q-ABFE`**, and **Settings → Cluster Profiles** (`CLUSTER_DICT` + `~/.qgui/clusters.json`). It works locally, directly on HPC login/compute nodes via `DirectSlurmBackend`, over firewalled SSH tunnels (`SSHSlurmBackend`), and in zero-network offline bundle mode (`OfflineBundleBackend`).

### GUI v2.0 Workflow Highlights
- **Focused Starting Page & Desktop Menus:** Opens cleanly with **New Project** (Mode A setup), **Open Project** (Mode B analysis), **Quick Open** recents/demos, and **File · Method · View · Settings** dropdown menus.
- **Big Method Icon Chooser:** Select **QligFEP**, **QresFEP**, or **Q-ABFE** (custom transparent SVG icons bundled offline) to enter that tool cleanly, then switch between **Setup** and **Analyze** via a single segmented header control.
- **6-Region Sticky Analysis Shell:** Responsive layout (`200 px` sticky On-This-Page index · flexible main column · `320 px` sticky Inspector collapsing cleanly below `1440 px`, plus `32 px` fixed activity readout), persistent Light (`#2A5A99` on `#FBF9F3`) / Dark (`#D4AF5A` on `#0B1A33`) localStorage theme toggle, and a unified **Export Figure** dialog (`SVG` / `PDF` / `PNG`, `85 / 114 / 174 mm`, `300 / 600 DPI`).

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
qfep-gui --project /path/to/fep_project --theme light --host 127.0.0.1 --port 8050
```

- `--theme {light,dark}`: **Light** (`#FBF9F3` cream + `#2A5A99` blue accent, zero gold) or **Dark** (`#0B1A33` navy + cream/`#D4AF5A` gold accents), persisted across sessions via `localStorage`.
- `--project <dir>`: Auto-loads `qfep_project.json` or auto-detects `QligFEP` (`1.water` + `2.protein` / `4_fep/`), `QresFEP` (`protein` + `tripeptide` / `legs/`), and `Q-ABFE` (`run_manifest.json`, `water` + `complex`, or batch parent directories).

### Interactive Workspace Browser, Progress/ETA Dock & Curated Demo Pack

Instead of copying long cluster paths manually, click **`Browse`** in the workspace bar:
- **Bookmarks & Workflow Badges:** Jump straight to **Demo Data**, **Tutorials**, **Current Workspace**, or **Home**, filter folders live, walk breadcrumbs, and preview detected workflows before loading.
- **Non-Blocking Load with Progress & ETA:** Clicking **Select & Load Folder** (or **Load Project**) runs analysis asynchronously inside `JobRunner`, displaying an animated `#md3-progress-banner` (`%`, active step, elapsed wall time, and ETA) above a sticky bottom **Activity Dock** (`md3-activity-dock`) with expandable **Job Logs**. Once finished, the matching tab (`QligFEP`, `QresFEP`, or `Q-ABFE`) activates automatically.
- **6-Dataset Demo Pack (`gui_demo_data/`, `~34 MB`):** Click the **Demo Data** bookmark to inspect lightweight real ILF Grid benchmarks (`01_qligfep_windowed_tyk2`, `02_qligfep_windowed_5ht2a_2cb_2ch`, `03_qligfep_neq_tyk2`, `04_qresfep_t4l`, `05_qabfe_eq_batch`, and `06_qabfe_neq`).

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
- **Mode A (Setup & Export):** Prepares inputs, writes `qfep_project.json` and `submit_all.sh` / `.offline_submit_plan.json`, ready to copy to any HPC system.
- **Mode B (Load & Analyze):** Parses local or pulled-back directories (cached under `.qfep_gui_cache/` keyed by file `st_mtime_ns` and size) and writes targeted `resubmit_selected.sh` scripts.

### Tier 2 — OpenSSH `ControlMaster` Sync (Opt-In)

When you run `qfep-gui` locally and want direct push / `sbatch` / `squeue` / lightweight pull against a cluster behind 2FA or a bastion jump host:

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

## 4. Guided Walkthrough Across All 4 Tabs

### Tab 1 — `QligFEP` (Ligand RBFE)

- **Mode A (Setup & Interactive FEP+ Map Editor):** Configure protein/sphere 3D preview (`build_mol_viewer_component` with **`↺ Reset View`**), inspect ligand readiness (`Overview` table), interactively **Add/Remove Edges** with live **RDKit MCS/LOMAP similarity scores** on edges & cycle-closure suggestions, use the **Intermediate Compound Designer** (auto-suggested MCS bridges or custom SMILES preview) to strengthen weak edges or close cycles, toggle **HMR 3.0 fs**, **Fast Nonbonded**, and **Compact Outputs** via ON/OFF switches + labeled settings, and auto-dispatch (`sbatch` via `DirectSlurmBackend`/`SSHSlurmBackend` on HPC, or local bundle locally).
- **Mode B (Triage & Analysis):**
  - **Linked Selection Across 4 Views:** Click an edge on the perturbation map (`↺ Reset View` included), a row in the AG Grid triage table, or a point in either `ΔΔG` / `ΔG` correlation plot (`qfep` Plotly template with non-overlapping legend & signed residual colourbar) to synchronize the **Sticky Right Edge Inspector** and **Edge Deep-Dive** card simultaneously.
  - **Filter Chips & Non-Destructive Exclusions:** One-click filter chips with counts (`All`, `● Good`, `▲ Fair`, `✕ Bad`, `Cycle Error > 1 kcal/mol`, `Excluded`) plus per-edge Exclude/Restore with a bottom warning banner (`▲ N edges excluded... · Restore`).
  - **Edge Deep-Dive & Export Figure:** Inspect Water vs. Protein forward/reverse `ΔG(λ)`, per-window `δΔG(λ_i)`, Part 0 energy breakdown, replicate strip plot, or NEQ² work KDE overlap, and export publication-grade `SVG`/`PDF`/`PNG` figures directly from plot card headers or `File → Export Figure`.

### Tab 2 — `QresFEP` (Protein Residue Mutation FEP)

- **Mode A (Setup & Validation):** Parse protein chains/residues, generate an **Alanine Scan** within cutoff Å of a bound ligand or site, choose per-mutation spheres vs. shared `-cog` sphere (`boundary = radius − neutralization_offset` check), pick `OPLSAAM` or `AMBER14sb` with ON/OFF toggles for `3fs` HMR & **Output Compaction**, and export or submit.
- **Mode B (3D Heatmap & 4-Panel Convergence):** Runs inside the 6-region sticky analysis shell with **Mutation Inspector**, diverging 3D receptor `ΔΔG` heatmap (`↺ Reset View`), 4-panel stage-split `ΔG(λ)` curves (`Protein FEP1/2`, `Tripeptide FEP1/2`), residue-ordered `ΔΔG ± SEM` bars, and `ΔΔG_calc` vs. `ΔΔG_exp` scatter.

### Tab 3 — `Q-ABFE` (Absolute Binding & Hydration Free Energy)

- **Mode A (Setup & 3D Boresch Anchor Preview):** Configure `abfe` or `hydration`, `eq` or `neq`, `charge_mode` (`coion` / `pb` / `auto` / `none`), `softcore_method` (`beutler` / `gapsys`), ON/OFF switches for **`HMR 3.0 fs`**, **`Fast Nonbonded`**, and **`Compact Outputs`**, and `ILF_SERIAL`. Click **Preview 3D Boresch Anchors** to inspect the 6 selected atoms (`p1–p3`, `l1–l3`), collinearity margins, and `↺ Reset View`.
- **Mode B (Cycle Waterfall, Overlap & Batch Correlation):**
  - Runs inside the 6-region sticky analysis shell with **Cycle Inspector** and Export Figure buttons on all plots:
  - **Thermodynamic Cycle Waterfall & Component Table:** Breaks down `water/{1.elec,2.vdw}`, `complex/{1.restr,2.elec,3.vdw}`, $\Delta G_{\text{restr,bulk}}$, $\Delta G_{\text{sym}}$, and $\Delta G_{\text{charge}}$ into $\Delta G^\circ_{\text{bind}}$ or $\Delta G_{\text{hyd}}$.
  - **MBAR Overlap Matrix ($O_{ij}$):** Flags any adjacent state pair with $O_{i,i+1} < 0.03$ (`LOW_OVERLAP`).
  - **Stage / NEQ Curves & Boresch Diagnostics:** Inspect cumulative Eq $\Delta G(\lambda)$ or NEQ $P_f(W)$ vs. $P_r(-W)$ distributions, and view `*.boresch` time-series + histograms with shaded `< 20°` and `> 160°` collinear danger zones.
  - **Multi-Ligand Batch View:** Load a batch parent directory cleanly (safe on partial/running ligands) and inspect $\Delta G_{\text{calc}}$ vs. $\Delta G_{\text{exp}}$ statistics.

### Settings → Cluster Profiles

Accessible from **Settings → Cluster Profiles & Scheduler** (as well as the `Cluster Profiles` tab) to inspect built-in `CLUSTER_DICT` profiles (`ILF`, `ILF_SERIAL`, `SNELLIUS`, `CSB`, `LOCAL`, etc.) and edit or save custom presets—including `SCRATCH_DIR`, `COMPACT_OUTPUTS`, and `ARCHIVE_LOGS`—to `~/.qgui/clusters.json`.

---

## 5. Convergence Grades, `resubmit_selected.sh`, and MD³ Exports

### Colorblind-Safe Convergence Encoding

Across all tables, maps, and badges, convergence quality pairs **hue + symbol + border/line style** (never red-vs-green):

| Grade | Symbol & Border | Hex Color | Meaning |
| --- | --- | --- | --- |
| **● Good** | `●` solid | `#028E99` (Teal) | Converged (`O_adj >= 0.03`, hysteresis and SEM within thresholds) |
| **▲ Fair** | `▲` dashed | `#EA6302` (Amber) | Moderate hysteresis, low overlap warning, or `EXTEND_SWITCHING_TIME` |
| **✕ Bad** | `✕` dotted | `#C13536` (Crimson) | Failed/missing replicates, incomplete windows, or `COLLINEAR_RISK` |
| **○ Missing** | `○` thin-dashed | `#8C97A9` (Slate) | Not yet finished or empty directory |

### Targeted Resubmission (`resubmit_selected.sh`)

Every analysis tab integrates `QligFEP.resubmit.build_resubmit_script` to generate `resubmit_selected.sh` for selected edges, mutations, or ABFE stages without re-running healthy tasks:
- **`failed`:** Emits `sbatch --array=<failed_or_missing_only>` (or local bash loop) by checking `slurm*.out` footers and output files.
- **`extend_reps`:** Appends fresh random seeds (`seeds=(...)`) to `run*.sh` and submits only the new array indices.
- **`extend_md`:** Extends production `steps` (or resamples $\lambda$-windows / `--time`) in `md_*.inp` and queues the selected targets.

### Standalone Offline HTML Reports & MD³ Publication Figures

Use `QligFEP.gui.reports` to export archival reports and clean publication figures (`#FFFFFF` background, `Arial` typography, MD³ publication palette):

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

# Clean MD³ publication-ready SVG/JSON figure bundle (no dark/gold styling)
export_workflow_publication_bundle(
    workflow="qabfe",
    data_or_path="abfe_prod",
    output_dir="abfe_prod/pub_figures",
)
```
