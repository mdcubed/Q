<p align="center">
  <img src="assets/qfep-overlap-lockup-blue.svg" alt="Q-FEP GUI — Interactive MD³ Workbench" width="320">
</p>

# Q-FEP GUI v3.0 — Interactive Workbench User Guide

**Q-FEP GUI** is an offline-first, Plotly Dash + MD³-themed workbench uniting **`QligFEP`** (ligand RBFE), **`QresFEP`** (protein residue mutation FEP), and **`Q-ABFE`** (absolute binding & hydration free energy), plus **Settings → Cluster Profiles**.

Base **Q** / **QligFEP** / **QresFEP** / **Q-ABFE** CLI workflows remain completely lightweight and usable without GUI dependencies installed.

---

## 1. Installation

Install the optional `[gui]` extras inside your environment from the `Q` repository root:

```bash
pip install -e ".[gui]"
qfep-gui --help
```

This installs `dash>=2.17`, `dash-bootstrap-components>=1.6`, `dash-cytoscape>=1.0`, `dash-ag-grid>=31.0`, `dash-molstar>=1.0`, and `plotly>=5.22` (the Python module also preserves runtime compatibility with Dash 1.14.0 environments).

*(If `[gui]` is not installed, `qfep-gui` prints a clear `pip install -e ".[gui]"` instruction and exits cleanly without breaking base CLI tools.)*

---

## 2. Launching Locally

Launch the workbench on `http://127.0.0.1:8050`:

```bash
qfep-gui
```

Optional startup flags:

```bash
qfep-gui --project /path/to/fep_project --host 127.0.0.1 --port 8050
```

- `--project <dir>`: Auto-loads `qfep_project.json` or auto-detects `QligFEP` (`1.water` + `2.protein` / `4_fep/`), `QresFEP` (`protein` + `tripeptide` / `legs/`), and `Q-ABFE` (`run_manifest.json` / `water` + `complex` / batch parent directories).
- **Light-Only Calm Workbench:** Uses the MD³ light palette (`#FBF9F3` page cream, `#FFFFFF` cards with `1 px` dividers and `8 px` radius, `#2A5A99` blue accent, `#0167A8` / `#028E99` / `#EA6302` / `#C13536` colorblind-safe semantics) with zero external CDN requests.

### Top Bar, Home Screen & Unified Templates

<p align="center">
  <img src="assets/v3-home.png" alt="Q-FEP GUI v3.0 Home Screen" width="760">
</p>

- **Starting Page (`Home`) & Method Chooser:** Opens with **New Project**, **Open Project**, **Recent Projects**, and **Try a Demo** pills. Clicking **New Project** presents large `QligFEP`, `QresFEP`, and `Q-ABFE` method cards; clicking a card opens its **Setup** workspace.
- **Single `56 px` Top Bar (`md3-topbar`):** Every open project has one compact top bar containing the **Q-FEP** home lockup, **Project Switcher** (Recent projects, Open Folder, New Project, Reload from Disk, Export Offline Report, Experimental Data CSV, Close Project), the segmented **`Setup | Results`** switcher, **`Jobs`** panel toggle + `2 px` top-edge progress line, **Settings (`⚙`)** dialog (Cluster Profiles & defaults), and **Help (`?`)** menu.
- **Directory Browser (`Open Project`):** Browse server/local folders with breadcrumbs, quick filter, parent navigation, detected workflow badges, and one-click bookmarks (**Demo Data**, **Tutorials**, **Current Workspace**, **Home**).
- **Unified Setup Stepper (`Setup`):** Numbered collapsible steps (one open by default; `Performance & storage` and `Advanced overrides` folded) paired with a sticky **`Review & Write`** card showing live step summaries, clickable validation issues, exact CLI preview + copy button, cluster/local execution mode indicator, and **`Write Bundle`** (writing scripts identical to the CLI and logging the command to **Jobs**).
- **Unified Results Template (`Results`):**
  - **Summary Strip:** Estimator selector (`CCC-BAR` / `BAR` / `NEQ-BAR` / `MBAR`), non-zero convergence count pills, experimental statistics (`RMSE`, `MUE`, `ρ`, `R²`, `τ`) or `"No experimental data"` CTA, **Export Figure** / **Export Report**, and one-click **`Restore All`**.
  - **Split Primary View & Table (`65 / 35`):** Interactive map / bar chart paired with an AG Grid triage table (`All`, non-zero status filter chips, Flags filter, and text search) that fits cleanly within the `1440 px` viewport without horizontal scrolling.
  - **Experimental Correlation Card:** `qfep`-templated OLS fit scatter with uncertainty bars, classification quadrants toggle, and **Add CSV** hook when experimental values are absent.
  - **Slide-Over Detail Drawer (`520 px`):** Click any edge, mutation, or target (or use arrow keys in the table) to inspect Convergence, Windows, Replicates, Overlap (`O_ij`), Boresch diagnostics, or Structure, navigate `Prev`/`Next`, **Exclude / Restore**, or open the **Resubmit** dialog.
- **Single Export Figure Dialog (`SVG`, `PDF`, `PNG`):** Hover any plot for its clean modebar or click any card **`⤓`** button to open one shared Export Figure dialog supporting journal widths (`85 mm`, `114 mm`, `174 mm`, or `Custom`), `300 / 600 DPI` (PNG), and white (`#FFFFFF`) or transparent backgrounds.
- **Lightweight Demo Data Pack (`gui_demo_data/`):** Pick **`Demo Data`** inside **Open Project** (or click a **Try a Demo** pill on Home, or pass `--project ../gui_demo_data/<folder>`) to explore all 6 pre-completed datasets (`~34 MB` total): `01_qligfep_windowed_tyk2`, `02_qligfep_windowed_5ht2a_2cb_2ch`, `03_qligfep_neq_tyk2`, `04_qresfep_t4l`, `05_qabfe_eq_batch`, and `06_qabfe_neq`.

---

## 3. Running on an HPC Cluster via SSH Port-Forwarding

To run `qfep-gui` directly against directories stored on an HPC login or interactive compute node without copying multi-GB trajectories locally:

1. Start an SSH tunnel from your local workstation:

   ```bash
   ssh -N -L 8050:localhost:8050 <user>@<cluster-login-node>
   ```

2. In your SSH session on the cluster, start the GUI bound to loopback (`127.0.0.1`):

   ```bash
   qfep-gui --host 127.0.0.1 --port 8050 --project /projects/.../my_campaign
   ```

3. Open **`http://127.0.0.1:8050`** in your local browser. All CSS, SVGs, and MD³ branding are bundled inside `QligFEP.gui` via `importlib.resources` with zero external CDN requests, so it works behind firewalled cluster networks.

---

## 4. Tier 1 Offline Bundles vs. Tier 2 OpenSSH `ControlMaster` Sync

### Tier 1 — Offline Cluster Bundle Mode (Default)

Works universally with zero SSH configuration:

- **Setup:** Generates self-contained submission bundles (`submit_all.sh`, `qfep_project.json`) ready to copy to any cluster, or submits directly via `sbatch` (`DirectSlurmBackend`) when launched on an HPC node.
- **Results:** Inspects local or pulled-back directories (safely handling partial/running/crashed replicates) and writes targeted `resubmit_selected.sh` scripts (`--array=` failed replicates, extra replicates with fresh random seeds, or extended MD/λ-windows).

### Tier 2 — Opt-In SSH / Slurm Sync (`ControlMaster`)

To enable direct push/submit/`squeue`/pull inside the GUI while remaining compatible with institutional 2FA, YubiKey, and bastion jump hosts:

1. Configure OpenSSH `ControlMaster` in `~/.ssh/config`:

   ```sshconfig
   Host ilfgrid
       HostName hpc.example.edu
       User <your_username>
       ControlMaster auto
       ControlPath ~/.ssh/cm-%r@%h:%p
       ControlPersist 8h
   ```

2. Authenticate once in your terminal to open the multiplexed socket:

   ```bash
   ssh -fN ilfgrid
   ssh -O check ilfgrid
   ```

3. When an active socket is detected (`ssh -O check` exits `0` under `BatchMode=yes`), Tier 2 `SSHSlurmBackend`:
   - **Push Bundle:** `rsync -avz` excluding large trajectory files (`*.dcd`, `*.xtc`, `*.trr`).
   - **Submit / Resubmit:** `sbatch` / `submit_all.sh` / `resubmit_selected.sh`.
   - **Poll Queue:** Live `squeue` status (`PENDING`, `RUNNING`, `FAILED`).
   - **Pull Lightweight Results:** Filtered `rsync` fetching only `qfep.out`, `slurm*.out`, `*.boresch`, `*.fhe`, `abfe_results.*`, `neq_*.log`, `run_manifest.json`, and `qfep_project.json` — skipping `.dcd` trajectories unless explicitly requested.

If no `ControlMaster` socket is open, `qfep-gui` silently falls back to Tier 1 Offline Mode without blocking or failing.

---

## 5. Workflows, Accessibility & Offline Reports

<p align="center">
  <img src="assets/v3-qligfep-results.png" alt="QligFEP Results in Q-FEP GUI v3.0" width="760">
</p>

- **QligFEP (`Setup` & `Results`):** Ligands/protein step (`Build Map`, aligned 2D overview, `~160 px` sphere placeholder), interactive `480 px` **Perturbation Map** editor (`Add Edge`, `Remove`, `Close Cycles`, **Suggest Intermediate** compound designer modal), folded `3fs` HMR / Fast Nonbonded / **Compact Outputs & Scratch Dir** switches, and linked selection across Map, AG Grid triage, correlation plots, and the `520 px` Edge Drawer (**Convergence**, **Windows**, **Replicates**, **Notes**).

<p align="center">
  <img src="assets/v3-qresfep-results.png" alt="QresFEP Results in Q-FEP GUI v3.0" width="760">
</p>

- **QresFEP (`Setup` & `Results`):** PDB residue parser, Alanine Scan generator, `-cog` vs per-mutation sphere boundary validation, folded HMR / **Output Compaction & Scratch Dir** switches, `ΔΔG` by residue bar chart, experimental correlation scatter, and slide-over Mutation Drawer with 4-panel Protein/Tripeptide `FEP1`/`FEP2` curves and 3D receptor `ΔΔG` heatmap (`↺ Reset View`).

<p align="center">
  <img src="assets/v3-qabfe-results.png" alt="Q-ABFE Batch Results in Q-FEP GUI v3.0" width="760">
</p>

- **Q-ABFE (`Setup` & `Results`):** `abfe`/`hydration` and `eq`/`neq` setup with folded `3fs` HMR, HMR on Q-atoms, Fast Nonbonded, and **`--compact-outputs`**, Boresch anchor preview + collinearity margins (`< 20°` / `> 160°`) + `↺ Reset View`, Batch view (`ΔG_bind` bars + Targets table + correlation + slide-over Cycle/Overlap/Convergence/Boresch drawer), and Single Run view (Cycle, Overlap, Convergence, and Boresch tabs directly in the main area).
- **Settings → Cluster Profiles:** Click **`⚙`** in the top bar to inspect built-in `CLUSTER_DICT` profiles (`CSB`, `SNELLIUS`, `ILF`, `ILF_SERIAL`, `LOCAL`, etc.) and edit or persist `NODES`, `NTASKS`, `ACCOUNT`, `TIME`, `MODULES`, `SCRATCH_DIR`, `COMPACT_OUTPUTS`, and `ARCHIVE_LOGS` to `~/.qgui/clusters.json`.
- **WCAG 2.2 AA & Colorblind-Safe Encoding:** Convergence grades pair hue, symbol, and line style (`● Good` `#028E99` teal solid, `▲ Fair` `#EA6302` amber dashed, `✕ Bad` `#C13536` crimson dotted, `○ Missing` `#8C97A9` slate thin-dashed) — never red-vs-green — with `>= 4.5:1` contrast, `>= 24 px` interactive hit targets, accessible names on all icon controls, and `0 px` horizontal overflow.
- **Offline Reports & Publication Figures (`QligFEP.gui.reports`):** Export standalone zero-CDN HTML convergence reports (`generate_convergence_report`) or MD³ Publication Figure bundles (`export_workflow_publication_bundle`) with `#FFFFFF` backgrounds, `Arial` typography, and the MD³ working palette.
