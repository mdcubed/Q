<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/qfep-overlap-lockup-dark.svg">
    <img src="assets/qfep-overlap-lockup-blue.svg" alt="Q-FEP GUI — Interactive MD³ Workbench" width="320">
  </picture>
</p>

# Q-FEP GUI v2.0 — Interactive Workbench User Guide

**Q-FEP GUI** is an offline-first, Plotly Dash + MD³-themed workbench uniting **`QligFEP`** (ligand RBFE), **`QresFEP`** (protein residue mutation FEP), and **`Q-ABFE`** (absolute binding & hydration free energy), plus **Settings → Cluster Profiles**.

Base **Q** / **QligFEP** / **QresFEP** / **Q-ABFE** CLI workflows remain completely lightweight and usable without GUI dependencies installed.

---

## 1. Installation

Install the optional `[gui]` extras inside your environment from the `Q` repository root:

```bash
pip install -e ".[gui]"
```

This installs `dash>=2.17`, `dash-bootstrap-components>=1.6`, `dash-cytoscape>=1.0`, `dash-ag-grid>=31.0`, `dash-molstar>=1.0`, and `plotly>=5.22`.

Verify the CLI entrypoint works:

```bash
qfep-gui --help
```

*(If `[gui]` is not installed, `qfep-gui` prints a clear `pip install -e ".[gui]"` instruction and exits cleanly without breaking base CLI tools.)*

---

## 2. Launching Locally

Launch the workbench on `http://127.0.0.1:8050`:

```bash
qfep-gui
```

Optional startup flags:

```bash
qfep-gui --project /path/to/fep_project --theme light --host 127.0.0.1 --port 8050
```

- `--theme {light,dark}`: Light theme (`#FBF9F3` cream + `#2A5A99` blue accent, zero gold) or Dark theme (`#0B1A33` navy + cream/`#D4AF5A` gold accents), persisted in browser `localStorage`.
- `--project <dir>`: Auto-loads `qfep_project.json` or auto-detects `QligFEP` (`1.water` + `2.protein` / `4_fep/`), `QresFEP` (`protein` + `tripeptide` / `legs/`), and `Q-ABFE` (`run_manifest.json` / `water` + `complex` / batch parent directories).

### Starting Page, Menus, Workspace Browser & Demo Pack

- **Starting Page & Big Method Chooser:** Opens with **New Project**, **Open Project**, and **Quick Open** recents/demos, plus desktop dropdown menus (**File · Method · View · Settings**). **New Project** presents large `QligFEP`, `QresFEP`, and `Q-ABFE` method cards; clicking a card opens its Mode A Setup workspace.
- **Sticky Header, Context Bar & 6-Region Analysis Shell:** Inside the workspace, a single segmented **Setup / Analyze** switch toggles Mode A vs Mode B. Mode B uses a responsive 6-region shell (`200 px` sticky On-This-Page section index, `>= 640 px` main column, `320 px` sticky Inspector collapsing to a `40 px` drawer rail below `1440 px`, and a `32 px` activity footer).
- **Directory Browser (`Browse`):** Browse server/local folders with breadcrumbs, quick filter, parent navigation, workflow badges, and one-click bookmarks (**Demo Data**, **Tutorials**, **Current Workspace**, **Home**). Clicking **Select & Load Folder** updates the workspace bar and closes the modal.
- **Non-Blocking Load & Activity Dock:** Dataset parsing executes asynchronously in `JobRunner` while an animated progress banner shows `%`, step label, elapsed wall time, and ETA (`md3-progress-banner`). Completion automatically syncs `md3-project-store` and activates the matching workflow tab (`QligFEP`, `QresFEP`, or `Q-ABFE`), while the bottom **Activity Dock** (`md3-activity-dock`) provides instant access to streaming Job Logs.
- **Export Figure (`SVG`, `PDF`, `PNG`):** Open from **File → Export Figure** or any plot card's **Export Figure** ghost button to export at journal widths (`85 mm`, `114 mm`, `174 mm`, or `Custom`), `300 / 600 DPI` (PNG), and opaque/transparent background.
- **Lightweight Demo Data Pack (`gui_demo_data/`):** Pick **`Demo Data`** inside `Browse` (or pass `--project ../gui_demo_data/<folder>`) to explore all 6 pre-completed datasets (`~34 MB` total): `01_qligfep_windowed_tyk2`, `02_qligfep_windowed_5ht2a_2cb_2ch`, `03_qligfep_neq_tyk2`, `04_qresfep_t4l`, `05_qabfe_eq_batch`, and `06_qabfe_neq`.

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

## 4. Tier 1 Offline Mode vs. Tier 2 OpenSSH `ControlMaster` Sync

### Tier 1 — Offline Cluster Bundle Mode (Default)

Works universally with zero SSH configuration:

- **Mode A (Setup & Export):** Generates self-contained submission bundles (`submit_all.sh`, `qfep_project.json`) ready to copy to any cluster.
- **Mode B (Load Results & Analyze):** Inspects local or pulled-back directories (safely handling partial/running/crashed replicates) and writes targeted `resubmit_selected.sh` scripts (`--array=` failed replicates, extra replicates with fresh random seeds, or extended MD/λ-windows).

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

## 5. Tabs, Visual Accessibility & Offline Reports

- **QligFEP:** Protein/sphere setup (`↺ Reset View`), aligned 2D ligand overview, interactive perturbation map editor (`Add Edge` / `Remove Edge` with immediate RDKit MCS/LOMAP similarity scores + **Intermediate Compound Designer**), ON/OFF toggles & labeled settings (`3fs` HMR, Fast Nonbonded, **Output Compaction & Scratch Dir**), **`DirectSlurmBackend`** auto-submission on HPC vs offline Slurm bundles locally, linked selection across map / AG Grid triage (`● Good`, `▲ Fair`, `✕ Bad` filter chips) / `qfep`-templated correlation plots / Sticky Edge Inspector / Edge Deep-Dive, and reversible exclusions with bottom restore banner.
- **QresFEP:** PDB residue parser, Alanine Scan generator, `-cog` vs per-mutation sphere boundary check, ON/OFF switches for HMR / **Output Compaction & Node-Local Scratch Dir**, sticky **Mutation Inspector**, 3D mutation `ΔΔG` heatmap (`↺ Reset View`), and 4-panel Protein/Tripeptide `FEP1`/`FEP2` stage convergence curves.
- **Q-ABFE:** `abfe`/`hydration` and `eq`/`neq` setup (ON/OFF toggles for `3fs` HMR, Fast Nonbonded, and **`--compact-outputs`** + **Node-Local Scratch Dir** override), 3D Boresch anchor preview + collinearity warnings (`< 20°` / `> 160°`) + `↺ Reset View`, sticky **Cycle Inspector**, thermodynamic cycle waterfall, MBAR overlap matrix `O_ij` (`< 0.03` highlighting), and multi-ligand batch analysis.
- **Cluster Profiles (Settings Modal / Tab):** Inspect built-in `CLUSTER_DICT` profiles (`CSB`, `SNELLIUS`, `ILF`, `ILF_SERIAL`, `LOCAL`, etc.) and edit or persist `NODES`, `NTASKS`, `ACCOUNT`, `TIME`, `MODULES`, `SCRATCH_DIR`, `COMPACT_OUTPUTS`, and `ARCHIVE_LOGS` to `~/.qgui/clusters.json`.
- **Colorblind-Safe Encoding:** Convergence grades pair hue, symbol, and line style (`● Good` `#028E99` teal solid, `▲ Fair` `#EA6302` amber dashed, `✕ Bad` `#C13536` crimson dotted, `○ Missing` `#8C97A9` slate thin-dashed) — never red-vs-green.
- **Offline Reports & Publication Figures (`QligFEP.gui.reports`):** Export standalone zero-CDN HTML convergence reports (`generate_convergence_report`) or MD³ Publication Figure bundles (`export_workflow_publication_bundle`) with `#FFFFFF` backgrounds, `Arial` typography, and the MD³ working palette.
