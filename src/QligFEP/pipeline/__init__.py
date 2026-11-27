"""Workflow tools around the QligFEP setup and analysis CLIs.

They take a calculation from a full-system PDB to a defended free energy, and each is a console
script (`<tool> -h` lists every option):

    qligfep_setup     ligand FEP (windowed, or NEQ2 with --neq) from a system PDB + ligand SDF:
                      name conversion by bond graph, sphere, ligand parameters, network, setupFEP
    qresfep_setup     QresFEP mutation legs (protein/tripeptide, or holo/apo/tripeptide with a ligand)
    qfep_workflow     submit, --status, --check (per-replicate diagnosis), --stage, --retry [--reseed]
    qfep_analysis     windowed | neq | resfep: check, stage, the Q analyser, convergence, summary
    qfep_convergence  windowed | neq: per-replicate and per-window convergence figures and flags
    qparams_ffld      OPLS_2005 ligand parameters from Schrodinger ffld_server (OPLS force fields)
    qpick_frame       the frame of an MD trajectory closest to the mean ligand pose

The tutorials in the repository's tutorials/ folder use them end to end.
"""
