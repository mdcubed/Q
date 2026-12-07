"""Smoke tests validating documented tutorial CLI commands and input paths."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from QligFEP.CLI import qabfe_cli
from QligFEP.CLI.parser_base import parse_arguments
from QligFEP.pipeline import analysis, qligfep_setup, qresfep_setup, workflow

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = ROOT / "tutorials"


@pytest.mark.parametrize(
    "rel_path",
    [
        "README.md",
        "qabfe/README.md",
        "gui/README.md",
        "Tyk2/README.md",
        "Tyk2/neq2/README.md",
        "soluble/README.md",
        "soluble/inputs/system.pdb",
        "soluble/inputs/ligands.sdf",
        "soluble/inputs/2LZM_prep.pdb",
        "membrane/README.md",
        "membrane/inputs/system.pdb.gz",
        "membrane/inputs/ligands.sdf",
    ],
)
def test_tutorial_paths_exist(rel_path: str):
    assert (TUTORIALS / rel_path).is_file(), f"Missing tutorial file: {TUTORIALS / rel_path}"


def test_tutorial_cli_invocations_parse_cleanly():
    setup_fep_eq = "-FF AMBER14sb -r 25 -ts 2fs -j lomap.json -clean dcd -rs 42 -c SNELLIUS"
    parse_arguments("setupFEP", shlex.split(setup_fep_eq))
    setup_fep_neq = (
        "-FF AMBER14sb -r 25 -ts 2fs -j lomap.json -rs 42 -c SNELLIUS "
        "--neq --neq-reps 5 --neq-steps 50000 --neq-eq-steps 1000 --neq-relax-steps 5000 "
        "-L 8 --neq-schedule sigmoidal"
    )
    parse_arguments("setupFEP", shlex.split(setup_fep_neq))

    ql_p = qligfep_setup.parser()
    ql_p.parse_args(
        shlex.split(
            "--system inputs/system.pdb --ligands inputs/ligands.sdf "
            "--align-to benzene --exp-key dG_exp --replicates 3 -c SNELLIUS --out bnz_tol"
        )
    )
    ql_p.parse_args(
        shlex.split(
            "--neq --system inputs/system.pdb --ligands inputs/ligands.sdf "
            "--align-to benzene --replicates 3 -c SNELLIUS --out bnz_tol_neq"
        )
    )
    ql_p.parse_args(
        shlex.split(
            "--system inputs/system.pdb --ligands inputs/ligands.sdf "
            "--replicates 3 -c SNELLIUS --out 2cb_2ch --slurm --dry-run"
        )
    )

    qresfep_setup.parse_args(
        shlex.split(
            "--system inputs/2LZM_prep.pdb --mutations L39A --chain A "
            "--ff OPLSAAM --replicates 3 -c SNELLIUS --out L39A"
        )
    )
    qresfep_setup.parse_args(
        shlex.split(
            "--system inputs/system.pdb --ligands inputs/ligands.sdf --cofactor 2cb "
            "--mutations S242A --chain R --ff OPLSAAM --ligand-params ffld "
            "--replicates 3 --eq5-steps 1250000 -c SNELLIUS --out S242A --dry-run"
        )
    )

    qa_setup = qabfe_cli.build_setup_parser()
    qa_setup.parse_args(
        shlex.split(
            "--protocol eq --mode hydration --ligand ligand.sdf --lig-resname LIG "
            "--charge-mode none -c ILF_SERIAL --timestep 3fs --hmr-mass 2.5 "
            "--fast-nonbond on --nb-precision double --prod-steps 33333 "
            "--smoke --dry-run --skip-pb -o hyd_smoke"
        )
    )
    qa_setup.parse_args(
        shlex.split(
            "--protocol neq --mode abfe --ligand ligand.sdf --protein complex_amber.pdb "
            "--lig-resname UNK --charge-mode coion -c ILF_SERIAL -r 5 "
            "--timestep 3fs --hmr-mass 2.5 --fast-nonbond on --nb-precision double "
            "--eq-prod-steps 166667 --n-switches 100 --switch-steps 166667 --work-interval 100 "
            "-o abfe_neq_prod"
        )
    )
    qa_an = qabfe_cli.build_analyze_parser()
    qa_an.parse_args(shlex.split("abfe_prod --protocol eq --skip 0 --stride 1"))
    qa_an.parse_args(shlex.split("abfe_neq_prod --protocol neq --n-boot 200"))

    workflow.parser().parse_args(shlex.split("bnz_tol/4_fep -r 1 --dry-run"))
    analysis.parser().parse_args(
        shlex.split("windowed precomputed/4_fep --target bnz_tol --exp-key ddg_value --no-convergence")
    )
    analysis.parser().parse_args(shlex.split("neq precomputed/4_fep"))
    analysis.parser().parse_args(shlex.split("resfep precomputed/legs --no-convergence"))
