"""Regression test for issue #131: heating of restrained atoms outside the sphere.

Excluded atoms are integrated under their positional restraints but do not
contribute to the free-atom temperature. Before the fix they were rescaled with
the factor computed from the free atoms only, which pumps kinetic energy into
the excluded region. ``excluded_thermostat separate`` (the default) couples them
to their own bath at the target temperature.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDYN = Path(os.environ.get("QDYN", PROJECT_ROOT / "src" / "q6" / "qdyn"))
TOPOLOGY = PROJECT_ROOT / "test" / "data" / "topology" / "ala_wat.top"
TARGET_K = 298.0

INPUT_TEMPLATE = """\
[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               {target}
bath_coupling             10
random_seed               971
initial_temperature       {target}
separate_scaling          on
{thermostat_line}
{hmr_line}
shake_solvent             on
shake_hydrogens           {shake_h}

[cut_offs]
solute_solute             10
solute_solvent            10
solvent_solvent           10
q_atom                    99
lrf                       99

[intervals]
non_bond                  25
output                    1000
temperature               10
energy                    0
trajectory                0

[files]
topology                  ala_wat.top
final                     final.re
"""


def _run(
    tmp_path: Path,
    mode: str | None,
    steps: int = 8000,
    stepsize: float = 1.0,
    hmr_mass: float = 0.0,
    shake_hydrogens: bool = False,
    name: str | None = None,
) -> str:
    workdir = tmp_path / (name or mode or "default")
    workdir.mkdir()
    shutil.copy(TOPOLOGY, workdir / TOPOLOGY.name)
    line = f"excluded_thermostat       {mode}" if mode else ""
    hmr_line = f"hmr_mass                  {hmr_mass}" if hmr_mass > 0.0 else ""
    (workdir / "md.inp").write_text(
        INPUT_TEMPLATE.format(
            steps=steps,
            stepsize=stepsize,
            target=TARGET_K,
            thermostat_line=line,
            hmr_line=hmr_line,
            shake_h="on" if shake_hydrogens else "off",
        )
    )
    result = subprocess.run(
        [str(QDYN), "md.inp"],
        cwd=workdir,
        text=True,
        capture_output=True,
        timeout=300,
    )
    log = result.stdout + result.stderr
    # Older engines may exit 0 on failure; require the normal-termination marker.
    assert "terminated normally" in log, log[-2000:]
    return log


def _late_excluded_temperature(log: str) -> float:
    values = [float(v) for v in re.findall(r"T_excl=\s*([-\d.]+)", log)]
    assert len(values) > 20, "excluded-atom temperature was not reported"
    return mean(values[len(values) // 2 :])


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDYN.is_file(), reason="qdyn must be compiled in src/q6 (or set QDYN)"),
]


def test_default_couples_excluded_atoms_to_their_own_bath(tmp_path):
    log = _run(tmp_path, None)
    assert "Excluded atoms coupled to their own heat bath." in log
    assert abs(_late_excluded_temperature(log) - TARGET_K) < 25.0


@pytest.mark.slow
def test_legacy_scaling_still_overheats_excluded_atoms(tmp_path):
    """Keeps the reproducer: the old coupling drives excluded atoms far above target."""
    legacy = _late_excluded_temperature(_run(tmp_path, "legacy", steps=20000))
    separate = _late_excluded_temperature(_run(tmp_path, "separate", steps=20000))
    assert legacy > 1.5 * TARGET_K
    assert legacy > separate + 150.0


def test_invalid_excluded_thermostat_is_rejected(tmp_path):
    workdir = tmp_path / "bogus"
    workdir.mkdir()
    shutil.copy(TOPOLOGY, workdir / TOPOLOGY.name)
    (workdir / "md.inp").write_text(
        INPUT_TEMPLATE.format(
            steps=10,
            stepsize=1.0,
            target=TARGET_K,
            thermostat_line="excluded_thermostat       bogus",
            hmr_line="",
            shake_h="off",
        )
    )
    result = subprocess.run(
        [str(QDYN), "md.inp"], cwd=workdir, text=True, capture_output=True, timeout=60
    )
    assert "terminated normally" not in result.stdout
    assert "excluded_thermostat must be separate, none or legacy" in result.stdout


def test_default_at_2fs_remains_separate_without_warning(tmp_path):
    log = _run(tmp_path, None, steps=200, stepsize=2.0, shake_hydrogens=True, name="default_2fs")
    assert "Excluded atoms coupled to their own heat bath." in log
    assert "parametric resonance" not in log


def test_default_above_2fs_remains_separate(tmp_path):
    """C14: omitted excluded_thermostat always defaults to 'separate', even at > 2.0 fs."""
    log = _run(
        tmp_path,
        None,
        steps=200,
        stepsize=3.0,
        hmr_mass=2.5,
        shake_hydrogens=True,
        name="default_3fs",
    )
    assert "Excluded atoms coupled to their own heat bath." in log
    assert ">>> WARNING: excluded_thermostat separate with stepsize > 2.0 fs" in log
    assert "parametric resonance" in log


def test_explicit_separate_above_2fs_is_honored_with_warning(tmp_path):
    log = _run(
        tmp_path,
        "separate",
        steps=200,
        stepsize=3.0,
        hmr_mass=2.5,
        shake_hydrogens=True,
        name="explicit_separate_3fs",
    )
    assert "Excluded atoms coupled to their own heat bath." in log
    assert ">>> WARNING: excluded_thermostat separate with stepsize > 2.0 fs" in log
    assert "parametric resonance" in log


def test_explicit_none_and_legacy_above_2fs_unchanged(tmp_path):
    log_none = _run(
        tmp_path,
        "none",
        steps=200,
        stepsize=3.0,
        hmr_mass=2.5,
        shake_hydrogens=True,
        name="explicit_none_3fs",
    )
    assert "Excluded atoms are not coupled to a heat bath.\n" in log_none
    assert "default for stepsize > 2.0 fs" not in log_none

    log_legacy = _run(
        tmp_path,
        "legacy",
        steps=200,
        stepsize=3.0,
        hmr_mass=2.5,
        shake_hydrogens=True,
        name="explicit_legacy_3fs",
    )
    assert ">>> WARNING: excluded_thermostat legacy scales excluded atoms" in log_legacy
