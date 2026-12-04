import shlex
import warnings
from multiprocessing import cpu_count
from typing import Any, Dict, Mapping, Optional

from QligFEP import SRC


def nljoin(list_strings):  # nl for new line
    return "\n".join(list_strings) + "\n"


ROOT_DIR = SRC / "QligFEP"

# The directories to the input FF and run related input files are given here
FF_DIR = ROOT_DIR / "FF"
INPUT_DIR = ROOT_DIR / "INPUTS"
# Dicionary of locations of Q executables
Q_DIR = SRC / "q6"
BIN = Q_DIR / "bin/q6"

if not BIN.exists():
    warnings.warn(
        f"Could not find {BIN}. Compile Q binaries in {Q_DIR} before running simulations.",
        RuntimeWarning,
        stacklevel=2,
    )

# some example schrodinger directory
SCHROD_DIR = r"/mnt/c/Program\sFiles/Schrodinger2022-2/"

# quick fix to run .exe files on wsl
EXE = ".exe"

def format_shell_var(var_name: str, cmd_or_path: str) -> str:
    """Return a shell assignment ``var=value`` safely quoting paths with spaces."""
    raw = str(cmd_or_path)
    prefix = f"{var_name}="
    if raw.startswith(prefix):
        raw = raw[len(prefix):]
    return f"{var_name}={shlex.quote(raw)}"


def quote_shell_assignment_or_cmd(expr: str) -> str:
    """Safely quote ``var=path`` or bare command path for shell scripts."""
    raw = str(expr).strip()
    if "=" in raw and not raw.startswith("="):
        var_name, rhs = raw.split("=", 1)
        if var_name.isidentifier():
            if len(rhs) >= 2 and ((rhs[0] == "'" and rhs[-1] == "'") or (rhs[0] == '"' and rhs[-1] == '"')):
                return raw
            return f"{var_name}={shlex.quote(rhs)}"
    if len(raw) >= 2 and ((raw[0] == "'" and raw[-1] == "'") or (raw[0] == '"' and raw[-1] == '"')):
        return raw
    return shlex.quote(raw)


def format_slurm_time_block(
    cluster_cfg: Mapping[str, Any] | str,
    cpus_per_task: Any = None,
) -> str:
    """Return ``TIME`` plus ``#SBATCH --cpus-per-task=...`` from ``CPUS_PER_TASK``.

    Accepts either a cluster config mapping (matching ``QFEP``) or ``(time_val, cpus_per_task)``,
    preserving legacy profiles whose ``TIME`` already embeds ``--cpus-per-task``.
    """
    if isinstance(cluster_cfg, Mapping):
        time_val = str(cluster_cfg.get("TIME") or "0-12:00:00").rstrip("\n")
        cpus = cluster_cfg.get("CPUS_PER_TASK") if cpus_per_task is None else cpus_per_task
    else:
        time_val = str(cluster_cfg or "0-12:00:00").rstrip("\n")
        cpus = cpus_per_task
    if cpus not in (None, "") and "--cpus-per-task" not in time_val:
        return f"{time_val}\n#SBATCH --cpus-per-task={int(cpus)}"
    return time_val


Q_PATHS = {
    # Windowed FEP run templates use $qdyn as the profile's primary engine (the MPI
    # qdynp on clusters, the serial qdyn on LOCAL).
    "QDYN": format_shell_var("qdyn", str((BIN / "qdynp").absolute())),
    # Non-equilibrium runs drive both engines by name: $qdynp (parallel) for the
    # fixed-lambda equilibration and $qdyn (serial) for the lambda switches, which select
    # NEQ mode from the input's [lambda_scaling] section. The standalone qdyn_neq binary
    # no longer exists -- the switch is the consolidated serial qdyn.
    "QDYNP": format_shell_var("qdynp", str((BIN / "qdynp").absolute())),
    "QDYN_NEQ": format_shell_var("qdyn", str((BIN / "qdyn").absolute())),
    "QPREP": shlex.quote(str(BIN / "qprep")),
    "QFEP": shlex.quote(str(BIN / "qfep")),
    "QCALC": shlex.quote(str(BIN / "qcalc")),
}

# Bare paths for local execution (Python template handles formatting, not shell assignment)
Q_PATHS_LOCAL = {
    "QDYN": shlex.quote(str((BIN / "qdyn").absolute())),
    "QPREP": shlex.quote(str(BIN / "qprep")),
    "QFEP": shlex.quote(str(BIN / "qfep")),
    "QCALC": shlex.quote(str(BIN / "qcalc")),
}

Q_PATHS_LOCALP = {
    "QDYN": shlex.quote(str((BIN / "qdynp").absolute())),
    "QPREP": shlex.quote(str(BIN / "qprep")),
    "QFEP": shlex.quote(str(BIN / "qfep")),
    "QCALC": shlex.quote(str(BIN / "qcalc")),
}

CONFIGS = {
    "ROOT_DIR": str(ROOT_DIR),
    "FF_DIR": str(FF_DIR),
    "INPUT_DIR": str(INPUT_DIR),
    "Q_DIR": str(Q_DIR),
    "BIN": str(BIN),
    "SCHROD_DIR": str(SCHROD_DIR),
    **Q_PATHS,
}
# CLUSTER INPUTS. To add your own cluster, use the same input as below
CSB = {
    "NODES": "1",
    "NTASKS": "8",
    "TIME": "0-12:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["module purge", "module load Q/6.0.1_ME"]),
    **Q_PATHS,
}

# CLUSTER INPUTS. To add your own cluster, use the same input as below
SNELLIUS = {
    "NODES": "1",
    "NTASKS": "16",
    "TIME": "0-08:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(
        [
            "module purge",
            "module load 2023",
            "module load AOCC/4.0.0-GCCcore-12.3.0",
            "module load OpenMPI/4.1.5-GCC-12.3.0",
        ]
    ),
    **Q_PATHS,
}

ALICE = {
    "MAINDIR": Q_DIR,
    "NODES": "1",
    "NTASKS": "24",
    "TIME": "0-3:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["module load OpenMPI/3.1.3-GCC-8.2.0-2.31.1"]),
    **Q_PATHS,
}


HEBBE = {
    "NODES": "1",
    "NTASKS": "20",
    "TIME": "0-02:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["module load GCC/5.4.0-2.26", "module load OpenMPI/1.10.3"]),
    "ACCOUNT": "SNIC2018-2-3",
    **Q_PATHS,
}

KEBNE = {
    "NODES": "1",
    "NTASKS": "28",
    "TIME": "0-04:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["module load gompi/2017b"]),
    "ACCOUNT": "SNIC2018-2-3",
    **Q_PATHS,
}

STALLO = {
    "NODES": "1",
    "NTASKS": "20",
    "TIME": "0-12:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["module load impi/2018.1.163-iccifort-2018.1.163-GCC-6.4.0-2.28"]),
    "ACCOUNT": "nn4654K",
    **Q_PATHS,
}

UPPMAX = {
    "NODES": "1",
    "NTASKS": "20",
    "TIME": "0-24:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["gcc/9.2.0", "openmpi/4.0.2"]),
    "ACCOUNT": "snic2018-2-3",
    **Q_PATHS,
}

TETRA = {
    "NODES": "1",
    "NTASKS": "8",
    "TIME": "0-06:00:00",  # d-hh:mm:ss
    # Commented out because we're not compiling Q during the job runtime
    "MODULES": "# module load buildenv-gcc/2022a-eb\n",
    "ACCOUNT": "naiss2023-3-5",
    **Q_PATHS,
}

DARDEL = {
    "NODES": "1",
    "NTASKS": "8",
    "TIME": "0-06:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(["# module purge", "# module load cpe/23.12", "# module load PrgEnv-gnu/8.5.0"]),
    "ACCOUNT": "naiss2023-3-5",
    **Q_PATHS,
}

HABROK = {
    "NODES": "1",
    "NTASKS": "8",
    "TIME": "0-08:00:00",  # d-hh:mm:ss
    "MODULES": nljoin(
        [
            "module purge",
            "module load OpenMPI/4.1.4-GCC-11.3.0",
        ]
    ),
    **Q_PATHS,
}

ILF = {
    # ILFGrid (University of Copenhagen). cpu_jobs has no time limit (MaxTime=UNLIMITED); the run templates
    # only expose TIME on the `#SBATCH --time=TIME` line, so the partition and QoS directives are appended here.
    # Slurm here counts hardware threads as CPUs (CR_CPU_MEMORY): 8 tasks would land on 4 physical cores and the
    # templates' `mpirun --map-by core --bind-to core` aborts, so 2 CPUs per task give one core per rank.
    "NODES": "1",
    "NTASKS": "8",
    "TIME": nljoin(["UNLIMITED", "#SBATCH --partition=cpu_jobs", "#SBATCH --qos=cpu"]).rstrip("\n"),
    "CPUS_PER_TASK": "2",
    "MODULES": nljoin(
        [
            "[ -f /etc/profile.d/2-modulepath.sh ] && source /etc/profile.d/2-modulepath.sh",
            "[ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh",
            "module purge",
            "module load openmpi/4.1.0",
        ]
    ),
    "SCRATCH_DIR": "/scratch",
    "ARCHIVE_LOGS": True,
    "COMPACT_OUTPUTS": True,
    **Q_PATHS,
}

ILF_SERIAL = {
    # 1-core serial Q6 profile on ILFGrid (optimal for AVX-512 fast_nonbond + HMR on small/medium spheres).
    "NODES": "1",
    "NTASKS": "1",
    "TIME": nljoin(["UNLIMITED", "#SBATCH --partition=cpu_jobs", "#SBATCH --qos=cpu"]).rstrip("\n"),
    "CPUS_PER_TASK": "2",
    "MODULES": nljoin(
        [
            "[ -f /etc/profile.d/2-modulepath.sh ] && source /etc/profile.d/2-modulepath.sh",
            "[ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh",
            "module purge",
            "module load openmpi/4.1.0",
        ]
    ),
    "SCRATCH_DIR": "/scratch",
    "ARCHIVE_LOGS": True,
    "COMPACT_OUTPUTS": True,
    "USE_MPI": False,
    "QDYN": format_shell_var("qdyn", str((BIN / "qdyn").absolute())),
    "QDYNP": Q_PATHS["QDYNP"],
    "QDYN_NEQ": Q_PATHS["QDYN_NEQ"],
    "QPREP": Q_PATHS["QPREP"],
    "QFEP": Q_PATHS["QFEP"],
    "QCALC": Q_PATHS["QCALC"],
}

LOCAL = {
    "NODES": "1",
    "NTASKS": "1",
    "TIME": "0-24:00:00",  # d-hh:mm:ss
    "MODULES": "\n",
    "USE_MPI": False,
    **Q_PATHS_LOCAL,
}

LOCALP = {
    "NODES": "1",
    "NTASKS": str(cpu_count()),
    "TIME": "0-24:00:00",  # d-hh:mm:ss
    "MODULES": "\n",
    "USE_MPI": True,
    **Q_PATHS_LOCALP,
}

CLUSTER_DICT = {
    "CSB": CSB,
    "SNELLIUS": SNELLIUS,
    "ALICE": ALICE,
    "HEBBE": HEBBE,
    "KEBNE": KEBNE,
    "STALLO": STALLO,
    "UPPMAX": UPPMAX,
    "TETRA": TETRA,
    "DARDEL": DARDEL,
    "HABROK": HABROK,
    "ILF": ILF,
    "ILF_SERIAL": ILF_SERIAL,
    "LOCAL": LOCAL,
    "LOCALP": LOCALP,
}


def resolve_io_options(
    cluster_cfg: Mapping[str, Any],
    *,
    compact_outputs: Optional[bool] = None,
    archive_logs: Optional[bool] = None,
    scratch_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve effective ``scratch_dir``, ``archive_logs``, and ``compact_outputs`` options."""
    resolved_compact = (
        bool(cluster_cfg.get("COMPACT_OUTPUTS", False))
        if compact_outputs is None
        else bool(compact_outputs)
    )
    if archive_logs is not None:
        resolved_archive = bool(archive_logs)
    elif compact_outputs is not None:
        resolved_archive = bool(compact_outputs)
    else:
        resolved_archive = bool(cluster_cfg.get("ARCHIVE_LOGS", False))

    if scratch_dir is None:
        resolved_scratch = str(cluster_cfg.get("SCRATCH_DIR", "") or "").strip()
    else:
        s_val = str(scratch_dir).strip()
        resolved_scratch = "" if s_val.lower() in {"", "off", "none", "false"} else s_val

    return {
        "scratch_dir": resolved_scratch,
        "archive_logs": resolved_archive,
        "compact_outputs": resolved_compact,
    }
