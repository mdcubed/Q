#!/bin/bash
#
#SBATCH --nodes=NODES
#SBATCH --ntasks-per-node=NTASKS
#SBATCH --mem-per-cpu=512
#SBATCH -A ACCOUNT
#              d-hh:mm:ss
#SBATCH --time=TIME
#SBATCH -J JOBNAME
#SBATCH --array=1-TOTAL_JOBS
#SBATCH -o slurm.run%a.%N.%j.out

# SLURM / local job script for file-based Hamiltonian Replica Exchange (HREX)
# using one serial qdyn per lambda window via QligFEP.pipeline.hrex_driver.

temperatures=(TEMP_VAR)
seeds=(RANDOM_SEEDS)
runs=${#seeds[@]}
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    workdir="${SLURM_SUBMIT_DIR%/inputfiles}"
else
    workdir="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
inputfiles="$workdir/inputfiles"
fepfiles=(FEPS)
QFEP_SCRATCH_BASE="SCRATCH_DIR_VAR"
QFEP_ARCHIVE_LOGS=ARCHIVE_LOGS_VAR
QFEP_COMPACT_OUTPUTS=COMPACT_OUTPUTS_VAR

HREX_SEGMENTS="${HREX_SEGMENTS:-20}"
HREX_SEGMENT_STEPS="${HREX_SEGMENT_STEPS:-500}"
HREX_ENERGY_INTERVAL="${HREX_ENERGY_INTERVAL:-10}"
HREX_THERMOSTAT="${HREX_THERMOSTAT:-csvr}"
HREX_TAU_T="${HREX_TAU_T:-100.0}"
HREX_AUTO_LENGTHEN="${HREX_AUTO_LENGTHEN:-1}"

resolve_scratch_base() {
    local base="$1"
    local user_tag="${USER:-$(id -un 2>/dev/null || echo user)}"
    local candidate=""
    local probe=""
    for parent in "$base" "${TMPDIR:-/tmp}"; do
        [ -n "$parent" ] || continue
        candidate="${parent%/}/$user_tag"
        if mkdir -p "$candidate" 2>/dev/null; then
            probe="$candidate/.qfep_write_probe.$$.$RANDOM"
            if : > "$probe" 2>/dev/null; then
                rm -f -- "$probe"
                printf '%s\n' "$candidate"
                return 0
            fi
        fi
    done
    return 1
}

active_scratch_dir=""
active_rundir=""

if [ "$runs" -eq 0 ] || [ ${#temperatures[@]} -eq 0 ] || [ ${#seeds[@]} -eq 0 ]; then
    echo "Error: temperatures, seeds, or runs not configured"
    exit 1
fi

TID=$(( ${SLURM_ARRAY_TASK_ID:-1} - 1 ))
temp_idx=$((TID / runs))
run_num=$((TID % runs + 1))

if [ "$temp_idx" -ge ${#temperatures[@]} ] || [ $((run_num - 1)) -ge ${#seeds[@]} ]; then
    echo "Error: Task index out of bounds (temp_idx=$temp_idx, run_num=$run_num)"
    exit 1
fi

temperature="${temperatures[$temp_idx]}"
seed="${seeds[$run_num-1]}"

## Load modules for qdyn / qdynp
MODULES

## Define serial qdyn location (fallback to QDYN if QDYN_NEQ unset)
QDYN_NEQ
if [ -z "${qdyn:-}" ]; then
    QDYN
fi

set -eo pipefail
export OMP_NUM_THREADS=1

starttime=$(date +%s)
starttime_readable=$(date)

# Keep footer keys in sync with run.sh / run_neq.sh for QligFEP.IO.read_slurm_diagnostics.
write_footer() {
    rc=$?
    if [ "$rc" -ne 0 ] && [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ -n "${active_rundir:-}" ] && [ "$active_scratch_dir" != "$active_rundir" ]; then
        mkdir -p "$active_rundir"
        for diag in "$active_scratch_dir"/*.log "$active_scratch_dir"/*.tar.gz "$active_scratch_dir"/*.gz \
                    "$active_scratch_dir"/energies.npz "$active_scratch_dir"/hrex_summary.json \
                    "$active_scratch_dir"/*.status; do
            [ -f "$diag" ] && cp -f -- "$diag" "$active_rundir/" 2>/dev/null || true
        done
    fi
    if [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ "$active_scratch_dir" != "${active_rundir:-}" ]; then
        rm -rf -- "$active_scratch_dir" 2>/dev/null || true
    fi
    endtime=$(date +%s)
    runtime=$((endtime - starttime))
    echo "#    EXPRESS LOG for jobid: ${SLURM_JOB_ID:-local}"
    echo "#    Slurm tasks: ${SLURM_NTASKS:-1}"
    echo "#    Starttime: $starttime_readable"
    echo "#    Endtime: $(date)"
    echo "#    Runtime: $((runtime / 3600))h:$((runtime % 3600 / 60))m:$((runtime % 60))s"
    echo "#    Random seed: ${seed:-unknown}"
    echo "#    Replicate Number: ${run_num:-unknown}"
    echo "#    Working Directory: ${workdir:-unknown}"
    echo "#    Exit status: $rc"
}
trap write_footer EXIT

resolve_python() {
    if command -v qligfep_analyze >/dev/null 2>&1; then
        local bin shebang py_cand
        bin="$(command -v qligfep_analyze)"
        shebang="$(head -n 1 "$bin" 2>/dev/null || true)"
        case "$shebang" in
            '#!'*)
                py_cand="${shebang#\#!}"
                py_cand="${py_cand%% *}"
                if [ -x "$py_cand" ]; then
                    printf '%s\n' "$py_cand"
                    return 0
                fi
                ;;
        esac
    fi
    command -v python3 || command -v python
}

py_cmd="$(resolve_python)"
if [ -z "$py_cmd" ]; then
    echo "Error: could not locate python3 interpreter for QligFEP.pipeline.hrex_driver"
    exit 1
fi

length=$((${#fepfiles[@]} - 1))
for index in $(seq 0 "$length"); do
    fepfile="${fepfiles[$index]}"
    fepdir="$workdir/FEP$((index+1))"
    tempdir="$fepdir/$temperature"
    rundir="$tempdir/$run_num"
    mkdir -p "$rundir"
    active_rundir="$rundir"
    execdir="$rundir"

    if [ -n "$QFEP_SCRATCH_BASE" ]; then
        if scratch_root=$(resolve_scratch_base "$QFEP_SCRATCH_BASE"); then
            execdir="$scratch_root/qfep_hrex_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}_fep$((index+1))"
            mkdir -p "$execdir"
            active_scratch_dir="$execdir"
        else
            active_scratch_dir=""
        fi
    else
        active_scratch_dir=""
    fi
    cd "$execdir" || exit 1

    cp "$inputfiles"/md*.inp .
    cp "$inputfiles"/*.top .
    [ -f "$inputfiles/qfep.inp" ] && cp "$inputfiles/qfep.inp" .
    cp "$inputfiles/$fepfile" .

    if [ "$index" -lt 1 ]; then
        cp "$inputfiles"/eq*.inp .
        sed -i "s/SEED_VAR/$seed/" eq1.inp
    else
        lastfep="FEP$index"
        cp "$workdir/$lastfep/$temperature/$run_num/eq5.re" "$execdir/eq5.re"
    fi
    sed -i "s/T_VAR/$temperature/g" ./*.inp
    sed -i "s/FEP_VAR/$fepfile/g" ./*.inp

    if [ "$index" -lt 1 ]; then
#EQ_FILES
        for eq_log in eq*.log; do
            [ -f "$eq_log" ] || continue
            if ! grep -q "terminated normally" "$eq_log" 2>/dev/null; then
                echo "ERROR: equilibration failed in $eq_log"
                exit 1
            fi
        done
    fi

    hrex_args=(
        -m QligFEP.pipeline.hrex_driver
        --workdir "$execdir"
        --qdyn "${qdyn:-qdyn}"
        --replicate "$run_num"
        --temperature "$temperature"
        --base-seed "$seed"
        --segments "$HREX_SEGMENTS"
        --segment-steps "$HREX_SEGMENT_STEPS"
        --energy-interval "$HREX_ENERGY_INTERVAL"
        --thermostat "$HREX_THERMOSTAT"
        --tau-t "$HREX_TAU_T"
    )
    [ -f "$execdir/eq5.re" ] && hrex_args+=(--eq-restart "$execdir/eq5.re")
    [ -n "${SLURM_NTASKS:-}" ] && hrex_args+=(--workers "$SLURM_NTASKS")
    [ "$HREX_AUTO_LENGTHEN" = "0" ] && hrex_args+=(--no-auto-lengthen)

    "$py_cmd" "${hrex_args[@]}"

#CLEANUP
    if [ "${QFEP_COMPACT_OUTPUTS:-0}" -eq 1 ]; then
        if [ "${QFEP_ARCHIVE_LOGS:-0}" -eq 1 ]; then
            tar -czf "hrex_logs_rep${run_num}.tar.gz" eq*.log hrex_win_*/seg_*.log 2>/dev/null || true
        fi
        rm -rf -- hrex_win_*/seg_*.dcd hrex_win_*/seg_*.en hrex_win_*/seg_*.inp hrex_win_*/seg_*.log 2>/dev/null || true
    fi

    if [ -n "${active_scratch_dir:-}" ] && [ "$active_scratch_dir" != "$rundir" ]; then
        cp -f -- "$execdir/energies.npz" "$execdir/hrex_summary.json" "$rundir/" 2>/dev/null || true
        [ -f "$execdir/eq5.re" ] && cp -f -- "$execdir/eq5.re" "$rundir/"
        [ -f "$execdir/hrex_logs_rep${run_num}.tar.gz" ] && cp -f -- "$execdir/hrex_logs_rep${run_num}.tar.gz" "$rundir/"
        cd "$rundir" || exit 1
        rm -rf -- "$active_scratch_dir"
        active_scratch_dir=""
    fi
done
