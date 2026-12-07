#!/bin/bash
#
#SBATCH --nodes=NODES
#SBATCH --ntasks-per-node=NTASKS
#SBATCH --mem-per-cpu=512  # more than enough for 25A sphere size FEP
#SBATCH -A ACCOUNT 
#              d-hh:mm:ss
#SBATCH --time=TIME
#SBATCH -J JOBNAME
#SBATCH --array=1-TOTAL_JOBS
#SBATCH -o slurm.run%a.%N.%j.out

# Define your parameters
temperatures=(TEMP_VAR)
seeds=(RANDOM_SEEDS)
runs=${#seeds[@]}
restartfile=md_0000_1000.re
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  workdir="${SLURM_SUBMIT_DIR%/inputfiles}"
else
  workdir="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
inputfiles=$workdir/inputfiles
fepfiles=(FEPS)
QFEP_SCRATCH_BASE="SCRATCH_DIR_VAR"
QFEP_ARCHIVE_LOGS=ARCHIVE_LOGS_VAR
QFEP_COMPACT_OUTPUTS=COMPACT_OUTPUTS_VAR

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

_expand_cpulist() {
    local spec="$1"
    local part lo hi idx
    local -a cpus=()
    local -a parts=()
    IFS=',' read -ra parts <<< "$spec"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then
            lo="${part%-*}"
            hi="${part#*-}"
            for ((idx=lo; idx<=hi; idx++)); do
                cpus+=("$idx")
            done
        elif [ -n "$part" ]; then
            cpus+=("$part")
        fi
    done
    if [ ${#cpus[@]} -gt 0 ]; then
        printf '%s\n' "${cpus[@]}"
    fi
}

active_scratch_dir=""
active_rundir=""

# Debug prints
echo "Number of temperatures: ${#temperatures[@]}"
echo "Number of runs: $runs"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"

# Validate inputs
if [ -z "$runs" ] || [ "$runs" -eq 0 ]; then
    echo "Error: 'runs' variable is not set or is zero"
    exit 1
fi

if [ ${#temperatures[@]} -eq 0 ]; then
    echo "Error: No temperatures specified"
    exit 1
fi

if [ ${#seeds[@]} -eq 0 ]; then
    echo "Error: No seeds specified"
    exit 1
fi

# Calculate indices based on array task ID
NUMTEMPS=${#temperatures[@]}
TID=$((SLURM_ARRAY_TASK_ID - 1))  # Convert to 0-based indexing

# Calculate which temperature and run this job corresponds to
temp_idx=$((TID / runs))
run_num=$((TID % runs + 1))

# Validate indices
if [ $temp_idx -ge ${#temperatures[@]} ]; then
    echo "Error: Temperature index ($temp_idx) out of bounds"
    exit 1
fi

if [ $((run_num - 1)) -ge ${#seeds[@]} ]; then
    echo "Error: Run number ($run_num) exceeds number of seeds"
    exit 1
fi

# Get the actual values for this job
temperature=${temperatures[$temp_idx]}
seed=${seeds[$run_num-1]}

## Load modules for qdynp
MODULES

## define qdynp location
QDYN

# Fail on the first error, so a failed mpirun can't exit 0 and be recorded COMPLETED. Set after
# `module`, which returns non-zero on some stacks just for unload warnings.
set -eo pipefail
export OMP_NUM_THREADS=1

starttime=$(date +%s)
starttime_readable=$(date)

# Emitted from an EXIT trap so the footer is written even when set -e aborts the job midway.
# Keep in sync with run_neq.sh; parsed by QligFEP.IO.read_slurm_diagnostics.
write_footer() {
    rc=$?
    if [ "$rc" -ne 0 ] && [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ -n "${active_rundir:-}" ] && [ "$active_scratch_dir" != "$active_rundir" ]; then
        mkdir -p "$active_rundir"
        for diag in "$active_scratch_dir"/*.log "$active_scratch_dir"/*.tar.gz "$active_scratch_dir"/*.gz \
                    "$active_scratch_dir"/qfep.out "$active_scratch_dir"/foreign_bar.* \
                    "$active_scratch_dir"/energies.csv "$active_scratch_dir"/energies.npz "$active_scratch_dir"/*.status \
                    "$active_scratch_dir"/*.work "$active_scratch_dir"/*.done \
                    "$active_scratch_dir"/*.minimization; do
            [ -f "$diag" ] && cp -f -- "$diag" "$active_rundir/" 2>/dev/null || true
        done
    fi
    if [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ "$active_scratch_dir" != "${active_rundir:-}" ]; then
        rm -rf -- "$active_scratch_dir" 2>/dev/null || true
    fi
    endtime=$(date +%s)
    runtime=$((endtime - starttime))
    echo "#    EXPRESS LOG for jobid: $SLURM_JOB_ID"
    echo "#    Slurm tasks: $SLURM_NTASKS"
    echo "#    Starttime: $starttime_readable"
    echo "#    Endtime: $(date)"
    echo "#    Runtime: $((runtime / 3600))h:$((runtime % 3600 / 60))m:$((runtime % 60))s"
    echo "#    Random seed: ${seed:-unknown}"
    echo "#    Replicate Number: ${run_num:-unknown}"
    echo "#    Working Directory: ${workdir:-unknown}"
    echo "#    Exit status: $rc"
}
trap write_footer EXIT

length=${#fepfiles[@]}
length=$((length-1))
for index in $(seq 0 $length); do
fepfile=${fepfiles[$index]}
fepdir=$workdir/FEP$((index+1))
mkdir -p $fepdir
cd $fepdir || exit
tempdir=$fepdir/$temperature
mkdir -p $tempdir
cd $tempdir || exit

rundir=$tempdir/$run_num
mkdir -p $rundir
active_rundir="$rundir"
execdir="$rundir"
if [ -n "$QFEP_SCRATCH_BASE" ]; then
    if scratch_root=$(resolve_scratch_base "$QFEP_SCRATCH_BASE"); then
        execdir="$scratch_root/qfep_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}_fep$((index+1))"
        mkdir -p "$execdir"
        active_scratch_dir="$execdir"
    else
        active_scratch_dir=""
    fi
else
    active_scratch_dir=""
fi
cd "$execdir" || exit

echo "Running job in $execdir (output dir: $rundir)"
echo "Parameters T=$temperature, replicate=$run_num, seed=$seed"
echo

echo "=== Process Binding Information ==="
echo "slurm tasks per node: $SLURM_TASKS_PER_NODE"
echo "slurm cpus per node: $SLURM_JOB_CPUS_PER_NODE"
echo

echo -e "\n=== CPU Model Information ==="
lscpu | grep -E "Model name|Architecture|CPU op|Thread|Core|Socket|NUMA|CPU(s)" || true
echo

# Diagnostics only -- must never be fatal under set -e, hence the `|| true`.
echo -e "\n=== Available CPU List ==="
cpu_list=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}') || true
echo "CPU list: $cpu_list"
echo

cp $inputfiles/md*.inp .
cp $inputfiles/*.top .
cp $inputfiles/qfep.inp .
cp $inputfiles/$fepfile .

if [ $index -lt 1 ]; then
cp $inputfiles/eq*.inp .
sed -i "s/SEED_VAR/$seed/" eq1.inp # change the random seed to custom
else
    lastfep=FEP$index
    prev_restart="${finalMDrestart:-$restartfile}"
    cp "$workdir/$lastfep/$temperature/$run_num/$prev_restart" "$execdir/eq5.re"
fi
sed -i "s/T_VAR/$temperature/" *.inp
sed -i "s/FEP_VAR/$fepfile/" *.inp
for inp_f in *.inp; do
    [ "$inp_f" = "eq1.inp" ] && continue
    if grep -q '^random_seed[[:space:]]' "$inp_f" 2>/dev/null; then
        awk -v rep="$run_num" -v rseed="$seed" '/^random_seed[[:space:]]+/ { if (rep > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\n", val; next } } {print}' "$inp_f" > "$inp_f.tmp" && mv "$inp_f.tmp" "$inp_f"
    fi
done
if [ $index -lt 1 ]; then
#EQ_FILES
fi
#RUN_FILES

# qdyn's serial abort still exits 0, so a completed run is confirmed by "terminated normally" in
# its log, not by the exit code. Failing here also stops FEP N+1 or analysis from running on a bad MD run.
incomplete=""
logs_to_check=(md*.log)  # only the first FEP equilibrates; later ones inherit eq5.re
if [ $index -lt 1 ]; then
    logs_to_check+=(eq*.log)
fi
for log in "${logs_to_check[@]}"; do
    if [ ! -s "$log" ] \
        || ! grep -q "terminated normally" "$log" 2>/dev/null \
        || grep -E -q "terminated abnormally|ABNORMAL" "$log" 2>/dev/null \
        || { grep -v "^Mean group temperatures" "$log" 2>/dev/null || true; } | grep -E -q '(^|[^[:alnum:]_])(nan|NaN|NAN)([^[:alnum:]_]|$)'; then
        incomplete="$incomplete $log"
    fi
done
if [ -n "$incomplete" ]; then
    echo "ERROR: FEP$((index+1)) replicate $run_num (T=$temperature, seed=$seed) is incomplete."
    echo "ERROR: logs without a normal qdyn termination:$incomplete"
    exit 1
fi

#QFEP_BEGIN
timeout 3m QFEP < qfep.inp > qfep.out || {
    qfep_rc=$?
    echo "ERROR: qfep failed for FEP$((index+1)) replicate $run_num with exit status $qfep_rc."
    exit 1
}
if [ ! -s qfep.out ]; then
    echo "ERROR: qfep produced an empty output for FEP$((index+1)) replicate $run_num."
    exit 1
fi
if grep -q "ERROR:" qfep.out; then
    echo "ERROR: qfep reported an error for FEP$((index+1)) replicate $run_num."
    exit 1
fi
if ! awk '
    /^# Part 3: Bin-averaged summary:/ {in_part3=1; next}
    /^# Part [4-9]:/ {in_part3=0}
    in_part3 && $1 !~ /^#/ && NF >= 8 {complete=1}
    END {exit complete ? 0 : 1}
' qfep.out; then
    echo "ERROR: qfep Part 3 is incomplete for FEP$((index+1)) replicate $run_num."
    exit 1
fi
#QFEP_END
_en_safe_to_delete=0
if [ -f qfep.inp ]; then
    _py_cmd=""
    if command -v qligfep_analyze >/dev/null 2>&1; then
        _qlig_bin="$(command -v qligfep_analyze)"
        _shebang="$(head -n 1 "$_qlig_bin" 2>/dev/null || true)"
        case "$_shebang" in
            '#!'*)
                _py_cmd="${_shebang#\#!}"
                _py_cmd="${_py_cmd%% *}"
                ;;
        esac
    fi
    if [ -z "$_py_cmd" ] || [ ! -x "$_py_cmd" ]; then
        _py_cmd="$(command -v python3 || command -v python || true)"
    fi
    if [ -n "$_py_cmd" ]; then
        if "$_py_cmd" -c "
from QligFEP.estimators import load_energies_npz, parse_qfep_inp, write_energies_npz
write_energies_npz('.')
data = load_energies_npz('energies.npz')
_, _, _, qfiles = parse_qfep_inp('qfep.inp')
assert len(data['windows']) == len(qfiles) and len(qfiles) > 0
for _, arr in data['windows']:
    assert arr.size > 0
" 2>/dev/null; then
            _en_safe_to_delete=1
        else
            echo "WARNING: failed to write or validate energies.npz; keeping *.en files"
        fi
    else
        echo "WARNING: failed to write energies.npz; keeping *.en files"
    fi
fi
#CLEANUP
if [ "${QFEP_COMPACT_OUTPUTS:-0}" -eq 1 ]; then
    if [ "${QFEP_ARCHIVE_LOGS:-0}" -eq 1 ]; then
        log_files=()
        for lf in eq*.log md*.log; do
            if [ -f "$lf" ]; then log_files+=("$lf"); fi
        done
        if [ ${#log_files[@]} -gt 0 ]; then
            tar -czf "logs_rep${run_num}.tar.gz" "${log_files[@]}"
            rm -f -- "${log_files[@]}"
        fi
    fi
    for gf in *.dcd *.en *.top eq*.inp md*.inp *.fep; do
        if [ -e "$gf" ]; then
            case "$gf" in
                *.en)
                    if [ "$_en_safe_to_delete" -eq 1 ]; then
                        rm -f -- "$gf"
                    fi
                    ;;
                *)
                    rm -f -- "$gf"
                    ;;
            esac
        fi
    done
    for rf in *.re; do
        if [ ! -e "$rf" ]; then continue; fi
        if [ "$index" -lt "$length" ] && [ "$rf" = "$restartfile" ]; then
            continue
        fi
        rm -f -- "$rf"
    done
fi
if [ -n "${active_scratch_dir:-}" ] && [ "$active_scratch_dir" != "$rundir" ]; then
    sync_files=()
    for sf in *; do
        if [ -f "$sf" ]; then sync_files+=("$sf"); fi
    done
    if [ ${#sync_files[@]} -gt 0 ]; then
        cp -f -- "${sync_files[@]}" "$rundir/"
    fi
    cd "$rundir" || exit
    rm -rf -- "$active_scratch_dir"
    active_scratch_dir=""
fi
done
