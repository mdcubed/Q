#!/bin/bash
#
#SBATCH --nodes=NODES
#SBATCH --ntasks-per-node=NTASKS
#SBATCH --mem-per-cpu=1700  # stay at/below the per-core memory so billing matches the core count
#SBATCH -A ACCOUNT
#              d-hh:mm:ss
#SBATCH --time=TIME
#SBATCH -J JOBNAME
#SBATCH --array=1-TOTAL_JOBS
#SBATCH -o slurm.run%a.%N.%j.out

starttime=$(date +%s)
starttime_readable=$(date)

# Emitted from an EXIT trap so the footer is written even when set -e aborts the job midway.
# Keep in sync with run.sh; parsed by QligFEP.IO.read_slurm_diagnostics.
write_footer() {
    rc=$?
    if [ "$rc" -ne 0 ] && [ -n "${active_scratch_dir:-}" ] && [ -d "$active_scratch_dir" ] && [ -n "${active_rundir:-}" ] && [ "$active_scratch_dir" != "$active_rundir" ]; then
        mkdir -p "$active_rundir"
        for diag in "$active_scratch_dir"/*.log "$active_scratch_dir"/*.tar.gz "$active_scratch_dir"/*.gz \
                    "$active_scratch_dir"/qfep.out "$active_scratch_dir"/*.status \
                    "$active_scratch_dir"/*.work "$active_scratch_dir"/*.done; do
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

# Number of forward/reverse switching pairs run per replicate.
neq_reps=NEQ_REPS

# Define your parameters
temperatures=(TEMP_VAR)
seeds=(RANDOM_SEEDS)
runs=${#seeds[@]}
if [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  workdir="${SLURM_SUBMIT_DIR%/inputfiles}"
else
  workdir="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
inputfiles=$workdir/inputfiles
fepfile=FEPS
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

active_scratch_dir=""
active_rundir=""
ncores=$SLURM_NTASKS

# Debug prints
echo "Number of temperatures: ${#temperatures[@]}"
echo "Number of runs: $runs"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"
echo "Cores available: $ncores"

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

# Calculate which temperature and replicate this array task corresponds to
TID=$((SLURM_ARRAY_TASK_ID - 1))  # 0-based
temp_idx=$((TID / runs))
run_num=$((TID % runs + 1))

if [ $temp_idx -ge ${#temperatures[@]} ]; then
    echo "Error: Temperature index ($temp_idx) out of bounds"
    exit 1
fi
if [ $((run_num - 1)) -ge ${#seeds[@]} ]; then
    echo "Error: Run number ($run_num) exceeds number of seeds"
    exit 1
fi

temperature=${temperatures[$temp_idx]}
seed=${seeds[$run_num-1]}

## Load modules
MODULES

## define the parallel equilibration engine (qdynp) and serial switching engine (qdyn)
QDYNP
QDYN_NEQ

# Fail on the first error, so a failed mpirun can't exit 0 and be recorded COMPLETED. Set after
# `module`, which returns non-zero on some stacks just for unload warnings.
set -eo pipefail
export OMP_NUM_THREADS=1

# Pin one rank per core: above two ranks mpirun maps by socket, which misplaces ranks when SLURM
# splits the allocated cores unevenly across sockets.
mpi_map="--map-by core --bind-to core"

rundir=$workdir/$temperature/$run_num
mkdir -p $rundir
active_rundir="$rundir"
execdir="$rundir"
if [ -n "$QFEP_SCRATCH_BASE" ]; then
    if scratch_root=$(resolve_scratch_base "$QFEP_SCRATCH_BASE"); then
        execdir="$scratch_root/qfep_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}_neq"
        mkdir -p "$execdir"
        active_scratch_dir="$execdir"
    else
        active_scratch_dir=""
    fi
else
    active_scratch_dir=""
fi
cd "$execdir" || exit

echo "Running NEQ in $execdir (output dir: $rundir)"
echo "Parameters T=$temperature, replicate=$run_num, seed=$seed, neq_reps=$neq_reps"
echo

cp $inputfiles/eq*.inp .
cp $inputfiles/relax_*.inp .
cp $inputfiles/neq_*.inp .
cp $inputfiles/*.top .
cp $inputfiles/$fepfile .

# Custom random seed, temperature and FEP file for this realization
sed -i "s/SEED_VAR/$seed/" eq1.inp
sed -i "s/T_VAR/$temperature/" *.inp
sed -i "s/FEP_VAR/$fepfile/" *.inp
for inp_f in eq5.inp; do
    if [ -f "$inp_f" ] && grep -q '^random_seed[[:space:]]' "$inp_f" 2>/dev/null; then
        awk -v rep="$run_num" -v rseed="$seed" '/^random_seed[[:space:]]+/ { if (rep > 1) { val = (($2 + (rep - 1) * 1000003 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\n", val; next } } {print}' "$inp_f" > "$inp_f.tmp" && mv "$inp_f.tmp" "$inp_f"
    fi
done

# 1) Equilibration eq1 -> eq5 with the MPI engine across all cores (fixed lambda)
for i in 1 2 3 4 5; do
    time mpirun -np $ncores $mpi_map $qdynp eq$i.inp > eq$i.log
done

# 2) Endpoint equilibration chain (MPI): one continuous trajectory per endpoint,
# saving a checkpoint per replicate to decorrelate the switch starting points.
# The first iteration is a longer one-time relaxation (relax_${s}.inp) that settles the
# nearly-decoupled ligand at each endpoint before any switching; later iterations use the
# shorter tEQ spacing (eq6_${s}.inp). State 0 sits at lambda (0 1), state 1 at (1 0).
cp eq5.re eq6_0_prev.re
cp eq5.re eq6_1_prev.re
for rep in $(seq 0 $((neq_reps - 1))); do
    for s in 0 1; do
        if [ "$rep" -eq 0 ]; then eqsrc=relax_${s}.inp; else eqsrc=eq6_${s}.inp; fi
        sed "s|RESTARTFILE|eq6_${s}_prev.re|; s|FINALFILE|eq6_${s}_${rep}.re|" \
            "$eqsrc" > eq6_${s}_run${rep}.inp
        if grep -q '^random_seed[[:space:]]' eq6_${s}_run${rep}.inp 2>/dev/null; then
            awk -v rep="$run_num" -v nrep="$rep" -v rseed="$seed" '/^random_seed[[:space:]]+/ { val = (($2 + (rep - 1) * 1000003 + nrep * 104729 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\n", val; next } {print}' eq6_${s}_run${rep}.inp > eq6_${s}_run${rep}.inp.tmp && mv eq6_${s}_run${rep}.inp.tmp eq6_${s}_run${rep}.inp
        fi
        time mpirun -np $ncores $mpi_map $qdynp eq6_${s}_run${rep}.inp > eq6_${s}_${rep}.log
        cp eq6_${s}_${rep}.re eq6_${s}_prev.re
    done
done

# 3) Lambda switches with the serial engine, one per core. Each switch only needs its own eq6
# checkpoint, so they are independent and run concurrently: mpirun launches one rank per switch,
# pins each to its own core, and the launcher routes each rank to its (input, log) pair.
# State 1 (1->0) is the forward work logged as neq_1; state 0 (0->1) is the reverse work
# logged as neq_0.
: > switch_list.txt
for rep in $(seq 0 $((neq_reps - 1))); do
    for s in 0 1; do
        sed "s|RESTARTFILE|eq6_${s}_${rep}.re|; s|FINALFILE|neq_${s}_${rep}.re|" \
            neq_${s}.inp > neq_${s}_run${rep}.inp
        if grep -q '^random_seed[[:space:]]' neq_${s}_run${rep}.inp 2>/dev/null; then
            awk -v rep="$run_num" -v nrep="$rep" -v rseed="$seed" '/^random_seed[[:space:]]+/ { val = (($2 + (rep - 1) * 1000003 + nrep * 104729 + rseed * 7919) % 2147483646) + 1; printf "random_seed               %d\n", val; next } {print}' neq_${s}_run${rep}.inp > neq_${s}_run${rep}.inp.tmp && mv neq_${s}_run${rep}.inp.tmp neq_${s}_run${rep}.inp
        fi
        echo "neq_${s}_run${rep}.inp neq_${s}_${rep}.log" >> switch_list.txt
    done
done

cat > neq_launch.sh <<EOF
#!/bin/bash
# one switch per MPI rank: read this rank's (input, log) from the list
idx=\$(( OMPI_COMM_WORLD_RANK + 1 + \${BATCH_OFFSET:-0} ))
line=\$(sed -n "\${idx}p" switch_list.txt)
[ -z "\$line" ] && exit 0
set -- \$line
# qdyn exits non-zero on abnormal termination; exiting 0 keeps mpirun from killing the sibling
# switches. The "terminated normally" count below decides whether the replicate is usable.
$qdyn "\$1" > "\$2" || true
EOF
chmod +x neq_launch.sh

nsw=$(wc -l < switch_list.txt)
# Setup sizes ncores to hold every switch in one wave (ncores >= nsw). If the node could not grant
# that many and --ntasks-per-node was lowered, the switches run in successive waves; a count that
# does not divide nsw leaves a partial last wave with billed cores idle. Prefer a divisor of nsw.
if [ "$ncores" -gt 0 ] && [ "$ncores" -lt "$nsw" ] && [ $(( nsw % ncores )) -ne 0 ]; then
    echo "WARNING: $nsw switches on $ncores cores run in uneven waves (partial last wave, cores idle)."
    echo "         For a single wave request $nsw cores; otherwise set --ntasks-per-node to a divisor of $nsw."
fi
for (( off=0; off<nsw; off+=ncores )); do
    remaining=$(( nsw - off ))
    np=$(( remaining < ncores ? remaining : ncores ))
    export BATCH_OFFSET=$off
    # A batch that loses ranks must not abort the others; the count below decides what to do.
    time mpirun -x BATCH_OFFSET $mpi_map -np $np ./neq_launch.sh || true
done

# neq_launch.sh masks qdyn's exit code (see above), so a completed run is confirmed by
# "terminated normally" in its log, not by the exit code.

# Equilibration must finish in full -- with no eq6 checkpoint there is nothing to switch from.
eq_bad=""
for log in eq*.log; do
    if [ ! -s "$log" ] \
        || ! grep -q "terminated normally" "$log" 2>/dev/null \
        || grep -E -q "terminated abnormally|ABNORMAL" "$log" 2>/dev/null \
        || grep -E -q '(^|[^[:alnum:]_])(nan|NaN|NAN)([^[:alnum:]_]|$)' "$log" 2>/dev/null; then
        eq_bad="$eq_bad $log"
    fi
done
if [ -n "$eq_bad" ]; then
    echo "ERROR: replicate $run_num (T=$temperature, seed=$seed): equilibration incomplete:$eq_bad"
    exit 1
fi

# A lost switch is tolerated -- analyze_neq discards it (analyze_neq._scan_leg). A partial loss is
# just sampling noise; only a total loss (e.g. mpirun never launched) is fatal.
nsw_ok=0
for swlog in neq_*.log; do
    [ -e "$swlog" ] || continue
    if [ -s "$swlog" ] \
        && grep -q "terminated normally" "$swlog" 2>/dev/null \
        && ! grep -E -q "terminated abnormally|ABNORMAL" "$swlog" 2>/dev/null \
        && ! grep -E -q '(^|[^[:alnum:]_])(nan|NaN|NAN)([^[:alnum:]_]|$)' "$swlog" 2>/dev/null; then
        nsw_ok=$((nsw_ok + 1))
    fi
done
if [ "$nsw_ok" -eq 0 ]; then
    echo "ERROR: replicate $run_num (T=$temperature, seed=$seed): no switch produced work."
    exit 1
elif [ "$nsw_ok" -lt "$nsw" ]; then
    echo "WARNING: replicate $run_num: $((nsw - nsw_ok))/$nsw switches lost (tolerated)."
fi

#CLEANUP
if [ "${QFEP_COMPACT_OUTPUTS:-0}" -eq 1 ]; then
    if [ "${QFEP_ARCHIVE_LOGS:-0}" -eq 1 ]; then
        eq_archive_logs=()
        for lf in eq*.log; do
            if [ -f "$lf" ]; then eq_archive_logs+=("$lf"); fi
        done
        if [ ${#eq_archive_logs[@]} -gt 0 ]; then
            tar -czf "eq_logs_rep${run_num}.tar.gz" "${eq_archive_logs[@]}"
            rm -f -- "${eq_archive_logs[@]}"
        fi
    fi
    for gf in *.dcd *.en *.re *.top eq*.inp relax_*.inp neq_*_run*.inp neq_*.inp switch_list.txt neq_launch.sh; do
        if [ -e "$gf" ]; then rm -f -- "$gf"; fi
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
