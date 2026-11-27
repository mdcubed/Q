#!/bin/bash
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem-per-cpu=512  # more than enough for 25A sphere size FEP
#              d-hh:mm:ss
#SBATCH --time=UNLIMITED
#SBATCH --partition=cpu_jobs
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=2
#SBATCH -J p_SER242ALA
#SBATCH --array=1-3
#SBATCH -o slurm.run%a.%N.%j.out

# Define your parameters
temperatures=(298)
seeds=(4902 1015 4645 7678 6139 3498 3070 7589 8359 3378)
runs=${#seeds[@]}
restartfile=md_1_0000_1000.re
workdir="$( cd -P "$( dirname "$SOURCE" )" && pwd )"
inputfiles=$workdir/inputfiles
fepfiles=(FEP1.fep FEP2.fep)

# Validate inputs
if [ -z "$runs" ] || [ "$runs" -eq 0 ]; then
    echo "Error: 'runs' variable is not set or is zero"
    exit 1
fi

if [ ${#temperatures[@]} -eq 0 ]; then
    echo "Error: No temperatures specified"
    exit 1
fi

# Calculate indices based on array task ID
TID=$((SLURM_ARRAY_TASK_ID - 1))  # Convert to 0-based indexing
temp_idx=$((TID / runs))
run_num=$((TID % runs + 1))

if [ $temp_idx -ge ${#temperatures[@]} ]; then
    echo "Error: Temperature index ($temp_idx) out of bounds"
    exit 1
fi

temperature=${temperatures[$temp_idx]}
seed=${seeds[$run_num-1]}
bridge_restart=$workdir/.fep1_${temperature}_${run_num}.re

## Load modules for qdynp
module purge
module load openmpi/4.1.0


## define qdynp location
qdyn=/projects/ilfgrid/apps/Q_engine/bin/q6/qdynp

# Fail on the first error, so a failed mpirun can't exit 0 and be recorded COMPLETED. Set after
# `module`, which returns non-zero on some stacks just for unload warnings.
set -eo pipefail

validate_qdyn_logs() {
    local description=$1
    shift
    local incomplete=""
    local log
    for log in "$@"; do
        grep -q "terminated normally" "$log" 2>/dev/null \
            || incomplete="$incomplete $log"
    done
    if [ -n "$incomplete" ]; then
        echo "ERROR: $description is incomplete."
        echo "ERROR: logs without a normal qdyn termination:$incomplete"
        exit 1
    fi
}

starttime=$(date +%s)
starttime_readable=$(date)

# Emitted from an EXIT trap so the footer is written even when set -e aborts the job midway.
# Keep in sync with run.sh; parsed by QligFEP.IO.read_slurm_diagnostics.
write_footer() {
    rc=$?
    rm -f -- "$bridge_restart"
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

# A dual-topology mutation runs as two consecutive FEP stages: stage 1 discharges the
# wild-type side chain while the mutant one is a soft-core ghost, stage 2 grows the mutant
# side chain in and removes the wild-type. Stage 2 starts from the final coordinates of
# stage 1, so the two cannot be reordered or run independently.
length=${#fepfiles[@]}
length=$((length-1))
for index in $(seq 0 $length); do
stage=$((index+1))
fepfile=${fepfiles[$index]}
fepdir=$workdir/FEP$stage
mkdir -p $fepdir
cd $fepdir || exit
tempdir=$fepdir/$temperature
mkdir -p $tempdir
cd $tempdir || exit

rundir=$tempdir/$run_num
mkdir -p $rundir
cd $rundir || exit

echo "Running FEP stage $stage in $rundir"
echo "Parameters T=$temperature, replicate=$run_num, seed=$seed"

cp $inputfiles/md_${stage}_*.inp .
cp $inputfiles/*.top .
cp $inputfiles/qfep.inp .
cp $inputfiles/$fepfile .

if [ $index -lt 1 ]; then
cp $inputfiles/eq*.inp .
sed -i "s/SEED_VAR/$seed/" eq1.inp # change the random seed to custom
else
    # Stage 2 inherits stage 1's endpoint instead of equilibrating again.
    if [ ! -s "$bridge_restart" ]; then
        echo "ERROR: FEP1 bridge restart is missing or empty: $bridge_restart"
        exit 1
    fi
    mv -- "$bridge_restart" "$rundir/eq5.re"
fi
sed -i "s/T_VAR/$temperature/" *.inp
sed -i "s/FEP_VAR/$fepfile/" *.inp
if [ $index -lt 1 ]; then
#EQ_FILES
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn eq1.inp > eq1.log
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn eq2.inp > eq2.log
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn eq3.inp > eq3.log
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn eq4.inp > eq4.log
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn eq5.inp > eq5.log
# Validate equilibration immediately. Its logs may then be removed for quota
# without making a completed FEP1 appear to have failed hours later.
eq_logs=(eq*.log)
validate_qdyn_logs \
    "equilibration for replicate $run_num (T=$temperature, seed=$seed)" \
    "${eq_logs[@]}"
printf 'status=ok\ntemperature=%s\nreplicate=%s\nseed=%s\nlogs_checked=%s\n' \
    "$temperature" "$run_num" "$seed" "${#eq_logs[@]}" > equilibration.status
rm -f -- "${eq_logs[@]}"
#RUN_1_FILES
echo md_1_1000_0000
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_1000_0000.inp > md_1_1000_0000.log
echo md_1_0993_0007
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0993_0007.inp > md_1_0993_0007.log
echo md_1_0985_0015
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0985_0015.inp > md_1_0985_0015.log
echo md_1_0976_0024
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0976_0024.inp > md_1_0976_0024.log
echo md_1_0966_0034
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0966_0034.inp > md_1_0966_0034.log
echo md_1_0955_0045
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0955_0045.inp > md_1_0955_0045.log
echo md_1_0941_0059
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0941_0059.inp > md_1_0941_0059.log
echo md_1_0927_0073
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0927_0073.inp > md_1_0927_0073.log
echo md_1_0910_0090
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0910_0090.inp > md_1_0910_0090.log
echo md_1_0891_0109
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0891_0109.inp > md_1_0891_0109.log
echo md_1_0870_0130
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0870_0130.inp > md_1_0870_0130.log
echo md_1_0845_0155
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0845_0155.inp > md_1_0845_0155.log
echo md_1_0818_0182
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0818_0182.inp > md_1_0818_0182.log
echo md_1_0786_0214
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0786_0214.inp > md_1_0786_0214.log
echo md_1_0751_0249
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0751_0249.inp > md_1_0751_0249.log
echo md_1_0711_0289
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0711_0289.inp > md_1_0711_0289.log
echo md_1_0665_0335
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0665_0335.inp > md_1_0665_0335.log
echo md_1_0614_0386
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0614_0386.inp > md_1_0614_0386.log
echo md_1_0555_0445
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0555_0445.inp > md_1_0555_0445.log
echo md_1_0489_0511
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0489_0511.inp > md_1_0489_0511.log
echo md_1_0414_0586
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0414_0586.inp > md_1_0414_0586.log
echo md_1_0329_0671
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0329_0671.inp > md_1_0329_0671.log
echo md_1_0233_0767
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0233_0767.inp > md_1_0233_0767.log
echo md_1_0124_0876
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0124_0876.inp > md_1_0124_0876.log
echo md_1_0000_1000
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_1_0000_1000.inp > md_1_0000_1000.log
else
#RUN_2_FILES
echo md_2_1000_0000
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_1000_0000.inp > md_2_1000_0000.log
echo md_2_0876_0124
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0876_0124.inp > md_2_0876_0124.log
echo md_2_0767_0233
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0767_0233.inp > md_2_0767_0233.log
echo md_2_0671_0329
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0671_0329.inp > md_2_0671_0329.log
echo md_2_0586_0414
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0586_0414.inp > md_2_0586_0414.log
echo md_2_0511_0489
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0511_0489.inp > md_2_0511_0489.log
echo md_2_0445_0555
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0445_0555.inp > md_2_0445_0555.log
echo md_2_0386_0614
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0386_0614.inp > md_2_0386_0614.log
echo md_2_0335_0665
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0335_0665.inp > md_2_0335_0665.log
echo md_2_0289_0711
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0289_0711.inp > md_2_0289_0711.log
echo md_2_0249_0751
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0249_0751.inp > md_2_0249_0751.log
echo md_2_0214_0786
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0214_0786.inp > md_2_0214_0786.log
echo md_2_0182_0818
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0182_0818.inp > md_2_0182_0818.log
echo md_2_0155_0845
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0155_0845.inp > md_2_0155_0845.log
echo md_2_0130_0870
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0130_0870.inp > md_2_0130_0870.log
echo md_2_0109_0891
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0109_0891.inp > md_2_0109_0891.log
echo md_2_0090_0910
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0090_0910.inp > md_2_0090_0910.log
echo md_2_0073_0927
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0073_0927.inp > md_2_0073_0927.log
echo md_2_0059_0941
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0059_0941.inp > md_2_0059_0941.log
echo md_2_0045_0955
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0045_0955.inp > md_2_0045_0955.log
echo md_2_0034_0966
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0034_0966.inp > md_2_0034_0966.log
echo md_2_0024_0976
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0024_0976.inp > md_2_0024_0976.log
echo md_2_0015_0985
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0015_0985.inp > md_2_0015_0985.log
echo md_2_0007_0993
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0007_0993.inp > md_2_0007_0993.log
echo md_2_0000_1000
time mpirun -n $SLURM_NTASKS --map-by core --bind-to core $qdyn md_2_0000_1000.inp > md_2_0000_1000.log
fi

# qdyn's serial abort still exits 0, so check every production window before qfep
# consumes its energy files and before any stage-local cleanup can run.
production_logs=(md_${stage}_*.log)
validate_qdyn_logs \
    "FEP$stage replicate $run_num (T=$temperature, seed=$seed)" \
    "${production_logs[@]}"

# qfep reads the energy files from lambda 1 down to 0; the list is built here because
# it differs per stage. Reverse lexicographic order is that order, since the file names
# carry lambda1 zero-padded (`sort -r` rather than `tac`, which BSD systems lack).
ls -1 md_${stage}_*.en | sort -r >> qfep.inp
timeout 3m /projects/ilfgrid/apps/Q_engine/bin/q6/qfep < qfep.inp > qfep.out || {
    qfep_rc=$?
    echo "ERROR: qfep failed for FEP$stage replicate $run_num with exit status $qfep_rc."
    exit 1
}

if [ ! -s qfep.out ]; then
    echo "ERROR: qfep produced an empty output for FEP$stage replicate $run_num."
    exit 1
fi
if grep -q "ERROR:" qfep.out; then
    echo "ERROR: qfep reported an error for FEP$stage replicate $run_num."
    exit 1
fi
# A Part 3 heading alone is not enough: require its numerical bin-summary row.
if ! awk '
    /^# Part 3: Bin-averaged summary:/ {in_part3=1; next}
    /^# Part [4-9]:/ {in_part3=0}
    in_part3 && $1 !~ /^#/ && NF >= 8 {complete=1}
    END {exit complete ? 0 : 1}
' qfep.out; then
    echo "ERROR: qfep Part 3 is incomplete for FEP$stage replicate $run_num."
    exit 1
fi
printf 'status=ok\nstage=%s\ntemperature=%s\nreplicate=%s\nseed=%s\nproduction_logs=%s\nqfep_part3=complete\n' \
    "$stage" "$temperature" "$run_num" "$seed" "${#production_logs[@]}" \
    > stage_validation.status
# Preserve the sole restart needed by FEP2 before stage-local cleanup removes
# FEP1's restart chain. The bridge name is unique per temperature and replicate.
if [ $index -lt 1 ]; then
    cp -- "$restartfile" "$bridge_restart"
fi
# Cleanup must stay inside the stage loop and follow all qdyn/qfep validation. On failure,
# the current stage's energy, restart, input, topology and log files remain for diagnosis.
#CLEANUP
rm -f -- *dcd
done
