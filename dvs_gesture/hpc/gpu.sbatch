#!/bin/bash -l
# One GPU job on Artemis. Submit it through hpc/submit.sh (runs of a config, a Slurm array) or
# hpc/job.sh (any single command), which set the job name, log file and folder.
# One training run holds about 28 GB of host memory (fold of 923 recordings, 16 Dec 2026), so 40 GB.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
set -eo pipefail

source hpc/env.sh "${DVS_ENV:-eventprop}"
echo "Job ${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+ (task $SLURM_ARRAY_TASK_ID)} on $(hostname)," \
     "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)," \
     "commit $(git rev-parse --short HEAD)"

# Each process encodes into a cache folder of its own, because GeNN builds the input downsampler
# inside the cache folder and processes building it in the same folder at the same time would
# collide. Encoded files already in the shared cache are linked in. New ones are moved to the
# shared cache when the job ends and linked back, so the paths that train.log names stay valid.
shared_cache=$DVS_GESTURE_CACHE
job_cache=$shared_cache/jobs/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}

private_cache() {  # private_cache FOLDER: make it and link the shared encoded files into it
    mkdir -p "$1"
    for file in "$shared_cache"/*.npz; do
        # name the link itself: with -n, "ln -sfn FILE DIR/" refuses to write into DIR
        [ -e "$file" ] && ln -sfn "$file" "$1/$(basename "$file")"
    done
    return 0
}

share_cache() {
    [ -d "$job_cache" ] || return 0
    while IFS= read -r file; do
        case $file in
            *.tmp.npz) rm -f "$file"; continue ;;  # left by an interrupted encoding
        esac
        target=$shared_cache/$(basename "$file")
        [ -e "$target" ] || mv "$file" "$target"
        ln -sfn "$target" "$file"
        echo "Encoded input shared: $target"
    done < <(find "$job_cache" -name '*.npz' -type f)
    find "$job_cache" -name evdownsampling_genn -type d -prune -exec rm -rf {} +
}
trap share_cache EXIT
trap 'exit 143' TERM  # time limit or scancel: still share what was encoded

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # single command from job.sh
    private_cache "$job_cache"
    DVS_GESTURE_CACHE=$job_cache "$@"
    exit
fi

# array task from submit.sh: $1 is the config, the rest are options for train.py
config=$1
shift
read -ra runs <<< "${DVS_RUNS:-}"
if [ ${#runs[@]} -eq 0 ]; then
    private_cache "$job_cache"
    DVS_GESTURE_CACHE=$job_cache python run.py "$config" "$@"
    exit
fi

# DVS_RUNS_PER_GPU runs share this task's GPU, each its own process, cache folder and log
per_gpu=${DVS_RUNS_PER_GPU:-1}
mine=("${runs[@]:$((SLURM_ARRAY_TASK_ID * per_gpu)):per_gpu}")
if [ ${#mine[@]} -eq 1 ]; then
    private_cache "$job_cache"
    DVS_GESTURE_CACHE=$job_cache python run.py "$config" --runs "${mine[0]}" "$@"
    exit
fi

pids=()
for run in "${mine[@]}"; do
    private_cache "$job_cache/$run"
    log=$ARTEMIS_WORK/slurm_logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${run}.out
    echo "Run $run: log $log"
    DVS_GESTURE_CACHE=$job_cache/$run python run.py "$config" --runs "$run" "$@" > "$log" 2>&1 &
    pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "Run ${mine[$i]}: finished"
    else
        echo "Run ${mine[$i]}: FAILED (exit $?)"
        failed=1
    fi
done
exit $failed
