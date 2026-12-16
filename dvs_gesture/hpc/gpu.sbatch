#!/bin/bash -l
# One GPU job on Artemis. Submit it through hpc/submit.sh (one run of a config per array task)
# or hpc/job.sh (any single command), which set the job name, log file and folder.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
set -eo pipefail

source hpc/env.sh "${DVS_ENV:-eventprop}"
echo "Job ${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+ (task $SLURM_ARRAY_TASK_ID)} on $(hostname)," \
     "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)," \
     "commit $(git rev-parse --short HEAD)"

# Each job encodes into a cache folder of its own, because GeNN builds the input downsampler
# inside the cache folder and jobs building it in the same folder at the same time would collide.
# Encoded files already in the shared cache are linked in. New ones are moved to the shared cache
# when the job ends and linked back, so the paths that train.log names stay valid.
shared_cache=$DVS_GESTURE_CACHE
job_cache=$shared_cache/jobs/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$job_cache"
for file in "$shared_cache"/*.npz; do
    [ -e "$file" ] && ln -sfn "$file" "$job_cache/"
done
export DVS_GESTURE_CACHE=$job_cache

share_cache() {
    for file in "$job_cache"/*.npz; do
        [ -f "$file" ] && [ ! -L "$file" ] || continue
        case $file in
            *.tmp.npz) rm -f "$file"; continue ;;  # left by an interrupted encoding
        esac
        target=$shared_cache/$(basename "$file")
        [ -e "$target" ] || mv "$file" "$target"
        ln -sfn "$target" "$file"
        echo "Encoded input shared: $target"
    done
    rm -rf "$job_cache/evdownsampling_genn"
}
trap share_cache EXIT
trap 'exit 143' TERM  # time limit or scancel: still share what was encoded

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # array job from submit.sh: $1 is the config, the rest are options for train.py
    config=$1
    shift
    read -ra runs <<< "${DVS_RUNS:-}"
    if [ ${#runs[@]} -gt 0 ]; then
        python run.py "$config" --runs "${runs[$SLURM_ARRAY_TASK_ID]}" "$@"
    else
        python run.py "$config" "$@"
    fi
else
    "$@"
fi
