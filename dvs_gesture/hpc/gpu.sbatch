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

if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # array job from submit.sh: $1 is the config, the rest are options for train.py
    config=$1
    shift
    read -ra runs <<< "${DVS_RUNS:-}"
    if [ ${#runs[@]} -gt 0 ]; then
        exec python run.py "$config" --runs "${runs[$SLURM_ARRAY_TASK_ID]}" "$@"
    fi
    exec python run.py "$config" "$@"
fi
exec "$@"
