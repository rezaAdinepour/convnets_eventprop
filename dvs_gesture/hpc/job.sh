#!/bin/bash
# Run one command as a GPU job on Artemis, in the folder dvs_gesture.
#
#     bash hpc/job.sh python run.py configs/conv_reg_upper.json --runs regup_04-06_seed1
#     bash hpc/job.sh --surrogate python surrogate.py $DVS_GESTURE_RESULTS/dvs_gesture_..._cv_04-06
#
# --surrogate uses the PyTorch environment. The job name is JOB_NAME if set, else the script's
# name; the log goes to $ARTEMIS_WORK/slurm_logs/<name>_<job>.out. Slurm settings can be changed
# with Slurm's own variables, e.g. SBATCH_TIMELIMIT=2:00:00 bash hpc/job.sh ...
set -eo pipefail

HPC_DIR=$(cd "$(dirname "$0")" && pwd)
source "$HPC_DIR/env.sh" eventprop  # an explicit argument, or env.sh would see this script's own
environment=eventprop
if [ "${1:-}" = "--surrogate" ]; then
    environment=surrogate
    shift
fi
[ $# -ge 1 ] || { echo "usage: bash hpc/job.sh [--surrogate] COMMAND ..." >&2; exit 1; }
name=${JOB_NAME:-$(basename "${2:-$1}" .py)}

DVS_ENV=$environment sbatch --chdir="$DVS_ROOT" --job-name="$name" --output="$ARTEMIS_WORK/slurm_logs/%x_%j.out" \
       "$HPC_DIR/gpu.sbatch" "$@"
