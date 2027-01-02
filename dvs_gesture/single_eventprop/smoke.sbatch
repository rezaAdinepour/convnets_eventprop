#!/bin/bash -l
#SBATCH --job-name=dvs_single
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
#SBATCH --output=smoke_%A_%a.out

set -eo pipefail
umask 077

cd "${1:?Missing experiment folder}"

sha256sum --quiet -c frozen.sha256

source ./dvs_gesture/slurm/env.sh

PYTHON="$ARTEMIS_WORK/venvs/eventprop/bin/python"

test -x "$PYTHON"

ARMS=(temporal combined)

TASK="${SLURM_ARRAY_TASK_ID:?}"

[[ "$TASK" =~ ^[01]$ ]]

ARM="${ARMS[$TASK]}"

echo "======================================================"
echo "SINGLE EVENTPROP GPU SMOKE"
echo "======================================================"

echo "Node: $(hostname)"
echo "Slurm job: $SLURM_JOB_ID"
echo "Task: $TASK"
echo "Representation: $ARM"
echo "Source: $(cat source_commit.txt)"
echo "Epochs: 2"
echo "Training seed: 1"

nvidia-smi \
    --query-gpu=name,memory.total,memory.free \
    --format=csv,noheader

df -h /tmp
df -i /tmp

"$PYTHON" -I -B -u \
    dvs_gesture/single_eventprop/smoke.py \
    "$ARM" \
    "$DVS_GESTURE_RESULTS" \
    --output "$PWD"

test -s "${ARM}_21-23/verified.json"

sha256sum --quiet -c frozen.sha256

echo "GPU SMOKE COMPLETE: $ARM"
