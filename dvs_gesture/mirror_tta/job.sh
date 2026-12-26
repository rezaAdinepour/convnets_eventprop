#!/bin/bash -l
set -eo pipefail

umask 077

source ./env.sh

if [[ ${1:-} == train ]]; then
    sha256sum --quiet -c frozen.sha256
    exec python -B -u train_mirror.py "${SLURM_ARRAY_TASK_ID:?}"
fi

echo "======================================================"
echo "MIRROR TTA GPU INFERENCE"
echo "======================================================"

echo "Node: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Fold task: $SLURM_ARRAY_TASK_ID"

nvidia-smi \
    --query-gpu=name,memory.total,memory.free \
    --format=csv,noheader

df -h /tmp

sha256sum --quiet -c frozen.sha256

for arm in duplicate mirror
do
    for seed in 1 2
    do

        echo
        echo "======================================================"
        echo "Arm: $arm"
        echo "Seed: $seed"
        echo "======================================================"

        python -B -u tta.py run \
            "$SLURM_ARRAY_TASK_ID" \
            "$arm" \
            "$seed"

    done
done

echo
echo "ALL FOUR MODELS IN FOLD COMPLETE"
