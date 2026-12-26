#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
set -eo pipefail
umask 077
source slurm/env.sh
conditions=(stock sync local deep)
condition=${conditions[${SLURM_ARRAY_TASK_ID:?}]}
echo "Replay $condition on $(hostname) from $(cat source_base.txt)"

# Run the two subject groups concurrently with separate compiler caches.
pids=()
for fold in 04-06 21-23; do
    name="${condition}_${fold}"
    cache="$DVS_GESTURE_CACHE/jobs/${SLURM_ARRAY_JOB_ID}_${name}"
    mkdir -p "$cache"
    for archive in "$DVS_GESTURE_CACHE"/*.npz; do
        [[ -f $archive ]] || continue
        ln -s "$archive" "$cache/"
    done
    log="$ARTEMIS_WORK/slurm_logs/replay_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${name}.out"
    echo "Run $name in $log"
    DVS_GESTURE_CACHE="$cache" python -B -u run.py configs/replay.json --runs "$name" "$@" >"$log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
