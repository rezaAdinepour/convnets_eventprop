#!/usr/bin/env bash
# Run on the workstation. Stage a source-only snapshot without changing either checkout.
set -eo pipefail
cd "$(dirname "$0")"
host=${ARTEMIS_HOST:-artemis}
mode=${1:-smoke}

if [[ $mode == status ]]; then
    [[ ${2:-} =~ ^dvs_replay\.[a-zA-Z0-9]{8}$ ]] || {
        echo "Usage: bash artemis_replay.sh status dvs_replay.XXXXXXXX" >&2
        exit 2
    }
    ssh "$host" "bash -l -s -- $2" <<'STATUS'
set -eo pipefail
cd "$HOME/$1"
if [[ -f slurm/env.sh ]]; then
    source slurm/env.sh
else
    # Older workstation snapshots contain the original site environment.
    source hpc/env.sh eventprop
fi
job=$(cat job_id.txt)
squeue -u "$USER"
if command -v sacct >/dev/null; then
    sacct -X -j "$job" --format=JobID,State,ExitCode,Elapsed,AllocTRES%48 ||
        echo "Slurm accounting unavailable, see squeue and log tails."
fi
echo "Results in $(cat results_path.txt)"
python compare_replay.py "$(cat results_path.txt)" || {
    for log in "$ARTEMIS_WORK"/slurm_logs/replay_"$job"_*.out; do
        [ -f "$log" ] || continue
        echo "=== $log"
        tail -c 8192 "$log" | tr '\r' '\n' | tail -n 10
    done
    exit 1
}
STATUS
    exit
fi

reference=${2:-none}
if [[ ( $mode != smoke && $mode != screen ) || $# -gt 2 ||
      ( $reference != none && ! $reference =~ ^dvs_replay\.[a-zA-Z0-9]{8}$ ) ||
      ( $mode == screen && $reference == none ) ]]; then
    echo "Usage: bash artemis_replay.sh smoke [SNAPSHOT] | screen SNAPSHOT | status SNAPSHOT" >&2
    echo "For screen, supply the snapshot containing both stock initial checkpoints." >&2
    exit 2
fi
base=$(git --no-optional-locks rev-parse HEAD)
snapshot=$(ssh "$host" 'cd "$HOME" && mktemp -d dvs_replay.XXXXXXXX' | tail -n 1)
[[ $snapshot =~ ^dvs_replay\.[a-zA-Z0-9]{8}$ ]] || {
    echo "Unexpected snapshot name: $snapshot" >&2
    exit 1
}
echo "Snapshot $host:$snapshot based on $base"
files=(data.py model.py train.py run.py same_batch.py replay_initial.py gradient_check.py plots.py
       ensemble.py compare_replay.py requirements.txt
       configs/base.json configs/best.json configs/replay.json
       slurm/env.sh slurm/replay.sbatch
       third_party/evdownsampling/event_downsampling_genn.py third_party/evdownsampling/LICENSE)
rsync -aR "${files[@]}" "$host:$snapshot/"
sha256sum "${files[@]}" | ssh "$host" "cd '$snapshot' && sha256sum --check --quiet -"
ssh "$host" "bash -l -s -- $snapshot $base $mode $reference" <<'SUBMIT'
set -eo pipefail
cd "$HOME/$1"
printf '%s\n' "$2" > source_base.txt
source slurm/env.sh
[[ -x "$ARTEMIS_WORK/venvs/eventprop/bin/python" &&
   -f "$DVS_GESTURE_DATA/DVSGesture/ibmGestureTrain.tar.gz" &&
   -d "$DVS_GESTURE_DATA/DVSGesture/ibmGestureTrain" ]] || {
    echo "Missing Artemis environment or training data. See slurm/README.md." >&2
    exit 1
}
results="$DVS_GESTURE_RESULTS/dvs_gesture_$1"
options=(--results "$results" --verify-validation)
if [[ $4 != none ]]; then
    options+=(--initial-reference "$DVS_GESTURE_RESULTS/dvs_gesture_$4")
fi
if [[ $3 == smoke ]]; then
    options+=(--epochs 2 --warmup-epochs 1)
    export SBATCH_TIMELIMIT=02:00:00
fi
# Use the training parser on the staged files before requesting any GPUs.
python -B run.py configs/replay.json --check-config "${options[@]}"
mkdir -p "$ARTEMIS_WORK/slurm_logs" "$DVS_GESTURE_RESULTS"
mkdir "$results"
printf '%s\n' "$results" > results_path.txt
sbatch --array=0-3 --job-name=replay --output="$ARTEMIS_WORK/slurm_logs/%x_%A_%a.out" \
    --chdir="$PWD" slurm/replay.sbatch "${options[@]}" | tee submission.txt
job=$(sed -n 's/^Submitted batch job \([0-9][0-9]*\).*/\1/p' submission.txt)
[[ -n $job ]] || { echo "Read submission.txt for the Slurm job ID" >&2; exit 1; }
printf '%s\n' "$job" > job_id.txt
echo "Logs: $ARTEMIS_WORK/slurm_logs/replay_${job}_*.out"
SUBMIT
echo "Check from this folder with: bash artemis_replay.sh status $snapshot"
