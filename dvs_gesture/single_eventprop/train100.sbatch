#!/bin/bash -l
#SBATCH --job-name=dvs_single100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --array=0-1%2
#SBATCH --no-requeue
#SBATCH --exclude=artemis-a40-15,artemis-rtx-01
#SBATCH --output=train100_%A_%a.out

set -eo pipefail
umask 077

ARMS=(temporal combined)

ORDER_HASH=68b6c4b2038b3f52d618f11dd194dbc835e4d42964dfb561b8beddea0ec3c75d

TRAINER=dvs_gesture/single_eventprop/train100.py

if [[ ${1:-} == "--plan" ]]; then

    echo "======================================================"
    echo "LOCAL ARTEMIS TRAINING PLAN"
    echo "======================================================"

    grep '^#SBATCH' "$0"

    for TASK in 0 1; do
        echo
        echo "Task: $TASK"
        echo "Representation: ${ARMS[$TASK]}"
        echo "Epochs: 100"
        echo "Training seed: 1"
        echo "Encoding seed: 1"
        echo "Validation subjects: 21,22,23"
        echo "Checkpoint weight files: 202"
    done

    echo
    echo "Independent runs: 2"
    echo "Maximum concurrent GPUs: 2"
    echo "Total training epochs: 200"
    echo "Total checkpoint weight files: 404"
    echo "Node-local training storage: YES"
    echo "Persistent checksum verification: YES"
    echo "Official test accessed: NO"
    echo "Training performed: NO"
    echo "GPU submission performed: NO"

    exit 0

fi

test -n "${SLURM_JOB_ID:?Missing Slurm allocation}"

TASK="${SLURM_ARRAY_TASK_ID:?Missing array task}"

[[ "$TASK" =~ ^[01]$ ]]

ARM="${ARMS[$TASK]}"
NAME="${ARM}_21-23"

DEST=$(cd "${1:?Missing experiment folder}" && pwd -P)

FINAL="$DEST/$NAME"
PARTIAL="$DEST/$NAME.partial"

cd "$DEST"

echo "======================================================"
echo "SINGLE CONVSNN EVENTPROP 100-EPOCH TRAINING"
echo "======================================================"

echo "Node: $(hostname)"
echo "Job: $SLURM_JOB_ID"
echo "Array: $SLURM_ARRAY_JOB_ID"
echo "Task: $TASK"
echo "Representation: $ARM"
echo "Source commit: $(cat source_commit.txt)"
echo "Destination: $DEST"

test ! -e "$FINAL"
test ! -e "$PARTIAL"

sha256sum --quiet -c frozen.sha256

test -s "$TRAINER"

echo "Frozen sources PASS"

echo
echo "CHECKING NODE-LOCAL STORAGE"

df -h /tmp
df -i /tmp

FS=$(stat -f -c %T /tmp)

case "$FS" in
    xfs|ext2/ext3|tmpfs|btrfs)
        ;;
    *)
        echo "Unexpected scratch filesystem: $FS"
        exit 1
        ;;
esac

AVAILABLE=$(df -Pk /tmp | awk 'NR==2 {print $4}')

test "$AVAILABLE" -gt 5242880

WORK=$(mktemp -d "/tmp/dvs_single100_${SLURM_JOB_ID}.XXXXXXXX")

echo "Local workspace: $WORK"

cp -a \
    "$DEST/dvs_gesture" \
    "$DEST/source_commit.txt" \
    "$DEST/frozen.sha256" \
    "$WORK/"

cd "$WORK"

sha256sum --quiet -c frozen.sha256

source ./dvs_gesture/slurm/env.sh

PYTHON="$ARTEMIS_WORK/venvs/eventprop/bin/python"

test -x "$PYTHON"

nvidia-smi \
    --query-gpu=name,memory.total,memory.free \
    --format=csv,noheader

echo
echo "STARTING EVENTPROP TRAINING"

TRAIN_STATUS=0

"$PYTHON" -I -B -u \
    "$TRAINER" \
    "$ARM" \
    "$DVS_GESTURE_RESULTS" \
    --output "$WORK" || TRAIN_STATUS=$?

echo "Training exit status: $TRAIN_STATUS"

if [[ ! -d "$WORK/$NAME" ]]; then
    echo "Training output directory missing"
    exit 1
fi

echo
echo "PRESERVING NODE-LOCAL RESULTS"

cd "$WORK/$NAME"

find . -type f -print0 |
    LC_ALL=C sort -z |
    xargs -0 sha256sum > "$WORK/SHA256SUMS"

test -s "$WORK/SHA256SUMS"

sha256sum --quiet -c "$WORK/SHA256SUMS"

mkdir "$PARTIAL"

cp -a "$WORK/$NAME/." "$PARTIAL/"
cp "$WORK/SHA256SUMS" "$PARTIAL/SHA256SUMS"

cd "$PARTIAL"

sha256sum --quiet -c SHA256SUMS

echo "Persistent storage checksum PASS"

if [[ "$TRAIN_STATUS" -ne 0 ]]; then
    echo "Training failed. Partial results preserved."
    echo "$PARTIAL"
    exit "$TRAIN_STATUS"
fi

echo
echo "VERIFYING COMPLETE TRAINING OUTPUTS"

for FILE in \
    config.json \
    encoding.npz \
    metrics.json \
    summary.json \
    verified.json \
    selection.json \
    reload.npz
do
    test -s "$FILE"
    echo "$FILE PASS"
done

for LAYER in conv1 output; do

    test -s "checkpoints/initial-${LAYER}-weight.npy"

    for EPOCH in {0..99}; do
        test -s "checkpoints/${EPOCH}-${LAYER}-weight.npy"
    done

    echo "$LAYER: 101 checkpoint files PASS"

done

for EPOCH in {0..99}; do
    test -s "validation_${EPOCH}.npz"
done

echo "All 100 validation archives PASS"

"$PYTHON" -I -B - "$ARM" "$ORDER_HASH" <<'VERIFY'
import json
import sys
from pathlib import Path

arm = sys.argv[1]
order_hash = sys.argv[2]

def read(name):
    return json.loads(Path(name).read_text())

verified = read("verified.json")
selected = read("selection.json")
metrics = read("metrics.json")

assert verified["arm"] == arm
assert verified["seed"] == 1
assert verified["epochs"] == 100
assert verified["training_count"] == 1868
assert verified["validation_count"] == 143
assert verified["order_sha256"] == order_hash
assert verified["reload_pass"] is True
assert verified["official_test_used"] is False

assert len(metrics) == 100

assert selected["representation"] == arm
assert selected["training_seed"] == 1
assert selected["epochs"] == 100
assert selected["initial_matches_smoke"] is True
assert selected["official_test_used"] is False
assert selected["cross_validation"] is False
assert selected["ensemble"] is False
assert selected["tta"] is False

best = min(
    metrics,
    key=lambda row: (
        -row["validation_correct"],
        row["validation_ce"],
        row["epoch"],
    ),
)

assert best["epoch"] == selected["checkpoint_index"]
assert best["epoch"] + 1 == selected["best_epoch"]
assert best["validation_correct"] == selected["validation_correct"]

assert selected["validation_total"] == 143

assert selected["validation_accuracy"] == (
    best["validation_correct"] / 143
)

assert selected["final_validation_accuracy"] == (
    metrics[-1]["validation_correct"] / 143
)

print("Initial weight identity PASS")
print("Training order identity PASS")
print("Checkpoint selection PASS")
print("Final checkpoint reload PASS")

print()
print("Best epoch:", selected["best_epoch"])
print("Checkpoint index:", selected["checkpoint_index"])

print(
    "Best validation accuracy:",
    f"{100 * selected['validation_accuracy']:.6f}%"
)

print(
    "Final validation accuracy:",
    f"{100 * selected['final_validation_accuracy']:.6f}%"
)

print(
    "Selected checkpoint reload verified:",
    selected["selected_checkpoint_reload_verified"]
)

print(
    "Validation above 95%:",
    selected["validation_correct"] >= 136
)

print("Official test accessed: NO")
VERIFY

sha256sum --quiet -c SHA256SUMS

cd "$DEST"

sha256sum --quiet -c frozen.sha256

test ! -e "$FINAL"

mv -Tn "$PARTIAL" "$FINAL"

test ! -e "$PARTIAL"

cd "$FINAL"

sha256sum --quiet -c SHA256SUMS

echo
echo "======================================================"
echo "SINGLE EVENTPROP 100-EPOCH TRAINING COMPLETE"
echo "======================================================"

echo "Representation: $ARM"
echo "Results: $FINAL"
echo "Training epochs: 100"
echo "Checkpoint weight files: 202"
echo "Validation archives: 100"
echo "Official test accessed: NO"
echo "Persistent verification: PASS"
