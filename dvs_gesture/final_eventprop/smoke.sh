#!/bin/bash -l
set -eo pipefail
umask 077

mode=${1:-}
entry=dvs_gesture/final_eventprop/smoke.sh
trainer=dvs_gesture/final_eventprop/train_final.py
branches=(regup spatial temporal)

if [[ "$mode" == cpu || "$mode" == gpu ]]; then

    cd "${2:?Missing experiment directory}"

    sha256sum --quiet -c frozen.sha256

    source ./dvs_gesture/slurm/env.sh

    unset DVS_TEMPORAL_ARCHIVE

    if [[ -f "$PWD/temporal_training.npz" ]]; then
        export DVS_TEMPORAL_ARCHIVE="$PWD/temporal_training.npz"
    fi

    DVS_SOURCE_COMMIT=$(cat source_commit.txt)
    export DVS_SOURCE_COMMIT

    python_bin="$ARTEMIS_WORK/venvs/eventprop/bin/python"

    test -x "$python_bin"

    echo "======================================================"
    echo "EVENTPROP ENVIRONMENT"
    echo "======================================================"
    echo "Node: $(hostname)"
    echo "Job: ${SLURM_JOB_ID:?}"
    echo "Source: $DVS_SOURCE_COMMIT"
    echo "Python: $python_bin"
    echo "Data: $DVS_GESTURE_DATA"
    echo "Cache: $DVS_GESTURE_CACHE"

    "$python_bin" --version

    if [[ "$mode" == cpu ]]; then

        echo
        echo "ARTEMIS CPU PREFLIGHT"

        for branch in "${branches[@]}"; do

            "$python_bin" -I -B -u "$trainer" "$branch" \
                --data "$DVS_GESTURE_DATA" \
                --cache "$DVS_GESTURE_CACHE" \
                --location artemis \
                --mode check

        done

        echo "ALL THREE ARTEMIS PREFLIGHT CHECKS PASSED"

        exit 0

    fi

    task=${SLURM_ARRAY_TASK_ID:?}

    [[ "$task" =~ ^[012]$ ]]

    branch=${branches[$task]}
    output="$PWD/${branch}_seed1"

    test ! -e "$output"

    echo
    echo "======================================================"
    echo "EVENTPROP GPU SMOKE"
    echo "======================================================"
    echo "Task: $task"
    echo "Branch: $branch"
    echo "Seed: 1"
    echo "Epochs: 2"
    echo "Output: $output"

    nvidia-smi \
        --query-gpu=name,memory.total,memory.free \
        --format=csv,noheader

    df -h /tmp
    df -i /tmp

    "$python_bin" -I -B -u "$trainer" "$branch" \
        --data "$DVS_GESTURE_DATA" \
        --cache "$DVS_GESTURE_CACHE" \
        --location artemis \
        --mode smoke \
        --seed 1 \
        --output "$output"

    echo
    echo "VERIFYING COMPLETED SMOKE OUTPUTS"

    "$python_bin" -I -B -u - "$output" "$branch" <<'VERIFY'
from pathlib import Path
import json
import sys
import numpy as np

root = Path(sys.argv[1])
branch = sys.argv[2]

assert (root / "COMPLETE").read_text().strip() == "PASS"

cfg = json.loads(
    (root / "config.json").read_text()
)

report = json.loads(
    (root / "reload.json").read_text()
)

history = [
    json.loads(line)
    for line in (root / "metrics.jsonl").read_text().splitlines()
]

n = 2154 if branch == "temporal" else 1077

assert cfg["branch"] == branch
assert cfg["seed"] == 1
assert cfg["epochs"] == 2
assert cfg["schedule_epochs"] == 100
assert cfg["training_recordings"] == 1077
assert cfg["training_samples"] == n
assert cfg["official_test_used"] is False
assert cfg["training_subjects"] == list(range(1, 24))

assert cfg["source_commit"] == (
    Path("source_commit.txt").read_text().strip()
)

assert len(history) == 2

for i, row in enumerate(history):

    assert row["epoch"] == i
    assert row["train_total"] == n
    assert 0 <= row["train_correct"] <= n

    assert np.isfinite(
        row["forward_cross_entropy"]
    )

    assert 0 <= row["train_accuracy"] <= 1

    expected_lr = (
        [0.0024, 0.0048][i]
        if branch == "regup"
        else 0.001
    )

    np.testing.assert_allclose(
        row["learning_rate"],
        expected_lr,
        rtol=1e-6,
    )

    print(
        f"Epoch {i+1}: "
        f"Train={100 * row['train_accuracy']:.4f}% "
        f"CE={row['forward_cross_entropy']:.6f} "
        f"LR={row['learning_rate']:.8f}"
    )

with np.load(
    root / "training_manifest.npz",
    allow_pickle=False,
) as z:

    assert len(z["original_paths"]) == 1077
    assert len(np.unique(z["original_paths"])) == 1077

    assert len(z["paths"]) == n
    assert len(z["labels"]) == n
    assert len(z["mirrored"]) == n
    assert len(z["source_index"]) == n

    np.testing.assert_array_equal(
        z["paths"],
        z["original_paths"][z["source_index"]],
    )

    np.testing.assert_array_equal(
        z["source_index"],
        np.arange(n) % 1077,
    )

    np.testing.assert_array_equal(
        z["mirrored"],
        np.arange(n) >= 1077,
    )

    if branch == "temporal":

        mapping = np.array(
            [0, 2, 1, 6, 5, 4, 3, 7, 8, 9, 10]
        )

        np.testing.assert_array_equal(
            z["labels"][1077:],
            mapping[z["labels"][:1077]],
        )

    assert len(z["probe_indices"]) == 32
    assert np.all(z["probe_indices"] < 1077)

    print("Training manifest PASS")

expected_layers = (
    ["conv1", "conv2", "conv3", "hidden", "output"]
    if branch == "regup"
    else ["conv1", "output"]
)

assert set(cfg["weight_sizes"]) == set(expected_layers)

for layer in expected_layers:

    weights = []

    for epoch in ("initial", 0, 1):

        p = root / "checkpoints" / (
            f"{epoch}-{layer}-weight.npy"
        )

        w = np.load(p, allow_pickle=False).ravel()

        assert np.isfinite(w).all()
        assert w.size == cfg["weight_sizes"][layer]

        weights.append(w)

    assert np.any(weights[0] != weights[1])
    assert np.any(weights[1] != weights[2])

    print(f"Weight updates {layer}: PASS")

assert report["passed"] is True
assert report["checkpoint"] == 1
assert report["changed_predictions"] == 0
assert report["probe_recordings"] == 32

with np.load(
    root / "reload.npz", allow_pickle=False
) as z:

    assert z["original"].shape == (32, 11)
    assert z["reloaded"].shape == (32, 11)

    assert np.isfinite(z["original"]).all()
    assert np.isfinite(z["reloaded"]).all()

    np.testing.assert_array_equal(
        z["original"].argmax(1),
        z["reloaded"].argmax(1),
    )

print("Checkpoint reload PASS")
print("Training-only probe PASS")
print("Official test accessed: NO")
print(f"GPU SMOKE {branch.upper()} PASS")
VERIFY

    printf 'PASS\n' > "$output/SMOKE_VERIFIED"

    exit 0

fi

cd "$(dirname "$0")/../.."

if [[ "$mode" == status ]]; then

    job=$(cat job_id.txt)

    echo "======================================================"
    echo "SLURM STATUS"
    echo "======================================================"

    sacct -X -j "$job" \
        --format=JobID%24,State%20,ExitCode,Elapsed,NodeList \
        || true

    echo
    echo "======================================================"
    echo "EVENTPROP SMOKE RESULTS"
    echo "======================================================"

    passed=0

    for task in 0 1 2; do

        branch=${branches[$task]}

        folder="${branch}_seed1"
        log="smoke_${job}_${task}.out"

        echo
        echo "======================================================"
        echo "TASK $task - $branch"
        echo "======================================================"

        if [[ -f "$folder/SMOKE_VERIFIED" ]] &&
           [[ $(cat "$folder/SMOKE_VERIFIED") == PASS ]]; then

            echo "Verification: PASS"
            passed=$((passed + 1))

        else

            echo "Verification: PENDING OR INCOMPLETE"

        fi

        if [[ -f "$folder/metrics.jsonl" ]]; then

            echo
            echo "Training metrics"
            cat "$folder/metrics.jsonl"

        fi

        if [[ -f "$folder/reload.json" ]]; then

            echo
            echo "Reload verification"
            cat "$folder/reload.json"
            echo

        fi

        if [[ -f "$log" ]]; then

            echo
            echo "Last log lines"
            tail -n 40 "$log"

        fi

    done

    echo
    echo "Verified GPU smoke runs: $passed / 3"

    if [[ "$passed" -eq 3 ]]; then
        echo "ALL THREE EVENTPROP SMOKE CHECKS PASSED"
    fi

    exit 0

fi

if [[ "$mode" != submit ]]; then

    echo "Usage: bash -l smoke.sh submit|status" >&2

    exit 2

fi

echo "======================================================"
echo "FINAL EVENTPROP GPU SMOKE SUBMISSION"
echo "======================================================"

branch=feat/dvs-gesture-eventprop-final

test "$(git branch --show-current)" = "$branch"

test -z "$(git --no-optional-locks status --porcelain)"

rev=$(git rev-parse HEAD)

test "$rev" = "$(git rev-parse '@{upstream}')"

echo "Source commit: $rev"

source ./dvs_gesture/slurm/env.sh

test -d "$DVS_GESTURE_DATA/DVSGesture/ibmGestureTrain"
test -d "$DVS_GESTURE_CACHE"
test -d "$DVS_GESTURE_RESULTS"

run=$(mktemp -d \
    "$DVS_GESTURE_RESULTS/dvs_final_smoke.XXXXXXXX")

echo "Experiment folder: $run"

if [[ -n ${2:-} ]]; then

    archive=$(realpath -e "$2")

    expected=47a462252731956937dc1e10b9ed147dc160350688d57f47d556b5b926e8271c

    actual=$(sha256sum "$archive" | cut -d' ' -f1)

    test "$actual" = "$expected"

    cp -- "$archive" "$run/temporal_training.npz"

    copied=$(sha256sum "$run/temporal_training.npz" | cut -d' ' -f1)

    test "$copied" = "$expected"

    echo "Verified temporal training archive copied PASS"

fi

git archive --format=tar "$rev" dvs_gesture \
    | tar -x -C "$run"

cd "$run"

printf '%s\n' "$rev" > source_commit.txt

bash -n "$entry"

echo
echo "1. Freezing experiment sources"

{
    find dvs_gesture -type f -print0 \
        | sort -z \
        | xargs -0 sha256sum

    sha256sum source_commit.txt

    if [[ -f temporal_training.npz ]]; then
        sha256sum temporal_training.npz
    fi

} > frozen.sha256

sha256sum --quiet -c frozen.sha256

echo "Frozen source verification PASS"

echo
echo "2. Running Artemis CPU preflight"

srun \
    --partition=general \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task=4 \
    --mem=16G \
    --time=00:20:00 \
    --input=none \
    --chdir="$run" \
    bash -l "$run/$entry" cpu "$run" \
    </dev/null 2>&1 | tee preflight.out

grep -Fq \
    "ALL THREE ARTEMIS PREFLIGHT CHECKS PASSED" \
    preflight.out

sha256sum --quiet -c frozen.sha256

echo
echo "3. Submitting three EventProp GPU jobs"

submission=$(sbatch \
    --parsable \
    --job-name=dvs_final_smoke \
    --partition=gpu \
    --nodes=1 \
    --ntasks=1 \
    --gres=gpu:1 \
    --cpus-per-task=4 \
    --mem=40G \
    --time=00:40:00 \
    --array=0-2%3 \
    --chdir="$run" \
    --output="$run/smoke_%A_%a.out" \
    "$run/$entry" gpu "$run" </dev/null)

job=${submission%%;*}

[[ "$job" =~ ^[0-9]+$ ]]

printf '%s\n' "$job" > job_id.txt

echo
echo "======================================================"
echo "FINAL EVENTPROP GPU SMOKE SUBMITTED"
echo "======================================================"
echo "Job ID: $job"
echo "Experiment folder: $run"
echo "Training runs: 3"
echo "Epochs per run: 2"
echo "Training seed: 1"
echo "Maximum concurrent GPUs: 3"
echo "Official test used: NO"

echo
echo "Queue:"
echo "ssh artemis 'squeue -r -j $job'"

echo
echo "Complete report:"
echo "ssh artemis 'bash $run/$entry status'"
