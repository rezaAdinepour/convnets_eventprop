#!/bin/bash -l
set -eo pipefail
umask 077

mode=${1:-}

base=dvs_gesture/final_eventprop
entry=$base/probe.sh
engine=$base/probe_final.py

expected_branch=feat/dvs-gesture-eventprop-final
training_commit=e4125cbcc6d068eecc38f89482ecf11e6699780a

source_digest=1eda88ee4cc7185d1d324230ab382de24eb49fc05d90998c0a97e21bb0e37967

reference_digest=31d887489d5b138387a79053bfe8b089882d0ad0e46103ceaa777f2879e38dff

gpu_options=(
    --job-name=dvs_ep_probe
    --partition=gpu
    --nodes=1
    --ntasks=1
    --gres=gpu:1
    --cpus-per-task=4
    --mem=32G
    --time=00:20:00
    --array=0-5%4
    --no-requeue
)

cpu_options=(
    --partition=general
    --nodes=1
    --ntasks=1
    --cpus-per-task=4
    --mem=16G
    --time=00:15:00
    --input=none
)

fail_probe() {
    echo "ERROR: $*" >&2
    exit 1
}

verify_probe_sources() {

    local actual

    actual=$(
        cd "$base"

        sha256sum \
            final_models.py \
            final_weights.sha256 \
            inference_inputs.py \
            check_inference_inputs.py \
            infer_final.py \
            check_infer_final.py \
            probe_final.py |
            sha256sum
    )

    test "${actual%% *}" = "$source_digest" ||
        fail_probe "Inference source checksum mismatch"

    echo "Seven inference source files PASS"
}

verify_training_files() {

    local training="$1"
    local weights="$PWD/$base/final_weights.sha256"

    test -d "$training" ||
        fail_probe "Missing training directory"

    (
        cd "$training"

        test "$(cat source_commit.txt)" = "$training_commit" ||
            fail_probe "Unexpected training commit"

        test "$(cat job_id.txt)" = "12655519" ||
            fail_probe "Unexpected training experiment"

        sha256sum --quiet --strict -c frozen.sha256

        echo "Frozen training experiment PASS"

        sha256sum --quiet --strict -c "$weights"

        test "$(wc -l < "$weights")" -eq 18

        echo "All 18 final checkpoint weights PASS"

        for branch in regup spatial temporal; do
            for seed in 1 2; do

                name="${branch}_seed${seed}"

                test "$(cat "$name/FINAL_VERIFIED")" = PASS ||
                    fail_probe "Unverified model $name"

                test -s "$name/reload.npz"
                test -s "$name/training_manifest.npz"

                echo "$name checkpoint and reference PASS"

            done
        done

        actual=$(
            sha256sum \
                regup_seed1/reload.npz \
                regup_seed2/reload.npz \
                spatial_seed1/reload.npz \
                spatial_seed2/reload.npz \
                temporal_seed1/reload.npz \
                temporal_seed2/reload.npz |
                sha256sum
        )

        test "${actual%% *}" = "$reference_digest" ||
            fail_probe "Reference prediction checksum mismatch"

        echo "All six reference prediction archives PASS"
    )

    test "$(grep -cF '  dvs_gesture/' "$training/frozen.sha256")" -eq 66

    grep -F '  dvs_gesture/' "$training/frozen.sha256" |
        sha256sum --quiet --strict -c -

    echo "Original training sources preserved PASS"

    verify_probe_sources
}

if [[ "$mode" == prepare ||
      "$mode" == worker ||
      "$mode" == summary-worker ]]; then

    cd "${2:?Missing experiment directory}"

    test -n "${SLURM_JOB_ID:-}" ||
        fail_probe "Slurm allocation required"

    sha256sum --quiet --strict -c sources.sha256

    training=$(cat training_root.txt)

    source ./dvs_gesture/slurm/env.sh

    python_bin="$ARTEMIS_WORK/venvs/eventprop/bin/python"

    test -x "$python_bin"

    echo "======================================================"
    echo "FINAL EVENTPROP INFERENCE"
    echo "======================================================"

    echo "Node: $(hostname)"
    echo "Job: $SLURM_JOB_ID"
    echo "Source: $(cat source_commit.txt)"
    echo "Training: $training"
    echo "Experiment: $PWD"
    echo "Mode: $mode"

    if [[ "$mode" == prepare ]]; then

        verify_training_files "$training"

        exec "$python_bin" -I -B -u "$engine" \
            prepare "$training" \
            --data "$DVS_GESTURE_DATA" \
            --cache "$DVS_GESTURE_CACHE" \
            --run "$PWD"

    fi

    sha256sum --quiet --strict -c inputs.sha256

    if [[ "$mode" == summary-worker ]]; then

        verify_training_files "$training"

        exec "$python_bin" -I -B -u "$engine" \
            summary "$training" \
            --run "$PWD"

    fi

    task=${SLURM_ARRAY_TASK_ID:?Missing array task}

    [[ "$task" =~ ^[0-5]$ ]] ||
        fail_probe "Unexpected GPU task"

    echo "GPU task: $task"

    nvidia-smi \
        --query-gpu=name,memory.total,memory.free \
        --format=csv,noheader

    df -h /tmp
    df -i /tmp

    exec "$python_bin" -I -B -u "$engine" \
        worker "$training" \
        --run "$PWD"

fi

if [[ "$mode" == plan || "$mode" == submit ]]; then

    training=$(realpath -e "${2:?Missing final training directory}")

fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ "$mode" == plan ]]; then

    echo "======================================================"
    echo "LOCAL INFERENCE WORKFLOW VERIFICATION"
    echo "======================================================"

    verify_training_files "$training"

    test -s "$entry"
    test -s "$engine"
    test -s dvs_gesture/slurm/env.sh

    bash -n "$entry"
    bash -n dvs_gesture/slurm/env.sh

    echo
    echo "======================================================"
    echo "CPU RESOURCE PLAN"
    echo "======================================================"

    printf '%s\n' "${cpu_options[@]}"

    echo
    echo "======================================================"
    echo "GPU RESOURCE PLAN"
    echo "======================================================"

    printf '%s\n' "${gpu_options[@]}"

    echo
    echo "Task 0: regup_seed1"
    echo "Task 1: regup_seed2"
    echo "Task 2: spatial_seed1"
    echo "Task 3: spatial_seed2"
    echo "Task 4: temporal_seed1"
    echo "Task 5: temporal_seed2"

    echo
    echo "Models: 6"
    echo "Training recordings selected: 33"
    echo "Reference recordings: 32"
    echo "Reference comparisons: 192"
    echo "Model-view groups: 22"
    echo "Recording-view predictions: 726"
    echo "Maximum concurrent GPUs: 4"
    echo "Training epochs: 0"
    echo "Official test accessed: NO"
    echo "GPU submission performed: NO"
    echo "LOCAL INFERENCE WORKFLOW PASS"

    exit 0

fi

if [[ "$mode" == status || "$mode" == verify ]]; then

    test -s job_id.txt ||
        fail_probe "Missing GPU job ID"

    job=$(cat job_id.txt)

    [[ "$job" =~ ^[0-9]+$ ]] ||
        fail_probe "Invalid GPU job ID"

    echo "======================================================"
    echo "FINAL EVENTPROP GPU PROBE STATUS"
    echo "======================================================"

    sacct -X -j "$job" \
        --format=JobID%24,State%20,ExitCode,Elapsed,NodeList ||
        true

    echo
    echo "======================================================"
    echo "PREDICTION ARCHIVES"
    echo "======================================================"

    passed=0

    for branch in regup spatial temporal; do
        for seed in 1 2; do

            name="${branch}_seed${seed}"

            if [[ -s "$name.npz" &&
                  -s "$name.complete" ]] &&
               [[ "$(cat "$name.complete")" == PASS ]]; then

                echo "$name PASS"

                passed=$((passed + 1))

            else

                echo "$name incomplete"

            fi

        done
    done

    echo
    echo "Completed models: $passed / 6"

    if [[ "$mode" == status ]]; then

        echo
        echo "======================================================"
        echo "UNFINISHED GPU LOGS"
        echo "======================================================"

        for log in probe_"${job}"_*.out; do

            [[ -f "$log" ]] || continue

            if ! grep -Fq \
                "GPU prediction archive verification PASS" \
                "$log"; then

                echo
                echo "=== $log ==="

                tail -n 25 "$log"

            fi

        done

        if [[ "$passed" -eq 6 ]]; then

            echo
            echo "ALL SIX GPU PREDICTION ARCHIVES READY"

            echo "Run final verification with:"
            echo "ssh artemis 'bash -l $PWD/$entry verify'"

        fi

        exit 0

    fi

    test "$passed" -eq 6 ||
        fail_probe "Wait for all six GPU models"

    sha256sum --quiet --strict -c sources.sha256
    sha256sum --quiet --strict -c inputs.sha256

    report=$(mktemp "$PWD/verification.XXXXXXXX.out")

    echo "Verification report: $report"

    srun "${cpu_options[@]}" \
        --chdir="$PWD" \
        bash -l "$PWD/$entry" summary-worker "$PWD" \
        </dev/null 2>&1 | tee "$report"

    grep -Fxq "FINAL EVENTPROP GPU PROBE PASS" "$report"

    echo
    echo "FINAL INFERENCE VERIFICATION COMPLETE"

    exit 0

fi

if [[ "$mode" != submit ]]; then

    echo "Available modes:"
    echo "  plan TRAINING_DIRECTORY"
    echo "  submit TRAINING_DIRECTORY"
    echo "  status"
    echo "  verify"

    exit 2

fi

echo "======================================================"
echo "FINAL EVENTPROP GPU PROBE SUBMISSION"
echo "======================================================"

test "$(git branch --show-current)" = "$expected_branch" ||
    fail_probe "Incorrect Git branch"

test -z "$(git --no-optional-locks status --porcelain)" ||
    fail_probe "Working tree is not clean"

rev=$(git rev-parse HEAD)

test "$rev" = "$(git rev-parse '@{upstream}')" ||
    fail_probe "Local and upstream commits differ"

echo "Source commit: $rev"

source ./dvs_gesture/slurm/env.sh

test -d "$DVS_GESTURE_DATA/DVSGesture/ibmGestureTrain"
test -d "$DVS_GESTURE_CACHE"
test -d "$DVS_GESTURE_RESULTS"

echo
echo "1. VERIFYING FINAL TRAINING EXPERIMENT"

verify_training_files "$training"

active=$(squeue -h -u "$USER" -n dvs_ep_probe -o "%i")

if [[ -n "$active" ]]; then

    echo "$active"

    fail_probe "Existing inference jobs detected"

fi

echo
echo "2. CREATING INDEPENDENT INFERENCE EXPERIMENT"

run=$(mktemp -d "$DVS_GESTURE_RESULTS/dvs_final_probe.XXXXXXXX")

echo "Experiment folder: $run"

git archive --format=tar "$rev" dvs_gesture |
    tar -x -C "$run"

cd "$run"

test -s "$entry"
test -s "$engine"

bash -n "$entry"

printf '%s\n' "$rev" > source_commit.txt
printf '%s\n' "$training" > training_root.txt

verify_probe_sources

{
    find dvs_gesture -type f -print0 |
        sort -z |
        xargs -0 sha256sum

    sha256sum source_commit.txt training_root.txt

} > sources.sha256

sha256sum --quiet --strict -c sources.sha256

echo "Frozen inference sources PASS"

echo
echo "3. RUNNING ARTEMIS CPU PREFLIGHT"

srun "${cpu_options[@]}" \
    --chdir="$run" \
    bash -l "$run/$entry" prepare "$run" \
    </dev/null 2>&1 | tee preflight.out

grep -Fxq "FINAL INFERENCE PROBE PREFLIGHT PASS" preflight.out

test -s probe_inputs.npz

sha256sum probe_inputs.npz > inputs.sha256

sha256sum --quiet --strict -c sources.sha256
sha256sum --quiet --strict -c inputs.sha256

echo "Frozen inference input archive PASS"

echo
echo "4. SUBMITTING SIX GPU INFERENCE JOBS"

submission=$(sbatch \
    --parsable \
    "${gpu_options[@]}" \
    --chdir="$run" \
    --output="$run/probe_%A_%a.out" \
    "$run/$entry" worker "$run" </dev/null)

job=${submission%%;*}

[[ "$job" =~ ^[0-9]+$ ]] ||
    fail_probe "Invalid Slurm submission response"

printf '%s\n' "$job" > job_id.txt

echo
echo "======================================================"
echo "FINAL EVENTPROP GPU PROBE SUBMITTED"
echo "======================================================"

echo "Job ID: $job"
echo "Experiment folder: $run"
echo "Source commit: $rev"
echo "Models: 6"
echo "Reference comparisons: 192"
echo "Maximum concurrent GPUs: 4"
echo "Training epochs: 0"
echo "Official test accessed: NO"

echo
echo "Queue:"
echo "ssh artemis 'squeue -r -j $job'"

echo
echo "Status:"
echo "ssh artemis 'bash $run/$entry status'"

echo
echo "Verification after GPU completion:"
echo "ssh artemis 'bash -l $run/$entry verify'"
