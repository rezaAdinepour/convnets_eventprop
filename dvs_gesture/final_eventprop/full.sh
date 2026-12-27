#!/bin/bash -l
set -eo pipefail
umask 077

mode=${1:-}

entry=dvs_gesture/final_eventprop/full.sh
engine=dvs_gesture/final_eventprop/full_runs.py

gpu_options=(
    --job-name=dvs_final100
    --partition=gpu
    --nodes=1
    --ntasks=1
    --gres=gpu:1
    --cpus-per-task=4
    --mem=40G
    --time=02:00:00
    --array=0-5%4
)

if [[ "$mode" == worker || "$mode" == preflight || "$mode" == verify-worker ]]; then

    cd "${2:?Missing experiment directory}"

    sha256sum --quiet -c frozen.sha256

    source ./dvs_gesture/slurm/env.sh

    DVS_SOURCE_COMMIT=$(cat source_commit.txt)
    export DVS_SOURCE_COMMIT

    python_bin="$ARTEMIS_WORK/venvs/eventprop/bin/python"

    test -x "$python_bin"

    echo "Node: $(hostname)"
    echo "Job: ${SLURM_JOB_ID:?}"
    echo "Source: $DVS_SOURCE_COMMIT"

    if [[ "$mode" == preflight ]]; then

        smoke=$(cat smoke_source.txt)

        "$python_bin" -I -B -u "$engine" smoke --root "$smoke"

        "$python_bin" -I -B -u "$engine" plan

        echo "FINAL ARTEMIS PREFLIGHT PASS"

        exit 0

    fi

    if [[ "$mode" == verify-worker ]]; then

        exec "$python_bin" -I -B -u "$engine" verify --root "$PWD"

    fi

    task=${SLURM_ARRAY_TASK_ID:?}

    [[ "$task" =~ ^[0-5]$ ]]

    echo "======================================================"
    echo "FINAL EVENTPROP GPU WORKER"
    echo "======================================================"

    echo "Task: $task"
    echo "Experiment: $PWD"

    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

    df -h /tmp
    df -i /tmp

    exec "$python_bin" -I -B -u "$engine" worker --root "$PWD" --task "$task"

fi

if [[ "$mode" == submit ]]; then

    smoke=$(realpath -e "${2:?Missing successful smoke directory}")

fi

cd "$(dirname "$0")/../.."

if [[ "$mode" == plan ]]; then

    python_bin=${DVS_PLAN_PYTHON:-python3}

    "$python_bin" -I -B -u "$engine" plan

    echo
    echo "======================================================"
    echo "SLURM RESOURCE PLAN"
    echo "======================================================"

    printf '%s\n' "${gpu_options[@]}"

    echo "Independent training jobs: 6"
    echo "Maximum concurrent GPUs: 4"
    echo "Epochs per model: 100"
    echo "Training performed: NO"
    echo "Slurm submission performed: NO"
    echo "LOCAL WORKFLOW PLAN PASS"

    exit 0

fi

if [[ "$mode" == status ]]; then

    job=$(cat job_id.txt)

    echo "======================================================"
    echo "FINAL EVENTPROP SLURM STATUS"
    echo "======================================================"

    sacct -X -j "$job" --format=JobID%24,State%20,ExitCode,Elapsed,NodeList || true

    echo
    echo "======================================================"
    echo "TRAINING PROGRESS"
    echo "======================================================"

    passed=0

    for branch in regup temporal spatial; do

        for seed in 1 2; do

            folder="${branch}_seed${seed}"

            echo
            echo "=== $folder ==="

            if [[ -s "$folder/metrics.jsonl" ]]; then

                count=$(wc -l < "$folder/metrics.jsonl")

                echo "Completed epochs: $count / 100"

                tail -n 1 "$folder/metrics.jsonl"

            else

                echo "No training metrics yet"

            fi

            if [[ -f "$folder/FINAL_VERIFIED" ]]; then

                if [[ $(cat "$folder/FINAL_VERIFIED") == PASS ]]; then

                    echo "Final verification PASS"

                    passed=$((passed + 1))

                fi

            fi

        done

    done

    echo
    echo "======================================================"
    echo "UNFINISHED JOB LOGS"
    echo "======================================================"

    for log in final_"${job}"_*.out; do

        [[ -f "$log" ]] || continue

        if ! grep -q "FINAL EVENTPROP MODEL VERIFIED" "$log"; then

            echo
            echo "=== $log ==="

            tail -n 20 "$log"

        fi

    done

    echo
    echo "Verified models: $passed / 6"

    if [[ "$passed" -eq 6 ]]; then

        echo "ALL SIX FINAL MODELS COMPLETE"

    fi

    exit 0

fi

cpu_options=(
    --partition=general
    --nodes=1
    --ntasks=1
    --cpus-per-task=4
    --mem=16G
    --time=00:15:00
    --input=none
)

if [[ "$mode" == verify ]]; then

    test -f frozen.sha256

    exec srun "${cpu_options[@]}" \
        --chdir="$PWD" \
        bash -l "$PWD/$entry" verify-worker "$PWD" </dev/null

fi

if [[ "$mode" != submit ]]; then

    echo "Available modes:"
    echo "  plan"
    echo "  submit SMOKE_DIRECTORY"
    echo "  status"
    echo "  verify"

    exit 2

fi

echo "======================================================"
echo "FINAL EVENTPROP TRAINING SUBMISSION"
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

test -f "$smoke/frozen.sha256"
test -f "$smoke/temporal_training.npz"
test -f "$smoke/source_commit.txt"

echo
echo "1. Verifying previous smoke experiment"

(
    cd "$smoke"

    sha256sum --quiet -c frozen.sha256

    for branch in regup spatial temporal; do

        folder="${branch}_seed1"

        test "$(cat "$folder/SMOKE_VERIFIED")" = PASS

    done
)

echo "Previous smoke checksums PASS"
echo "All three smoke completion markers PASS"

active=$(squeue -h -u "$USER" -n dvs_final100 -o "%i")

if [[ -n "$active" ]]; then

    echo "Existing final training jobs detected"
    echo "$active"

    exit 1

fi

echo
echo "2. Creating independent experiment"

run=$(mktemp -d "$DVS_GESTURE_RESULTS/dvs_final100.XXXXXXXX")

echo "Experiment folder: $run"

git archive --format=tar "$rev" dvs_gesture | tar -x -C "$run"

cp -- "$smoke/temporal_training.npz" "$run/temporal_training.npz"

cd "$run"

printf '%s\n' "$rev" > source_commit.txt
printf '%s\n' "$smoke" > smoke_source.txt

echo
echo "3. Checking compatibility with successful smoke sources"

grep -v '  source_commit.txt$' "$smoke/frozen.sha256" \
    | sha256sum --quiet -c -

echo "Successful training sources preserved PASS"

echo
echo "4. Freezing final experiment"

{
    find dvs_gesture -type f -print0 \
        | sort -z \
        | xargs -0 sha256sum

    sha256sum source_commit.txt smoke_source.txt temporal_training.npz

} > frozen.sha256

sha256sum --quiet -c frozen.sha256

echo "Final experiment checksums PASS"

echo
echo "5. Running final CPU preflight"

srun "${cpu_options[@]}" \
    --chdir="$run" \
    bash -l "$run/$entry" preflight "$run" \
    </dev/null 2>&1 | tee preflight.out

grep -Fq "FINAL ARTEMIS PREFLIGHT PASS" preflight.out

sha256sum --quiet -c frozen.sha256

echo
echo "6. Submitting six independent GPU training jobs"

submission=$(sbatch \
    --parsable \
    "${gpu_options[@]}" \
    --chdir="$run" \
    --output="$run/final_%A_%a.out" \
    "$run/$entry" worker "$run" </dev/null)

job=${submission%%;*}

[[ "$job" =~ ^[0-9]+$ ]]

printf '%s\n' "$job" > job_id.txt

echo
echo "======================================================"
echo "FINAL EVENTPROP TRAINING SUBMITTED"
echo "======================================================"

echo "Job ID: $job"
echo "Experiment folder: $run"
echo "Source commit: $rev"
echo "Models: 6"
echo "Epochs per model: 100"
echo "Total training epochs: 600"
echo "Maximum concurrent GPUs: 4"
echo "Official test accessed: NO"

echo
echo "Queue:"
echo "ssh artemis 'squeue -r -j $job'"

echo
echo "Training status:"
echo "ssh artemis 'bash $run/$entry status'"

echo
echo "Final verification after completion:"
echo "ssh artemis 'bash -l $run/$entry verify'"
