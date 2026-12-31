#!/bin/bash -l
set -eo pipefail
umask 077

mode=${1:-}

base=dvs_gesture/final_eventprop
entry=$base/official.sh
engine=$base/official_eval.py

expected_branch=feat/dvs-gesture-eventprop-final
previous_commit=7a05fa77d1f744415d804fd6c5a6202c0423aa68

models=(
    regup_seed1
    regup_seed2
    spatial_seed1
    spatial_seed2
    temporal_seed1
    temporal_seed2
)

common=(
    --nodes=1
    --ntasks=1
    --cpus-per-task=4
    --no-requeue
)

gpu=(
    --partition=gpu
    --gres=gpu:1
    --mem=32G
)

cpu=(
    --partition=general
    --mem=16G
    --time=00:20:00
)

fail_official() {
    echo "ERROR: $*" >&2
    exit 1
}

verify_official_sources() {

    (
        cd "$base"

        sha256sum --strict -c - <<'DIGESTS'
5d4ff9f6a3d370353b3d0b23041d2f77d50f472fb91ed4eb7dd7b25f57b47dfe  official_inputs.py
d20c7e4ac115ee29733d991f9812f6efaba7cd3316c38a3b56f9ccfc07375ba4  official_eval.py
256dc57a2ca2a95c5c360ea09530eace4ab19aa9553f5e7a6903eaead40187d9  selection.json
c6d4420a05f44081d443c68effae0c7a5ec74e5ef7262b65cac00f15c2b4ae19  final_weights.sha256
cac18f648536b48d525f5d4e1a2cfea84c9f10100c37dd23b7104446c3f3566a  infer_final.py
fda5fd26facbdedf5263eb88150a37876c48fbdb4555baa3a0593e4aeacf9c91  probe.sh
123ad56e36c8d9126d12d8adb519521a59eb5746f838b995b7a0efce9b87c256  ../slurm/env.sh
DIGESTS
    )

    bash -n "$entry"
    bash -n dvs_gesture/slurm/env.sh

    echo "Evaluation source verification PASS"
}

verify_official_training() {

    test -d "$training"

    test "$(cat "$training/job_id.txt")" = 12655519

    test "$(cat "$training/source_commit.txt")" = \
        e4125cbcc6d068eecc38f89482ecf11e6699780a

    bash "$base/probe.sh" plan "$training" >/dev/null

    echo "Frozen training sources PASS"
    echo "All six final models PASS"
    echo "All 18 checkpoint weights PASS"
    echo "All six reference archives PASS"
}

verify_prediction_seal() {

    local seal=${1:-}

    [[ "$seal" =~ ^[0-9a-f]{64}$ ]] ||
        fail_official "Expected a 64-character prediction SHA256"

    test -s frozen_predictions.json
    test -s frozen_predictions.json.sha256
    test -s freeze_id.txt

    local freeze_job
    freeze_job=$(cat freeze_id.txt)

    [[ "$freeze_job" =~ ^[0-9]+$ ]] ||
        fail_official "Invalid freeze job ID"

    grep -Fxq "PREDICTION FREEZE PASS" \
        "freeze_${freeze_job}.out" ||
        fail_official "Prediction freeze is incomplete"

    sha256sum --strict -c frozen_predictions.json.sha256

    printf '%s  frozen_predictions.json\n' "$seal" |
        sha256sum --strict -c -

    test ! -e official_metrics.json ||
        fail_official "Official results already exist"

    test ! -e official_metrics.json.sha256 ||
        fail_official "Official metrics checksum already exists"

    echo "External prediction seal PASS"
}

submit_official_stage() {

    local stage=$1
    local logfile=$2
    local response

    shift 2

    local arguments=(
        --parsable
        --job-name="dvs_off_$stage"
        "${common[@]}"
        "$@"
        --chdir="$run"
        --output="$run/$logfile"
        "$run/$entry"
        "$stage"
        "$run"
    )

    if [[ "$mode" == plan ]]; then

        echo
        echo "Stage: $stage"

        printf '  %s\n' "${arguments[@]}"

        job="${stage^^}_JOB_ID"

        return 0
    fi

    test ! -e "$run/${stage}_id.txt" ||
        fail_official "Previously submitted stage $stage"

    response=$(sbatch "${arguments[@]}" </dev/null)

    job=${response%%;*}

    [[ "$job" =~ ^[0-9]+$ ]] ||
        fail_official "Invalid sbatch response: $response"

    (
        set -o noclobber
        printf '%s\n' "$job" > "$run/${stage}_id.txt"
    )

    echo "Submitted $stage job: $job"
}

case "$mode" in

    encode|worker|freeze|score-worker)

        cd "${2:?Missing experiment directory}"

        test -n "${SLURM_JOB_ID:-}" ||
            fail_official "A Slurm allocation is required"

        sha256sum --quiet --strict -c sources.sha256

        training=$(cat training_root.txt)

        source ./dvs_gesture/slurm/env.sh

        python_bin="$ARTEMIS_WORK/venvs/eventprop/bin/python"

        test -x "$python_bin"

        echo "======================================================"
        echo "OFFICIAL EVENTPROP EVALUATION"
        echo "======================================================"

        echo "Node: $(hostname)"
        echo "Job: $SLURM_JOB_ID"
        echo "Stage: $mode"
        echo "Source: $(cat source_commit.txt)"
        echo "Training: $training"
        echo "Experiment: $PWD"

        extra=()

        case "$mode" in

            encode)

                test ! -e official_inputs.npz
                test ! -e official_inputs.npz.sha256

                extra=(--data "$DVS_GESTURE_DATA")

                ;;

            worker)

                task=${SLURM_ARRAY_TASK_ID:?Missing array task}

                [[ "$task" =~ ^[0-5]$ ]] ||
                    fail_official "Invalid inference task"

                sha256sum --strict -c official_inputs.npz.sha256

                echo "Model: ${models[$task]}"

                ;;

            freeze)

                sha256sum --strict -c official_inputs.npz.sha256

                for name in "${models[@]}"; do
                    sha256sum --strict -c "$name.npz.sha256"
                done

                test ! -e frozen_predictions.json
                test ! -e frozen_predictions.json.sha256

                ;;

            score-worker)

                seal=${3:?Missing external prediction seal}

                verify_prediction_seal "$seal"

                mode=score

                extra=(
                    --data "$DVS_GESTURE_DATA"
                    --seal "$seal"
                )

                ;;

        esac

        if [[ "$mode" == encode || "$mode" == worker ]]; then

            nvidia-smi \
                --query-gpu=name,memory.total,memory.free \
                --format=csv,noheader

            df -h /tmp
            df -i /tmp

        fi

        exec "$python_bin" -I -B -u "$engine" \
            "$mode" "$training" \
            --run "$PWD" \
            "${extra[@]}"

        ;;

esac

if [[ "$mode" == plan || "$mode" == submit ]]; then

    training=$(realpath -e \
        "${2:?Missing final training directory}")

fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ "$mode" == status ]]; then

    echo "======================================================"
    echo "OFFICIAL EVENTPROP SLURM STATUS"
    echo "======================================================"

    echo "Experiment: $PWD"

    sha256sum --quiet --strict -c sources.sha256

    echo "Frozen sources PASS"

    for stage in encode worker freeze; do

        if [[ -s "${stage}_id.txt" ]]; then

            job=$(cat "${stage}_id.txt")

            [[ "$job" =~ ^[0-9]+$ ]] ||
                fail_official "Invalid saved Slurm job ID"

            echo
            echo "Stage: $stage"

            sacct -X -j "$job" \
                --format=JobID%24,State%20,ExitCode,Elapsed,NodeList ||
                true

        else

            echo "$stage job ID not recorded"

        fi

    done

    echo
    echo "======================================================"
    echo "INPUT AND MODEL ARCHIVES"
    echo "======================================================"

    if [[ -s official_inputs.npz.sha256 ]]; then

        sha256sum --strict -c official_inputs.npz.sha256

    else

        echo "Input encoding incomplete"

    fi

    completed=0

    for name in "${models[@]}"; do

        if [[ -s "$name.npz.sha256" ]]; then

            sha256sum --strict -c "$name.npz.sha256"

            completed=$((completed + 1))

        else

            echo "$name incomplete"

        fi

    done

    echo "Completed models: $completed / 6"

    echo
    echo "======================================================"
    echo "RECENT JOB LOGS"
    echo "======================================================"

    for log in encode_*.out model_*.out freeze_*.out; do

        [[ -f "$log" ]] || continue

        echo
        echo "=== $log ==="

        tail -n 15 "$log"

    done

    echo
    echo "======================================================"
    echo "PREDICTION FREEZE STATUS"
    echo "======================================================"

    if [[ -s frozen_predictions.json.sha256 ]]; then

        sha256sum --strict -c frozen_predictions.json.sha256

        sha256sum frozen_predictions.json

        echo "Frozen prediction archive present"

    else

        echo "Prediction freeze incomplete"

    fi

    if [[ -s official_metrics.json.sha256 ]]; then

        sha256sum --strict -c official_metrics.json.sha256

        echo "Official evaluation report present"

    else

        echo "Official evaluation report not generated"

    fi

    exit 0

fi

if [[ "$mode" == score ]]; then

    seal=${2:?Provide the previously recorded prediction SHA256}

    sha256sum --quiet --strict -c sources.sha256

    verify_prediction_seal "$seal"

    report=$(mktemp "$PWD/scoring.XXXXXXXX.out")

    echo "Scoring report: $report"

    srun \
        --nodes=1 \
        --ntasks=1 \
        --cpus-per-task=4 \
        --input=none \
        "${cpu[@]}" \
        --chdir="$PWD" \
        bash -l "$PWD/$entry" score-worker "$PWD" "$seal" \
        </dev/null 2>&1 | tee "$report"

    grep -Fxq "OFFICIAL TEST EVALUATION COMPLETE" "$report"

    sha256sum --strict -c official_metrics.json.sha256

    echo "OFFICIAL SCORING VERIFICATION PASS"

    exit 0

fi

if [[ "$mode" != plan && "$mode" != submit ]]; then

    echo "Available modes:"
    echo "  plan TRAINING_DIRECTORY"
    echo "  submit TRAINING_DIRECTORY"
    echo "  status"
    echo "  score PREVIOUSLY_RECORDED_SHA256"

    exit 2

fi

verify_official_sources

verify_official_training

echo
echo "======================================================"
echo "OFFICIAL INFERENCE CONFIGURATION"
echo "======================================================"

for task in "${!models[@]}"; do

    echo "Task $task: ${models[$task]}"

done

echo "Models: 6"
echo "Checkpoint index: 99"
echo "Training seeds: 1 and 2"
echo "Official recordings: 264"
echo "Gesture classes: 11"
echo "Model-view groups: 22"
echo "Recording-view predictions: 5808"
echo "Maximum concurrent GPUs: 4"
echo "Training epochs: 0"

if [[ "$mode" == plan ]]; then

    run="<NEW_EXPERIMENT>"

else

    test "$(git branch --show-current)" = "$expected_branch" ||
        fail_official "Incorrect Git branch"

    test -z "$(git --no-optional-locks status --porcelain)" ||
        fail_official "Working tree is not clean"

    rev=$(git rev-parse HEAD)

    test "$rev" = "$(git rev-parse '@{upstream}')" ||
        fail_official "Git synchronization failure"

    expected_files=$(
        printf '%s\n' \
            "$base/official.sh" \
            "$base/official_eval.py" \
            "$base/official_inputs.py" |
            LC_ALL=C sort
    )

    changed_files=$(
        git diff --name-only "$previous_commit" "$rev" -- |
            LC_ALL=C sort
    )

    test "$expected_files" = "$changed_files" ||
        fail_official "Unexpected changes since inference probe"

    echo "Evaluation commit: $rev"

    source ./dvs_gesture/slurm/env.sh

    test -d "$DVS_GESTURE_RESULTS"

    archive="$DVS_GESTURE_DATA/DVSGesture/ibmGestureTest.tar.gz"

    test -f "$archive"
    test ! -L "$archive"

    test "$(stat -c %s "$archive")" = 691455012 ||
        fail_official "Unexpected official archive size"

    active=$(
        squeue -h -u "$USER" -o "%j" |
            grep '^dvs_off_' || true
    )

    test -z "$active" ||
        fail_official "An official evaluation job is already active"

    run="$DVS_GESTURE_RESULTS/dvs_official_12655519"

    mkdir "$run" ||
        fail_official "Official experiment already exists"

    echo "Experiment folder: $run"

    git archive --format=tar "$rev" dvs_gesture |
        tar -x -C "$run"

    cd "$run"

    printf '%s\n' "$rev" > source_commit.txt
    printf '%s\n' "$training" > training_root.txt

    verify_official_sources

    {
        find dvs_gesture -type f -print0 |
            sort -z |
            xargs -0 sha256sum

        sha256sum source_commit.txt training_root.txt

    } > sources.sha256

    sha256sum --quiet --strict -c sources.sha256

    echo "Frozen evaluation experiment PASS"

fi

echo
echo "======================================================"
echo "SLURM EXECUTION PLAN"
echo "======================================================"

submit_official_stage \
    encode \
    'encode_%j.out' \
    "${gpu[@]}" \
    --time=02:00:00

encode_job=$job

submit_official_stage \
    worker \
    'model_%A_%a.out' \
    "${gpu[@]}" \
    --time=00:45:00 \
    --array=0-5%4 \
    --dependency="afterok:$encode_job"

worker_job=$job

submit_official_stage \
    freeze \
    'freeze_%j.out' \
    "${cpu[@]}" \
    --dependency="afterok:$worker_job"

freeze_job=$job

echo

if [[ "$mode" == plan ]]; then

    echo "Encoding GPU jobs: 1"
    echo "Inference GPU tasks: 6"
    echo "Prediction freeze CPU jobs: 1"
    echo "Automatic official scoring: NO"
    echo "External prediction seal required: YES"
    echo "Official test accessed: NO"
    echo "Training performed: NO"
    echo "Slurm submission performed: NO"
    echo "LOCAL OFFICIAL WORKFLOW PLAN PASS"

    exit 0

fi

echo "======================================================"
echo "OFFICIAL EVENTPROP INFERENCE SUBMITTED"
echo "======================================================"

echo "Experiment folder: $run"
echo "Encoding job: $encode_job"
echo "Inference array: $worker_job"
echo "Prediction freeze: $freeze_job"
echo "Automatic official scoring: NO"

echo
echo "Complete status:"
echo "ssh artemis 'bash $run/$entry status'"
