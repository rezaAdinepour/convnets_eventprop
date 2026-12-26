#!/bin/bash -l
# Run from a clean Git checkout. Every submission gets an independent snapshot.
set -eo pipefail
umask 077

if [[ $# != 2 || ! $1 =~ ^(infer|infer-retrained|train)$ ]]; then
    echo "Usage: bash -l mirror_tta/submit.sh infer|infer-retrained|train CV_DIRECTORY" >&2
    exit 2
fi
mode=$1
cv=$(realpath -e "$2")
[[ -f "$cv/inputs/mirror_inputs.npz" ]] || { echo "Missing inputs in $cv" >&2; exit 2; }
cd "$(dirname "$0")/.."
changes=$(git --no-optional-locks status --porcelain -- .)
if [[ -n $changes ]]; then
    echo 'Use a clean checkout to identify the source revision.' >&2
    exit 1
fi
rev=$(git rev-parse HEAD)
source slurm/env.sh
mkdir -p "$DVS_GESTURE_RESULTS"
run=$(mktemp -d "$DVS_GESTURE_RESULTS/dvs_mirror_${mode}.XXXXXXXX")
echo "Experiment folder: $run"
mkdir "$run/slurm"
cp slurm/env.sh "$run/slurm/"
cp data.py model.py mirror_tta/{tta.py,mirror_worker.py,env.sh,job.sh,status.sh} "$run/"
printf '%s\n' "$rev" >"$run/source_base.txt"

if [[ $mode == train ]]; then
    cp mirror_tta/train_mirror.py "$run/"
    mkdir "$run/inputs"
    cp "$cv"/inputs/{mirror_inputs.npz,mirror_permutation.npy,reference_*.npz} "$run/inputs/"
    array=0-31%4
    limit=04:00:00
else
    ln -s "$cv" "$run/source"
    array=0-7%4
    limit=00:40:00
fi

cd "$run"
export DVS_ROOT="$run"
preflight=(srun --partition=general --nodes=1 --ntasks=1 --cpus-per-task=2
           --time=00:10:00 --mem=8G python -B -u)
if [[ $mode == train ]]; then
    "${preflight[@]}" train_mirror.py check
    sha256sum -- *.py *.sh slurm/env.sh source_base.txt inputs/* >frozen.sha256
else
    check=check
    if [[ $mode == infer-retrained ]]; then
        check=check-retrained
    fi
    "${preflight[@]}" tta.py "$check"
fi
sha256sum --quiet -c frozen.sha256

submission=$(sbatch --parsable --job-name="mirror_$mode" --partition=gpu \
    --gres=gpu:1 --cpus-per-task=4 --mem=32G --time="$limit" \
    --array="$array" --chdir="$run" --output="$run/tta_%A_%a.out" job.sh "$mode")
job=${submission%%;*}
printf '%s\n' "$job" > job_id.txt
echo "Job ID: $job"
printf 'Check with bash -l %q\n' "$run/status.sh"
