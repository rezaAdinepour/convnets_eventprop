#!/bin/bash
# Run every run of a config in parallel on Artemis, one GPU job each (a Slurm array).
#
#     bash hpc/submit.sh configs/regup_cv8_seed2.json
#     bash hpc/submit.sh configs/regup_cv8_seed2.json --runs regup_01-03_seed2 regup_04-06_seed2
#     bash hpc/submit.sh configs/base.json --epochs 2 --warmup-epochs 1
#
# Options other than --runs go to train.py, as with run.py. Slurm settings can be changed with
# Slurm's own variables, e.g. SBATCH_TIMELIMIT=4:00:00 bash hpc/submit.sh ...
# Logs: $ARTEMIS_WORK/slurm_logs/<config>_<job>_<task>.out; results: $DVS_GESTURE_RESULTS as usual.
set -eo pipefail

HPC_DIR=$(cd "$(dirname "$0")" && pwd)
source "$HPC_DIR/env.sh" eventprop  # an explicit argument, or env.sh would see this script's own
[ $# -ge 1 ] || { echo "usage: bash hpc/submit.sh CONFIG [--runs NAME ...] [train.py options]" >&2; exit 1; }
config=$(realpath "$1")
shift

runs=()
options=()
while [ $# -gt 0 ]; do
    if [ "$1" = "--runs" ]; then
        shift
        while [ $# -gt 0 ] && [[ "$1" != --* ]]; do
            runs+=("$1")
            shift
        done
    else
        options+=("$1")
        shift
    fi
done
if [ ${#runs[@]} -eq 0 ]; then
    mapfile -t runs < <(python -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1])).get("runs", {})))' "$config")
    [ -n "${runs[0]}" ] || runs=()
fi
count=$(( ${#runs[@]} > 0 ? ${#runs[@]} : 1 ))

echo "Config $config: ${count} job(s) ${runs[*]:+(${runs[*]})}"
DVS_RUNS="${runs[*]}" DVS_ENV=eventprop sbatch --array="0-$((count - 1))" --chdir="$DVS_ROOT" --job-name="$(basename "$config" .json)" \
       --output="$ARTEMIS_WORK/slurm_logs/%x_%A_%a.out" --export=ALL \
       "$HPC_DIR/gpu.sbatch" "$config" "${options[@]}"
