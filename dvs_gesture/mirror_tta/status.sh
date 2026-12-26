#!/bin/bash -l
set -eo pipefail

cd "$(dirname "$0")"

source ./env.sh

JOB=$(cat job_id.txt)

echo "======================================================"
echo "SLURM STATUS"
echo "======================================================"

sacct -X -j "$JOB" \
    --format=JobID%24,State%20,ExitCode,Elapsed,NodeList || true

if [[ -f train_mirror.py ]]; then
    echo "Finished training runs (expected 32)"
    find . -mindepth 2 -maxdepth 2 -name COMPLETE -type f | sort
    exit
fi

echo
echo "======================================================"
echo "MIRROR TTA RESULTS"
echo "======================================================"

python -B -u tta.py status

echo
echo "======================================================"
echo "UNFINISHED OR FAILED JOB LOGS"
echo "======================================================"

for file in tta_"${JOB}"_*.out
do

    [ -f "$file" ] || continue

    if ! grep -q "ALL FOUR MODELS IN FOLD COMPLETE" "$file"
    then

        echo
        echo "=== $file"

        tail -n 35 "$file"

    fi

done
