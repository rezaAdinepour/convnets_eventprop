#!/bin/bash
# On the workstation: copy runs from Artemis into $DVS_GESTURE_RESULTS/artemis, without the
# per-epoch checkpoints and GeNN's generated code (metrics, spikes, logs, configs and figures
# are kept). Runs that are there already are only updated.
#
#     ARTEMIS_WORK=/mnt/lustre/users/<department>/<user> bash hpc/fetch_results.sh [PATTERN]
#
# PATTERN selects run folders by name, e.g. regup_ (default: all). ARTEMIS_HOST is the ssh host,
# default "artemis" (~/.ssh/config). Runs from Artemis stay apart from the workstation's, since
# paired comparisons should use runs from the same machine.
set -eo pipefail

: "${ARTEMIS_WORK:?set ARTEMIS_WORK to your Lustre folder on Artemis}"
: "${DVS_GESTURE_RESULTS:?set DVS_GESTURE_RESULTS (the local Experiments folder)}"
host=${ARTEMIS_HOST:-artemis}
pattern=${1:-}
mkdir -p "$DVS_GESTURE_RESULTS/artemis"
rsync -av --exclude 'checkpoints/' --exclude '*_CODE/' --exclude '__pycache__/' \
      "$host:$ARTEMIS_WORK/Experiments/dvs_gesture_*${pattern}*" "$DVS_GESTURE_RESULTS/artemis/"
