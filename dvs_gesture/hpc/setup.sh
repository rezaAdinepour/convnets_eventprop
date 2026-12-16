#!/bin/bash
# One-off setup on Artemis: folders, the two Python environments, and the data.
#
#     bash hpc/setup.sh
#
# The first time, run it as a job (hpc/setup.sbatch): building PyGeNN needs more memory than the
# login node allows. It can be run again, also on the login node: an environment whose imports
# already work is left alone (pip would rebuild PyGeNN otherwise), and the data is only unpacked
# once. Copy the two DVS Gesture archives to $ARTEMIS_WORK/data/DVSGesture (see hpc/README.md);
# they are checked and unpacked here. To rebuild an environment, delete its folder in
# $ARTEMIS_WORK/venvs first.
set -eo pipefail

HPC_DIR=$(cd "$(dirname "$0")" && pwd)
source "$HPC_DIR/env.sh" eventprop  # an explicit argument, or env.sh would see this script's own
# login and compute nodes reach the internet through the university proxy
module load proxy/public 2> /dev/null || echo "setup.sh: no proxy module, trying without"

mkdir -p "$ARTEMIS_WORK"/{venvs,data/DVSGesture,cache,Experiments,slurm_logs}
BASE_PYTHON=$EBROOTPYTHON/bin/python3

echo "=== EventProp environment ($ARTEMIS_WORK/venvs/eventprop)"
[ -d "$ARTEMIS_WORK/venvs/eventprop" ] || "$BASE_PYTHON" -m venv "$ARTEMIS_WORK/venvs/eventprop"
PIP="$ARTEMIS_WORK/venvs/eventprop/bin/pip"
if "$ARTEMIS_WORK/venvs/eventprop/bin/python" -c "import pygenn, ml_genn, tonic, matplotlib" 2> /dev/null; then
    echo "already installed, left as it is"
else
    "$PIP" install --upgrade pip
    # PyGeNN is built from source here, against CUDA_PATH; ml_genn comes from GitHub at a fixed commit.
    # tonic 1.5.0 declares numpy<2 but runs with numpy 2.5.5, as on the workstation, so pip cannot
    # resolve it together with the rest: install everything else first, then tonic without its
    # dependencies, then those dependencies (all at the workstation's versions)
    grep -v -i '^tonic' "$DVS_ROOT/requirements.txt" > "$ARTEMIS_WORK/venvs/requirements-without-tonic.txt"
    "$PIP" install -r "$ARTEMIS_WORK/venvs/requirements-without-tonic.txt" -c "$HPC_DIR/constraints-eventprop.txt"
    "$PIP" install --no-deps "$(grep -i '^tonic' "$DVS_ROOT/requirements.txt")"
    "$PIP" install h5py importRosbag typing_extensions librosa pbr expelliarmus -c "$HPC_DIR/constraints-eventprop.txt"
fi
"$ARTEMIS_WORK/venvs/eventprop/bin/python" -c "import pygenn, ml_genn, tonic, matplotlib; print('EventProp environment: imports work')"
"$PIP" list 2> /dev/null | grep -i -E "^(pygenn|ml.genn|numpy|scipy|tonic|matplotlib) "

echo "=== Surrogate-gradient environment ($ARTEMIS_WORK/venvs/surrogate)"
[ -d "$ARTEMIS_WORK/venvs/surrogate" ] || "$BASE_PYTHON" -m venv "$ARTEMIS_WORK/venvs/surrogate"
if "$ARTEMIS_WORK/venvs/surrogate/bin/python" -c "import torch" 2> /dev/null; then
    echo "already installed, left as it is"
else
    "$ARTEMIS_WORK/venvs/surrogate/bin/pip" install --upgrade pip
    "$ARTEMIS_WORK/venvs/surrogate/bin/pip" install -r "$HPC_DIR/requirements-surrogate.txt"
fi
"$ARTEMIS_WORK/venvs/surrogate/bin/python" -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"

echo "=== Data ($DVS_GESTURE_DATA/DVSGesture)"
cd "$DVS_GESTURE_DATA/DVSGesture"
# the checksums tonic expects
declare -A MD5=([ibmGestureTrain]=3a8f0d4120a166bac7591f77409cb105
                [ibmGestureTest]=56070e45dadaa85fff82e0fbfbc06de5)
for name in ibmGestureTrain ibmGestureTest; do
    if [ -d "$name" ]; then
        echo "$name: unpacked, $(find "$name" -name '*.npy' | wc -l) recordings"
    elif [ -f "$name.tar.gz" ]; then
        sum=$(md5sum "$name.tar.gz" | cut -d ' ' -f 1)
        if [ "$sum" != "${MD5[$name]}" ]; then
            echo "$name.tar.gz: wrong checksum $sum (copy it again)" >&2
            exit 1
        fi
        echo "$name.tar.gz: checksum right, unpacking"
        tar xzf "$name.tar.gz"
        echo "$name: $(find "$name" -name '*.npy' | wc -l) recordings"
    else
        echo "$name.tar.gz missing: copy it from the workstation (hpc/README.md)" >&2
    fi
done
echo "=== Done. Next: the smoke job in hpc/README.md"
