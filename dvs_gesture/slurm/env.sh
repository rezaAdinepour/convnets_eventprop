# Source in a login shell on Artemis. Use an existing environment, never install into it.
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ -z ${ARTEMIS_WORK:-} ]]; then
    roots=(/mnt/lustre/users/*/"$USER")
    if (( ${#roots[@]} != 1 )) || [[ ! -d ${roots[0]} ]]; then
        echo 'Set ARTEMIS_WORK to your Lustre workspace.' >&2
        return 1
    fi
    ARTEMIS_WORK=${roots[0]}
fi
export ARTEMIS_WORK
export DVS_GESTURE_DATA="$ARTEMIS_WORK/data"
export DVS_GESTURE_CACHE="$ARTEMIS_WORK/cache"
export DVS_GESTURE_RESULTS="$ARTEMIS_WORK/Experiments"
DVS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export DVS_ROOT

for tree in /mnt/shared/easybuild/modules/all /opt/ohpc/pub/modulefiles; do
    if [[ -d $tree && :${MODULEPATH:-}: != *":$tree:"* ]]; then
        module use "$tree"
    fi
done
module purge
module load Python/3.12.3-GCCcore-13.3.0 GCC/13.3.0 CUDA/12.4.0
export CUDA_PATH="${EBROOTCUDA:?Load the CUDA module first}"
source "$ARTEMIS_WORK/venvs/eventprop/bin/activate"
