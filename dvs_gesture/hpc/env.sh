# Environment for this project on Artemis (Sussex HPC). Source it, don't run it:
#
#     source hpc/env.sh              # EventProp environment (train.py, run.py, plots.py, ...)
#     source hpc/env.sh surrogate    # PyTorch environment (surrogate.py)
#
# Loads the modules, sets the DVS_GESTURE_* folders to your Lustre space and activates the
# Python environment that hpc/setup.sh built. ARTEMIS_WORK can be set beforehand to use another
# folder; by default it is your Lustre user space, /mnt/lustre/users/<department>/<user>.

# Batch jobs can lose the shared software tree from MODULEPATH (Artemis FAQ, "Software Not Found")
for dir in /mnt/shared/easybuild/modules/all /opt/ohpc/pub/modulefiles; do
    case ":${MODULEPATH:-}:" in
        *":$dir:"* | *":$dir/:"*) ;;
        *) [ -d "$dir" ] && export MODULEPATH=${MODULEPATH:+$MODULEPATH:}$dir ;;
    esac
done
module purge > /dev/null 2>&1
# Python 3.12.3 as on the workstation; GCC and CUDA for GeNN, which compiles each model with nvcc
if ! module load Python/3.12.3-GCCcore-13.3.0 GCC/13.3.0 CUDA/12.4.0 git/2.45.1-GCCcore-13.3.0; then
    echo "env.sh: modules not found on $(hostname); MODULEPATH=$MODULEPATH" >&2
    ls -d /mnt/shared/easybuild/modules/all/Python* >&2
    return 1
fi

if [ -z "${ARTEMIS_WORK:-}" ]; then
    ARTEMIS_WORK=$(ls -d /mnt/lustre/users/*/"$USER" 2> /dev/null | head -n 1)
fi
if [ -z "$ARTEMIS_WORK" ]; then
    echo "env.sh: no Lustre space found under /mnt/lustre/users/*/$USER; set ARTEMIS_WORK" >&2
    return 1
fi
export ARTEMIS_WORK
export DVS_ROOT
DVS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export DVS_GESTURE_DATA=$ARTEMIS_WORK/data
export DVS_GESTURE_CACHE=$ARTEMIS_WORK/cache
export DVS_GESTURE_RESULTS=$ARTEMIS_WORK/Experiments
export CUDA_PATH=$EBROOTCUDA

DVS_VENV=$ARTEMIS_WORK/venvs/${1:-eventprop}
if [ -f "$DVS_VENV/bin/activate" ]; then
    source "$DVS_VENV/bin/activate"
else
    echo "env.sh: no Python environment at $DVS_VENV yet (bash hpc/setup.sh builds it)" >&2
fi
