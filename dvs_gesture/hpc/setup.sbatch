#!/bin/bash -l
# Runs hpc/setup.sh on a compute node. Building PyGeNN compiles about 16 files at once, which
# needs more memory than one user gets on the login node (there the compiler is killed).
# The compute node reaches the internet through the proxy module that setup.sh loads.
#
#     sbatch --chdir="$HOME/convnets_eventprop/dvs_gesture" --output="$ARTEMIS_WORK/slurm_logs/setup_%j.out" hpc/setup.sbatch
#
#SBATCH --partition=general
#SBATCH --job-name=setup
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
# artemis-cpu-01 could not find the shared modules (nor the user name) on 16 Dec 2026
#SBATCH --exclude=artemis-cpu-01
set -eo pipefail
echo "Setup job ${SLURM_JOB_ID} on $(hostname), $(nproc) CPUs"
exec bash hpc/setup.sh
