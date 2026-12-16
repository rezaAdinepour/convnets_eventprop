# Running on Artemis (Sussex HPC)

Artemis has 11 GPU nodes with two NVIDIA A40 (48 GB) each, scheduled by Slurm. Its `gpu`
partition allows jobs of up to 3 days. These scripts run the code of this folder there, with the
same Python and package versions as the workstation. Each run of a config gets its own GPU, so
the eight folds of a cross-validation run at the same time instead of one after another.

| File | Where | What |
|---|---|---|
| `env.sh` | Artemis | `source hpc/env.sh [surrogate]`: modules (Python 3.12.3, GCC 13.3, CUDA 12.4, git), `DVS_GESTURE_*` folders on Lustre, Python environment |
| `setup.sh` | Artemis, once | Folders, both Python environments, checks and unpacks the data |
| `setup.sbatch` | Artemis, once | Runs `setup.sh` as a job (building PyGeNN needs more memory than the login node has) |
| `submit.sh` | Artemis | Every run of a config as its own GPU job (Slurm array) |
| `job.sh` | Artemis | Any single command as a GPU job (e.g. `surrogate.py`, `ensemble.py`) |
| `gpu.sbatch` | (used by the two above) | 1 A40, 8 CPUs, 40 GB, 12 h by default; with `DVS_RUNS_PER_GPU=2`, two runs share the GPU (80 GB) |
| `fetch_results.sh` | Workstation | Copies runs from Artemis without checkpoints (about 2 MB a run instead of 47 MB) |
| `constraints-eventprop.txt`, `requirements-surrogate.txt` | | Exact package versions of the workstation |

The folders on Artemis (`$ARTEMIS_WORK` is your Lustre space, 2 TB, not backed up):

```
~/convnets_eventprop/dvs_gesture     code (git clone; home is backed up)
$ARTEMIS_WORK/venvs/{eventprop,surrogate}
$ARTEMIS_WORK/data/DVSGesture        the two archives and the unpacked recordings
$ARTEMIS_WORK/cache                  encoded input (DVS_GESTURE_CACHE)
$ARTEMIS_WORK/Experiments            run folders (DVS_GESTURE_RESULTS)
$ARTEMIS_WORK/slurm_logs             one log per job
```

## Once: access

1. Log in once through the web portal, https://ood.artemis.hrc.sussex.ac.uk (from campus or
   the VPN), with your Sussex username. This sets up your home folder.
2. On the workstation, copy your ssh key over (`~/.ssh/config` already has the host `artemis`):

   ```bash
   ssh-copy-id -i ~/.ssh/id_ed25519.pub artemis
   ```

3. Log in and find your Lustre space:

   ```bash
   ssh artemis
   ls -d /mnt/lustre/users/*/$USER
   ```

## Once: code, environments, data

On Artemis (the repository is public, so no GitHub key is needed there):

```bash
git clone -b feat/dvs-gesture-mlgenn3-core https://github.com/rezaAdinepour/convnets_eventprop.git ~/convnets_eventprop
cd ~/convnets_eventprop/dvs_gesture
source hpc/env.sh
mkdir -p $ARTEMIS_WORK/slurm_logs
sbatch --chdir="$HOME/convnets_eventprop/dvs_gesture" --output="$ARTEMIS_WORK/slurm_logs/setup_%j.out" hpc/setup.sbatch
```

The first setup runs as a job on a compute node (16 CPUs, 64 GB): it builds PyGeNN from source,
which on the login node is killed for lack of memory, and installs PyTorch. Follow it with
`tail -f $ARTEMIS_WORK/slurm_logs/setup_*.out`; it takes about 10 to 20 minutes and ends saying
that the data is missing. Then copy the two archives from the workstation (about 3 GB), with the
Lustre path from above:

```bash
rsync -avP /its/home/ra679/Research/Experiments/reference_data_verified_vdCGRkGx/DVSGesture/ibmGestureT*.tar.gz artemis:/mnt/lustre/users/inf/ra679/data/DVSGesture/
```

and run `bash hpc/setup.sh` again on Artemis (now on the login node: PyGeNN is already built).
It checks the archives against tonic's checksums and
unpacks them: 1077 training and 264 test recordings.

To have the environment in every new shell:

```bash
echo 'source ~/convnets_eventprop/dvs_gesture/hpc/env.sh' >> ~/.bashrc
```

## Once: first runs, encoded input and the same results as the workstation?

The cache key of the encoded input includes the absolute path of each recording, so the
workstation's cache files do not match on Artemis, and Artemis encodes the input itself, once
per training/validation split (about 20 minutes a fold on Lustre). GeNN builds the input
downsampler inside the cache folder, so `gpu.sbatch` gives each job a cache folder of its own
(`$ARTEMIS_WORK/cache/jobs/<job>_<task>`): encoded files already in `$ARTEMIS_WORK/cache` are
linked in, and new ones are moved there when the job ends and linked back. Jobs can therefore
encode in parallel; two jobs needing the same new split both encode it.

The first job runs the eight seed-1 folds of the adopted network (upper-limit conv regulariser)
in parallel, one A40 each. It encodes every fold and repeats runs whose workstation results are
known: last-20-epoch validation 88.9% on average over the eight folds, fold 04-06 83.5%
(`20261214_232435_regup_04-06_seed1`). Runs on the A40 need not match the RTX 4080 number for
number; until this is checked, and in any case for paired comparisons, compare runs from the
same machine only.

```bash
cd ~/convnets_eventprop/dvs_gesture
bash hpc/submit.sh configs/regup_cv8.json
bash hpc/submit.sh configs/conv_reg_upper.json --runs regup_04-06_seed1
```

Expected in each `$ARTEMIS_WORK/slurm_logs/<config>_<job>_<task>.out`: the GPU (`NVIDIA A40`),
`Encoding training` and `Encoding validation`, the epochs, `Finished: 1/1 runs succeeded` and
`Encoded input shared: ...` for the two new files.

## Every day

Code changes are committed on the workstation and pushed; on Artemis only pull:

```bash
cd ~/convnets_eventprop/dvs_gesture && git pull
```

Run a config, all runs in parallel (the commit is recorded in each run folder as before):

```bash
bash hpc/submit.sh configs/regup_cv8_seed2.json
```
```

Artemis allows 4 GPUs per user at a time (`QOSMaxGRESPerUser` in `squeue`); further tasks wait. One run keeps an
A40 busy only about 60% of the time (the rest is Python on one CPU core) and uses 13.5 GB of its 48 GB, so two
runs can share a GPU, each with its own log `<config>_<job>_<task>_<run>.out`:

```bash
DVS_RUNS_PER_GPU=2 bash hpc/submit.sh configs/cv8_long.json

Some runs only, or with options for `train.py`, or a shorter time limit (shorter jobs start
sooner):

```bash
SBATCH_TIMELIMIT=4:00:00 bash hpc/submit.sh configs/regup_cv8_seed2.json --runs regup_01-03_seed2 regup_04-06_seed2
```

Surrogate gradients for finished EventProp runs (PyTorch environment):

```bash
bash hpc/job.sh --surrogate python surrogate.py $DVS_GESTURE_RESULTS/dvs_gesture_YYYYMMDD_HHMMSS_RUN
```

Watching and stopping jobs:

```bash
squeue -u $USER
```

```bash
tail -f $ARTEMIS_WORK/slurm_logs/regup_cv8_seed2_JOBID_0.out
```

```bash
scancel JOBID
```

Back on the workstation, copy the results (without checkpoints) to
`Experiments/artemis/`:

```bash
ARTEMIS_WORK=/mnt/lustre/users/DEPARTMENT/ra679 bash hpc/fetch_results.sh regup_
```

## If something fails

* `module: command not found` in a job: `~/.bashrc` or `~/.bash_profile` was replaced; restore
  them as in the Artemis FAQ.
* No internet on compute nodes: pip and git only work on the login node or after
  `module load proxy/public`.
* `Unable to allocate resources`: the request exceeds the partition's limits (`gpu`: 3 days).
* `nvcc` or `make` not found while GeNN builds the model: check `module list` in the job log
  and `echo $CUDA_PATH`.
* `g++: fatal error: Killed signal terminated program cc1plus` while pip builds PyGeNN: it ran
  on the login node, which has too little memory for the build; use `hpc/setup.sbatch`.
