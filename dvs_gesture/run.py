"""Train the runs of a config one after another, then plot each of them.

    python run.py configs/best.json
    python run.py configs/cv8.json --runs cv_04-06 cv_10-12
    python run.py configs/best.json --seed 2 --epochs 50

Other options are passed on to train.py and override the config.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from data import CACHE_DIR, DATA_DIR, RESULTS_DIR

ROOT = Path(__file__).resolve().parent


def environment():
    env = dict(os.environ)
    # GeNN needs CUDA_PATH to build the model
    nvcc = shutil.which("nvcc")
    if "CUDA_PATH" not in env and nvcc:
        env["CUDA_PATH"] = str(Path(nvcc).resolve().parents[1])
    return env


def git(*args):
    try:
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT,
                              capture_output=True, text=True).stdout
    except FileNotFoundError:
        return ""


def provenance(run_dir, config):
    # Artemis snapshots deliberately have no .git directory. The base SHA
    # alone cannot identify local changes, so hash the actual inputs too.
    base = ROOT / "source_base.txt"
    if base.exists():
        head, status = base.read_text(), "Staged source snapshot, see provenance.json\n"
    else:
        head, status = git("rev-parse", "HEAD"), git("status", "--short")
    (run_dir / "git_commit.txt").write_text(head)
    (run_dir / "git_status.txt").write_text(status)
    files = set(ROOT.glob("*.py")) | set((ROOT / "configs").glob("*.json")) | {config}
    files.add(ROOT / "requirements.txt")
    files.update((ROOT / "third_party" / "evdownsampling").glob("*.py"))
    for pattern in ("*.sh", "*.sbatch"):
        files.update((ROOT / "slurm").glob(pattern))
    packages = {pkg: metadata.version(pkg) for pkg in ("ml_genn", "pygenn", "numpy", "tonic")}
    origin = metadata.distribution("ml_genn").read_text("direct_url.json")
    source = json.loads(origin) if origin else {}
    record = dict(base_commit=head.strip(), python=sys.version, packages=packages,
                  ml_genn_commit=source.get("vcs_info", {}).get("commit_id"),
                  slurm_job=os.environ.get("SLURM_JOB_ID"),
                  slurm_array=os.environ.get("SLURM_ARRAY_JOB_ID"),
                  sha256={os.path.relpath(f, ROOT): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in sorted(files)})
    (run_dir / "provenance.json").write_text(json.dumps(record, indent=2))


def verify_validation(run_dir, data_dir, env):
    """Rebuild the unmodified inference model in a new process, without auxiliary heads."""
    config = json.loads((run_dir / "run_config.json").read_text())
    if config["train_all"] or config["test_every_epoch"]:
        raise ValueError("--verify-validation requires a validation split")
    replay = run_dir / "reload_last"
    command = [sys.executable, "-u", str(ROOT / "ensemble.py"), str(replay),
               str(run_dir), "--data", str(data_dir)]
    if train(command, run_dir / "reload.log", env) != 0:
        raise RuntimeError("Inference failed, see reload.log")
    with open(run_dir / "metrics.csv") as f:
        row = list(csv.DictReader(f))[-1]
    with np.load(replay / "readouts.npz") as reloaded:
        y, z = reloaded["y"], reloaded[f"seed{config['seed']}"]
    if not np.isfinite(z).all():
        raise FloatingPointError("Non-finite inference scores")
    epoch = int(row["epoch"])
    correct = int((z.argmax(axis=1) == y).sum())
    check = dict(epoch=epoch, correct=correct, recorded=int(row["val_correct"]), total=len(y))
    with np.load(run_dir / "validation_last.npz") as live:
        np.testing.assert_array_equal(live["labels"], y)
        if int(live["epoch"]) != epoch or z.shape != live["logits"].shape:
            raise ValueError("Validation epoch or shape mismatch")
        check["changed_predictions"] = int(np.sum(z.argmax(1) != live["logits"].argmax(1)))
        check["max_logit_difference"] = float(np.abs(z - live["logits"]).max())
    check["passed"] = (epoch == config["epochs"] - 1 and correct == check["recorded"]
                       and len(y) == int(row["val_total"]) and check["changed_predictions"] == 0)
    (run_dir / "reload.json").write_text(json.dumps(check, indent=2))
    print(f"Checkpoint reload: {check}", flush=True)
    if not check["passed"]:
        raise RuntimeError("Inspect validation_last.npz and reload_last/readouts.npz")


def train(command, log_path, env):
    # like tee, but keeps the progress bars
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   env=env)
        while chunk := process.stdout.read1(4096):
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            log.write(chunk)
        return process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--runs", nargs="+", help="default: every run of the config")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--verify-validation", action="store_true",
                        help="reload the last checkpoint and compare validation predictions")
    parser.add_argument("--check-config", action="store_true",
                        help="parse each selected training configuration and exit without training")
    args, overrides = parser.parse_known_args()

    config = args.config.resolve()
    available = list(json.loads(config.read_text()).get("runs", {}))
    unknown = sorted(set(args.runs or []) - set(available))
    if unknown:
        parser.error(f"Unknown runs {unknown}; available: {', '.join(available) or 'none'}")
    names = args.runs or available or [None]

    env = environment()
    failed = []
    for i, name in enumerate(names, 1):
        label = name or config.stem
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = args.results.resolve() / f"dvs_gesture_{stamp}_{label}"
        training_args = [str(args.data.resolve()), str(run_dir), "--config", str(config),
                         "--cache-dir", str(args.cache.resolve())]
        training_args += (["--run", name] if name else []) + overrides
        if args.check_config:
            from train import parse_args as parse_training_args
            settings = parse_training_args(training_args)
            if args.verify_validation and (settings.train_all or settings.test_every_epoch):
                parser.error(f"{label} needs a validation split for --verify-validation")
            if i == 1 and settings.initial_reference:
                from replay_initial import report_previous_starts
                print(f"Reference initial weights: {settings.initial_sha256[:12]} "
                      f"from {settings.initial_reference.name}")
                report_previous_starts(settings.initial_reference)
            print(f"Config OK {label}: epochs={settings.epochs}, same_batch={settings.same_batch}, "
                  f"local_windows={settings.local_windows}, aux_weight={settings.aux_weight}")
            continue
        run_dir.mkdir(parents=True)
        provenance(run_dir, config)
        print(f"\n=== Run {i}/{len(names)}: {label}\nRun directory: {run_dir}", flush=True)

        command = [sys.executable, "-u", str(ROOT / "train.py"), *training_args]
        if train(command, run_dir / "train.log", env) != 0:
            print(f"=== {label} failed, see {run_dir / 'train.log'}", flush=True)
            failed.append(label)
            continue
        try:
            from plots import make_figures
            make_figures(run_dir)
        except Exception as error:
            print(f"=== {label}: plotting failed ({error!r}); retry with: "
                  f"python plots.py {run_dir}", flush=True)
        if args.verify_validation:
            try:
                verify_validation(run_dir, args.data.resolve(), env)
            except Exception as error:
                print(f"=== {label}: reload failed ({error!r})", flush=True)
                failed.append(label)

    if args.check_config:
        print(f"Validated {len(names)} training configurations.")
        return
    print(f"\nFinished: {len(names) - len(failed)}/{len(names)} runs succeeded")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
