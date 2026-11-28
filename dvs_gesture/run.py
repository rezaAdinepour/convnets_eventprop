"""Train the runs of a config one after another, then plot each of them.

    python run.py configs/base.json
    python run.py configs/regulariser.json --runs reg_off_seed1 reg_weak_seed1
    python run.py configs/base.json --epochs 2 --warmup-epochs 1

Any other option (e.g. --epochs) is passed on to train.py and overrides the config.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from data import CACHE_DIR, DATA_DIR, RESULTS_DIR
from plots import make_figures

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
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout
    except FileNotFoundError:
        return ""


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
        run_dir.mkdir(parents=True)
        (run_dir / "git_commit.txt").write_text(git("rev-parse", "HEAD"))
        (run_dir / "git_status.txt").write_text(git("status", "--short"))
        print(f"\n=== Run {i}/{len(names)}: {label}\nRun directory: {run_dir}", flush=True)

        command = [sys.executable, "-u", str(ROOT / "train.py"), str(args.data.resolve()),
                   str(run_dir), "--config", str(config),
                   "--cache-dir", str(args.cache.resolve())]
        command += (["--run", name] if name else []) + overrides
        if train(command, run_dir / "train.log", env) != 0:
            print(f"=== {label} failed, see {run_dir / 'train.log'}", flush=True)
            failed.append(label)
            continue
        try:
            make_figures(run_dir)
        except Exception as error:
            print(f"=== {label}: plotting failed ({error!r}); retry with: "
                  f"python plots.py {run_dir}", flush=True)

    print(f"\nFinished: {len(names) - len(failed)}/{len(names)} runs succeeded")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
