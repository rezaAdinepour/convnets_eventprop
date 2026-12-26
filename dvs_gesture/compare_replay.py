"""Read the eight validation runs from one Artemis snapshot. No GPU or dataset access."""
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from replay_initial import initial_digest


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(root):
    runs = read_json(Path(__file__).parent / "configs/replay.json")["runs"]
    complete = True
    reference = {}
    signatures = set()
    starts = {}
    slopes = []
    print("Run              epochs  train%  val%   vs stock (pp)   last val   updates/epoch   reload")
    for name, settings in runs.items():
        paths = list(root.glob(f"dvs_gesture_*_{name}"))
        if len(paths) != 1:
            state = "no run folder yet" if not paths else f"ambiguous, {len(paths)} folders"
            print(f"{name:<16} {state}")
            complete = False
            continue
        path = paths[0]
        if not (path / "metrics.csv").exists():
            print(f"{name:<16} no metrics yet, see {path.name}/train.log")
            complete = False
            continue
        config = read_json(path / "run_config.json")
        if config["train_all"] or config["test_every_epoch"] or config["run"] != name:
            raise ValueError(f"Expected a validation run for {name}")
        if any(config[k] != v for k, v in settings.items()):
            raise ValueError(f"Settings do not match {name}")
        origin = read_json(path / "provenance.json")
        signatures.add((config["epochs"], config["seed"], origin["ml_genn_commit"],
                        json.dumps(origin["packages"], sort_keys=True),
                        json.dumps(origin["sha256"], sort_keys=True)))
        rows = read_csv(path / "metrics.csv")
        if not rows:
            print(f"{name:<16} waiting for first epoch")
            complete = False
            continue
        last = rows[-1]
        recent = rows[-20:]
        train = 100 * mean(int(r["train_correct"]) / int(r["train_total"]) for r in recent)
        val = 100 * mean(int(r["val_correct"]) / int(r["val_total"]) for r in recent)
        n, m = int(last["train_total"]), int(last["val_total"])
        fold = tuple(config["val_subjects"])
        if (n + m != 1077 or m != {(4, 5, 6): 154, (21, 22, 23): 143}[fold]
                or any((int(r["train_total"]), int(r["val_total"])) != (n, m) for r in rows)
                or [int(r["epoch"]) for r in rows] != list(range(len(rows)))):
            raise ValueError(f"Incomplete coverage or out-of-order epochs for {name}")
        starts[name] = initial_digest(path)
        if config.get("initial_reference") and starts[name] != config["initial_sha256"]:
            raise ValueError(f"Initial weights for {name} do not match the reference")
        done = len(rows) == config["epochs"]
        if name.startswith("stock_") and done:
            reference[fold] = val
        gain = f"{val - reference[fold]:+.2f}" if done and fold in reference else "-"
        expected = math.ceil(n / config["batch_size"])
        if config["same_batch"]:
            if any(int(r["updates"]) != expected or not math.isfinite(float(r["objective"]))
                   or not math.isfinite(float(r["val_loss"])) for r in rows):
                raise ValueError(f"Invalid update count or loss in {name}")
            updates = str(expected)
            diagnostics = read_csv(path / "gradients.csv")
            for record in diagnostics:
                if record["epoch"] != last["epoch"]:
                    continue
                layer = record["layer"]
                if layer == "output" or layer.startswith("aux_"):
                    if not record["class_slope_cosine"]:
                        slopes.append(f"{name} {layer}  undefined (zero slope)")
                    else:
                        cos = float(record["class_slope_cosine"])
                        ratio = float(record["class_slope_norm_ratio"])
                        if not (math.isfinite(cos) and math.isfinite(ratio)):
                            raise ValueError(f"Non-finite slope check in {name} {layer}")
                        slopes.append(f"{name:<16} {layer:<10} {cos:8.4f} {ratio:9.4f}")
        else:
            if any(int(r["backward_batches"]) != expected - 1 for r in rows):
                raise ValueError(f"Unexpected stock backward-pass count in {name}")
            updates = f"{expected - 1} (stock*)"
        reload_path = path / "reload.json"
        status = "pending"
        if reload_path.exists():
            check = read_json(reload_path)
            status = "PASS" if check["passed"] else f"FAIL ({check['changed_predictions']} changed)"
        complete &= done and status == "PASS"
        print(f"{name:<16} {len(rows):>3}/{config['epochs']:<3} {train:6.2f} {val:6.2f} "
              f"{gain:>9}      {last['val_correct']:>3}/{m:<3}   {updates:>12}   {status}")
    if len(signatures) > 1:
        raise ValueError("Mixed seeds, schedules or sources. Do not pool these runs.")
    if signatures:
        epochs, seed, revision, versions, _ = next(iter(signatures))
        print(f"Seed {seed}, mlGeNN commit {revision or 'unknown'}, versions {versions}")
        if revision != "a00d91bf18450716d099e4d1caf400c0aaf40b2a":
            print("WARNING: cannot verify the expected mlGeNN revision for this replay loop.")
    print("Percentages use the last up to 20 epochs. *Stock counts use recorded backward losses.")
    if len(set(starts.values())) > 1:
        print("WARNING: initial weights differ. Do not attribute all differences to training.")
        print({name: digest[:12] for name, digest in starts.items()})
        if epochs >= 20:
            raise ValueError("Cannot compare long runs with different initial weights")
    elif len(starts) == len(runs):
        print(f"Matched initial weights across all runs: {next(iter(starts.values()))[:12]}")
    if slopes:
        print("Last epoch, per-class scaling derivatives of terminal weights")
        print("Run              classifier   cosine  norm EP/CE")
        print("\n".join(slopes))
    if not complete:
        raise SystemExit("Incomplete or failed checks. See job logs below.")
    print("All eight validation reloads passed.")
    if epochs < 20:
        print("Smoke check only. Do not rank the methods by these early accuracies.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
