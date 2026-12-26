"""Train the duplicate and mirror arms for all subject folds in independent jobs.

The archived worker expects its dataset loader and layout to be supplied by the
controller, exactly as in the pilot and the subsequent eight-fold experiment.
"""
import contextlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

import mirror_worker as m
from tta import ARMS, SEEDS, TAGS, check_inputs, count, environment, section

ROOT = Path(__file__).resolve().parent
EPOCHS = 100
INPUT = ROOT / "inputs" / "mirror_inputs.npz"
TASKS = [(arm, f, seed) for seed in SEEDS for f in range(len(TAGS)) for arm in ARMS]


def check():
    d = check_inputs(INPUT)
    assert m.LR == 0.001 and m.EPOCHS == EPOCHS
    for f, tag in enumerate(TAGS):
        mask = d["folds"] == f
        with np.load(INPUT.with_name(f"reference_{tag}.npz"), allow_pickle=False) as ref:
            for key in ["y", "subjects", "paths"]:
                np.testing.assert_array_equal(d[key][mask], ref[key])
            for key in ["B", "A", "F"]:
                assert ref[key].shape == (int(mask.sum()), 11)
                assert np.isfinite(ref[key]).all()
        print(f"Fold {tag} reference aligned, validation size {int(mask.sum())}")
    assert len(TASKS) == 32
    print("Training preflight passed")


def load(arm, f):

    with np.load(
        INPUT,
        allow_pickle=False
    ) as z:

        q = z["original"].copy()
        qm = z["mirrored"].copy()

        y = z["y"].astype(np.int64)
        folds = z["folds"].astype(int)
        subjects = z["subjects"].astype(int)
        paths = z["paths"].astype(str)

        slots = z["slots"].astype(np.int64)
        shape = tuple(map(int, z["shape"]))
        phase = z["phase"]

        mapping = z["mirror_labels"].astype(int)

    tr = np.flatnonzero(folds != f)
    va = np.flatnonzero(folds == f)

    assert len(q) == 1077

    assert set(subjects[tr]).isdisjoint(
        set(subjects[va])
    )

    extra_q = (
        qm[tr] if arm == "mirror"
        else q[tr]
    )

    extra_y = (
        mapping[y[tr]] if arm == "mirror"
        else y[tr]
    )

    x = np.concatenate([q, extra_q])
    labels = np.concatenate([y, extra_y])

    groups = np.concatenate([
        folds, folds[tr]
    ])

    users = np.concatenate([
        subjects, subjects[tr]
    ])

    names = np.concatenate([
        paths, paths[tr]
    ])

    train = np.flatnonzero(groups != f)
    valid = np.flatnonzero(groups == f)

    assert len(train) == 2 * len(tr)

    np.testing.assert_array_equal(
        valid, va
    )

    np.testing.assert_array_equal(
        x[valid], q[va]
    )

    np.testing.assert_array_equal(
        labels[valid], y[va]
    )

    np.testing.assert_array_equal(
        x[1077:].sum(axis=1),
        q[tr].sum(axis=1)
    )

    np.testing.assert_array_equal(
        phase,
        np.random.default_rng(1).random(
            int(np.prod(shape))
        )
    )

    assert set(users[train]).isdisjoint(
        set(users[valid])
    )

    print("Arm:", arm)
    print("Fold:", TAGS[f])
    print("Training:", len(train))
    print("Validation:", len(valid))
    print("Extra training recordings:", len(extra_q))

    return (
        x, labels, groups,
        users, names,
        (slots, shape)
    )


def archive(src, dest, f, seed):

    if not src.is_dir():

        print("No run directory was created")
        return

    print("Archiving training outputs", flush=True)

    with tarfile.open(
        dest / "run.tar", "x"
    ) as archive_file:

        archive_file.add(
            src,
            arcname=src.name
        )

    for filename in [
        "config.json",
        "metrics.json",
        "summary.json",
        "encoding.npz",
        "reload.npz"
    ]:

        if (src / filename).is_file():

            shutil.copy2(
                src / filename,
                dest / filename
            )

    if not (src / "metrics.json").is_file():
        return

    history = json.loads(
        (src / "metrics.json").read_text()
    )

    if not history:
        return

    assert [
        r["epoch"] for r in history
    ] == list(range(len(history)))

    best = max(
        history,
        key=lambda r: r["validation_correct"]
    )

    last = history[-1]["epoch"]

    print("Archived epochs:", len(history))
    print("Best epoch:", best["epoch"] + 1)
    print("Last epoch:", last + 1)

    saved = dest / "checkpoints"

    saved.mkdir()

    selected = (
        ["initial"]
        + sorted(set([best["epoch"], last]))
    )

    for epoch in selected:

        for layer in ["conv1", "output"]:

            filename = f"{epoch}-{layer}-weight.npy"

            source = src / "checkpoints" / filename

            if not source.is_file():

                if len(history) == EPOCHS:
                    raise FileNotFoundError(source)

                continue

            target = saved / filename

            shutil.copy2(source, target)

            original = np.load(
                source, allow_pickle=False
            )

            copied = np.load(
                target, allow_pickle=False
            )

            assert np.isfinite(copied).all()

            np.testing.assert_array_equal(
                original, copied
            )

    with np.load(
        ROOT / "inputs"
        / f"reference_{TAGS[f]}.npz",
        allow_pickle=False
    ) as ref:

        y = ref["y"].copy()
        paths = ref["paths"].astype(str)

    values = []

    for row in history:

        epoch = row["epoch"]

        file = src / f"validation_{epoch}.npz"

        if not file.is_file():

            if len(history) == EPOCHS:
                raise FileNotFoundError(file)

            break

        with np.load(
            file, allow_pickle=False
        ) as z:

            logits = z["logits"].copy()

            np.testing.assert_array_equal(
                z["labels"], y
            )

            np.testing.assert_array_equal(
                z["paths"].astype(str), paths
            )

            assert logits.shape == (len(y), 11)
            assert np.isfinite(logits).all()

            assert count(
                logits.argmax(1) == y
            ) == row["validation_correct"]

            values.append(logits)

        if epoch in (best["epoch"], last):

            shutil.copy2(
                file, dest / file.name
            )

    if values:

        with (
            dest / "all_validation.npz"
        ).open("xb") as fp:

            np.savez_compressed(
                fp,
                logits=np.stack(values),
                y=y,
                paths=paths,
                best_epoch=best["epoch"],
                last_epoch=last
            )

    selection = {
        "seed": seed,
        "best_epoch": best["epoch"] + 1,
        "best_correct": best["validation_correct"],
        "last_epoch": last + 1,
        "archived_epochs": len(values)
    }

    with (
        dest / "selection.json"
    ).open("x") as fp:

        json.dump(selection, fp, indent=2)

    if len(history) == EPOCHS:

        with tarfile.open(
            dest / "run.tar", "r"
        ) as tar:

            names = set(tar.getnames())

            for epoch in range(EPOCHS):

                for layer in ["conv1", "output"]:

                    expected = (
                        f"{src.name}/checkpoints/"
                        f"{epoch}-{layer}-weight.npy"
                    )

                    assert expected in names, expected

    print("Archive verification: PASS", flush=True)


def train(task):

    if not 0 <= task < len(TASKS):
        raise ValueError(f"Invalid array task {task}")
    arm, f, seed = TASKS[task]
    name = f"{arm}_{TAGS[f]}"
    dest = ROOT / f"{name}_seed{seed}"

    section("100-EPOCH MIRROR EVENTPROP TRAINING")

    environment()

    print("Task:", task)
    print("Run:", name)
    print("Seed:", seed)
    print("Epochs:", EPOCHS)
    print("Encoding seed: 1")
    print("Destination:", dest)

    data = load(arm, f)

    m.SEED = seed
    m.EPOCHS = EPOCHS

    m.TASKS = [(arm, f)]
    m.FOLD_NAMES = TAGS

    m.load_data = lambda kind: data
    m.make_layout = lambda kind, geom: geom

    dest.mkdir(exist_ok=False)

    with tempfile.TemporaryDirectory(
        prefix=f"dvs_mirror100_{task}_",
        dir="/tmp"
    ) as tmp:

        work = Path(tmp)

        m.ROOT = work

        print("Node-local workspace:", work)

        try:

            with contextlib.chdir(work):
                m.worker(0)

        finally:

            archive(
                work / name,
                dest,
                f,
                seed
            )

    summary = json.loads(
        (dest / "summary.json").read_text()
    )

    config = json.loads(
        (dest / "config.json").read_text()
    )

    assert config["seed"] == seed
    assert config["epochs"] == EPOCHS

    assert summary["input_verification"]
    assert summary["weight_updates"]
    assert summary["reload_pass"]
    assert summary["changed_predictions"] == 0

    assert len(summary["epochs"]) == EPOCHS

    with np.load(
        dest / "encoding.npz",
        allow_pickle=False
    ) as encoding:

        np.testing.assert_array_equal(
            encoding["phase"],
            np.random.default_rng(1).random(
                4*4*2368
            )
        )

    with np.load(
        dest / "all_validation.npz",
        allow_pickle=False
    ) as z, np.load(
        dest / "reload.npz",
        allow_pickle=False
    ) as reload:

        assert z["logits"].shape[0] == EPOCHS

        np.testing.assert_array_equal(
            z["logits"][-1].argmax(1),
            reload["reloaded"].argmax(1)
        )

    (dest / "COMPLETE").touch(
        exist_ok=False
    )

    section(
        f"TRAINING PASS: {name} SEED {seed}"
    )


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        train(int(sys.argv[1]))
