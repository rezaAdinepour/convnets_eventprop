"""Validate frozen EventProp runs, execute mirror inference and score archived runs."""
import contextlib
import hashlib
import json
import os
import sys
import tempfile

from importlib.metadata import version
from pathlib import Path

import numpy as np

import mirror_worker as worker


if not __debug__:
    raise RuntimeError("Validation requires Python assertions. Disable optimization.")

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "source"
MODEL = Path(os.environ.get("DVS_ROOT", ROOT.parent)) / "model.py"

MODEL_HASH = (
    "2e8f5b467e7cfba38ed0bda214d8f4b7"
    "d9c1af132860d7efd3d471fec772a292"
)

WORKER_HASH = (
    "76581c8e889c41889abbc7f887c2ed8a"
    "4df532fc24676adc7b6d2b552c213504"
)

TAGS = [
    "01-03", "04-06", "07-09", "10-12",
    "13-15", "16-18", "19-20", "21-23"
]

ARMS = ["duplicate", "mirror"]

SEEDS = [1, 2]

MAP = np.array(
    [0, 2, 1, 6, 5, 4, 3, 7, 8, 9, 10],
    dtype=np.int64
)

N = 1077
TARGET = 1024
EPOCH = 99

INPUT = OLD / "inputs" / "mirror_inputs.npz"


def section(title):
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88, flush=True)


def digest(file):
    return hashlib.sha256(
        file.read_bytes()
    ).hexdigest()


def count(x):
    return int(np.count_nonzero(x))


def unit(x):

    x = np.asarray(x, dtype=np.float64)

    x = x - x.mean(axis=1, keepdims=True)

    return x / np.maximum(
        np.linalg.norm(x, axis=1, keepdims=True),
        1e-12
    )


def name(f, arm, seed):
    return f"{arm}_{TAGS[f]}_seed{seed}"


def source(f, arm, seed):
    return OLD / name(f, arm, seed)


def result(f, arm, seed):
    return ROOT / (name(f, arm, seed) + ".npz")


def complete(f, arm, seed):
    return ROOT / (name(f, arm, seed) + ".done")


def environment():

    versions = {
        k: version(k)
        for k in ["ml_genn", "pygenn", "numpy"]
    }

    expected = {
        "ml_genn": "3.0.0",
        "pygenn": "5.5.0",
        "numpy": "2.5.5"
    }

    assert versions == expected, versions

    assert digest(MODEL) == MODEL_HASH

    assert digest(
        ROOT / "mirror_worker.py"
    ) == WORKER_HASH

    assert worker.T == 128
    assert worker.WINDOW == 96
    assert worker.BATCH == 32
    assert worker.FILTERS == 16

    print("Environment:", versions)
    print("Frozen model source: PASS")
    print("Original spike encoder: PASS")


def load_inputs(path=INPUT):

    with np.load(
        path,
        allow_pickle=False
    ) as z:

        return {
            k: z[k].copy()
            for k in z.files
        }


def check_inputs(path=INPUT):

    section("ENVIRONMENT VERIFICATION")

    environment()

    section("INPUT VERIFICATION")

    d = load_inputs(path)

    q = d["original"]
    qm = d["mirrored"]

    y = d["y"]
    paths = d["paths"]
    folds = d["folds"]
    subjects = d["subjects"]

    slots = d["slots"]
    phase = d["phase"]

    assert q.shape == (N, 20528)
    assert qm.shape == q.shape

    assert tuple(d["shape"]) == (4, 4, 2368)

    assert len(set(paths)) == N
    assert len(set(subjects)) == 23
    assert y.shape == paths.shape == subjects.shape == folds.shape == (N,)
    assert np.array_equal(np.unique(y), np.arange(11))
    assert np.array_equal(np.unique(folds), np.arange(8))
    assert q.dtype == qm.dtype == np.uint8
    assert not q[:, :3152].any() and not qm[:, :3152].any()
    for f, tag in enumerate(TAGS):
        first, last = map(int, tag.split("-"))
        np.testing.assert_array_equal(
            np.unique(subjects[folds == f]), np.arange(first, last + 1)
        )

    assert int(q.sum()) == 5966639

    np.testing.assert_array_equal(
        q.sum(axis=1),
        qm.sum(axis=1)
    )

    np.testing.assert_array_equal(
        d["mirror_labels"],
        MAP
    )

    np.testing.assert_array_equal(
        MAP[MAP],
        np.arange(11)
    )

    p = np.load(path.with_name("mirror_permutation.npy"), allow_pickle=False)

    assert p.shape == (2896,)
    np.testing.assert_array_equal(np.sort(p), np.arange(len(p)))

    np.testing.assert_array_equal(
        p[p],
        np.arange(len(p))
    )

    np.testing.assert_array_equal(
        q[:, 3152:].reshape(N, 6, 2896)[:, :, p],
        qm[:, 3152:].reshape(N, 6, 2896)
    )

    size = int(np.prod(d["shape"]))
    assert slots.shape == (q.shape[1],)
    assert slots.min() >= 0 and slots.max() < size
    assert len(np.unique(slots)) == len(slots)
    np.testing.assert_array_equal(phase, np.random.default_rng(1).random(size))

    for j in [0, 1, 1032, 1076]:

        for row in [q[j], qm[j]]:

            end, times = worker.encode(
                row, slots, size, phase
            )

            assert int(end[-1]) == len(times)
            assert int(row.sum()) == len(times)

    print("Original and mirrored inputs: PASS")
    print("Class inverse mapping: PASS")
    print("Exact integer reflection: PASS")
    print("Spike encoder: PASS")
    return d


def preflight(*, retrained=False):

    d = check_inputs()
    q, slots, phase = d["original"], d["slots"], d["phase"]
    y, paths, folds, subjects = d["y"], d["paths"], d["folds"], d["subjects"]

    section("VERIFYING 32 MODELS")

    B = np.zeros((N, 11))
    A = np.zeros((N, 11))
    F = np.zeros((N, 11))

    archived = np.full(
        (2, 2, N, 11),
        np.nan
    )

    files = [
        INPUT,
        INPUT.with_name("mirror_permutation.npy"),
        MODEL,
        ROOT / "mirror_worker.py"
    ]

    for f, tag in enumerate(TAGS):

        va = np.flatnonzero(folds == f)
        tr = np.flatnonzero(folds != f)

        assert set(subjects[tr]).isdisjoint(
            set(subjects[va])
        )

        ref_file = (
            OLD / "inputs" / f"reference_{tag}.npz"
        )

        files.append(ref_file)

        with np.load(
            ref_file,
            allow_pickle=False
        ) as ref:

            np.testing.assert_array_equal(
                ref["y"], y[va]
            )

            np.testing.assert_array_equal(
                ref["paths"], paths[va]
            )

            np.testing.assert_array_equal(
                ref["subjects"], subjects[va]
            )

            B[va] = ref["B"]
            A[va] = ref["A"]
            F[va] = ref["F"]

        for ai, arm in enumerate(ARMS):

            for seed in SEEDS:

                folder = source(f, arm, seed)

                assert (folder / "COMPLETE").is_file()

                config_file = folder / "config.json"

                cfg = json.loads(
                    config_file.read_text()
                )

                assert cfg["seed"] == seed
                assert cfg["fold"] == f
                assert cfg["epochs"] == 100
                assert cfg["representation"] == arm
                assert cfg["timesteps"] == 128
                assert cfg["input_window"] == 96
                assert cfg["batch_size"] == 32
                assert cfg["filters"] == 16
                assert cfg["model_sha256"] == MODEL_HASH

                assert cfg["input_buffer"] >= (
                    32 * int(q[va].sum(axis=1).max())
                )

                files.append(config_file)

                encoding = folder / "encoding.npz"

                files.append(encoding)

                with np.load(
                    encoding,
                    allow_pickle=False
                ) as enc:

                    np.testing.assert_array_equal(
                        enc["slots"], slots
                    )

                    np.testing.assert_array_equal(
                        enc["phase"], phase
                    )

                    np.testing.assert_array_equal(
                        enc["validation_indices"],
                        va
                    )

                reload_file = folder / "reload.npz"

                files.append(reload_file)

                with np.load(
                    reload_file,
                    allow_pickle=False
                ) as z:

                    np.testing.assert_array_equal(
                        z["y"], y[va]
                    )

                    np.testing.assert_array_equal(
                        z["paths"], paths[va]
                    )

                    np.testing.assert_array_equal(
                        z["validation"].argmax(1),
                        z["reloaded"].argmax(1)
                    )

                    archived[ai, seed - 1, va, :] = (
                        z["validation"]
                    )

                for layer, expected_size in [
                    ("conv1", 340992),
                    ("output", 2816)
                ]:

                    file = (
                        folder
                        / "checkpoints"
                        / f"{EPOCH}-{layer}-weight.npy"
                    )

                    w = np.load(
                        file,
                        allow_pickle=False
                    )

                    assert w.size == expected_size
                    assert np.isfinite(w).all()

                    files.append(file)

        print(
            f"Fold {tag} N={len(va):3d} "
            "four models PASS",
            flush=True
        )

    assert np.isfinite(archived).all()

    D = unit(archived[0].mean(axis=0))
    M = unit(archived[1].mean(axis=0))

    checks = {
        "B": (B, 1003),
        "F": (F, 1017),
        "Duplicate": (D, 992),
        "Mirror": (M, 1001),
        "Simple Duplicate": (B + D, 1016),
        "Simple Mirror": (B + M, 1022),
        "Replace Mirror": (B + 0.5*A + 0.5*M, 1021),
        "Primary Mirror": (F + 0.25*M, 1020)
    }

    section("REPRODUCING FROZEN BASELINES")

    for label, (z, expected) in checks.items():

        correct = count(z.argmax(1) == y)

        print(
            f"{label:25s} "
            f"{correct}/{N}"
        )

        # Newly trained arms can change. B and F remain the frozen reference.
        if not retrained or label in ("B", "F"):
            assert correct == expected, (label, correct, expected)

    baseline_correct = count((B + M).argmax(1) == y)

    with (ROOT / "reference.npz").open("xb") as out:

        np.savez_compressed(
            out,
            B=B,
            A=A,
            F=F,
            y=y,
            paths=paths,
            subjects=subjects,
            folds=folds,
            archived=archived,
            mapping=MAP,
            baseline_correct=baseline_correct
        )

    protocol = {
        "method": "Mirror test-time augmentation",
        "training": False,
        "learning_of_checkpoints": "EventProp",
        "primary": "B + unit(mean original and unmirrored logits)",
        "reference_correct": baseline_correct,
        "retrained_source": retrained,
        "target": TARGET,
        "epoch_index": EPOCH,
        "seeds": SEEDS,
        "arms": ARMS,
        "folds": TAGS,
        "model_sha256": MODEL_HASH,
        "worker_sha256": WORKER_HASH,
        "official_test_used": False,
        "prediction_order": [
            "original",
            "mirrored",
            "mirrored_repeat",
            "original_repeat"
        ]
    }

    with (ROOT / "protocol.json").open("x") as out:
        json.dump(protocol, out, indent=2)

    files.extend([
        ROOT / "reference.npz",
        ROOT / "protocol.json",
        ROOT / "tta.py",
        ROOT / "env.sh",
        ROOT / "job.sh",
        ROOT / "status.sh",
        ROOT / "slurm" / "env.sh",
        ROOT / "data.py",
        ROOT / "source_base.txt"
    ])

    with (ROOT / "frozen.sha256").open("x") as out:

        for file in sorted(set(files)):

            out.write(
                f"{digest(file)}  {file}\n"
            )

    section("PREFLIGHT COMPLETE")

    print("Models verified: 32")
    print("Recordings verified: 1077")
    print(f"Source baseline: {baseline_correct}/{N}")
    print("No new training required")
    print("Ready for GPU inference")


def inference(f, arm, seed):

    environment()

    from ml_genn import (
        SequentialNetwork,
        InputLayer,
        Layer
    )

    from ml_genn.neurons import (
        SpikeInput,
        LeakyIntegrateFire,
        LeakyIntegrate
    )

    from ml_genn.connectivity import Conv2D, Dense
    from ml_genn.synapses import Exponential
    from ml_genn.initializers import Normal
    from ml_genn.callbacks import SpikeRecorder
    from ml_genn.utils.data import PreprocessedSpikes

    sys.path.insert(0, os.environ["DVS_ROOT"])

    import model

    assert Path(model.__file__).resolve() == MODEL.resolve()

    folder = source(f, arm, seed)

    dest = result(f, arm, seed)

    assert not dest.exists(), dest
    assert not complete(f, arm, seed).exists()

    cfg = json.loads(
        (folder / "config.json").read_text()
    )

    section(f"INFERENCE: {name(f, arm, seed)}")

    d = load_inputs()

    va = np.flatnonzero(d["folds"] == f)

    q = d["original"][va]
    qm = d["mirrored"][va]

    y = d["y"][va]
    paths = d["paths"][va]

    slots = d["slots"]
    phase = d["phase"]

    shape = tuple(map(int, d["shape"]))

    size = int(np.prod(shape))

    assert tuple(cfg["input_shape"]) == shape

    n = len(va)

    np.random.seed(seed)

    def encode(rows):

        output = []

        for row in rows:

            end, times = worker.encode(
                row, slots, size, phase
            )

            output.append(
                PreprocessedSpikes(end, times)
            )

        return output

    x = encode(q)
    xm = encode(qm)

    print("Validation recordings:", n)
    print("Original spikes:", int(q.sum()))
    print("Mirrored spikes:", int(qm.sum()))

    with tempfile.TemporaryDirectory(
        prefix=f"dvs_tta_{f}_{arm}_{seed}_",
        dir="/tmp"
    ) as tmp, contextlib.chdir(tmp):

        net = SequentialNetwork()

        with net:

            InputLayer(
                SpikeInput(
                    max_spikes=cfg["input_buffer"]
                ),
                shape,
                record_spikes=True,
                name="input"
            )

            Layer(
                Conv2D(
                    Normal(
                        mean=0.0,
                        sd=cfg["conv_sd"]
                    ),
                    cfg["filters"],
                    3,
                    conv_padding="same",
                    flatten=True
                ),
                LeakyIntegrateFire(
                    v_thresh=1.0,
                    tau_mem=cfg["tau_mem"]
                ),
                synapse=Exponential(cfg["tau_syn"]),
                record_spikes=True,
                name="conv1"
            )

            Layer(
                Dense(
                    Normal(
                        mean=0.0,
                        sd=cfg["output_sd"]
                    )
                ),
                LeakyIntegrate(
                    tau_mem=cfg["tau_mem"],
                    readout="avg_var_exp_weight"
                ),
                11,
                synapse=Exponential(cfg["tau_syn"]),
                name="output"
            )

        inp, hidden, output = net.populations

        assert tuple(hidden.shape) == (256,)
        assert tuple(output.shape) == (11,)

        assert [c.name for c in net.connections] == [
            "conv1", "output"
        ]

        model.load_weights(
            net,
            folder / "checkpoints",
            EPOCH,
            ["conv1", "output"]
        )

        for connection in net.connections:

            expected = np.load(
                folder
                / "checkpoints"
                / f"{EPOCH}-{connection.name}-weight.npy",
                allow_pickle=False
            )

            np.testing.assert_array_equal(
                np.asarray(
                    connection.connectivity.weight
                ).ravel(),
                expected.ravel()
            )

        print("Checkpoint weight loading: PASS")

        compiled = model.compile_for_inference(
            net,
            cfg["timesteps"],
            seed=seed
        )

        def predict(inputs, expected_counts, label):

            rec = SpikeRecorder(
                inp,
                key="input_counts",
                record_counts=True,
                example_filter=np.arange(n)
            )

            predictions, recorded = compiled.predict(
                {inp: inputs},
                output,
                callbacks=[rec]
            )

            z = predictions[output].copy()

            observed = np.asarray(
                recorded["input_counts"]
            )

            assert z.shape == (n, 11)
            assert np.isfinite(z).all()

            assert observed.shape == (n, size)

            np.testing.assert_array_equal(
                observed[:, slots],
                expected_counts
            )

            assert int(observed.sum()) == int(
                expected_counts.sum()
            )

            print(
                label,
                "GPU spike verification: PASS",
                flush=True
            )

            return z.astype(np.float64)

        with compiled:

            original = predict(
                x, q, "Original"
            )

            mirror = predict(
                xm, qm, "Mirrored"
            )

            mirror_repeat = predict(
                xm, qm, "Mirrored repeat"
            )

            original_repeat = predict(
                x, q, "Original repeat"
            )

    with np.load(
        folder / "reload.npz",
        allow_pickle=False
    ) as old:

        stored = old["validation"].astype(np.float64)

    restored = mirror[:, MAP]

    combined = (original + restored) / 2.0

    repeated = (
        original_repeat + mirror_repeat[:, MAP]
    ) / 2.0

    original_changes = count(
        original.argmax(1) != stored.argmax(1)
    )

    repeat_changes = count(
        combined.argmax(1) != repeated.argmax(1)
    )

    print("Stored correct:", count(stored.argmax(1) == y))
    print("Original correct:", count(original.argmax(1) == y))
    print("Mirrored correct:", count(restored.argmax(1) == y))
    print("TTA correct:", count(combined.argmax(1) == y))

    print("Original changes:", original_changes)
    print("TTA repeat changes:", repeat_changes)

    print(
        "Maximum original logit delta:",
        float(np.max(np.abs(stored - original)))
    )

    with dest.open("xb") as file:

        np.savez_compressed(
            file,
            original=original,
            mirror=mirror,
            original_repeat=original_repeat,
            mirror_repeat=mirror_repeat,
            y=y,
            paths=paths,
            fold=f,
            arm=arm,
            seed=seed
        )

    complete(f, arm, seed).touch(exist_ok=False)

    print(
        "INFERENCE COMPLETE:",
        name(f, arm, seed),
        flush=True
    )


def report():

    section("MIRROR TTA COMPLETION STATUS")

    done = 0

    for f, tag in enumerate(TAGS):

        n = sum(
            complete(f, arm, seed).is_file()
            for arm in ARMS
            for seed in SEEDS
        )

        done += n

        print(f"Fold {tag}: {n}/4")

    print("Completed:", done, "/ 32")

    if done != 32:
        print("Waiting for remaining models")
        return

    with np.load(
        ROOT / "reference.npz",
        allow_pickle=False
    ) as ref:

        B = ref["B"]
        A = ref["A"]
        F = ref["F"]

        y = ref["y"]
        paths = ref["paths"]
        subjects = ref["subjects"]
        folds = ref["folds"]

        archived = ref["archived"]
        # The original validation archive predates this field.
        baseline_correct = int(ref["baseline_correct"]) if "baseline_correct" in ref else 1022

        np.testing.assert_array_equal(
            ref["mapping"], MAP
        )

    raw = {}

    unstable = 0

    section("VERIFYING PREDICTION REPRODUCIBILITY")

    for ai, arm in enumerate(ARMS):

        views = {
            k: np.full((2, N, 11), np.nan)
            for k in [
                "original",
                "mirror",
                "original_repeat",
                "mirror_repeat"
            ]
        }

        for f, tag in enumerate(TAGS):

            va = np.flatnonzero(folds == f)

            for seed in SEEDS:

                with np.load(
                    result(f, arm, seed),
                    allow_pickle=False
                ) as z:

                    assert int(z["fold"]) == f
                    assert int(z["seed"]) == seed
                    assert str(z["arm"].item()) == arm

                    np.testing.assert_array_equal(
                        z["y"], y[va]
                    )

                    np.testing.assert_array_equal(
                        z["paths"], paths[va]
                    )

                    for k in views:

                        assert z[k].shape == (
                            len(va), 11
                        )

                        views[k][seed - 1, va, :] = z[k]

        for z in views.values():
            assert np.isfinite(z).all()

        o = views["original"]
        m = views["mirror"][:, :, MAP]

        o2 = views["original_repeat"]
        m2 = views["mirror_repeat"][:, :, MAP]

        tta = (o + m) / 2.0

        tta2 = (o2 + m2) / 2.0

        for label, x, z in [
            ("Archived vs original", archived[ai], o),
            ("Original repeat", o, o2),
            ("Mirrored repeat", m, m2),
            ("TTA repeat", tta, tta2)
        ]:

            changes = count(
                x.argmax(2) != z.argmax(2)
            )

            unstable += changes

            print(
                f"{arm:12s} {label:24s} "
                f"Changed={changes:3d} "
                f"MaxDelta={np.max(np.abs(x-z)):.9f}"
            )

        raw[arm] = {
            "Archived": archived[ai],
            "Original": o,
            "Mirrored": m,
            "TTA": tta,
            "TTA repeat": tta2
        }

    weak = np.isin(y, [0, 8, 9, 10])

    mg = (
        (y == 9)
        & np.isin(subjects, [2, 17])
    )

    def prediction(z):
        return z.argmax(1)

    def correct(z):
        return prediction(z) == y

    def total(z):
        return count(correct(z))

    scores = {}

    for arm in ARMS:

        scores[arm] = {
            k: unit(v.mean(axis=0))
            for k, v in raw[arm].items()
        }

    base = B + scores["mirror"]["Archived"]

    assert total(base) == baseline_correct

    section("FULL EIGHT-FOLD EVENTPROP COMPARISON")

    print(
        "Method                         "
        "Correct    Acc% Fixed Lost Net Weak MG"
    )

    def show(name, z):

        ok = correct(z)

        fixed = count(~correct(base) & ok)
        lost = count(correct(base) & ~ok)

        print(
            f"{name:31s} "
            f"{count(ok):4d} "
            f"{100*count(ok)/N:8.4f} "
            f"{fixed:5d} "
            f"{lost:4d} "
            f"{fixed-lost:+4d} "
            f"{count(ok & weak):4d} "
            f"{count(ok & mg):2d}"
        )

    show("Frozen B", B)
    show("Frozen EP", F)
    show("Previous Simple Mirror", base)

    for arm in ARMS:

        print()

        for view, z in scores[arm].items():

            show(f"{arm} {view}", z)
            show(f"B + {arm} {view}", B + z)

        t = scores[arm]["TTA"]

        show(
            f"Replacement {arm} TTA",
            B + 0.5*A + 0.5*t
        )

        show(
            f"Primary {arm} TTA",
            F + 0.25*t
        )

    section("PAIRED TTA EFFECT")

    for arm in ARMS:

        old = scores[arm]["Original"]
        new = scores[arm]["TTA"]

        for label, a, b in [
            ("Standalone", old, new),
            ("Simple", B + old, B + new),
            (
                "Replacement",
                B + 0.5*A + 0.5*old,
                B + 0.5*A + 0.5*new
            )
        ]:

            ca = correct(a)
            cb = correct(b)

            print(
                f"{arm:12s} {label:15s} "
                f"Original={count(ca):4d} "
                f"TTA={count(cb):4d} "
                f"Fixed={count(~ca & cb):3d} "
                f"Lost={count(ca & ~cb):3d} "
                f"Net={count(cb)-count(ca):+3d}"
            )

    old = B + scores["mirror"]["Original"]

    new = B + scores["mirror"]["TTA"]

    repeat = B + scores["mirror"]["TTA repeat"]

    control = B + scores["duplicate"]["TTA"]

    section("PER-FOLD PRIMARY RESULTS")

    print(
        "Fold      N Archived Original "
        "DuplicateTTA MirrorTTA Net"
    )

    for f, tag in enumerate(TAGS):

        mask = folds == f

        values = [
            count(mask & correct(z))
            for z in [base, old, control, new]
        ]

        print(
            f"{tag:8s} "
            f"{count(mask):3d} "
            f"{values[0]:8d} "
            f"{values[1]:8d} "
            f"{values[2]:12d} "
            f"{values[3]:9d} "
            f"{values[3]-values[1]:+3d}"
        )

    section("PER-CLASS PRIMARY RESULTS")

    names = [
        "Clapping", "R_wave", "L_wave",
        "R_cw", "R_ccw", "L_cw", "L_ccw",
        "Arm_roll", "Air_drums",
        "Air_guitar", "Other"
    ]

    for j, label in enumerate(names):

        mask = y == j

        print(
            f"{label:15s} "
            f"N={count(mask):3d} "
            f"Original={count(mask & correct(old)):3d} "
            f"TTA={count(mask & correct(new)):3d} "
            f"Net={count(mask & correct(new))-count(mask & correct(old)):+3d}"
        )

    section("PER-SUBJECT PRIMARY RESULTS")

    for u in range(1, 24):

        mask = subjects == u

        a = count(mask & correct(old))
        b = count(mask & correct(new))

        print(
            f"User {u:02d} "
            f"N={count(mask):2d} "
            f"Original={a:2d} "
            f"TTA={b:2d} "
            f"Net={b-a:+3d}"
        )

    section("INDIVIDUAL SEED RESULTS")

    for seed in SEEDS:

        for arm in ARMS:

            zo = unit(
                raw[arm]["Original"][seed - 1]
            )

            zt = unit(
                raw[arm]["TTA"][seed - 1]
            )

            print(
                f"Seed={seed} "
                f"Arm={arm:10s} "
                f"Original={total(zo):4d} "
                f"TTA={total(zt):4d} "
                f"B+Original={total(B+zo):4d} "
                f"B+TTA={total(B+zt):4d}"
            )

    section("PRIMARY CORRECTIONS AND ERRORS")

    changed = correct(old) != correct(new)

    for i in np.flatnonzero(changed):

        state = "FIXED" if correct(new)[i] else "LOST"

        print(
            f"{paths[i]:43s} "
            f"True={y[i]:2d} "
            f"Old={prediction(old)[i]:2d} "
            f"New={prediction(new)[i]:2d} "
            f"{state}"
        )

    section("FINAL SUMMARY")

    original_changes = count(
        prediction(base) != prediction(old)
    )

    repeat_changes = count(
        prediction(new) != prediction(repeat)
    )

    for label, z in [
        ("Archived Simple Mirror", base),
        ("Reproduced Simple Mirror", old),
        ("Simple Duplicate TTA", control),
        ("Simple Mirror TTA", new),
        ("Simple Mirror TTA repeat", repeat)
    ]:

        v = total(z)

        print(
            f"{label:30s} "
            f"{v:4d}/{N} "
            f"{100*v/N:8.4f}% "
            f"Needed={max(0, TARGET-v)}"
        )

    print()
    print("Target:", TARGET)
    print("Primary net gain:", total(new)-total(old))
    print("Primary above 95%:", total(new) >= TARGET)
    print("Original combined changes:", original_changes)
    print("Repeated combined changes:", repeat_changes)
    print("Individual comparison changes:", unstable)

    if original_changes or repeat_changes or unstable:

        print(
            "REPRODUCIBILITY REVIEW REQUIRED"
        )

        print(
            "Raw predictions retained for inspection."
        )

    else:

        print("PREDICTION REPRODUCIBILITY: PASS")

    print("Official test data used: NO")
    print("New training performed: NO")
    print("Checkpoint modification: NO")

    print()
    print("ALL 32 MIRROR TTA INFERENCES COMPLETE")


if __name__ == "__main__":

    mode = sys.argv[1]

    if mode in ("check", "check-retrained"):

        preflight(retrained=mode == "check-retrained")

    elif mode == "status":

        if len(sys.argv) == 3:
            ROOT = Path(sys.argv[2]).resolve(strict=True)
        report()

    elif mode == "run":

        inference(
            int(sys.argv[2]),
            sys.argv[3],
            int(sys.argv[4])
        )

    else:

        raise ValueError(mode)
