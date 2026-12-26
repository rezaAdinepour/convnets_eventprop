"""Subject-held-out CPU screen for position and scale effects in temporal features."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from analyze_errors import CLASSES, load_run, reconstruct
from motion_grid import ARMS, PAIRS, check_geometry, frames_from_cache, motion_views
from motion_grid import pair_bins, scaled_features
from prepare_inputs import LAGS, PREFIX
from tta import N, TAGS, unit

RIDGE = 0.1
MIX = 0.25
PRIMARY = "center_scale"
CONTROL = "soft"


def fold_views(job):
    """Read a single existing training-split cache, without compiling or writing files."""
    file, labels, archived, bins = job
    features = np.empty((len(ARMS), *archived.shape), dtype=np.uint8)
    with np.load(file, allow_pickle=False) as c:
        np.testing.assert_array_equal(c["labels"].reshape(-1), labels)
        ends = c["end_spikes"]
        times = c["spike_times"]
        lengths = c["lengths"].reshape(-1)
        counts = c["spike_counts"].astype(np.int64).reshape(-1)
    assert ends.shape == (len(labels), 34 * 34 * 2)
    assert lengths.shape == counts.shape == labels.shape
    assert counts.min() > 0 and lengths.max() <= 4000
    offsets = np.r_[0, np.cumsum(counts)]
    assert offsets[-1] == len(times)
    drift = 0
    for i, end in enumerate(ends):
        t = times[offsets[i]:offsets[i + 1]]
        views = motion_views(frames_from_cache(end, t, lengths[i]))
        hard = scaled_features(next(views), bins)
        # The original quantization has known near-half-integer roundoff.
        # Check the unrounded value, then keep the frozen integers for the control.
        delta = np.abs(hard - archived[i])
        if delta.max() > 0.501:
            raise ValueError(f"Count mismatch at {file.name}, row {i}, max {delta.max():.6f}")
        drift += int(np.count_nonzero(np.rint(hard) != archived[i]))
        for k, view in enumerate(views):
            features[k, i] = np.rint(scaled_features(view, bins)).astype(np.uint8)
    return features, drift


def reference(inputs, data):
    with np.load(inputs / "mirror_inputs.npz", allow_pickle=False) as z:
        for key in ("paths", "subjects", "folds", "y"):
            np.testing.assert_array_equal(z[key], data[key])
        original = z["original"]
        assert original.dtype == np.uint8 and not original[:, :PREFIX].any()
        counts = original[:, PREFIX:].reshape(N, len(LAGS), 2 * PAIRS)
        assert int(counts.sum()) == 5966639
    with np.load(inputs / "temporal_scores.npz", allow_pickle=False) as z:
        for key in ("paths", "subjects", "y"):
            np.testing.assert_array_equal(z[key], data[key])
        np.testing.assert_array_equal(z["fold"], data["folds"])
        np.testing.assert_allclose(unit(z["baseline"]), data["B"], rtol=1e-9, atol=1e-10)
        previous = z["ordered_time_only"]
    perm = np.load(inputs / "mirror_permutation.npy", allow_pickle=False)
    return counts, previous, pair_bins(perm)


def extract(data, manifest, hard, bins):
    rows = json.loads(manifest.read_text())
    assert len(rows) == len(TAGS)
    specs, indices = [], []
    for f, tag in enumerate(TAGS):
        idx = np.flatnonzero(data["folds"] == f)
        row, = [item for item in rows if int(item["fold"]) == f]
        np.testing.assert_array_equal(row["paths"], data["paths"][idx])
        np.testing.assert_array_equal(np.asarray(row["labels"]).ravel(), data["y"][idx])
        np.testing.assert_array_equal(row["subjects"], np.unique(data["subjects"][idx]))
        file = Path(row["cache"])
        if not file.is_file() or not file.name.startswith("evdownsampling_crop4000_"):
            raise ValueError(f"Invalid training cache for fold {tag}: {file}")
        specs.append((file, data["y"][idx], hard[idx], bins))
        indices.append(idx)
    assert len({spec[0].resolve() for spec in specs}) == len(TAGS)

    workers = min(len(TAGS), int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    outputs = {arm: np.empty_like(hard) for arm in ARMS}
    print(f"Validated {len(specs)} fold manifests. CPU workers {workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tag, idx, (views, drift) in zip(TAGS, indices, pool.map(fold_views, specs)):
            for arm, values in zip(ARMS, views, strict=True):
                outputs[arm][idx] = values
            print(f"Fold {tag} n={len(idx)} hard-grid rounding differences={drift}", flush=True)
    return outputs


def probe(counts, data):
    """Match the earlier ordered-time-only kernel ridge experiment."""
    kernel = np.zeros((N, N), dtype=np.float64)
    for j in range(len(LAGS)):
        block = counts[:, j].astype(np.float32)
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        block = block / np.maximum(norm, 1e-12)
        gram = (block @ block.T).astype(np.float64)
        kernel += (gram + gram.T) * 0.5
    kernel /= len(LAGS)

    labels, folds, users = data["y"], data["folds"], data["subjects"]
    scores = np.full((N, len(CLASSES)), np.nan)
    for f in range(len(TAGS)):
        tr = np.flatnonzero(folds != f)
        va = np.flatnonzero(folds == f)
        assert set(users[tr]).isdisjoint(users[va])
        assert set(data["paths"][tr]).isdisjoint(data["paths"][va])
        g = kernel[np.ix_(tr, tr)]
        q = kernel[np.ix_(va, tr)]
        columns, mean = g.mean(axis=0), g.mean()

        def center(k):
            return k - k.mean(axis=1, keepdims=True) - columns + mean

        g = center(g)
        g = (g + g.T) / 2
        penalty = RIDGE * np.trace(g) / len(tr)
        assert penalty > 0
        target = np.eye(len(CLASSES))[labels[tr]]
        bias = target.mean(axis=0)
        coef = np.linalg.solve(g + penalty * np.eye(len(tr)), target - bias)
        scores[va] = center(q) @ coef + bias
    assert np.isfinite(scores).all()
    return scores


def paired(label, candidate, reference_ok, blocked):
    fixed = candidate & ~reference_ok
    lost = ~candidate & reference_ok
    print(f"{label:21s} {candidate.sum():4d}/{N}  {fixed.sum():3d}  {lost.sum():3d}  "
          f"{int(fixed.sum()) - int(lost.sum()):+4d}  {np.sum(blocked & candidate):3d}")


def report(data, baseline, blocked, predictions):
    y = data["y"]
    correct = baseline.argmax(1) == y
    # The supplementary coefficient is fixed for every arm and fold.
    mixed = {key: (unit(baseline) + MIX * unit(z)).argmax(1) == y
             for key, z in predictions.items()}
    print("\nCPU ridge probes only. No new EventProp training or inference.")
    print("Probe                 Alone  AloneOnBlocked")
    for key, z in predictions.items():
        ok = z.argmax(1) == y
        print(f"{key:21s} {ok.sum():4d}   {np.sum(ok & blocked):3d}")
    print("\nFrozen + probe        Correct    Fix Lost   Net  CorrectOnBlocked")
    for key, ok in mixed.items():
        paired(key, ok, correct, blocked)
    main, control = mixed[PRIMARY], mixed[CONTROL]
    print("\nJoint normalization against matched controls")
    paired("vs soft", main, control, blocked)
    paired("vs archived grid", main, mixed["hard"], blocked)

    print("\nFold       N    EP   Hard Soft Center Scale Both  vsEP vsSoft")
    for f, tag in enumerate(TAGS):
        mask = data["folds"] == f
        n = [int(np.sum(mask & ok)) for ok in (correct, *mixed.values())]
        print(f"{tag:8s} {mask.sum():3d} " + " ".join(f"{c:4d}" for c in n)
              + f"  {n[-1]-n[0]:+4d}  {n[-1]-n[2]:+4d}")
    print("\nJoint normalization by gesture vs frozen validation")
    for j, label in enumerate(CLASSES):
        mask = y == j
        print(f"{label:13s} N={mask.sum():2d} Fixed={np.sum(mask & main & ~correct):2d} "
              f"Lost={np.sum(mask & ~main & correct):2d} "
              f"Blocked fixed={np.sum(mask & main & blocked):2d}")
    print("\nJoint normalization by subject vs frozen validation")
    gains = []
    for user in np.unique(data["subjects"]):
        mask = data["subjects"] == user
        gains.append(int(main[mask].sum()) - int(correct[mask].sum()))
        if np.any(mask & (correct != main)):
            print(f"Subject {user:2d} Net={gains[-1]:+3d} "
                  f"Fixed={np.sum(mask & main & ~correct):2d} Lost={np.sum(mask & ~main & correct):2d}")
    print("Subjects improved / unchanged / worse",
          sum(g > 0 for g in gains), gains.count(0), sum(g < 0 for g in gains))
    print("Primary changes vs frozen validation")
    for idx in np.flatnonzero(main != correct):
        status = "FIXED" if main[idx] else "LOST"
        print(f"{status:5s} {data['paths'][idx]} Blocked={int(blocked[idx])}")
    print("GEOMETRY PROBE COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Mirror inference snapshot with its source link")
    parser.add_argument("manifest", type=Path, help="Eight validation cache entries from the training split")
    parser.add_argument("--inputs", type=Path, help="Override the original CV inputs directory")
    args = parser.parse_args()

    print(f"NumPy {np.__version__}, ridge={RIDGE}, fixed mix={MIX}, primary={PRIMARY}")
    check_geometry()
    print("Synthetic translation, scale, reflection and mass checks passed.")
    data, raw = load_run(args.run)
    baseline, _, limits = reconstruct(data, raw)
    blocked, bound = limits[0]
    np.testing.assert_array_equal(blocked, limits[1][0])
    assert (baseline.argmax(1) == data["y"]).sum() == 1024
    assert blocked.sum() == 34 and bound == 1024
    print("Frozen validation 1024/1077, blocked 34, shared-weight bound 1024 confirmed.")
    inputs = args.inputs or args.run / "source" / "inputs"
    hard, previous, bins = reference(inputs, data)
    scores = probe(hard, data)
    np.testing.assert_array_equal(scores.argmax(1), previous.argmax(1))
    assert (scores.argmax(1) == data["y"]).sum() == 1002
    assert ((data["B"] + MIX * unit(scores)).argmax(1) == data["y"]).sum() == 1022
    print("Historical CPU probe 1002/1077, with spatial B 1022/1077 confirmed.", flush=True)

    predictions = {"hard": scores}
    for arm, counts in extract(data, args.manifest, hard, bins).items():
        predictions[arm] = probe(counts, data)
    report(data, baseline, blocked, predictions)


if __name__ == "__main__":
    main()
