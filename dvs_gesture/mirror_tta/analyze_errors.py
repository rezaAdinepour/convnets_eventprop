"""Diagnose held-out Mirror TTA errors from saved predictions, without fitting weights."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from tta import MAP, N, SEEDS, TAGS, name, unit

CLASSES = (
    "Clapping", "R_wave", "L_wave", "R_cw", "R_ccw", "L_cw", "L_ccw",
    "Arm_roll", "Air_drums", "Air_guitar", "Other",
)
VIEWS = ("original", "mirror", "original_repeat", "mirror_repeat")


def load_run(folder):
    """Load only the mirror arm used by the final ensemble, aligned by recording."""
    with np.load(folder / "reference.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["mapping"], MAP)
        data = {key: ref[key] for key in ("paths", "subjects", "folds", "y", "B")}

    y, paths, folds = data["y"], data["paths"], data["folds"]
    assert y.shape == paths.shape == folds.shape == data["subjects"].shape == (N,)
    assert len(set(paths)) == N
    np.testing.assert_array_equal(np.unique(y), np.arange(len(CLASSES)))
    np.testing.assert_array_equal(np.unique(folds), np.arange(len(TAGS)))
    assert data["B"].shape == (N, len(CLASSES)) and np.isfinite(data["B"]).all()

    raw = np.full((len(SEEDS), len(VIEWS), N, len(CLASSES)), np.nan)
    for f, tag in enumerate(TAGS):
        idx = np.flatnonzero(folds == f)
        low, high = map(int, tag.split("-"))
        np.testing.assert_array_equal(np.unique(data["subjects"][idx]), np.arange(low, high + 1))
        for s, seed in enumerate(SEEDS):
            key = name(f, "mirror", seed)
            if not (folder / (key + ".done")).is_file():
                raise RuntimeError(f"Missing completion marker for {key}")
            with np.load(folder / (key + ".npz"), allow_pickle=False) as z:
                assert z["arm"].item() == "mirror" and int(z["fold"]) == f
                assert int(z["seed"]) == seed
                np.testing.assert_array_equal(z["paths"], paths[idx])
                np.testing.assert_array_equal(z["y"], y[idx])
                for v, view in enumerate(VIEWS):
                    logits = z[view]
                    assert logits.shape == (len(idx), len(CLASSES))
                    raw[s, v, idx, :] = logits[:, MAP] if view.startswith("mirror") else logits
    assert np.isfinite(raw).all()
    return data, raw


def fusion_limits(y, spatial, temporal, tol=1e-12):
    """Bound what per-recording and shared convex weights can achieve on these scores.

    For every rival, the true score minus its score must be nonnegative.
    Each difference is linear in the temporal weight. Intersect its allowable
    interval with [0, 1]. Allow ties and a small tolerance to be conservative.
    """
    bounds = np.empty((len(y), 2), dtype=np.float64)
    for i, target in enumerate(y):
        b = spatial[i, target] - spatial[i]
        t = temporal[i, target] - temporal[i]
        slope = t - b
        rising, falling = slope > 0, slope < 0
        lower = np.max((-tol - b[rising]) / slope[rising], initial=0.0)
        upper = np.min((-tol - b[falling]) / slope[falling], initial=1.0)
        if np.any((slope == 0) & (b < -tol)):
            upper = -1.0
        bounds[i] = lower, upper

    blocked = bounds[:, 0] > bounds[:, 1]
    left, right = np.sort(bounds[~blocked], axis=0).T
    # Closed intervals overlap most at a left endpoint. Count overlapping
    # intervals, without selecting or exporting a weight from validation data.
    ended = np.searchsorted(right, left, side="left")
    active = np.arange(1, len(left) + 1) - ended
    return blocked, int(active.max(initial=0))


def check_limits():
    # Different wrong winners can permit a rescue, conflict, or allow only a tie.
    # A shared strict winner blocks all weights. Last two rows need opposite ends.
    b = np.array([[0, 1, -2], [0, 2, -1], [0, 1, -1], [0, 1, 0],
                  [0, -1, -1], [0, 4, -1]], dtype=float)
    t = np.array([[0, -2, 1], [0, -1, 2], [0, -1, 1], [0, 1, 0],
                  [0, 4, -1], [0, -1, -1]], dtype=float)
    blocked, ceiling = fusion_limits(np.zeros(len(b), dtype=int), b, t, tol=0)
    np.testing.assert_array_equal(blocked, [False, True, False, True, False, False])
    assert ceiling == 2


def reconstruct(data, raw):
    """Match the mean over views, mean over seeds and normalization in tta.report."""
    b, y = data["B"], data["y"]
    tta = (raw[:, 0::2] + raw[:, 1::2]) / 2.0
    temporal, repeat = (unit(view) for view in tta.mean(axis=0))
    scores = b + temporal
    pred = scores.argmax(1)
    np.testing.assert_array_equal(pred, (b + repeat).argmax(1))
    limits = [fusion_limits(y, b, view) for view in (temporal, repeat)]
    for blocked, ceiling in limits:
        assert not np.any(blocked & (pred == y))
        assert np.sum(pred == y) <= ceiling <= np.sum(~blocked)
    return scores, temporal, limits


def show_groups(title, group, wrong, blocked):
    print(f"\n{title:18s}  Errors/Total    Error%  Blocked")
    for value in np.unique(group):
        mask = group == value
        errors = np.sum(mask & wrong)
        print(f"{str(value):18s}  {errors:3d}/{mask.sum():4d}       "
              f"{100 * errors / mask.sum():5.1f}  {np.sum(mask & blocked):7d}")


def report(args):
    check_limits()
    print("Synthetic interval checks passed.")
    data, raw = load_run(args.run)
    b, y, paths = data["B"], data["y"], data["paths"]
    scores, temporal, limits = reconstruct(data, raw)
    pred = scores.argmax(1)
    wrong = pred != y
    correct = int((~wrong).sum())
    if args.expect_correct is not None and correct != args.expect_correct:
        raise ValueError(f"Expected {args.expect_correct} correct, reconstructed {correct}")

    if args.compare:
        other, other_raw = load_run(args.compare)
        for key, value in data.items():
            np.testing.assert_array_equal(value, other[key], err_msg=key)
        other_scores, _, other_limits = reconstruct(other, other_raw)
        np.testing.assert_array_equal(pred, other_scores.argmax(1))
        limits.extend(other_limits)
        print("Recording alignment, frozen B and final classes match both runs.")

    # Label a recording blocked only if the certificate holds on every checked pass.
    masks, ceilings = zip(*limits)
    blocked = np.logical_and.reduce(masks)
    unstable = np.logical_or.reduce(masks) & ~blocked
    bp, tp = b.argmax(1), temporal.argmax(1)
    both_wrong = wrong & (bp != y) & (tp != y)
    seed_predictions = ((raw[:, 0] + raw[:, 1]) / 2.0).argmax(2)
    seed_conflict = seed_predictions[0] != seed_predictions[1]
    order = np.argsort(-scores, axis=1, kind="stable")
    rank = 1 + (order == y[:, None]).argmax(1)
    gap = scores.max(1) - scores[np.arange(N), y]

    print(f"Validation {correct}/{N} ({100 * correct / N:.6f}%), errors {wrong.sum()}")
    print(f"Spatial alone {(bp == y).sum()}/{N}, temporal alone {(tp == y).sum()}/{N}")
    print("\nBreakdown of final errors")
    for label, mask in [
        ("Only spatial correct", wrong & (bp == y) & (tp != y)),
        ("Only temporal correct", wrong & (tp == y) & (bp != y)),
        ("Both wrong, same choice", both_wrong & (bp == tp)),
        ("Both wrong, different choices", both_wrong & (bp != tp)),
    ]:
        print(f"{label:36s} {mask.sum():3d}")
    print("Both wrong among final errors", both_wrong.sum())
    print("Correct only after fusion", np.sum(~wrong & (bp != y) & (tp != y)))
    print("Temporal seeds disagree on errors", np.sum(wrong & seed_conflict))
    print("True class rank on errors", dict(sorted(Counter(rank[wrong].tolist()).items())))
    print("Blocked on primary pass", masks[0].sum())
    print("Blocked on all checked passes", blocked.sum())
    print("Certificate differs across passes", unstable.sum())
    print(f"Conservative upper bound with a separate weight per recording "
          f"{N - blocked.sum()}/{N} ({100 * (N - blocked.sum()) / N:.4f}%)")
    print("Single shared weight, upper bounds in pass order", ceilings)
    print(f"Most optimistic shared-weight bound {max(ceilings)}/{N} "
          f"({100 * max(ceilings) / N:.4f}%)")

    print("\nTrue class -> predicted class, most frequent first")
    for (truth, guess), count in Counter(zip(y[wrong], pred[wrong])).most_common():
        print(f"{CLASSES[truth]:12s} -> {CLASSES[guess]:12s} {count:3d}")
    show_groups("Subject", data["subjects"], wrong, blocked)
    show_groups("Gesture", np.asarray(CLASSES)[y], wrong, blocked)
    conditions = [Path(str(p)).parent.name.partition("_")[2] or "unknown" for p in paths]
    show_groups("Folder condition", np.asarray(conditions), wrong, blocked)

    if args.details:
        print("\nRecording  True  Final  Spatial  Temporal  Rank  ScoreGap  Blocked")
        for i in np.flatnonzero(wrong):
            print(f"{paths[i]}  {y[i]}  {pred[i]}  {bp[i]}  {tp[i]}  {rank[i]}  "
                  f"{gap[i]:.6f}  {int(blocked[i])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed mirror inference directory")
    parser.add_argument("--compare", type=Path, help="Independent repeat with the same reference")
    parser.add_argument("--expect-correct", type=int, help="Require this many correct validation predictions")
    parser.add_argument("--details", action="store_true", help="Print one row per error")
    report(parser.parse_args())
