"""Does a trained network recognise the mirrored gestures?

    python ensemble.py WORK_DIR RUN_DIR [...] --swa-epochs 0             # normal input
    python ensemble.py MIRRORED_DIR RUN_DIR [...] --swa-epochs 0 --mirror
    python mirror_test.py --normal WORK_DIR [...] --mirrored MIRRORED_DIR [...]

Validation only; give the folders of both lists in the same order. Answers three questions:
is the guitar of the mirrored players recognised once it is mirrored back, do the left and right
classes turn into the classes of data.MIRRORED_LABEL, and does averaging the predictions for the
normal and the mirrored input help? The output is also saved as --out/summary.txt.
"""
import argparse
from pathlib import Path

import numpy as np
from tonic.datasets import DVSGesture

from data import MIRRORED_LABEL, NUM_CLASSES, RESULTS_DIR
from margins import load_readouts, most_common

GUITAR = 9
# they hold the guitar the other way round (guitar_hands.py, checked by eye)
MIRRORED_PLAYERS = (2, 17)


def load(folders):
    parts = [load_readouts(d.resolve()) for d in folders]
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def percent(values):
    return f"{100 * np.mean(values):.1f}%" if len(values) else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--normal", type=Path, nargs="+", required=True)
    parser.add_argument("--mirrored", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "mirror_test")
    args = parser.parse_args()
    normal, mirrored = load(args.normal), load(args.mirrored)
    if any(not np.array_equal(normal[k], mirrored[k]) for k in ("index", "run", "subject")):
        parser.error("--normal and --mirrored must hold the same runs and recordings, in order")
    if not np.array_equal(MIRRORED_LABEL[normal["y"]], mirrored["y"]):
        parser.error("the labels of --mirrored are not those of mirrored recordings")
    names = list(DVSGesture.classes)

    y, subject = normal["y"], normal["subject"]
    before, after = normal["p"].argmax(axis=1), mirrored["p"].argmax(axis=1)
    right_before, right_after = before == y, after == mirrored["y"]
    # probabilities of the mirrored input, back in the order of the normal classes
    both = (normal["p"] + mirrored["p"][:, MIRRORED_LABEL]).argmax(axis=1) == y

    lines = [f"{len(y)} predictions ({len(set(normal['index']))} recordings)", "",
             f"{'correct':<24} {'normal':>7} {'mirrored':>9} {'averaged':>9}"]
    groups = [("all", np.ones(len(y), dtype=bool)),
              ("without mirrored guitars", ~((y == GUITAR) & np.isin(subject, MIRRORED_PLAYERS)))]
    groups += [(f"run {f}/{r}", (normal["folder"] == f) & (normal["run"] == r))
               for f, r in sorted(set(zip(normal["folder"], normal["run"])))]
    for label, mask in groups:
        lines.append(f"{label:<24} {percent(right_before[mask]):>7} {percent(right_after[mask]):>9} "
                     f"{percent(both[mask]):>9}")

    lines += ["", f"{'class':<16} {'normal':>7} {'mirrored':>9} {'averaged':>9}  "
                  f"{'mirrored should be':<19} mirrored is mostly called"]
    for c in range(NUM_CLASSES):
        mask = y == c
        if mask.any():
            lines.append(f"{names[c]:<16} {percent(right_before[mask]):>7} "
                         f"{percent(right_after[mask]):>9} {percent(both[mask]):>9}  "
                         f"{names[MIRRORED_LABEL[c]]:<19} {most_common(after[mask], names)}")

    lines += ["", f"{'air guitar':<24} {'normal':>7} {'mirrored':>9}"]
    for s in np.unique(subject[y == GUITAR]):
        mask = (y == GUITAR) & (subject == s)
        note = " (plays mirrored)" if s in MIRRORED_PLAYERS else ""
        lines.append(f"{f'subject {s}{note}':<24} {percent(right_before[mask]):>7} "
                     f"{percent(right_after[mask]):>9}")
    lines += ["", "Guitars of the mirrored players, one line per recording and run:"]
    for i in np.flatnonzero((y == GUITAR) & np.isin(subject, MIRRORED_PLAYERS)):
        lines.append(f"  subject {subject[i]}, recording {normal['index'][i]}, {normal['run'][i]}: "
                     f"{names[before[i]]} (p guitar {normal['p'][i, GUITAR]:.2f}) -> "
                     f"{names[after[i]]} ({mirrored['p'][i, GUITAR]:.2f})")
    text = "\n".join(lines)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
