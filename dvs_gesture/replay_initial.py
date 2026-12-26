"""Pair the five shared connections using snapshots from before the first update."""
import hashlib
import json
from pathlib import Path

LAYERS = ("conv1", "conv2", "conv3", "hidden", "output")


def initial_file(run, layer):
    return run / "checkpoints" / f"initial-{layer}-weight.npy"


def initial_digest(run):
    digest = hashlib.sha256()
    for layer in LAYERS:
        digest.update(initial_file(run, layer).read_bytes())
    return digest.hexdigest()


def find_reference(root, args):
    """Require matching untrained stock weights from both validation splits."""
    references = []
    for suffix in ("04-06", "21-23"):
        name = f"stock_{suffix}"
        paths = list(root.glob(f"dvs_gesture_*_{name}"))
        if len(paths) != 1:
            raise ValueError(f"Expected one {name} reference under {root}, found {len(paths)}")
        run = paths[0]
        source = json.loads((run / "run_config.json").read_text())
        if (source["run"] != name or source.get("init_run") or source["train_all"]
                or source["test_every_epoch"] or source["same_batch"]):
            raise ValueError(f"Expected a stock validation run at {run}")
        for field in ("seed", "channels", "hidden_size", "spiking_weight_sd"):
            expected = list(args.channels) if field == "channels" else getattr(args, field)
            if source[field] != expected:
                raise ValueError(f"Initial reference differs in {field} at {run}")
        references.append((run, initial_digest(run)))
    if references[0][1] != references[1][1]:
        raise ValueError("Reference stock folds have different initial weights")
    return references[0]


def report_previous_starts(reference):
    """Distinguish real value differences from differences in .npy metadata."""
    import numpy as np

    for deep in sorted(reference.parent.glob("dvs_gesture_*_deep_*")):
        if not all(initial_file(deep, layer).is_file() for layer in LAYERS):
            continue
        changed = []
        for layer in LAYERS:
            a = np.load(initial_file(reference, layer), allow_pickle=False)
            b = np.load(initial_file(deep, layer), allow_pickle=False)
            if not np.array_equal(a.ravel(), b.ravel()):
                changed.append(layer)
        print(f"{deep.name} initial values differing from stock: {', '.join(changed) or 'none'}")


def apply_reference(compiled, run):
    """Install only main weights after GeNN initialisation, leaving Adam fresh."""
    import numpy as np
    from gradient_check import set_weights

    connections = {c.name: c for c in compiled.connection_populations}
    for layer in LAYERS:
        weights = np.load(initial_file(run, layer), allow_pickle=False)
        if not np.isfinite(weights).all():
            raise ValueError(f"Non-finite initial weights in {layer}")
        set_weights(compiled, connections[layer], weights)


def verify_start(expected, auxiliary):
    """Check the device round trip before presenting any training examples."""
    import numpy as np

    actual = initial_digest(Path.cwd())
    if actual != expected:
        raise RuntimeError(f"Initial weights differ after device reload: {actual} != {expected}")
    if auxiliary:
        for head in ("aux_conv2", "aux_conv3"):
            if np.any(np.load(initial_file(Path.cwd(), head), allow_pickle=False)):
                raise RuntimeError(f"Expected zero initial weights in {head}")
    print(f"Matched initial weights: {actual[:12]}", flush=True)
