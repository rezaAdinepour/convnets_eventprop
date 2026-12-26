# Running EventProp on Artemis

Start with the [mirror validation workflow](../mirror_tta/README.md) for the
eight-fold ensemble. The steps below cover the earlier replay comparison.

Use a login shell on Artemis. The shared environment script loads Python 3.12.3,
GCC 13.3 and CUDA 12.4. It locates your Lustre directory automatically or uses
`ARTEMIS_WORK` if set. It expects an existing environment in
`$ARTEMIS_WORK/venvs/eventprop` matching [requirements.txt](../requirements.txt).
Keep data, caches and output under `data`, `cache` and `Experiments` in that
workspace. Jobs and snapshots are independent of later changes to the checkout.

## Validation experiment from a workstation snapshot

Run the following from the workstation's `dvs_gesture` directory. The script
uses the SSH host `artemis` (override with `ARTEMIS_HOST`) and rsync. Both the
archive and the unpacked training split must be under `data/DVSGesture` on
Artemis. It checksums the source snapshot and validates the eight configurations
before submitting four tasks with two processes per GPU.

```bash
bash artemis_replay.sh smoke
bash artemis_replay.sh status dvs_replay.XXXXXXXX
```

Replace the placeholder with the snapshot name printed at submission. Wait for
all eight validation reloads to pass. Use the same smoke snapshot to supply
matched initial weights for the 100-epoch comparison.

```bash
bash artemis_replay.sh screen dvs_replay.XXXXXXXX
```

Check the new snapshot with the status command it prints. The comparison
uses two validation folds. See the [protocol](../README.md#synchronous-eventprop-experiment).
