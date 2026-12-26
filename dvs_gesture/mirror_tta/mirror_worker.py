import os
import sys
import json
import tempfile
import contextlib
import hashlib
from pathlib import Path
from time import perf_counter
import numpy as np
ROOT = Path(__file__).resolve().parent
PREVIOUS = Path.home() / 'dvs_multiscale.COlo0kFr'
TASKS = [('compact', 1), ('full', 1), ('compact', 3), ('full', 3)]
SEED = 1
T = 128
WINDOW = 96
BATCH = 32
EPOCHS = 100
FILTERS = 16
LR = 0.001
RING = 2 * T + 4
FOLD_NAMES = {1: '04-06', 3: '10-12'}

def section(title):
    print('\n' + '=' * 76)
    print(title)
    print('=' * 76, flush=True)

def load_data(kind):
    with np.load(PREVIOUS / 'multiscale_counts.npz', allow_pickle=False) as d:
        q = d[kind].copy()
        y = d['y'].astype(np.int64)
        folds = d['fold'].astype(int)
        subjects = d['subjects'].astype(int)
        paths = d['paths'].astype(str)
        geom = {k: d[k].astype(np.int64) for k in ['local_pair_i', 'local_pair_j', 'distant_pair_i', 'distant_pair_j', 'group_codes']}
    with np.load(PREVIOUS / 'multiscale_scores.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(y, ref['y'])
        np.testing.assert_array_equal(folds, ref['fold'])
        np.testing.assert_array_equal(paths, ref['paths'])
        np.testing.assert_array_equal(subjects, ref['subjects'])
        assert int((ref['eventprop'].argmax(1) == y).sum()) == 977
    expected = {'compact': 3152, 'full': 16640}
    assert q.shape == (1077, expected[kind])
    assert q.dtype == np.uint8
    assert q.max() <= 63
    assert q.max() < WINDOW
    assert np.all(q.sum(axis=1) > 0)
    assert len(np.unique(paths)) == 1077
    assert len(np.unique(subjects)) == 23
    assert set(np.unique(y)) == set(range(11))
    return (q, y, folds, subjects, paths, geom)

def pair_layout(a, b, side):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    group_size = side // 4
    ay = a // 2 // side
    ax = a // 2 % side
    by = b // 2 // side
    bx = b // 2 % side
    cells = ay // group_size * 4 + ax // group_size
    keys = np.column_stack([ay % group_size, ax % group_size, a % 2, by - ay, bx - ax, b % 2])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return (cells, inverse.reshape(-1), len(unique))

def make_layout(kind, geom):
    u = np.arange(128, dtype=np.int64)
    mean_cells = u // 32 * 4 + u // 4 % 4
    mean_channels = u // 16 % 2 * 4 + u % 4
    if kind == 'full':
        a, b = np.triu_indices(128)
        distance = np.maximum(np.abs(a // 16 - b // 16), np.abs(a // 2 % 8 - b // 2 % 8))
        np.testing.assert_array_equal(a[distance <= 1], geom['local_pair_i'])
        np.testing.assert_array_equal(b[distance <= 1], geom['local_pair_j'])
        np.testing.assert_array_equal(a[distance > 1], geom['distant_pair_i'])
        np.testing.assert_array_equal(b[distance > 1], geom['distant_pair_j'])
        cells, channels, n = pair_layout(a, b, 8)
    else:
        c1, h1, n1 = pair_layout(geom['local_pair_i'], geom['local_pair_j'], 8)
        codes = geom['group_codes']
        c2, h2, n2 = pair_layout(codes // 32, codes % 32, 4)
        cells = np.concatenate([c1, c2])
        channels = np.concatenate([h1, n1 + h2])
        n = n1 + n2
    depth = int(8 + 2 * n)
    cell = np.concatenate([mean_cells, cells, cells])
    channel = np.concatenate([mean_channels, 8 + channels, 8 + n + channels])
    slots = (cell * depth + channel).astype(np.int64)
    assert slots.min() >= 0
    assert slots.max() < 16 * depth
    assert len(np.unique(slots)) == len(slots)
    return (slots, (4, 4, depth))

def encode(row, slots, size, phase):
    counts = np.zeros(size, dtype=np.int32)
    counts[slots] = row
    end = np.cumsum(counts, dtype=np.int64)
    ids = np.repeat(np.arange(size, dtype=np.int32), counts)
    starts = end - counts
    ordinal = np.arange(len(ids), dtype=np.int64) - starts[ids]
    times = 1 + np.floor(WINDOW * (ordinal + phase[ids]) / counts[ids])
    times = times.astype(np.float32)
    assert len(times) == int(row.sum())
    assert times.min() >= 1
    assert times.max() <= WINDOW
    assert times.max() < T
    repeated = ids[1:] == ids[:-1]
    assert np.all(times[1:][repeated] > times[:-1][repeated])
    np.testing.assert_array_equal(np.diff(end, prepend=0)[slots], row)
    return (end, times)

def preflight():
    section('INPUT AND SUBJECT VALIDATION')
    for kind in ['compact', 'full']:
        q, y, folds, subjects, paths, geom = load_data(kind)
        slots, shape = make_layout(kind, geom)
        assert len(slots) == q.shape[1]
        size = int(np.prod(shape))
        phase = np.random.default_rng(1).random(size)
        test_indices = np.unique([0, 1, len(q) - 1, int(q.sum(axis=1).argmax()), int(q.sum(axis=1).argmin())])
        for j in test_indices:
            end, times = encode(q[j], slots, size, phase)
            assert end[-1] == len(times)
        print(f'\nInput: {kind}')
        print('Original channels:', q.shape[1])
        print('Spatial input shape:', shape)
        print('Mapped channels:', len(slots))
        print('Zero-padding slots:', size - len(slots))
        print('Maximum spikes per neuron:', q.max())
        print('Maximum recording spikes:', q.sum(1).max())
        print('Spike encoding: PASS')
        print('Feature mapping: PASS')
        for f in [1, 3]:
            tr = np.flatnonzero(folds != f)
            va = np.flatnonzero(folds == f)
            assert set(subjects[tr]).isdisjoint(set(subjects[va]))
            expected = {4, 5, 6} if f == 1 else {10, 11, 12}
            assert set(subjects[va]) == expected
            print(f'Fold {FOLD_NAMES[f]} train={len(tr)} validation={len(va)} PASS')
    print('\nALL INPUT PREFLIGHT CHECKS PASSED')

def cross_entropy(z, y):
    z = np.asarray(z, dtype=np.float64)
    assert np.isfinite(z).all()
    return float(np.mean(np.logaddexp.reduce(z, axis=1) - z[np.arange(len(y)), y]))

def worker(task):
    from importlib.metadata import version
    from ml_genn import SequentialNetwork, InputLayer, Layer
    from ml_genn.neurons import SpikeInput, LeakyIntegrateFire, LeakyIntegrate
    from ml_genn.connectivity import Conv2D, Dense
    from ml_genn.synapses import Exponential
    from ml_genn.initializers import Normal
    from ml_genn.callbacks import Callback, SpikeRecorder
    from ml_genn.serialisers import Numpy
    from ml_genn.utils.data import PreprocessedSpikes
    sys.path.insert(0, os.environ['DVS_ROOT'])
    import model
    kind, f = TASKS[task]
    name = f'{kind}_{FOLD_NAMES[f]}'
    out = ROOT / name
    out.mkdir(exist_ok=False)
    section(f'EVENTPROP SMOKE: {name}')
    versions = {k: version(k) for k in ['ml_genn', 'pygenn', 'numpy']}
    print('Versions:', versions)
    print('Model source:', model.__file__)
    np.random.seed(SEED)
    q, y, folds, subjects, paths, geom = load_data(kind)
    slots, shape = make_layout(kind, geom)
    assert len(slots) == q.shape[1]
    size = int(np.prod(shape))
    phase = np.random.default_rng(1).random(size)
    tr = np.flatnonzero(folds != f)
    va = np.flatnonzero(folds == f)
    assert set(subjects[tr]).isdisjoint(set(subjects[va]))
    print('Train:', len(tr))
    print('Validation:', len(va))
    print('Validation subjects:', np.unique(subjects[va]))
    print('Input shape:', shape)
    print('Simulation steps:', T)
    print('Active input steps:', WINDOW)
    x = []
    section('ENCODING ALL RECORDINGS')
    for row in q:
        end, times = encode(row, slots, size, phase)
        x.append(PreprocessedSpikes(end, times))
    assert len(x) == len(y)
    assert len(x) == 1077 + len(tr) // 2
    assert len(tr) % 2 == 0
    assert len(tr) + len(va) == len(x)
    print("Augmented dataset size:", len(x))
    print('ALL AUGMENTED SPIKE ENCODINGS PASSED')
    train_x = [x[i] for i in tr]
    val_x = [x[i] for i in va]
    train_y = y[tr]
    val_y = y[va]
    input_buffer = max(BATCH, model.INFERENCE_BATCH_SIZE) * int(q.sum(axis=1).max())
    config = {'name': name, 'representation': kind, 'fold': f, 'seed': SEED, 'epochs': EPOCHS, 'input_shape': shape, 'input_buffer': input_buffer, 'timesteps': T, 'input_window': WINDOW, 'batch_size': BATCH, 'max_spikes': RING, 'filters': FILTERS, 'learning_rate': LR, 'tau_mem': 20.0, 'tau_syn': 5.0, 'conv_sd': 0.45, 'output_sd': 0.4, 'grad_limit': 200.0, 'versions': versions, 'validation_subjects': np.unique(subjects[va]).tolist(), 'source': str(model.__file__), 'model_sha256': hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()}
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    np.savez(out / 'encoding.npz', slots=slots, phase=phase, train_indices=tr, validation_indices=va)
    section('BUILDING CONVOLUTIONAL SNN')
    net = SequentialNetwork()
    with net:
        InputLayer(SpikeInput(max_spikes=input_buffer), shape, record_spikes=True, name='input')
        Layer(Conv2D(Normal(mean=0.0, sd=0.45), FILTERS, 3, conv_padding='same', flatten=True), LeakyIntegrateFire(v_thresh=1.0, tau_mem=20.0), synapse=Exponential(5.0), record_spikes=True, name='conv1')
        Layer(Dense(Normal(mean=0.0, sd=0.4)), LeakyIntegrate(tau_mem=20.0, readout='avg_var_exp_weight'), 11, synapse=Exponential(5.0), name='output')
    inp, hidden, output = net.populations
    assert tuple(hidden.shape) == (256,)
    assert tuple(output.shape) == (11,)
    print('Input:', inp.shape)
    print('Hidden:', hidden.shape)
    print('Output:', output.shape)
    print('Connections:', [c.name for c in net.connections])

    class ReadoutRecorder(Callback):

        def create_state(self, compiled_network, **kwargs):
            return (compiled_network, [])

        def on_batch_end(self, state, batch, metrics):
            compiled, values = state
            values.append(compiled.get_readout(output).copy())

        def get_data(self, state):
            return ('raw_readout', np.concatenate(state[1], axis=0))

    def recorder(pop, key, n):
        return SpikeRecorder(pop, key=key, record_counts=True, example_filter=np.arange(n))
    checkpoint_dir = out / 'checkpoints'
    serialiser = Numpy(str(checkpoint_dir))

    def weight_file(epoch, layer):
        return checkpoint_dir / f'{epoch}-{layer}-weight.npy'

    def weight(epoch, layer):
        w = np.load(weight_file(epoch, layer), allow_pickle=False).astype(np.float64).ravel()
        assert np.isfinite(w).all()
        return w
    history = []
    section('COMPILING EVENTPROP')
    compiled = model.compile_for_training(net, T, learning_rate=LR, batch_size=BATCH, max_spikes=RING, grad_limit=200.0, reg_strength=(0.0, 0.0), reg_target=1.0, seed=SEED, record_loss=False)
    with compiled:
        compiled.save(('initial',), serialiser)
        for layer in ['conv1', 'output']:
            w = weight('initial', layer)
            print(f'Initial {layer}: N={w.size} mean={w.mean():.7f} sd={w.std():.7f}')
        section('STARTING EVENTPROP TRAINING')
        for epoch in range(EPOCHS):
            start = perf_counter()
            permutation = np.random.default_rng(SEED + 1000 + epoch).permutation(len(tr))
            ex = [train_x[i] for i in permutation]
            ey = train_y[permutation]
            tm, vm, td, vd = compiled.train_validate({inp: ex}, {output: ey}, validation_x={inp: val_x}, validation_y={output: val_y}, num_epochs=1, start_epoch=epoch, shuffle=False, callbacks=[ReadoutRecorder(), recorder(hidden, 'hidden', len(tr))], validation_callbacks=[ReadoutRecorder(), recorder(hidden, 'hidden', len(va))])
            compiled.save((epoch,), serialiser)
            train_logits = td['raw_readout'][:len(tr)]
            val_logits = vd['raw_readout'][:len(va)]
            assert train_logits.shape == (len(tr), 11)
            assert val_logits.shape == (len(va), 11)
            train_ce = cross_entropy(train_logits, ey)
            val_ce = cross_entropy(val_logits, val_y)
            assert np.isfinite(train_ce)
            assert np.isfinite(val_ce)
            train_correct = int((train_logits.argmax(1) == ey).sum())
            val_correct = int((val_logits.argmax(1) == val_y).sum())
            assert train_correct == tm[output].correct
            assert val_correct == vm[output].correct
            assert tm[output].total == len(tr)
            assert vm[output].total == len(va)
            htrain = np.asarray(td['hidden'])
            hval = np.asarray(vd['hidden'])
            assert htrain.shape == (len(tr), 256)
            assert hval.shape == (len(va), 256)
            assert np.isfinite(htrain).all()
            assert np.isfinite(hval).all()
            row = {'epoch': epoch, 'train_correct': train_correct, 'train_total': len(tr), 'validation_correct': val_correct, 'validation_total': len(va), 'train_ce': train_ce, 'validation_ce': val_ce, 'mean_hidden_spikes': float(htrain.mean()), 'max_hidden_spikes': int(htrain.max()), 'dead_hidden_fraction': float(np.mean(htrain.sum(axis=0) == 0)), 'active_hidden_fraction': float(np.mean(htrain > 0)), 'validation_mean_hidden_spikes': float(hval.mean()), 'seconds': perf_counter() - start}
            print(f'\nEpoch {epoch + 1}/{EPOCHS}\nTrain: {train_correct}/{len(tr)} ({100 * train_correct / len(tr):.3f}%)\nValidation: {val_correct}/{len(va)} ({100 * val_correct / len(va):.3f}%)\nTrain CE: {train_ce:.6f}\nValidation CE: {val_ce:.6f}\nHidden mean: {htrain.mean():.4f}\nHidden max: {htrain.max()}\nActive hidden fraction: {100 * np.mean(htrain > 0):.3f}%\nDead hidden fraction: {100 * np.mean(htrain.sum(axis=0) == 0):.3f}%', flush=True)
            for layer in ['conv1', 'output']:
                w0 = weight('initial', layer)
                w = weight(epoch, layer)
                delta = np.linalg.norm(w - w0)
                relative = delta / max(np.linalg.norm(w0), 1e-12)
                changed = np.mean(w != w0)
                row[f'{layer}_relative_change'] = float(relative)
                row[f'{layer}_changed_fraction'] = float(changed)
                print(f'{layer}: relative_change={relative:.8f} changed={100 * changed:.3f}%', flush=True)
            history.append(row)
            (out / 'metrics.json').write_text(json.dumps(history, indent=2))
            np.savez(out / f'validation_{epoch}.npz', logits=val_logits, labels=val_y, paths=paths[va], hidden_counts=hval)
    section('CHECKING WEIGHT UPDATES')
    assert history[-1]['mean_hidden_spikes'] > 0
    for layer in ['conv1', 'output']:
        change = history[-1][f'{layer}_relative_change']
        assert change > 0, f'No weight update in {layer}'
        print(f'{layer} weight update: PASS ({change:.8f})')
    section('RELOADING FINAL CHECKPOINT')
    final_epoch = EPOCHS - 1
    model.load_weights(net, checkpoint_dir, final_epoch, ['conv1', 'output'])
    inference = model.compile_for_inference(net, T, seed=SEED)
    with inference:
        results, data = inference.predict({inp: val_x}, output, callbacks=[recorder(inp, 'input', len(va))])
        reloaded = results[output].copy()
        observed = np.asarray(data['input'])

        probe = np.linspace(
            1077, len(q) - 1, 32, dtype=int
        )

        probe_x = [x[int(i)] for i in probe]

        _, probe_data = inference.predict(
            {inp: probe_x},
            output,
            callbacks=[
                recorder(inp, 'augmentation_probe', len(probe))
            ]
        )

        probe_counts = np.asarray(
            probe_data['augmentation_probe']
        )

        assert probe_counts.shape == (len(probe), size)

        np.testing.assert_array_equal(
            probe_counts[:, slots],
            q[probe]
        )

        assert int(probe_counts.sum()) == int(q[probe].sum())

        print("Augmented GPU spike verification: PASS")

    assert reloaded.shape == (len(va), 11)
    assert np.isfinite(reloaded).all()
    section('VERIFYING ACTUAL GPU INPUT SPIKES')
    assert observed.shape == (len(va), size)
    np.testing.assert_array_equal(observed[:, slots], q[va])
    assert int(observed.sum()) == int(q[va].sum())
    print('Exact per-channel input count: PASS')
    print('Unexpected padding spikes: 0')
    delta = np.abs(reloaded.astype(np.float64) - val_logits.astype(np.float64))
    changed = int(np.count_nonzero(reloaded.argmax(1) != val_logits.argmax(1)))
    reload_correct = int(np.count_nonzero(reloaded.argmax(1) == val_y))
    print('\nFinal recorded correct:', val_correct)
    print('Reloaded correct:', reload_correct)
    print('Changed predictions:', changed)
    print('Maximum logit difference:', delta.max())
    print('Mean logit difference:', delta.mean())
    np.savez(out / 'reload.npz', validation=val_logits, reloaded=reloaded, y=val_y, paths=paths[va])
    summary = {'name': name, 'input_verification': True, 'recorded_correct': val_correct, 'reload_correct': reload_correct, 'changed_predictions': changed, 'max_logit_difference': float(delta.max()), 'mean_logit_difference': float(delta.mean()), 'reload_pass': changed == 0, 'weight_updates': True, 'epochs': history}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    if changed != 0:
        print('RELOAD REQUIRES REVIEW')
        print('Changed indices:', np.flatnonzero(reloaded.argmax(1) != val_logits.argmax(1)).tolist())
        raise RuntimeError('Checkpoint prediction mismatch. Diagnostic results preserved.')
    section(f'EVENTPROP SMOKE PASS: {name}')
if __name__ == '__main__':
    if sys.argv[1] == 'check':
        preflight()
    else:
        task = int(sys.argv[1])
        assert 0 <= task < len(TASKS)
        with tempfile.TemporaryDirectory(prefix=f'dvs_count_ep_{task}_', dir='/tmp') as temporary:
            print('Local build directory:', temporary)
            with contextlib.chdir(temporary):
                worker(task)
