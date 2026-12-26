"""Keep the best five validation epochs of each Post-LN run during the original training loop."""

from contextlib import contextmanager
from pathlib import Path

import train
import torch


KEEP = 5
SEEDS = (42, 43, 44)


def ranking(rows):
    """Stable ordering. The first entry is the checkpoint chosen by train.py."""
    if len(rows) != len({int(row['epoch']) for row in rows}):
        raise ValueError('Epoch numbers must be distinct')
    rows = sorted(
        rows, key=lambda row: (-float(row['val_bleu4']), float(row['val_nll']), int(row['epoch']))
    )
    return [int(row['epoch']) for row in rows[:KEEP]]


def snapshot(folder, epoch):
    return Path(folder) / 'pool' / f'epoch{int(epoch):03}.pt'


def retain(path, state, save):
    """Use the same completed epoch that is about to be persisted by the trainer."""
    config = state['config']
    if (
        path.name != 'last.pt'
        or config['model_type'] != 'transformer'
        or config['lr'] != 0.001
        or config['seed'] not in SEEDS
    ):
        save(path, state)
        return
    epoch, history = state['epoch'], state['history']
    assert epoch == len(history) and history[-1]['epoch'] == epoch
    keep = ranking(history)
    if epoch in keep:
        target = snapshot(path.parent, epoch)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Writing before last.pt lets a resumed epoch safely overwrite an interrupted snapshot.
        save(
            target,
            {
                k: state[k]
                for k in (
                    'config',
                    'epoch',
                    'model_state',
                    'validation',
                    'parameters',
                    'model_type',
                    'vocab_size',
                    'provenance',
                )
            },
        )
    save(path, state)
    # Evict only our superseded snapshots after the resumable checkpoint has been committed.
    for dropped in set(ranking(history[:-1])) - set(keep):
        snapshot(path.parent, dropped).unlink(missing_ok=True)


@contextmanager
def capture():
    save = train.save_checkpoint
    try:
        train.save_checkpoint = lambda path, state: retain(path, state, save)
        yield
    finally:
        train.save_checkpoint = save


def averaged_state(states):
    """Floating-point parameters are added in rank order. Buffers are not trained."""
    if len(states) != KEEP:
        raise ValueError(f'Expected {KEEP} states, got {len(states)}')
    keys = states[0].keys()
    if any(s.keys() != keys for s in states):
        raise ValueError('State dictionaries differ')
    out = {}
    for name, first in states[0].items():
        if any(s[name].shape != first.shape or s[name].dtype != first.dtype for s in states):
            raise ValueError(f'Incompatible tensors at {name}')
        if name == 'positional.pe' or not first.is_floating_point():
            if any(not torch.equal(first, s[name]) for s in states):
                raise ValueError(f'Different fixed buffer at {name}')
            out[name] = first.clone()
        else:
            acc = torch.zeros_like(first, dtype=torch.float64)
            for state in states:
                acc.add_(state[name])
            out[name] = acc.div_(KEEP).to(first.dtype)
            if not torch.isfinite(out[name]).all():
                raise ValueError(f'Nonfinite tensor at {name}')
    if any(not torch.equal(s['embedding.weight'], s['output.weight']) for s in states):
        raise ValueError('Untied embedding and output weights')
    assert torch.equal(out['embedding.weight'], out['output.weight'])
    return out


if __name__ == '__main__':
    with capture():
        train.main()
