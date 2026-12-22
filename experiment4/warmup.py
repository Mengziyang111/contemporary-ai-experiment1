"""Validation only: change epochs 1-3, then rejoin the original 60-epoch LR curve."""
import argparse
from contextlib import contextmanager, nullcontext
import math
from pathlib import Path
from unittest.mock import patch

import train
from train_variants import variant_training

ROOT = Path(__file__).resolve().parent
PROTOCOL = 'linear 0.1/0.55/1 in epochs 1-3, original 60-epoch cosine from epoch 4'
STEPS = 20


def multiplier(step):
    """LambdaLR is zero-based: step 0 determines the first epoch."""
    if step < 3:
        return (.1, .55, 1.)[step]
    return .1 + .45 * (1 + math.cos(math.pi * step / 60))


def schedule(optimizer, T_max, eta_min):
    assert T_max == STEPS and math.isclose(eta_min, .0001)
    return train.torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@contextmanager
def warmup_training(kind):
    if kind not in ('transformer', 'pre_ln'):
        raise ValueError(kind)
    # Reuse the released training loop without changing any of the baseline files.
    with (variant_training() if kind == 'pre_ln' else nullcontext()):
        original, identity, record = train.train_run, train.run_provenance, train.record_environment
        digest = train.file_sha256(Path(__file__))

        def run(bundle, config, folder, device):
            assert config['model_type'] == kind and config['seed'] == 42
            return original(bundle, dict(config, scheduler=PROTOCOL), folder, device)

        def provenance(bundle):
            info = identity(bundle)
            info['source_sha256']['warmup.py'] = digest
            return info

        def environment(folder, info):
            info['source_sha256']['warmup.py'] = digest
            info['schedule'] = PROTOCOL
            record(folder, info)

        # The adapters are scoped to a single-process training call, including restoration on error.
        with patch.object(train, 'train_run', run), patch.object(train, 'run_provenance', provenance), \
             patch.object(train, 'record_environment', environment), \
             patch.object(train.torch.optim.lr_scheduler, 'CosineAnnealingLR', schedule):
            yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    for name in ('transformer', 'pre_ln'):
        folder = args.results_dir / 'warmup' / name
        print(f'Starting 20-epoch warmup comparison: {name}', flush=True)
        with warmup_training(name):
            train.main(['--results-dir', str(folder), '--data-dir', str(args.data_dir),
                        '--models', name, '--seed', '42', '--lrs', '0.001',
                        '--epochs', str(STEPS), '--patience', str(STEPS)])


if __name__ == '__main__':
    main()
