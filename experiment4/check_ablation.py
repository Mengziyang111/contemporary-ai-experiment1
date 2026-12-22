"""Tiny CPU training, resume, and schedule checks, with no downloads or GPU training."""
import csv
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
from check_reproduction import TinyTokenizer, tiny_model
from warmup import warmup_training, train, PROTOCOL


def main():
    torch.set_num_threads(1)
    sentence = [2, 4, 5, 6, 7, 3]
    bundle = dict(vocab_size=8, metadata={'fixture': 'warmup-test'},
                  train=[(sentence, sentence)] * 4, valid=[(sentence, sentence)] * 2,
                  tokenizer=TinyTokenizer(), raw={'valid': [{'en': 'one small test sentence'}] * 2})
    base = dict(lr=.001, epochs=20, batch_size=2, eval_batch_size=2, patience=20,
                seed=42, dropout=0., label_smoothing=.1, weight_decay=.0001, clip_norm=1.,
                max_len=6, teacher_forcing=1., vocab_size=8)
    original = (train.train_run, train.build_model, torch.optim.lr_scheduler.CosineAnnealingLR)
    with tempfile.TemporaryDirectory(prefix='hw4_ablation_') as temp:
        for name in ('transformer', 'pre_ln'):
            target = Path(temp) / name
            config = dict(base, model_type=name, run_id=name)
            save = train.save_checkpoint

            class Pause(Exception):
                pass

            def interrupt(path, payload):
                save(path, payload)
                if path.name == 'last.pt' and payload['epoch'] == 2:
                    raise Pause

            def run():
                return train.train_run(bundle, config, target, torch.device('cpu'))

            with warmup_training(name), patch.object(train, 'build_model', tiny_model):
                try:
                    with patch.object(train, 'save_checkpoint', interrupt):
                        run()
                except Pause:
                    pass
                else:
                    raise AssertionError('Did not exercise resume')
                result = run()
                assert result['config']['scheduler'] == PROTOCOL and result['epochs_completed'] == 20
                assert run() == result
            assert original == (train.train_run, train.build_model, torch.optim.lr_scheduler.CosineAnnealingLR)
            folder = target / 'runs' / name
            with (folder/'history.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 20
            for i, row in enumerate(rows):
                expected = [.0001, .00055, .001][i] if i < 3 else .0001 + .00045*(1+math.cos(math.pi*i/60))
                assert math.isclose(float(row['lr']), expected, rel_tol=1e-12)
            assert 'warmup.py' in json.loads((folder/'provenance.json').read_text())['source_sha256']
    print('PASS warmup LR, early interruption, resume, complete-run skip, source identity, hook restoration')


if __name__ == '__main__':
    main()
