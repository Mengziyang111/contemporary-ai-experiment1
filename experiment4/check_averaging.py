"""CPU checks for snapshot retention, restart, ranking, averaging and the validation gate."""

import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''

from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
import torch

from audit import compare_scores
from check_reproduction import TinyTokenizer
from checkpoint_average import gate, history, ranking
from keep_checkpoints import KEEP, averaged_state, capture, snapshot
from models import TransformerSeq2Seq
import train


class StopEarly(Exception):
    pass


class ReplayTests(unittest.TestCase):
    def test_bert_roundoff_only(self):
        row = dict(index=0, prediction='a dog', rougeL=0.75, bert_f1=0.8,
                   bert_precision=0.7, bert_recall=0.9)
        metrics = {'BLEU-4': 42.0, 'ROUGE-L': 0.75, 'BERTScore': 0.8}

        def compare(change=None, scores=None, strict=False):
            stats = {}
            compare_scores(metrics, metrics | (scores or {}), [row], [row | (change or {})],
                           stats, 'test', strict)
            return stats

        small = dict(bert_f1=0.800003)
        stats = compare(small, {'BERTScore': 0.8000001})
        self.assertEqual(stats['bert_f1']['different'], 1)
        self.assertEqual(stats['BERTScore']['different'], 1)
        self.assertEqual(stats['bert_precision']['different'], 0)
        with self.assertRaises(ValueError):
            compare(small, strict=True)
        for change in [dict(bert_recall=0.91), dict(bert_precision=float('nan')),
                       dict(rougeL=0.750000001), dict(prediction='a cat'), dict(index=1),
                       dict(another_field=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(change)
        for change in [{'BERTScore': 0.800002}, {'BLEU-4': 42.0000001}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(scores=change)


class PoolTests(unittest.TestCase):
    def test_stable_order(self):
        rows = [
            dict(epoch=i, val_bleu4=a, val_nll=b)
            for i, a, b in [
                (3, 4.0, 1.0),
                (1, 4.0, 2.0),
                (2, 4.0, 1.0),
                (4, 5.0, 4.0),
                (5, 1.0, 5.0),
                (6, 2.0, 5.0),
            ]
        ]
        self.assertEqual(ranking(rows), [4, 2, 3, 1, 6])
        with self.assertRaises(ValueError):
            ranking(rows + [rows[0]])

    def test_precision_and_buffers(self):
        def make(x):
            w = torch.tensor([x], dtype=torch.float32)
            return {
                'embedding.weight': w,
                'output.weight': w,
                'positional.pe': torch.ones(1),
                'counter': torch.tensor([9]),
            }

        states = [make(x) for x in [1e8, 1, -1e8, 2, 2]]
        self.assertEqual(averaged_state(states)['embedding.weight'].item(), 1.0)
        for name in ('counter', 'positional.pe', 'output.weight'):
            bad = [*states[:-1], dict(states[-1])]
            bad[-1][name] = states[-1][name] + 1
            with self.assertRaises(ValueError):
                averaged_state(bad)

    def test_validation_gate(self):
        def check(values, beam=0.0):
            rows = {
                str(s): {
                    'greedy': {'best': 40.0, 'average': 40.0 + v},
                    'beam4': {'best': 42.0, 'average': 42.0 + beam},
                }
                for s, v in zip((42, 43, 44), values)
            }
            return gate(rows)['evaluate_test']

        self.assertTrue(check((0.7, 0.5, -0.2)))
        self.assertFalse(check((0.1, 0.1, 0.1)))
        self.assertFalse(check((1.5, -0.1, -0.1)))
        self.assertFalse(check((0.6, 0.5, 0.3), -0.01))

    def test_resume(self):
        def small(kind, size, dropout):
            return TransformerSeq2Seq(
                size, embedding_dim=16, heads=2, layers=1, feedforward_dim=32, dropout=dropout
            )

        sent = [2, 4, 5, 6, 7, 3]
        bundle = dict(
            vocab_size=8,
            metadata={'synthetic': 'snapshot-test'},
            train=[(sent, sent)] * 4,
            valid=[(sent, sent)] * 2,
            tokenizer=TinyTokenizer(),
            raw={'valid': [{'en': 'one small test sentence'}] * 2},
        )
        cfg = dict(
            model_type='transformer',
            run_id='transformer_lr0.001',
            lr=0.001,
            epochs=8,
            batch_size=2,
            eval_batch_size=2,
            patience=10,
            seed=42,
            dropout=0.1,
            label_smoothing=0.1,
            weight_decay=0.0001,
            clip_norm=1.0,
            max_len=6,
            teacher_forcing=1.0,
            vocab_size=8,
        )
        original = train.save_checkpoint

        def interrupt(path, state):
            original(path, state)
            if path.name == 'last.pt' and state['epoch'] == 3:
                raise StopEarly

        def run(target):
            return train.train_run(bundle, cfg, target, torch.device('cpu'))

        with (
            tempfile.TemporaryDirectory(prefix='hw4_pool_') as tmp,
            patch.object(train, 'build_model', small),
        ):
            fresh, restarted = Path(tmp) / 'reference', Path(tmp) / 'resumed'
            reference = run(fresh)
            with (
                self.assertRaises(StopEarly),
                patch.object(train, 'save_checkpoint', interrupt),
                capture(),
            ):
                run(restarted)
            self.assertIs(train.save_checkpoint, original)
            with capture():
                complete = run(restarted)
                self.assertEqual(run(restarted), complete)
            directories = [d / 'runs' / cfg['run_id'] for d in (fresh, restarted)]
            for a, b in zip(*map(history, directories), strict=True):
                for key in ('train_nll', 'val_nll', 'val_bleu4'):
                    self.assertEqual(a[key], b[key])
            retained = ranking(history(directories[1]))
            self.assertEqual(retained[0], reference['best_epoch'])
            self.assertEqual(len(list((directories[1] / 'pool').glob('*.pt'))), KEEP)
            snapshots = [
                torch.load(snapshot(directories[1], i), map_location='cpu', weights_only=False)
                for i in retained
            ]
            self.assertEqual([obj['epoch'] for obj in snapshots], retained)
            model = small('transformer', 8, 0.0)
            model.load_state_dict(averaged_state([s['model_state'] for s in snapshots]))
            self.assertIs(model.embedding.weight, model.output.weight)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
