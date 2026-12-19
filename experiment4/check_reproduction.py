"""Offline CPU regression checks for retraining, completion, and resume decisions.

Uses a tiny real GRU and synthetic sentences; never reads or changes experiment results.
Run: python check_reproduction.py
"""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train
from models import GRUSeq2Seq


class TinyTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join({4: "one", 5: "small", 6: "test", 7: "sentence"}[value] for value in ids)


def tiny_model(model_type, vocab_size, **kwargs):
    return GRUSeq2Seq(vocab_size, embedding_dim=8, hidden_dim=8, layers=1, dropout=0)


class ReproductionChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="experiment4_reproduction_")
        self.root = Path(self.temporary.name).resolve()
        # Verify the exact recursive-cleanup target belongs to the system temp directory.
        assert self.root.parent == Path(tempfile.gettempdir()).resolve()
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(patch.stopall)
        patch.object(train, "build_model", side_effect=tiny_model).start()
        sentence = [2, 4, 5, 6, 7, 3]
        self.bundle = {"vocab_size": 8, "metadata": {"fixture": "synthetic-4-pairs-v1"},
                       "train": [(sentence, sentence)] * 4, "valid": [(sentence, sentence)] * 2,
                       "tokenizer": TinyTokenizer(),
                       "raw": {"valid": [{"en": "one small test sentence"}] * 2}}
        self.config = {"run_id": "rnn_lr0.001", "model_type": "rnn", "lr": 0.001,
                       "epochs": 2, "batch_size": 2, "eval_batch_size": 2, "patience": 10,
                       "seed": 42, "dropout": 0.0, "label_smoothing": 0.1,
                       "weight_decay": 0.0001, "clip_norm": 1.0, "max_len": 6,
                       "scheduler": "cosine, eta_min=0.1*initial_lr", "teacher_forcing": 1.0,
                       "vocab_size": 8}
        self.folder = self.root / "runs" / self.config["run_id"]
        self.device = torch.device("cpu")

    def run_training(self, root=None, bundle=None, config=None):
        return train.train_run(bundle or self.bundle, config or self.config, root or self.root, self.device)

    def update_checkpoint_digest(self):
        path = self.folder / "metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        metrics["best_checkpoint_sha256"] = train.file_sha256(self.folder / "best.pt")
        train.write_json(path, metrics)

    def test_historical_metrics_without_weights_retrain_and_preserve_record(self):
        old = {"config": {"epochs": 20}, "note": "historical submission without weights"}
        train.write_json(self.folder / "metrics.json", old)
        with patch.object(train, "train_epoch", wraps=train.train_epoch) as epochs:
            result = self.run_training()
        self.assertEqual(epochs.call_count, 2)
        self.assertTrue((self.folder / "best.pt").is_file())
        archives = list((self.folder / "record_archive").glob("*/metrics.json"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(json.loads(archives[0].read_text(encoding="utf-8")), old)
        self.assertEqual(result["epochs_completed"], 2)
        self.assertIn("grad_clip_fraction", (self.folder / "history.csv").read_text(encoding="utf-8"))

    def test_completed_run_skips_only_with_verified_checkpoint(self):
        first = self.run_training()
        with patch.object(train, "train_epoch", side_effect=AssertionError("must not retrain")):
            second = self.run_training()
        self.assertEqual(first, second)

    def test_completed_run_can_move_to_another_results_directory(self):
        first = self.run_training()
        moved = self.root / "relocated_results"
        shutil.copytree(self.root / "runs", moved / "runs")
        with patch.object(train, "train_epoch", side_effect=AssertionError("must not retrain")):
            self.assertEqual(first, self.run_training(root=moved))

    def test_changed_configuration_is_rejected(self):
        self.run_training()
        changed = dict(self.config, seed=43)
        with self.assertRaisesRegex(ValueError, "Configuration differs"):
            self.run_training(config=changed)

    def test_changed_dataset_is_rejected(self):
        self.run_training()
        changed = copy.deepcopy(self.bundle)
        changed["metadata"]["fixture"] = "different-tokenizer-or-data"
        with self.assertRaisesRegex(ValueError, "identity"):
            self.run_training(bundle=changed)

    def test_changed_source_is_rejected(self):
        self.run_training()
        changed = train.run_provenance(self.bundle)
        changed["source_sha256"]["models.py"] = "changed"
        with patch.object(train, "run_provenance", return_value=changed):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.run_training()

    def test_corrupt_checkpoint_is_rejected(self):
        self.run_training()
        (self.folder / "best.pt").write_bytes(b"not a checkpoint")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_training()

    def test_malformed_checkpoint_with_matching_digest_is_rejected(self):
        self.run_training()
        (self.folder / "best.pt").write_bytes(b"not a checkpoint")
        self.update_checkpoint_digest()
        with self.assertRaisesRegex(ValueError, "Cannot use checkpoint"):
            self.run_training()

    def test_wrong_model_weights_with_matching_digest_are_rejected(self):
        self.run_training()
        path = self.folder / "best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        saved["model_state"].pop("encoder.weight_ih_l0")
        train.save_checkpoint(path, saved)
        self.update_checkpoint_digest()
        with self.assertRaisesRegex(ValueError, "Cannot use checkpoint"):
            self.run_training()

    def test_interrupted_run_resumes_from_last_epoch(self):
        original_save = train.save_checkpoint

        def interrupt_after_first_epoch(path, payload):
            original_save(path, payload)
            if path.name == "last.pt" and payload["epoch"] == 1:
                raise InterruptedError("simulated interruption")

        with patch.object(train, "save_checkpoint", side_effect=interrupt_after_first_epoch):
            with self.assertRaises(InterruptedError):
                self.run_training()
        self.assertFalse((self.folder / "metrics.json").exists())
        with patch.object(train, "train_epoch", wraps=train.train_epoch) as epochs:
            result = self.run_training()
        self.assertEqual(epochs.call_count, 1)
        self.assertEqual(epochs.call_args.args[5], 2)
        self.assertEqual(result["epochs_completed"], 2)
        uninterrupted_root = self.root / "uninterrupted"
        uninterrupted = self.run_training(root=uninterrupted_root)
        self.assertEqual(result["best_val_nll"], uninterrupted["best_val_nll"])
        resumed_weights = torch.load(self.folder / "last.pt", map_location="cpu", weights_only=False)["model_state"]
        full_weights = torch.load(uninterrupted_root / "runs" / self.config["run_id"] / "last.pt",
                                  map_location="cpu", weights_only=False)["model_state"]
        for name, tensor in resumed_weights.items():
            self.assertTrue(torch.equal(tensor, full_weights[name]), name)

    def test_previous_environment_is_archived(self):
        old = {"source_sha256": {"train.py": "old"}, "dataset": {"version": 1}}
        new = {"source_sha256": {"train.py": "new"}, "dataset": {"version": 1}}
        train.write_json(self.root / "environment.json", old)
        train.record_environment(self.root, new)
        archives = list((self.root / "record_archive").glob("*/environment.json"))
        self.assertEqual(json.loads(archives[0].read_text(encoding="utf-8")), old)
        self.assertEqual(json.loads((self.root / "environment.json").read_text(encoding="utf-8")), new)

    def test_checkpoint_source_environment_cannot_be_overwritten(self):
        self.run_training()
        old = {"source_sha256": {"train.py": "old"}, "dataset": {"version": 1}}
        new = {"source_sha256": {"train.py": "new"}, "dataset": {"version": 1}}
        train.write_json(self.root / "environment.json", old)
        with self.assertRaisesRegex(ValueError, "different source_sha256"):
            train.record_environment(self.root, new)
        self.assertEqual(json.loads((self.root / "environment.json").read_text(encoding="utf-8")), old)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
