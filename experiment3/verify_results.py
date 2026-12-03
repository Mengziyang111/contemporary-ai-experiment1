"""独立重算划分、选型和测试指标，防止报告与实际记录不一致。"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(results: Path, data: Path) -> dict:
    metadata, selection = read_json(results / "metadata.json"), read_json(results / "selection.json")
    project = Path(__file__).resolve().parent
    for filename, expected_hash in metadata["source_sha256"].items():
        assert hashlib.sha256((project / filename).read_bytes()).hexdigest() == expected_hash
    expected_epochs = int(metadata["initial_protocol"]["epochs"])
    with np.load(data / "cifar10.npz") as cache:
        train_labels, test_labels = cache["train_labels"], cache["test_labels"]
    with np.load(results / "split_indices.npz") as indices:
        train, val = indices["train_indices"], indices["validation_indices"]
    assert len(train) == 45000 and len(val) == 5000
    assert not len(np.intersect1d(train, val))
    assert np.array_equal(np.sort(np.r_[train, val]), np.arange(50000))
    assert np.array_equal(np.bincount(train_labels[train]), np.full(10, 4500))
    assert np.array_equal(np.bincount(train_labels[val]), np.full(10, 500))
    assert metadata["normalization"]["computed_on"] == "45000 training subset only"
    runs = []
    for folder in sorted((results / "runs").iterdir()):
        if not folder.is_dir() or not (folder / "metrics.json").exists():
            continue
        metrics = read_json(folder / "metrics.json")
        with (folder / "history.csv").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        assert len(history) == metrics["config"]["epochs"] == expected_epochs
        assert [int(row["epoch"]) for row in history] == list(range(1, expected_epochs + 1))
        expected_best = sorted(history, key=lambda row: (-float(row["val_accuracy"]), float(row["val_loss"]), int(row["epoch"])))[0]
        assert int(expected_best["epoch"]) == metrics["best_epoch"]
        assert float(expected_best["val_accuracy"]) == metrics["best_val_accuracy"]
        assert float(expected_best["val_loss"]) == metrics["best_val_loss"]
        assert all(np.isfinite(float(row[key])) for row in history for key in ["train_loss", "val_loss", "train_accuracy", "val_accuracy", "lr"])
        assert (folder / "best.pt").stat().st_size > 100000
        runs.append(metrics)
    assert len(runs) == 4
    chosen = sorted(runs, key=lambda row: (-row["best_val_accuracy"], row["best_val_loss"], row["run_id"]))[0]
    assert chosen["run_id"] == selection["selected_run"] and selection["test_used_for_selection"] is False
    assert chosen["best_epoch"] == selection["selected_epoch"]
    with (results / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10000 and [int(row["index"]) for row in rows] == list(range(10000))
    truth = np.asarray([int(row["true_label"]) for row in rows])
    predicted = np.asarray([int(row["pred_label"]) for row in rows])
    probabilities = np.asarray([[float(row[f"p{i}"]) for i in range(10)] for row in rows])
    assert np.array_equal(truth, test_labels)
    assert np.allclose(probabilities.sum(1), 1, atol=2e-6)
    assert np.array_equal(probabilities.argmax(1), predicted)
    assert np.allclose(probabilities.max(1), [float(row["confidence"]) for row in rows], atol=1e-8)
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (truth, predicted), 1)
    accuracy = float((truth == predicted).mean())
    recall = np.diag(confusion) / confusion.sum(1)
    precision = np.divide(np.diag(confusion), confusion.sum(0), out=np.zeros(10), where=confusion.sum(0) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(10), where=(precision + recall) != 0)
    analysis = read_json(results / "analysis.json")
    assert abs(analysis["test_accuracy"] - accuracy) < 1e-12
    assert abs(analysis["macro_f1"] - float(f1.mean())) < 1e-12
    assert analysis["correct"] == int(np.trace(confusion))
    assert abs(read_json(results / "test_metrics.json")["accuracy"] - accuracy) < 1e-12
    with (results / "per_class_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        per_class = list(csv.DictReader(stream))
    assert len(per_class) == 10
    for i, row in enumerate(per_class):
        assert int(row["support"]) == 1000 and int(row["correct"]) == int(confusion[i, i])
        assert abs(float(row["accuracy"]) - recall[i]) < 1e-9
    return {"passed": True, "checks": ["training source SHA-256", "disjoint stratified split", f"all {len(runs) * expected_epochs} epoch records finite", "best checkpoints and validation-only selection",
             "10000 official test labels and normalized probabilities", "independent confusion/accuracy/macro-F1/per-class recomputation"],
            "selected_run": chosen["run_id"], "test_accuracy": accuracy, "macro_f1": float(f1.mean()),
            "test_correct": int(np.trace(confusion)), "test_examples": 10000}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    args = parser.parse_args()
    result = verify(args.results_dir, args.data_dir)
    (args.results_dir / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
