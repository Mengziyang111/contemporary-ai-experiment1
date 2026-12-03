"""核验并分析作业三的真实实验结果；不训练模型、不修改预测、不重新选型。

从项目根目录执行：python experiment3/analyze.py
纯内存检查：python experiment3/analyze.py --self-test
依赖：numpy、matplotlib。所有准确率和概率均使用 0--1 比例。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
N_CLASSES = len(CLASS_NAMES)
HISTORY_FIELDS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
    "lr", "epoch_seconds",
)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns {sorted(missing)}: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return rows


def finite_number(value: Any, description: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite number for {description}: {value}")
    return result


def integer(value: Any, description: str) -> int:
    number = finite_number(value, description)
    if not number.is_integer():
        raise ValueError(f"Expected an integer for {description}: {value}")
    return int(number)


def load_runs(results_dir: Path) -> list[dict[str, Any]]:
    """仅接纳已写出 metrics.json 的完成实验，核对最优 epoch 与完整曲线。"""
    runs: list[dict[str, Any]] = []
    for metrics_path in sorted((results_dir / "runs").glob("*/metrics.json")):
        metrics = read_json(metrics_path)
        run_id = str(metrics["run_id"])
        if run_id != metrics_path.parent.name:
            raise ValueError(f"Run ID does not match its directory: {metrics_path}")
        rows = read_csv(metrics_path.parent / "history.csv", HISTORY_FIELDS)
        history = {
            field: np.array([
                finite_number(row[field], f"{run_id}.{field}") for row in rows
            ], dtype=np.float64)
            for field in HISTORY_FIELDS
        }
        epochs = history["epoch"]
        if (epochs < 1).any() or not np.equal(epochs, np.floor(epochs)).all():
            raise ValueError(f"Epochs must be positive integers: {run_id}")
        if not (np.diff(epochs) > 0).all():
            raise ValueError(f"Epochs must be strictly increasing: {run_id}")
        for field in ("train_accuracy", "val_accuracy"):
            if ((history[field] < 0) | (history[field] > 1)).any():
                raise ValueError(f"Accuracy must use the 0--1 scale: {run_id}.{field}")
        for field in ("train_loss", "val_loss", "lr", "epoch_seconds"):
            if (history[field] < 0).any():
                raise ValueError(f"Negative values in {run_id}.{field}")
        best_epoch = integer(metrics["best_epoch"], "best_epoch")
        positions = np.flatnonzero(epochs == best_epoch)
        if len(positions) != 1:
            raise ValueError(f"best_epoch is missing from history: {run_id}")
        position = int(positions[0])
        best_accuracy = finite_number(metrics["best_val_accuracy"], "best_val_accuracy")
        best_loss = finite_number(metrics["best_val_loss"], "best_val_loss")
        if not np.isclose(best_accuracy, history["val_accuracy"][position], atol=2e-6, rtol=0):
            raise ValueError(f"best_val_accuracy disagrees with history: {run_id}")
        if not np.isclose(best_loss, history["val_loss"][position], atol=2e-6, rtol=0):
            raise ValueError(f"best_val_loss must be the loss at best_epoch: {run_id}")
        if best_accuracy + 2e-6 < float(history["val_accuracy"].max()):
            raise ValueError(f"best_epoch does not have maximum validation accuracy: {run_id}")
        tied_epochs = np.isclose(history["val_accuracy"], history["val_accuracy"].max(), atol=2e-6, rtol=0)
        if best_loss > float(history["val_loss"][tied_epochs].min()) + 2e-6:
            raise ValueError(f"Validation-accuracy ties must use the lower validation loss: {run_id}")
        parameters = integer(metrics["parameters"], "parameters")
        training_seconds = finite_number(metrics["training_seconds"], "training_seconds")
        if parameters <= 0 or training_seconds < 0:
            raise ValueError(f"Invalid parameter count or training duration: {run_id}")
        if not isinstance(metrics["config"], dict):
            raise ValueError(f"config must be a JSON object: {run_id}")
        runs.append({
            "run_id": run_id,
            "name": str(metrics["name"]),
            "best_epoch": best_epoch,
            "best_val_accuracy": best_accuracy,
            "best_val_loss": best_loss,
            "parameters": parameters,
            "training_seconds": training_seconds,
            "config": metrics["config"],
            "history": history,
        })
    if not runs:
        raise ValueError(f"No completed runs found in {results_dir / 'runs'}")
    return runs


def load_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """图像与真实标签来自数据文件；CSV 中的 true_label 不能替代数据集核验。"""
    path = data_dir / "cifar10.npz"
    with np.load(path, allow_pickle=False) as archive:
        required = {"train_images", "train_labels", "test_images", "test_labels"}
        if not required.issubset(archive.files):
            raise ValueError(f"Missing arrays in {path}: {sorted(required.difference(archive.files))}")
        counts: dict[str, int] = {}
        class_counts: dict[str, list[int]] = {}
        for split in ("train", "test"):
            images = archive[f"{split}_images"]
            labels = archive[f"{split}_labels"]
            if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (3, 32, 32):
                raise ValueError(f"{split}_images must be uint8 [N,3,32,32]")
            if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError(f"{split}_labels must be a one-dimensional integer array")
            if len(labels) != len(images) or len(labels) == 0:
                raise ValueError(f"Image/label count mismatch or empty split: {split}")
            if ((labels < 0) | (labels >= N_CLASSES)).any():
                raise ValueError(f"Invalid CIFAR-10 labels in {split}")
            counts[split] = len(labels)
            class_counts[split] = np.bincount(labels, minlength=N_CLASSES).tolist()
            if split == "test":
                test_images = images
                test_labels = labels.astype(np.int64, copy=False)
            del images, labels
    provenance_path = data_dir / "provenance.json"
    information: dict[str, Any] = {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "train_count": counts["train"],
        "test_count": counts["test"],
        "train_class_counts": class_counts["train"],
        "test_class_counts": class_counts["test"],
        "image_shape": [3, 32, 32],
        "image_dtype": "uint8",
        "canonical_cifar10_counts": counts == {"train": 50000, "test": 10000},
        "canonical_balanced_classes": (
            class_counts["train"] == [5000] * N_CLASSES
            and class_counts["test"] == [1000] * N_CLASSES
        ),
        "provenance": read_json(provenance_path) if provenance_path.exists() else None,
        "verification": "Array shapes, dtypes, counts and label ranges checked; provenance recorded as supplied.",
    }
    return test_images, test_labels, information


def load_predictions(path: Path, test_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = ("index", "true_label", "pred_label", "confidence") + tuple(
        f"p{index}" for index in range(N_CLASSES)
    )
    rows = read_csv(path, required)
    if len(rows) != len(test_labels):
        raise ValueError(f"Expected {len(test_labels)} test predictions, got {len(rows)}")
    indices = np.array([integer(row["index"], "prediction index") for row in rows])
    order = np.argsort(indices)
    if not np.array_equal(indices[order], np.arange(len(test_labels))):
        raise ValueError("Prediction indices must cover every test index exactly once")
    rows = [rows[int(position)] for position in order]
    true_labels = np.array([integer(row["true_label"], "true_label") for row in rows])
    if not np.array_equal(true_labels, test_labels):
        raise ValueError("Prediction true_label values disagree with cifar10.npz test_labels")
    predicted = np.array([integer(row["pred_label"], "pred_label") for row in rows])
    confidence = np.array([finite_number(row["confidence"], "confidence") for row in rows])
    probabilities = np.array([
        [finite_number(row[f"p{index}"], f"p{index}") for index in range(N_CLASSES)]
        for row in rows
    ])
    validate_predictions(test_labels, predicted, confidence, probabilities)
    return predicted, confidence, probabilities


def validate_predictions(
    true_labels: np.ndarray,
    predicted: np.ndarray,
    confidence: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    size = len(true_labels)
    if predicted.shape != (size,) or confidence.shape != (size,) or probabilities.shape != (size, N_CLASSES):
        raise ValueError("Invalid prediction or probability array dimensions")
    if size == 0 or ((predicted < 0) | (predicted >= N_CLASSES)).any():
        raise ValueError("Empty predictions or invalid predicted class")
    if not np.isfinite(probabilities).all() or not np.isfinite(confidence).all():
        raise ValueError("Nonfinite probabilities or confidence")
    if ((probabilities < 0) | (probabilities > 1)).any() or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("Probabilities and confidence must use the 0--1 scale")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=2e-4, rtol=0):
        raise ValueError("Per-image class probabilities do not sum to one")
    chosen = probabilities[np.arange(size), predicted]
    # CSV 四舍五入可能把极接近的概率写成并列，故用小容差检查最大概率。
    if np.any(chosen + 2e-6 < probabilities.max(axis=1)):
        raise ValueError("pred_label is not a maximum-probability class")
    if not np.allclose(chosen, confidence, atol=2e-5, rtol=0):
        raise ValueError("confidence does not match the predicted-class probability")


def compute_metrics(true_labels: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted), 1)
    support = matrix.sum(axis=1)
    predicted_support = matrix.sum(axis=0)
    correct = matrix.diagonal()
    recall = np.divide(correct, support, out=np.zeros(N_CLASSES), where=support != 0)
    precision = np.divide(correct, predicted_support, out=np.zeros(N_CLASSES), where=predicted_support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(N_CLASSES), where=precision + recall != 0)
    per_class = [{
        "class_index": index,
        "class_name": name,
        "support": int(support[index]),
        "predicted_support": int(predicted_support[index]),
        "correct": int(correct[index]),
        # 按真实类别计算的准确率即 recall，不使用易混淆的一对其余准确率。
        "accuracy": float(recall[index]),
        "precision": float(precision[index]),
        "recall": float(recall[index]),
        "f1": float(f1[index]),
    } for index, name in enumerate(CLASS_NAMES)]
    total = int(matrix.sum())
    summary: dict[str, Any] = {
        "test_accuracy": float(correct.sum() / total),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.dot(f1, support) / total),
        "total": total,
        "correct": int(correct.sum()),
        "incorrect": int(total - correct.sum()),
        "class_names": CLASS_NAMES,
        "per_class": per_class,
        "per_class_accuracy_definition": "correct / true-class support (equal to recall)",
        "zero_division_policy": "Precision, recall or F1 with zero denominator is defined as 0.",
        "most_accurate_classes": [
            CLASS_NAMES[index] for index in range(N_CLASSES)
            if support[index] and np.isclose(recall[index], recall[support > 0].max())
        ],
        "least_accurate_classes": [
            CLASS_NAMES[index] for index in range(N_CLASSES)
            if support[index] and np.isclose(recall[index], recall[support > 0].min())
        ],
    }
    return matrix, per_class, summary


def top_confusions(matrix: np.ndarray, limit: int = 15) -> list[dict[str, Any]]:
    pairs = [
        (int(matrix[true_class, predicted_class]), true_class, predicted_class)
        for true_class in range(N_CLASSES) for predicted_class in range(N_CLASSES)
        if true_class != predicted_class and matrix[true_class, predicted_class] > 0
    ]
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [{
        "true_class": CLASS_NAMES[true_class],
        "predicted_class": CLASS_NAMES[predicted_class],
        "true_label": true_class,
        "predicted_label": predicted_class,
        "count": count,
        "fraction_of_true_class": float(count / matrix[true_class].sum()),
    } for count, true_class, predicted_class in pairs[:limit]]


def select_errors(
    true_labels: np.ndarray, predicted: np.ndarray, confidence: np.ndarray, limit: int,
) -> list[int]:
    """每个真实类别先取置信度最高的错误，再用全局高置信度错误补足。"""
    wrong = np.flatnonzero(true_labels != predicted).tolist()
    ranked = sorted(wrong, key=lambda index: (-float(confidence[index]), index))
    representative: dict[int, int] = {}
    for index in ranked:
        representative.setdefault(int(true_labels[index]), index)
    chosen = sorted(representative.values(), key=lambda index: (-float(confidence[index]), index))[:limit]
    chosen_set = set(chosen)
    for index in ranked:
        if len(chosen) >= limit:
            break
        if index not in chosen_set:
            chosen.append(index)
            chosen_set.add(index)
    return chosen


def save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def draw_curves(runs: list[dict[str, Any]], figures_dir: Path, dpi: int) -> None:
    for metric, title, filename in (
        ("loss", "Loss", "loss_curves.png"),
        ("accuracy", "Accuracy", "accuracy_curves.png"),
    ):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
        for axis, split in zip(axes, ("train", "val")):
            for run in runs:
                axis.plot(run["history"]["epoch"], run["history"][f"{split}_{metric}"],
                          label=run["name"], linewidth=1.8)
            axis.set(title=f"{'Training' if split == 'train' else 'Validation'} {title}",
                     xlabel="Epoch", ylabel=title)
            axis.grid(alpha=0.25)
            if metric == "accuracy":
                axis.set_ylim(0, 1)
            axis.legend(fontsize=8)
        save_figure(figure, figures_dir / filename, dpi)


def draw_validation(runs: list[dict[str, Any]], selected_run: str, path: Path, dpi: int) -> None:
    figure, axis = plt.subplots(figsize=(max(8, 1.5 * len(runs)), 5), constrained_layout=True)
    values = [run["best_val_accuracy"] for run in runs]
    colors = ["#cc6b26" if run["run_id"] == selected_run else "#4c78a8" for run in runs]
    bars = axis.bar(np.arange(len(runs)), values, color=colors)
    labels = [f"{run['name']}\nbest epoch {run['best_epoch']}" for run in runs]
    axis.set_xticks(np.arange(len(runs)), labels, rotation=20, ha="right", fontsize=8)
    axis.set(ylim=(0, 1), ylabel="Validation accuracy",
             title="Validation-only model comparison (orange = selected)")
    axis.bar_label(bars, labels=[f"{value:.2%}" for value in values], padding=3)
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, path, dpi)


def draw_confusion(matrix: np.ndarray, path: Path, dpi: int, normalized: bool) -> None:
    values = matrix.astype(float)
    if normalized:
        values = np.divide(values, matrix.sum(axis=1, keepdims=True),
                           out=np.zeros_like(values), where=matrix.sum(axis=1, keepdims=True) != 0)
    figure, axis = plt.subplots(figsize=(10.3, 8.5), constrained_layout=True)
    image = axis.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    figure.colorbar(image, ax=axis, label="Fraction of true class" if normalized else "Image count", shrink=0.8)
    axis.set_xticks(np.arange(N_CLASSES), CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticks(np.arange(N_CLASSES), CLASS_NAMES)
    axis.set(xlabel="Predicted class", ylabel="True class",
             title="Test confusion matrix (row-normalized)" if normalized else "Test confusion matrix (counts)")
    threshold = (1 if normalized else values.max()) * 0.52
    for row in range(N_CLASSES):
        for column in range(N_CLASSES):
            value = values[row, column]
            axis.text(column, row, f"{value:.1%}" if normalized else str(int(value)),
                      ha="center", va="center", fontsize=8,
                      color="white" if value > threshold else "#17212b")
    save_figure(figure, path, dpi)


def draw_per_class(per_class: list[dict[str, Any]], path: Path, dpi: int) -> None:
    figure, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    x = np.arange(N_CLASSES)
    for offset, field, color in ((-0.25, "precision", "#4c78a8"),
                                 (0, "recall", "#f58518"), (0.25, "f1", "#54a24b")):
        axis.bar(x + offset, [row[field] for row in per_class], width=0.24,
                 label=field.upper() if field == "f1" else field.capitalize(), color=color)
    labels = [f"{row['class_name']}\nn={row['support']}" for row in per_class]
    axis.set_xticks(x, labels, rotation=30, ha="right")
    axis.set(ylim=(0, 1.05), ylabel="Score", title="Test metrics by true class (class accuracy = recall)")
    axis.legend(ncol=3)
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, path, dpi)


def draw_gallery(
    images: np.ndarray, true_labels: np.ndarray, predicted: np.ndarray,
    confidence: np.ndarray, indices: list[int], path: Path, dpi: int,
) -> None:
    if not indices:
        figure, axis = plt.subplots(figsize=(8, 3))
        axis.text(0.5, 0.5, "No misclassified test images", ha="center", va="center")
        axis.axis("off")
    else:
        columns = min(4, len(indices))
        rows = math.ceil(len(indices) / columns)
        figure, axes = plt.subplots(rows, columns, figsize=(3.25 * columns, 3.45 * rows), squeeze=False)
        for axis, index in zip(axes.flat, indices):
            # 使用未经归一化的原始 uint8 图片，并用最近邻插值呈现原始像素。
            axis.imshow(np.transpose(images[index], (1, 2, 0)), interpolation="nearest")
            axis.set_title(
                f"True: {CLASS_NAMES[int(true_labels[index])]}\n"
                f"Pred: {CLASS_NAMES[int(predicted[index])]} ({confidence[index]:.1%})\n"
                f"Test index: {index}", fontsize=9,
            )
            axis.axis("off")
        for axis in list(axes.flat)[len(indices):]:
            axis.axis("off")
        figure.suptitle("High-confidence test errors, represented by true class", fontsize=13)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(figure, path, dpi)


def run_self_test() -> None:
    """只在内存中验证指标与抽样，不生成任何实验结果文件。"""
    true_labels = np.repeat(np.arange(N_CLASSES), 2)
    predicted = true_labels.copy()
    predicted[1::2] = (predicted[1::2] + 1) % N_CLASSES
    probabilities = np.zeros((len(true_labels), N_CLASSES))
    probabilities[np.arange(len(true_labels)), predicted] = 0.9
    probabilities[np.arange(len(true_labels)), (predicted + 1) % N_CLASSES] += 0.1
    confidence = np.full(len(true_labels), 0.9)
    validate_predictions(true_labels, predicted, confidence, probabilities)
    matrix, per_class, summary = compute_metrics(true_labels, predicted)
    assert matrix.sum() == 20 and summary["correct"] == 10
    assert summary["test_accuracy"] == 0.5 and summary["macro_f1"] == 0.5
    assert all(row["support"] == 2 and row["precision"] == 0.5 for row in per_class)
    chosen = select_errors(true_labels, predicted, confidence, 12)
    assert len(chosen) == 10 and len(set(chosen)) == 10
    assert set(true_labels[chosen]) == set(range(N_CLASSES))
    assert all(true_labels[index] != predicted[index] for index in chosen)
    assert len(top_confusions(matrix)) == 10
    assert select_errors(true_labels, true_labels, confidence, 12) == []
    _, perfect_classes, perfect = compute_metrics(true_labels, true_labels)
    assert perfect["test_accuracy"] == 1 and perfect["macro_f1"] == 1
    assert all(row["f1"] == 1 for row in perfect_classes)
    invalid = probabilities.copy()
    invalid[0, 0] = -1
    try:
        validate_predictions(true_labels, predicted, confidence, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid probabilities were not rejected")
    print("In-memory self-test passed; no experiment artifacts were written.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("experiment3/results"))
    parser.add_argument("--data-dir", type=Path, default=Path("experiment3/data"))
    parser.add_argument("--gallery-size", type=int, default=12)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.gallery_size < 1 or args.dpi < 50:
        raise ValueError("gallery-size must be positive and dpi must be at least 50")
    results_dir = args.results_dir.resolve()
    runs = load_runs(results_dir)
    selection_path = results_dir / "selection.json"
    selection = read_json(selection_path)
    selected_id = str(selection["selected_run"])
    selected = next((run for run in runs if run["run_id"] == selected_id), None)
    if selected is None:
        raise ValueError(f"Selected run is not among completed runs: {selected_id}")
    # 选型由训练阶段写定。这里只核验验证集指标，不利用测试集更改选择。
    best_validation = max(run["best_val_accuracy"] for run in runs)
    if selected["best_val_accuracy"] + 2e-6 < best_validation:
        raise ValueError("selection.json does not select the best validation-accuracy run")
    tied_runs = [run for run in runs if abs(run["best_val_accuracy"] - best_validation) <= 2e-6]
    if selected["best_val_loss"] > min(run["best_val_loss"] for run in tied_runs) + 2e-6:
        raise ValueError("Validation-accuracy ties between runs must use the lower validation loss")
    test_images, test_labels, dataset = load_dataset(args.data_dir.resolve())
    predictions_path = results_dir / "test_predictions.csv"
    predicted, confidence, probabilities = load_predictions(predictions_path, test_labels)
    matrix, per_class, summary = compute_metrics(test_labels, predicted)
    indices = select_errors(test_labels, predicted, confidence, args.gallery_size)
    examples = [{
        "index": index,
        "true_class": CLASS_NAMES[int(test_labels[index])],
        "predicted_class": CLASS_NAMES[int(predicted[index])],
        "true_label": int(test_labels[index]),
        "predicted_label": int(predicted[index]),
        "confidence": float(confidence[index]),
        "true_class_probability": float(probabilities[index, int(test_labels[index])]),
    } for index in indices]
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    draw_curves(runs, figures_dir, args.dpi)
    draw_validation(runs, selected_id, figures_dir / "validation_comparison.png", args.dpi)
    draw_confusion(matrix, figures_dir / "confusion_matrix_counts.png", args.dpi, normalized=False)
    draw_confusion(matrix, figures_dir / "confusion_matrix_normalized.png", args.dpi, normalized=True)
    draw_per_class(per_class, figures_dir / "per_class_metrics.png", args.dpi)
    draw_gallery(test_images, test_labels, predicted, confidence, indices,
                 figures_dir / "misclassified_examples.png", args.dpi)
    with (results_dir / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    confusion_pairs = top_confusions(matrix)
    with (results_dir / "top_confusions.json").open("w", encoding="utf-8") as handle:
        json.dump(confusion_pairs, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    summary.update({
        "selected_run": selected_id,
        "selected_name": selected["name"],
        "selected_best_epoch": selected["best_epoch"],
        "selected_best_val_accuracy": selected["best_val_accuracy"],
        "selection": selection,
        "selection_basis": "Highest validation accuracy, then lower validation loss; test predictions are evaluated only after selection.",
        "selection_sha256": sha256(selection_path),
        "test_predictions_sha256": sha256(predictions_path),
        "dataset": dataset,
        "experiment_metadata": read_json(results_dir / "metadata.json") if (results_dir / "metadata.json").exists() else None,
        "runs": [{key: value for key, value in run.items() if key != "history"} for run in runs],
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_axes": {"rows": "true class", "columns": "predicted class"},
        "top_confusions": confusion_pairs,
        "error_examples": examples,
        "error_selection_strategy": "First take the highest-confidence error from each true class, then fill remaining slots with globally highest-confidence unused errors; ties use test index.",
        "error_examples_requested": args.gallery_size,
        "error_examples_count": len(examples),
        "figures": {name: f"figures/{name}.png" for name in (
            "loss_curves", "accuracy_curves", "validation_comparison",
            "confusion_matrix_counts", "confusion_matrix_normalized",
            "per_class_metrics", "misclassified_examples",
        )},
    })
    with (results_dir / "analysis.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Analyzed {len(runs)} completed runs; validation-selected run: {selected_id}")
    print(f"Test accuracy: {summary['test_accuracy']:.4%} ({summary['correct']}/{summary['total']})")
    print(f"Macro F1: {summary['macro_f1']:.6f}; figures: {figures_dir}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        sys.exit(1)
