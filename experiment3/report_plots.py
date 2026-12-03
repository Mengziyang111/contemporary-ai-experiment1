"""Draw compact, readable report figures from archived real experiment results.

This script never trains or loads a model, edits a prediction, or overwrites the
full-size analysis figures.  Grad-CAM uses the already saved 8x8 maps only.

    python experiment3/report_plots.py --results-dir experiment3/results \
        --data-dir experiment3/data

Use --self-test for numerical checks entirely in memory, without making figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from analyze import (
    CLASS_NAMES,
    compute_metrics,
    load_dataset,
    load_predictions,
    load_runs,
    read_json,
    sha256,
)


ROOT = Path(__file__).resolve().parent
RUN_IDS = ("A_baseline", "B_augmentation", "C_cosine", "D_se_attention")
COLORS = ("#1b5e9a", "#c77812", "#268044", "#ad3b55")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    })


def save_figure(figure: plt.Figure, destination: Path, dpi: int) -> dict[str, Any]:
    """Preserve exact physical dimensions; subplot margins account for text."""
    temporary = destination.with_name(destination.stem + ".tmp.png")
    figure.savefig(temporary, dpi=dpi, facecolor="white")
    dimensions = figure.get_size_inches().tolist()
    plt.close(figure)
    temporary.replace(destination)
    return {"file": destination.name, "size_inches": dimensions, "dpi": dpi}


def draw_curves(runs: list[dict[str, Any]], metric: str) -> plt.Figure:
    require(metric in ("loss", "accuracy"), "Unknown curve metric")
    figure, axes = plt.subplots(1, 2, figsize=(8.5, 3.5))
    for axis, split, title in zip(axes, ("train", "val"), ("Training", "Validation")):
        for index, (run, color) in enumerate(zip(runs, COLORS)):
            history = run["history"]
            values = history[f"{split}_{metric}"]
            if metric == "accuracy":
                values = 100 * values
            axis.plot(history["epoch"], values, label=chr(65 + index), color=color, linewidth=1.55)
            if split == "val":
                best_index = int(np.flatnonzero(history["epoch"] == run["best_epoch"])[0])
                axis.scatter(history["epoch"][best_index], values[best_index], color=color,
                             s=29, edgecolors="white", linewidths=0.5, zorder=4)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Accuracy (%)" if metric == "accuracy" else "Cross-entropy")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        axis.grid(alpha=0.18, linewidth=0.65)
        axis.legend(ncol=2, frameon=False, loc="lower right" if metric == "accuracy" else "upper right")
        axis.set_ylim(bottom=0)
        if metric == "accuracy":
            axis.set_ylim(top=100)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.89, wspace=0.29)
    return figure


def draw_confusion(matrix: np.ndarray) -> plt.Figure:
    require(matrix.shape == (10, 10), "CIFAR-10 confusion matrix must be 10x10")
    figure, axis = plt.subplots(figsize=(6.6, 5.2))
    visual = axis.imshow(matrix, cmap="Blues", vmin=0, interpolation="nearest")
    axis.set_xticks(np.arange(10), CLASS_NAMES, rotation=35, ha="right", fontsize=9)
    axis.set_yticks(np.arange(10), CLASS_NAMES, fontsize=9)
    axis.set_xlabel("Predicted class", fontsize=11)
    axis.set_ylabel("True class", fontsize=11)
    threshold = float(matrix.max()) * 0.5
    for row in range(10):
        for column in range(10):
            value = int(matrix[row, column])
            axis.text(column, row, str(value), fontsize=10, ha="center", va="center",
                      color="white" if value > threshold else "#202020")
    colorbar = figure.colorbar(visual, ax=axis, fraction=0.043, pad=0.035)
    colorbar.ax.tick_params(labelsize=9)
    figure.subplots_adjust(left=0.17, right=0.94, bottom=0.20, top=0.98)
    return figure


def draw_comparison(runs: list[dict[str, Any]], selected_run: str) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(8.5, 2.6))
    values = [100 * float(run["best_val_accuracy"]) for run in runs]
    bars = axis.bar(list("ABCD"), values,
                    color=["#c77812" if run["run_id"] == selected_run else "#4c78a8" for run in runs],
                    width=0.58)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.2f}%",
                  ha="center", va="bottom", fontsize=11)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Validation accuracy (%)", fontsize=11)
    axis.set_title("Best validation accuracy (orange: selected)", fontsize=12)
    axis.tick_params(labelsize=11)
    axis.grid(axis="y", alpha=0.16)
    axis.set_axisbelow(True)
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.13, top=0.84)
    return figure


def rgb_image(images: np.ndarray, index: int) -> np.ndarray:
    require(0 <= index < len(images), f"Test index out of range: {index}")
    return images[index].transpose(1, 2, 0)


def class_id(value: Any) -> int:
    if isinstance(value, str) and value in CLASS_NAMES:
        return CLASS_NAMES.index(value)
    result = int(value)
    require(0 <= result < 10, f"Unknown class: {value}")
    return result


def draw_errors(images: np.ndarray, true: np.ndarray, predicted: np.ndarray,
                confidence: np.ndarray, examples: list[dict[str, Any]]) -> tuple[plt.Figure, list[int]]:
    require(len(examples) >= 4, "At least four real error examples are required")
    chosen = examples[:4]
    figure, axes = plt.subplots(1, 4, figsize=(8.5, 2.1))
    indices = []
    for axis, example in zip(axes, chosen):
        index = int(example["index"])
        require(index not in indices, "The compact error examples must not repeat")
        require(0 <= index < len(true), "Error example index is outside the dataset")
        require(true[index] != predicted[index], f"Index {index} is not an error")
        require(class_id(example["true_class"]) == int(true[index]), "Error true class disagrees with dataset")
        require(class_id(example["predicted_class"]) == int(predicted[index]), "Error prediction disagrees with archived CSV")
        require(np.isclose(float(example["confidence"]), confidence[index], atol=2e-5), "Error confidence disagrees with archived CSV")
        indices.append(index)
        axis.imshow(rgb_image(images, index), interpolation="nearest")
        axis.set_title(f"#{index}  true: {CLASS_NAMES[true[index]]}\npred: {CLASS_NAMES[predicted[index]]} | {confidence[index]:.1%}", fontsize=10, pad=5)
        axis.axis("off")
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.76, wspace=0.13)
    return figure, indices


def resize_bilinear_half_pixel(array: np.ndarray, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    """NumPy equivalent of bilinear align_corners=False, with edge clamping."""
    array = np.asarray(array, dtype=np.float64)
    require(array.ndim == 2 and bool(np.isfinite(array).all()), "CAM must be a finite 2D array")
    height, width = array.shape
    output_height, output_width = size
    require(min(height, width, output_height, output_width) > 0, "Invalid CAM dimensions")
    y = np.clip((np.arange(output_height) + 0.5) * height / output_height - 0.5, 0, height - 1)
    x = np.clip((np.arange(output_width) + 0.5) * width / output_width - 0.5, 0, width - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, height - 1), np.minimum(x0 + 1, width - 1)
    wy, wx = (y - y0)[:, None], (x - x0)[None, :]
    return ((1 - wy) * ((1 - wx) * array[y0[:, None], x0[None, :]] + wx * array[y0[:, None], x1[None, :]])
            + wy * ((1 - wx) * array[y1[:, None], x0[None, :]] + wx * array[y1[:, None], x1[None, :]]))


def draw_gradcam(images: np.ndarray, true: np.ndarray, predicted: np.ndarray,
                 confidence: np.ndarray, records: dict[str, Any]) -> tuple[plt.Figure, list[int]]:
    samples = records.get("samples")
    require(isinstance(samples, list), "gradcam.json is missing samples")
    chosen = []
    for is_correct in (True, False):
        candidates = [sample for sample in samples if bool(sample.get("correct")) == is_correct]
        require(bool(candidates), "Grad-CAM needs one saved correct example and one saved error")
        chosen.append(candidates[0])
    figure, axes = plt.subplots(1, 4, figsize=(8.5, 2.1))
    indices = []
    for offset, sample in enumerate(chosen):
        index = int(sample["index"])
        require(0 <= index < len(true), "Grad-CAM index is outside dataset")
        require(bool(sample["correct"]) == bool(true[index] == predicted[index]), "Grad-CAM correctness disagrees with archived predictions")
        require(class_id(sample.get("true_class", sample.get("true"))) == int(true[index]), "Grad-CAM true class mismatch")
        require(class_id(sample.get("predicted_class", sample.get("pred"))) == int(predicted[index]), "Grad-CAM prediction mismatch")
        require(class_id(sample["target_class"]) == int(predicted[index]), "Grad-CAM must explain the archived predicted class")
        require(np.isclose(float(sample["confidence"]), confidence[index], atol=2e-5), "Grad-CAM confidence mismatch")
        cam = np.asarray(sample["cam_8x8"], dtype=np.float64)
        require(cam.shape == (8, 8) and bool(np.isfinite(cam).all()), "Expected a saved finite 8x8 CAM")
        require(float(cam.min()) >= 0 and float(cam.max()) <= 1 + 1e-6, "Saved CAM is outside [0,1]")
        image = rgb_image(images, index)
        indices.append(index)
        original_axis, overlay_axis = axes[offset * 2:offset * 2 + 2]
        original_axis.imshow(image, interpolation="nearest")
        state = "Correct" if true[index] == predicted[index] else "Error"
        original_axis.set_title(f"{state} #{index}\n{CLASS_NAMES[true[index]]} / {CLASS_NAMES[predicted[index]]} ({confidence[index]:.1%})", fontsize=10, pad=5)
        overlay_axis.imshow(image, interpolation="nearest")
        no_positive = bool(sample.get("cam_all_zero")) or float(cam.max()) == 0
        negligible = bool(sample.get("cam_numerically_negligible"))
        if no_positive or negligible:
            label = "No positive CAM" if no_positive else "Negligible CAM"
        else:
            upsampled = resize_bilinear_half_pixel(cam)
            overlay_axis.imshow(upsampled, cmap="magma", vmin=0, vmax=1,
                                alpha=0.4, interpolation="nearest")
            label = "Grad-CAM (8x8)"
        overlay_axis.set_title(f"#{index} predicted logit\n{label}", fontsize=10, pad=5)
        original_axis.axis("off")
        overlay_axis.axis("off")
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.76, wspace=0.13)
    return figure, indices


def self_test() -> None:
    """Numerical checks only; no result files or images are saved."""
    constant = np.full((8, 8), 0.35)
    np.testing.assert_allclose(resize_bilinear_half_pixel(constant), 0.35)
    np.testing.assert_array_equal(resize_bilinear_half_pixel(np.zeros((8, 8))), 0)
    gradient = np.arange(64, dtype=float).reshape(8, 8) / 63
    output = resize_bilinear_half_pixel(gradient)
    require(output.shape == (32, 32), "Resize self-test shape failed")
    require(0 <= output.min() <= output.max() <= 1, "Resize self-test range failed")
    np.testing.assert_allclose([output[0, 0], output[-1, -1]], [0, 1])
    print("Numerical self-test passed; no experiment figures were created.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Generate compact figures for the five-page report")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(args.dpi >= 150, "Report figure DPI must be at least 150")
    results_dir, data_dir = args.results_dir.resolve(), args.data_dir.resolve()
    analysis_path = results_dir / "analysis.json"
    analysis = read_json(analysis_path)
    require(analysis.get("class_names") == CLASS_NAMES, "analysis class order differs from CIFAR-10")
    selection_path = results_dir / "selection.json"
    selection = read_json(selection_path)
    require(analysis.get("selected_run") == selection.get("selected_run"), "analysis and selection disagree")
    runs = load_runs(results_dir)
    by_id = {run["run_id"]: run for run in runs}
    require(set(RUN_IDS).issubset(by_id), "All four runs must be complete before report plots")
    runs = [by_id[run_id] for run_id in RUN_IDS]
    images, true, dataset = load_dataset(data_dir)
    predictions_path = results_dir / "test_predictions.csv"
    predicted, confidence, _ = load_predictions(predictions_path, true)
    matrix, _, measured = compute_metrics(true, predicted)
    require(measured["correct"] == analysis.get("correct") and measured["total"] == analysis.get("total"), "analysis counts disagree with archived predictions")
    require(np.isclose(measured["test_accuracy"], analysis.get("test_accuracy"), atol=1e-8), "analysis accuracy disagrees with archived predictions")
    if "confusion_matrix" in analysis:
        require(np.array_equal(matrix, analysis["confusion_matrix"]), "analysis confusion matrix disagrees with archived predictions")
    examples = analysis.get("error_examples")
    require(isinstance(examples, list), "analysis is missing the real error gallery")
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    setup_style()
    generated = []
    generated.append(save_figure(draw_comparison(runs, selection["selected_run"]),
                                 figures_dir / "report_validation_comparison.png", args.dpi))
    for metric in ("loss", "accuracy"):
        generated.append(save_figure(draw_curves(runs, metric), figures_dir / f"report_{metric}_curves.png", args.dpi))
    generated.append(save_figure(draw_confusion(matrix), figures_dir / "report_confusion_matrix.png", args.dpi))
    gallery, error_indices = draw_errors(images, true, predicted, confidence, examples)
    generated.append(save_figure(gallery, figures_dir / "report_error_examples.png", args.dpi))
    cam_indices = []
    gradcam_path = results_dir / "gradcam.json"
    if gradcam_path.is_file():
        gradcam = read_json(gradcam_path)
        require(gradcam.get("selected_run") == selection["selected_run"], "Grad-CAM model differs from selected model")
        if gradcam.get("test_predictions_sha256"):
            require(gradcam["test_predictions_sha256"] == sha256(predictions_path), "Grad-CAM prediction hash mismatch")
        if gradcam.get("dataset_sha256"):
            require(gradcam["dataset_sha256"] == sha256(data_dir / "cifar10.npz"), "Grad-CAM dataset hash mismatch")
        figure, cam_indices = draw_gradcam(images, true, predicted, confidence, gradcam)
        generated.append(save_figure(figure, figures_dir / "report_gradcam_examples.png", args.dpi))
    manifest = {
        "selected_run": selection["selected_run"],
        "analysis_sha256": sha256(analysis_path),
        "selection_sha256": sha256(selection_path),
        "test_predictions_sha256": sha256(predictions_path),
        "generated": generated,
        "curves": {"smoothing": False, "run_labels": dict(zip("ABCD", RUN_IDS)),
                   "validation_markers": "checkpoint with highest validation accuracy, then lowest validation loss"},
        "error_indices": error_indices,
        "error_selection": "analysis.error_examples[:4], unchanged archived order",
        "gradcam_indices": cam_indices,
        "gradcam_selection": "first archived correct sample and first archived error; no new model evaluation",
        "gradcam_upsampling": "bilinear half-pixel coordinates, edge clamping, equivalent to align_corners=False",
        "full_figures": "The full-size analysis and four-example Grad-CAM figures are preserved unchanged.",
        "dataset": dataset,
    }
    (results_dir / "report_plots_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"generated": [item["file"] for item in generated], "error_indices": error_indices, "gradcam_indices": cam_indices}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Compact report plots failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
