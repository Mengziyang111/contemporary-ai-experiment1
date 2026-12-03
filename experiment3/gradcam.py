"""对已经冻结并完成独立测试的模型做 Grad-CAM 事后解释。

运行：python experiment3/gradcam.py --device auto
只做内存自检：python experiment3/gradcam.py --self-test
不训练、不重新选择模型、不修改测试预测，也不依赖 torchvision。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from analyze import CLASS_NAMES, load_predictions, read_json, sha256
from models import SmallCNN, build_model


ROOT = Path(__file__).resolve().parent
TARGET_LAYER = "blocks.2.features.5 (last block final ReLU, before SE/max-pooling)"
SELECTION_RULE = (
    "Within correct predictions and errors separately, take the highest-confidence sample "
    "and the remaining sample closest to that group's median confidence. "
    "Ties are resolved by the smallest test index. These examples are selected only after model selection."
)


def select_examples(true_labels: np.ndarray, predicted: np.ndarray,
                    confidence: np.ndarray) -> list[dict[str, Any]]:
    """确定性选两张正确和两张错误；样本不足时报错，绝不重复或补造图片。"""
    selected: list[dict[str, Any]] = []
    for is_correct, group_name in ((True, "correct"), (False, "error")):
        indices = np.flatnonzero((true_labels == predicted) == is_correct).tolist()
        if len(indices) < 2:
            raise ValueError(f"At least two {group_name} predictions are required for the four-example gallery")
        high = min(indices, key=lambda index: (-float(confidence[index]), index))
        median_confidence = float(np.median(confidence[indices]))
        middle = min((index for index in indices if index != high),
                     key=lambda index: (abs(float(confidence[index]) - median_confidence), index))
        selected.extend([
            {"index": high, "correct": is_correct, "selection_role": f"{group_name}_high_confidence"},
            {"index": middle, "correct": is_correct, "selection_role": f"{group_name}_median_confidence",
             "group_median_confidence": median_confidence},
        ])
    return selected


class GradCAM:
    """输出对目标 logit 的梯度；避免 backward-module-hook 与原模型 inplace ReLU 冲突。"""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activation: torch.Tensor | None = None
        self.gradient: torch.Tensor | None = None
        self.handle = target_layer.register_forward_hook(self._capture_activation)

    def _capture_activation(self, _module: nn.Module, _inputs: tuple,
                            output: torch.Tensor) -> None:
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError("The Grad-CAM target layer must return an NCHW tensor")
        if not output.requires_grad:
            raise ValueError("Target activation has no gradient; Grad-CAM must run with autograd enabled")
        self.activation = output.detach()
        output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        self.gradient = gradient.detach()

    def close(self) -> None:
        self.handle.remove()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def explain(self, image: torch.Tensor, target_class: int) -> dict[str, Any]:
        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError("Grad-CAM expects one image, shape [1,3,32,32]")
        if target_class < 0 or target_class >= len(CLASS_NAMES):
            raise ValueError("Invalid target class")
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activation = self.gradient = None
        # 用 FP32 计算解释，避免半精度对很小梯度的下溢；目标仍为已有测试预测类别。
        with torch.enable_grad():
            logits = self.model(image)
            if logits.shape != (1, len(CLASS_NAMES)) or not torch.isfinite(logits).all():
                raise ValueError("Invalid model logits during Grad-CAM")
            logits[0, target_class].backward()
        if self.activation is None or self.gradient is None:
            raise RuntimeError("Target layer hooks did not capture both activations and gradients")
        if self.activation.shape != self.gradient.shape:
            raise RuntimeError("Activation and gradient dimensions differ")
        activation = self.activation.float()
        gradient = self.gradient.float()
        if not torch.isfinite(activation).all() or not torch.isfinite(gradient).all():
            raise ValueError("Nonfinite Grad-CAM activations or gradients")
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        positive = (weights * activation).sum(dim=1, keepdim=True).relu()
        peak = float(positive.max().item())
        exactly_zero = peak == 0.0
        negligible = peak <= 1e-12
        # 全零或数值上微不足道的图不做强行拉伸，不制造醒目的假高亮。
        normalized = torch.zeros_like(positive) if negligible else positive / peak
        upsampled = F.interpolate(normalized, size=(32, 32), mode="bilinear", align_corners=False)
        probabilities = logits.detach().float().softmax(dim=1)[0]
        return {
            "cam_8x8": normalized[0, 0].cpu().numpy().copy(),
            "cam_32x32": upsampled[0, 0].cpu().numpy().copy(),
            "cam_grid_size": list(normalized.shape[-2:]),
            "activation_shape": list(activation.shape),
            "gradient_abs_sum": float(gradient.abs().sum().item()),
            "cam_peak_before_normalization": peak,
            "cam_all_zero": exactly_zero,
            "cam_numerically_negligible": negligible,
            "recomputed_predicted_label": int(probabilities.argmax().item()),
            "recomputed_target_probability": float(probabilities[target_class].item()),
            "target_logit": float(logits.detach()[0, target_class].item()),
        }


def draw_gallery(images: np.ndarray, examples: list[dict[str, Any]],
                 maps: list[np.ndarray]) -> plt.Figure:
    """上排原图按最近邻呈现；下排叠加真实低分辨率CAM的双线性上采样。"""
    figure, axes = plt.subplots(2, 4, figsize=(12.8, 6.9))
    for column, (example, cam) in enumerate(zip(examples, maps)):
        image = images[example["index"]].transpose(1, 2, 0)
        role = example["selection_role"].replace("_", " ")
        axes[0, column].imshow(image, interpolation="nearest")
        axes[0, column].set_title(
            f"{role.capitalize()}\nTrue: {example['true']}\n"
            f"Pred: {example['pred']} ({example['confidence']:.1%})\nIndex: {example['index']}",
            fontsize=9,
        )
        axes[1, column].imshow(image, interpolation="nearest")
        if example["cam_numerically_negligible"]:
            title = "No positive CAM (all zero)" if example["cam_all_zero"] else "CAM numerically negligible"
        else:
            axes[1, column].imshow(cam, cmap="magma", vmin=0, vmax=1,
                                   alpha=0.4, interpolation="nearest")
            title = "Grad-CAM: 8x8 -> 32x32"
        axes[1, column].set_title(title, fontsize=9)
        for row in range(2):
            axes[row, column].axis("off")
    figure.suptitle("Post-hoc Grad-CAM of the frozen validation-selected model", fontsize=13, y=0.99)
    figure.text(0.5, 0.935, "Target: the recorded predicted-class logit; original images above, overlays below",
                ha="center", fontsize=10)
    figure.text(0.5, 0.025,
                "8x8 evidence is coarse, not precise localization. Each map is normalized within its image; magnitudes are not comparable across images.",
                ha="center", fontsize=8)
    figure.subplots_adjust(left=0.025, right=0.91, bottom=0.09, top=0.78, hspace=0.30, wspace=0.12)
    color_axis = figure.add_axes((0.935, 0.14, 0.012, 0.55))
    figure.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="magma"), cax=color_axis,
                   label="Normalized positive Grad-CAM")
    return figure


def run_self_test() -> None:
    """合成输入只在内存计算和渲染，不写入真实实验目录。"""
    torch.set_num_threads(2)
    torch.manual_seed(12)
    rng = np.random.default_rng(12)
    images = rng.integers(0, 256, (6, 3, 32, 32), dtype=np.uint8)
    true_labels = np.array([0, 1, 2, 3, 4, 5])
    predicted = np.array([0, 1, 2, 4, 5, 6])
    confidence = np.array([0.75, 0.99, 0.85, 0.6, 0.95, 0.8])
    chosen = select_examples(true_labels, predicted, confidence)
    assert [row["index"] for row in chosen] == [1, 2, 4, 5]
    assert sum(row["correct"] for row in chosen) == 2
    test_examples, maps = [], []
    for attention in (False, True):
        model = SmallCNN(attention=attention).eval()
        with GradCAM(model, model.blocks[-1].features[-1]) as explainer:
            value = torch.from_numpy(images[0:1]).float() / 255
            explained = explainer.explain(value, target_class=0)
            assert explained["cam_grid_size"] == [8, 8]
            assert explained["cam_32x32"].shape == (32, 32)
            assert np.isfinite(explained["cam_32x32"]).all()
            assert explained["gradient_abs_sum"] > 0
            assert (explained["cam_32x32"] >= 0).all() and (explained["cam_32x32"] <= 1 + 1e-6).all()
            reference = (explainer.gradient.float().mean((2, 3), keepdim=True)
                         * explainer.activation.float()).sum(1, keepdim=True).relu()
            if not explained["cam_numerically_negligible"]:
                np.testing.assert_allclose(explained["cam_8x8"], (reference / reference.max())[0, 0].numpy())
            # 分类器全零会令目标logit对激活的梯度为零，应确实得到全零CAM。
            with torch.no_grad():
                model.classifier.weight.zero_()
                model.classifier.bias.zero_()
            zero = explainer.explain(value, target_class=0)
            assert zero["cam_all_zero"] and np.count_nonzero(zero["cam_32x32"]) == 0
        for source in (explained, zero):
            index = len(test_examples)
            test_examples.append({
                "index": index, "true": CLASS_NAMES[index], "pred": CLASS_NAMES[(index + 1) % 10],
                "confidence": 0.8, "selection_role": "synthetic_memory_check",
                "cam_numerically_negligible": source["cam_numerically_negligible"],
                "cam_all_zero": source["cam_all_zero"],
            })
            maps.append(source["cam_32x32"])
    figure = draw_gallery(images, test_examples, maps)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=70, bbox_inches="tight")
    assert len(buffer.getvalue()) > 1000
    plt.close(figure)
    print("CPU in-memory Grad-CAM self-test passed: 8x8 maps, finite gradients, zero-CAM handling, deterministic selection and rendering.")
    print("No model training, real test inference or experiment artifacts were produced.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.dpi < 50:
        raise ValueError("dpi must be at least 50")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose --device cpu or install a CUDA-enabled PyTorch")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    results_dir, data_dir = args.results_dir.resolve(), args.data_dir.resolve()
    selection_path = results_dir / "selection.json"
    selection = read_json(selection_path)
    if selection.get("test_used_for_selection") is True:
        raise ValueError("Grad-CAM requires a model selected without using the test set")
    selected_run = str(selection["selected_run"])
    run_dir = (results_dir / "runs" / selected_run).resolve()
    if run_dir.parent != (results_dir / "runs").resolve():
        raise ValueError("Selected run must be one directory inside results/runs")
    metadata = read_json(results_dir / "metadata.json")
    if metadata.get("class_names", CLASS_NAMES) != CLASS_NAMES:
        raise ValueError("Class names do not match the CIFAR-10 label order")
    checkpoint_path = run_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if checkpoint["epoch"] != selection["selected_epoch"] or config["seed"] != metadata["seed"]:
        raise ValueError("Checkpoint epoch or data-split seed does not match the frozen experiment")
    if not np.isclose(checkpoint["val_accuracy"], selection["validation_accuracy"], atol=2e-6, rtol=0):
        raise ValueError("Checkpoint validation accuracy does not match frozen selection")
    dataset_path = data_dir / "cifar10.npz"
    dataset_hash = sha256(dataset_path)
    recorded_hash = metadata.get("dataset", {}).get("cache_sha256")
    if recorded_hash and dataset_hash != recorded_hash:
        raise ValueError("Dataset SHA-256 does not match the frozen experiment")
    with np.load(dataset_path, allow_pickle=False) as archive:
        images, true_labels = archive["test_images"], archive["test_labels"]
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (3, 32, 32):
        raise ValueError("test_images must be uint8 [N,3,32,32]")
    if true_labels.ndim != 1 or len(images) != len(true_labels):
        raise ValueError("Test image and label arrays have inconsistent counts")
    if not np.issubdtype(true_labels.dtype, np.integer) or ((true_labels < 0) | (true_labels >= 10)).any():
        raise ValueError("Invalid CIFAR-10 test labels")
    predictions_path = results_dir / "test_predictions.csv"
    predicted, confidence, _probabilities = load_predictions(predictions_path, true_labels)
    selected_examples = select_examples(true_labels, predicted, confidence)
    mean_array = np.asarray(metadata["normalization"]["mean"], dtype=np.float32)
    std_array = np.asarray(metadata["normalization"]["std"], dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,) or not np.isfinite(mean_array).all() or not np.isfinite(std_array).all() or (std_array <= 0).any():
        raise ValueError("Normalization requires three finite means and three positive finite standard deviations")
    mean = torch.as_tensor(mean_array, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(std_array, device=device).view(1, 3, 1, 1)
    model = build_model(config).to(device=device, dtype=torch.float32).to(memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["model"])
    examples: list[dict[str, Any]] = []
    maps: list[np.ndarray] = []
    with GradCAM(model, model.blocks[-1].features[-1]) as explainer:
        for choice in selected_examples:
            index = choice["index"]
            target = int(predicted[index])
            image = torch.from_numpy(images[index:index + 1]).to(device=device, dtype=torch.float32) / 255.0
            normalized = ((image - mean) / std).contiguous(memory_format=torch.channels_last)
            explanation = explainer.explain(normalized, target)
            if explanation["cam_grid_size"] != [8, 8]:
                raise ValueError("Expected the selected SmallCNN layer to have an 8x8 activation grid")
            maps.append(explanation.pop("cam_32x32"))
            explanation["cam_8x8"] = explanation["cam_8x8"].tolist()
            record = {
                **choice, "true": CLASS_NAMES[int(true_labels[index])], "pred": CLASS_NAMES[target],
                "true_class": CLASS_NAMES[int(true_labels[index])], "predicted_class": CLASS_NAMES[target],
                "true_label": int(true_labels[index]), "predicted_label": target,
                "confidence": float(confidence[index]), "target_class": CLASS_NAMES[target],
                "target_class_index": target, "layer": TARGET_LAYER, **explanation,
            }
            record["prediction_agreement_with_archived"] = record["recomputed_predicted_label"] == target
            record["target_probability_difference_fp32_minus_archived"] = record["recomputed_target_probability"] - record["confidence"]
            examples.append(record)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure = draw_gallery(images, examples, maps)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / "gradcam_examples.png"
    temporary_figure = figures_dir / "gradcam_examples.tmp.png"
    figure.savefig(temporary_figure, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    temporary_figure.replace(output_path)
    result = {
        "selected_run": selected_run, "checkpoint_epoch": checkpoint["epoch"],
        "selection_sha256": sha256(selection_path), "checkpoint_sha256": sha256(checkpoint_path),
        "test_predictions_sha256": sha256(predictions_path), "dataset_sha256": dataset_hash,
        "device": str(device), "explanation_precision": "float32 evaluation mode",
        "archived_test_amp": bool(config.get("amp", False)),
        "selection_rule": SELECTION_RULE, "sample_count": len(examples),
        "method": "Grad-CAM: spatially average the target-logit gradient for each activation channel; channel-weighted sum; ReLU; divide by the positive maximum within each image.",
        "layer": TARGET_LAYER, "cam_grid_size": [8, 8],
        "upsampling": {"size": [32, 32], "mode": "bilinear", "align_corners": False},
        "overlay": {"colormap": "magma", "alpha": 0.4, "original_interpolation": "nearest"},
        "zero_cam_policy": "A zero or numerically negligible CAM is recorded and displayed without a heat overlay; no synthetic highlighting is substituted.",
        "target": "The class recorded as predicted in test_predictions.csv, explained via its pre-softmax logit.",
        "interpretation_limit": "Coarse 8x8 class-specific evidence, not precise object localization or a causal proof; per-image normalization prevents cross-image magnitude comparison.",
        "post_hoc_only": True, "changes_model_selection": False,
        "samples": examples, "figure": "figures/gradcam_examples.png",
    }
    temporary_json = results_dir / "gradcam.json.tmp"
    temporary_json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary_json.replace(results_dir / "gradcam.json")
    print(f"Saved four post-hoc Grad-CAM examples for frozen model {selected_run}: {output_path}")
    disagreements = [record["index"] for record in examples if not record["prediction_agreement_with_archived"]]
    if disagreements:
        print(f"FP32 explanation predictions differ from archived inference at indices {disagreements}; targets remain the archived predicted classes.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"Grad-CAM failed: {error}", file=sys.stderr)
        sys.exit(1)
