"""Build a Chinese PDF and editable HTML report from completed experiment results.

No experiment result is synthesized here.  All reported measurements are read
from result files, checked for consistency, and formatted by the same content
model for PDF and HTML.  Example:

    python experiment3/build_report.py --results-dir experiment3/results \
        --output-dir output/experiment3

The PDF requires reportlab and a Chinese TrueType font.  Microsoft YaHei,
SimHei, and SimSun are detected on Windows; --font can select another font.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
RUN_IDS = ("A_baseline", "B_augmentation", "C_cosine", "D_se_attention")
RUN_LABELS = {
    "A_baseline": "A 基线",
    "B_augmentation": "B 数据增强",
    "C_cosine": "C 余弦调度",
    "D_se_attention": "D SE 注意力",
}
FONT_NAME = "ReportChinese"
FONT_BOLD = "ReportChineseBold"
REPOSITORY_URL = "https://github.com/Mengziyang111/contemporary-ai-experiment1"


class ReportInputError(ValueError):
    """An input is absent or cannot support the claimed report result."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReportInputError(message)


def read_json(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"缺少结果文件：{path}")
    with path.open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    require(isinstance(value, dict), f"JSON 顶层必须为对象：{path}")
    return value


def needed(data: dict[str, Any], key: str, source: str) -> Any:
    require(key in data and data[key] is not None, f"{source} 缺少字段 {key}")
    return data[key]


def number(value: Any, label: str) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ReportInputError(f"{label} 必须为数值，实际为 {value!r}") from exc
    require(math.isfinite(result), f"{label} 不是有限数值")
    return result


def integer(value: Any, label: str) -> int:
    result = number(value, label)
    require(result == int(result), f"{label} 必须为整数")
    return int(result)


def fraction(value: Any, label: str) -> float:
    result = number(value, label)
    # Both machine-readable fractions and percent-valued exports are accepted.
    if 1 < result <= 100:
        result /= 100
    require(0 <= result <= 1, f"{label} 必须在 [0,1] 或 [0,100] 范围")
    return result


def pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def pp(value: float) -> str:
    return f"{value * 100:+.2f} 个百分点"


def elapsed(seconds: float) -> str:
    return f"{seconds / 60:.1f} 分钟" if seconds < 3600 else f"{seconds / 3600:.2f} 小时"


def printable(value: Any) -> str:
    if value is None:
        return "未记录"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def path_value(data: dict[str, Any], path: str) -> Any:
    value: Any = data
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def pick(data: dict[str, Any], *paths: str, default: Any = None) -> Any:
    for path in paths:
        value = path_value(data, path)
        if value is not None:
            return value
    return default


def flatten(data: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                yield from flatten(value, name)
            else:
                yield name, value


def compact_json(value: Any, limit: int = 180) -> str:
    result = printable(value)
    return result if len(result) <= limit else result[: limit - 1] + "…"


@dataclass
class Run:
    run_id: str
    name: str
    best_epoch: int
    val_accuracy: float
    val_loss: float
    parameters: int
    training_seconds: float
    config: dict[str, Any]
    history: list[dict[str, float]]

    @property
    def label(self) -> str:
        return RUN_LABELS.get(self.run_id, self.name)

    @property
    def epochs(self) -> int:
        return int(self.history[-1]["epoch"])


@dataclass
class Results:
    directory: Path
    runs: list[Run]
    selected: Run
    analysis: dict[str, Any]
    metadata: dict[str, Any]
    class_rows: list[dict[str, Any]]
    class_names: list[str]
    figures: dict[str, Path]
    selection: dict[str, Any]
    error_observations: dict[str, Any] = field(default_factory=dict)

    @property
    def test_accuracy(self) -> float:
        return self.analysis["test_accuracy"]

    @property
    def macro_f1(self) -> float:
        return self.analysis["macro_f1"]


def load_run(directory: Path, run_id: str) -> Run:
    source = directory / "runs" / run_id
    data = read_json(source / "metrics.json")
    require(data.get("run_id") == run_id, f"{source} 的 run_id 与目录不一致")
    config = needed(data, "config", str(source))
    require(isinstance(config, dict), f"{source} 的 config 必须为对象")
    history_path = source / "history.csv"
    require(history_path.is_file(), f"缺少学习曲线数据：{history_path}")
    fields = ("epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "epoch_seconds")
    with history_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(set(fields).issubset(reader.fieldnames or []), f"{history_path} 缺少列 {fields}")
        history = []
        for row in reader:
            item = {key: number(row[key], f"{history_path}:{key}") for key in fields}
            for key in ("train_accuracy", "val_accuracy"):
                item[key] = fraction(item[key], key)
            history.append(item)
    require(bool(history), f"{history_path} 没有训练记录")
    require([r["epoch"] for r in history] == list(range(1, len(history) + 1)), f"{history_path} 的 epoch 必须从 1 连续递增")
    best_epoch = integer(needed(data, "best_epoch", str(source)), "best_epoch")
    require(1 <= best_epoch <= len(history), f"{source} 的 best_epoch 不在训练记录中")
    val_accuracy = fraction(needed(data, "best_val_accuracy", str(source)), "best_val_accuracy")
    val_loss = number(needed(data, "best_val_loss", str(source)), "best_val_loss")
    best_row = history[best_epoch - 1]
    require(abs(best_row["val_accuracy"] - val_accuracy) < 1e-5, f"{source} 最佳验证准确率与 history 不一致")
    require(abs(best_row["val_loss"] - val_loss) < 1e-4, f"{source} 最佳验证损失与 history 不一致")
    best_from_history = min(history, key=lambda row: (-row["val_accuracy"], row["val_loss"]))
    require(best_epoch == int(best_from_history["epoch"]), f"{source} 未按验证 accuracy 优先、loss 破平局选择检查点")
    parameters = integer(needed(data, "parameters", str(source)), "parameters")
    training_seconds = number(needed(data, "training_seconds", str(source)), "training_seconds")
    require(parameters > 0 and training_seconds > 0, f"{source} 参数量、训练耗时必须为正")
    return Run(run_id, str(data.get("name", run_id)), best_epoch, val_accuracy, val_loss, parameters, training_seconds, config, history)


def class_label(value: Any, names: list[str]) -> str:
    if isinstance(value, (int, float)) or (isinstance(value, str) and value.isdigit()):
        index = integer(value, "类别编号")
        require(0 <= index < len(names), f"类别编号越界：{index}")
        return names[index]
    label = str(value)
    require(label in names, f"未知类别：{label}")
    return label


def locate_figure(directory: Path, role: str, candidates: tuple[str, ...], mandatory: bool = True) -> Path | None:
    for name in candidates:
        path = directory / "figures" / name
        if path.is_file():
            require(path.stat().st_size > 0, f"图表为空：{path}")
            return path
    require(not mandatory, f"缺少 {role} 图：{directory / 'figures'}，候选文件名 {candidates}")
    return None


def load_results(directory: Path) -> Results:
    require(directory.is_dir(), f"结果目录不存在：{directory}")
    runs = [load_run(directory, run_id) for run_id in RUN_IDS]
    shared_keys = ("epochs", "batch_size", "seed", "optimizer", "learning_rate", "weight_decay", "dropout", "channels")
    for key in shared_keys:
        values = [needed(run.config, key, f"{run.run_id}/config") for run in runs]
        require(all(value == values[0] for value in values), f"四组对照的 {key} 不一致，不能按当前受控实验方案描述")
    for run, augmentation, scheduler, attention in zip(runs, (False, True, True, True), ("constant", "constant", "cosine", "cosine"), (False, False, False, True)):
        require(run.config.get("augmentation") == augmentation, f"{run.run_id} 的增强设置与实验设计不符")
        require(run.config.get("scheduler") == scheduler, f"{run.run_id} 的学习率方案与实验设计不符")
        require(run.config.get("attention") == attention, f"{run.run_id} 的注意力设置与实验设计不符")
    selection = read_json(directory / "selection.json")
    selected_id = needed(selection, "selected_run", "selection.json")
    if isinstance(selected_id, dict):
        selected_id = selected_id.get("run_id")
    matches = [run for run in runs if run.run_id == selected_id]
    require(len(matches) == 1, "selection.json 的 selected_run 不是本实验的四个运行之一")
    selected = matches[0]
    expected = min(runs, key=lambda run: (-run.val_accuracy, run.val_loss))
    require(selected.run_id == expected.run_id, "selected_run 不符合验证 accuracy 优先、loss 破平局的规则")
    analysis = read_json(directory / "analysis.json")
    metadata = read_json(directory / "metadata.json")
    require(pick(metadata, "split.train") == 45000 and pick(metadata, "split.validation") == 5000 and pick(metadata, "split.test") == 10000, "metadata.json 未确认 45000/5000/10000 的数据划分")
    require(pick(metadata, "split.disjoint") is True, "metadata.json 未确认数据子集互不重叠")
    require(isinstance(pick(metadata, "normalization.mean"), list) and isinstance(pick(metadata, "normalization.std"), list), "metadata.json 缺少训练标准化统计量")
    names = needed(analysis, "class_names", "analysis.json")
    require(isinstance(names, list) and len(names) == 10 and len(set(names)) == 10, "class_names 必须为十个不同类别")
    names = [str(name) for name in names]
    for key in ("test_accuracy", "macro_f1"):
        analysis[key] = fraction(needed(analysis, key, "analysis.json"), key)
    for key in ("total", "correct"):
        analysis[key] = integer(needed(analysis, key, "analysis.json"), key)
    require(analysis["total"] == 10000, "最终评估必须覆盖 CIFAR-10 官方 10,000 张测试图片")
    require(0 <= analysis["correct"] <= analysis["total"], "correct 必须在 [0,total] 范围")
    require(abs(analysis["correct"] / analysis["total"] - analysis["test_accuracy"]) < 1e-5, "测试准确率与 correct/total 不一致")
    analyzed_run = pick(analysis, "selected_run", "run_id")
    if analyzed_run is not None:
        require(analyzed_run == selected.run_id, "analysis.json 与 selection.json 的模型不一致")
    for key in ("top_confusions", "error_examples"):
        require(isinstance(needed(analysis, key, "analysis.json"), list), f"{key} 必须为数组")
    for item in analysis["top_confusions"]:
        require(isinstance(item, dict), "top_confusions 每项必须为对象")
        item["true_class"] = class_label(needed(item, "true_class", "top_confusions"), names)
        item["predicted_class"] = class_label(needed(item, "predicted_class", "top_confusions"), names)
        item["count"] = integer(needed(item, "count", "top_confusions"), "混淆次数")
        require(item["true_class"] != item["predicted_class"] and item["count"] > 0, "混淆项必须为非对角、正计数")
    for item in analysis["error_examples"]:
        require(isinstance(item, dict), "error_examples 每项必须为对象")
        item["index"] = integer(pick(item, "index", "test_index"), "误分类测试索引")
        require(0 <= item["index"] < analysis["total"], "误分类索引超出测试集")
        item["true_class"] = class_label(needed(item, "true_class", "error_examples"), names)
        item["predicted_class"] = class_label(needed(item, "predicted_class", "error_examples"), names)
        item["confidence"] = fraction(needed(item, "confidence", "error_examples"), "错误预测置信度")
        require(item["true_class"] != item["predicted_class"], "error_examples 中存在正确预测")
    if analysis["correct"] < analysis["total"]:
        require(bool(analysis["top_confusions"]) and bool(analysis["error_examples"]), "存在测试错误却缺少混淆项或真实错误样例")
    csv_path = directory / "per_class_metrics.csv"
    require(csv_path.is_file(), f"缺少逐类指标：{csv_path}")
    fields = ("class_name", "support", "correct", "accuracy", "precision", "recall", "f1")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(set(fields).issubset(reader.fieldnames or []), f"{csv_path} 缺少列 {fields}")
        rows = []
        for row in reader:
            item: dict[str, Any] = {"class_name": class_label(row["class_name"], names)}
            for key in ("support", "correct"):
                item[key] = integer(row[key], key)
            for key in ("accuracy", "precision", "recall", "f1"):
                item[key] = fraction(row[key], key)
            require(item["support"] > 0 and 0 <= item["correct"] <= item["support"], "逐类样本数无效")
            require(item["support"] == 1000, "CIFAR-10 官方测试集每类应有 1000 张")
            require(abs(item["correct"] / item["support"] - item["accuracy"]) < 1e-5, "逐类 accuracy 与 correct/support 不一致")
            require(abs(item["accuracy"] - item["recall"]) < 1e-5, "本报告的逐类准确率必须等于该类别 recall")
            rows.append(item)
    require(len(rows) == 10 and {row["class_name"] for row in rows} == set(names), "逐类指标必须覆盖十个类别且不能重复")
    rows.sort(key=lambda row: names.index(row["class_name"]))
    require(sum(row["support"] for row in rows) == analysis["total"], "逐类 support 之和与测试集不一致")
    require(sum(row["correct"] for row in rows) == analysis["correct"], "逐类 correct 之和与总体不一致")
    require(abs(sum(row["f1"] for row in rows) / len(rows) - analysis["macro_f1"]) < 1e-4, "macro_f1 与逐类 F1 均值不一致")
    figure_specs = {
        "loss": (("report_loss_curves.png", "loss_curves.png"), True),
        "accuracy": (("report_accuracy_curves.png", "accuracy_curves.png"), True),
        "comparison": (("report_validation_comparison.png", "validation_comparison.png", "comparison.png"), True),
        "confusion_counts": (("report_confusion_matrix.png", "confusion_matrix_counts.png", "confusion_matrix.png"), True),
        "confusion_normalized": (("confusion_matrix_normalized.png",), False),
        "per_class": (("per_class_metrics.png", "per_class_accuracy.png"), True),
        "errors": (("report_error_examples.png", "misclassified_examples.png"), True),
        "gradcam": (("report_gradcam_examples.png", "gradcam_examples.png", "grad_cam_examples.png", "gradcam.png"), False),
    }
    figures = {}
    for role, (candidates, mandatory) in figure_specs.items():
        figure = locate_figure(directory, role, candidates, mandatory)
        if figure is not None:
            figures[role] = figure
    observation_path = directory / "error_observations.json"
    observations = read_json(observation_path) if observation_path.is_file() else {}
    if observations:
        require(isinstance(needed(observations, "summary", str(observation_path)), str), "error_observations.summary 必须为字符串")
        require(isinstance(needed(observations, "observations", str(observation_path)), list), "error_observations.observations 必须为数组")
        for item in observations["observations"]:
            require(isinstance(item, dict), "每条错误观察必须为对象")
            index = integer(needed(item, "index", "错误观察"), "错误观察索引")
            require(0 <= index < analysis["total"], "错误观察索引超出测试集")
            require(isinstance(needed(item, "description", "错误观察"), str), "错误观察 description 必须为字符串")
    return Results(directory, runs, selected, analysis, metadata, rows, names, figures, selection, observations)


@dataclass
class Block:
    kind: str
    text: str = ""
    rows: list[list[str]] = field(default_factory=list)
    widths: list[float] | None = None
    figures: list[tuple[str, str]] = field(default_factory=list)
    max_height: float = 200


@dataclass
class Page:
    title: str
    subtitle: str = ""
    blocks: list[Block] = field(default_factory=list)
    repository_url: str = ""

    def paragraph(self, text: str) -> None:
        self.blocks.append(Block("paragraph", text))

    def heading(self, text: str) -> None:
        self.blocks.append(Block("heading", text))

    def table(self, rows: list[list[Any]], widths: list[float] | None = None) -> None:
        self.blocks.append(Block("table", rows=[[printable(cell) for cell in row] for row in rows], widths=widths))

    def figure(self, role: str, caption: str, max_height: float = 200) -> None:
        self.blocks.append(Block("figure", figures=[(role, caption)], max_height=max_height))

    def figure_pair(self, items: list[tuple[str, str]], max_height: float = 230) -> None:
        self.blocks.append(Block("figure", figures=items, max_height=max_height))


def describe_config(run: Run, field_name: str) -> str:
    aliases = {
        "epochs": ("epochs", "num_epochs", "training.epochs"),
        "batch": ("batch_size", "training.batch_size"),
        "lr": ("lr", "learning_rate", "optimizer.lr", "training.lr"),
        "wd": ("weight_decay", "optimizer.weight_decay", "training.weight_decay"),
        "seed": ("seed", "random_seed", "training.seed"),
        "optimizer": ("optimizer.name", "optimizer", "training.optimizer"),
        "dropout": ("dropout", "dropout_rate", "model.dropout"),
        "augmentation": ("augmentation", "augment", "use_augmentation", "data.augmentation"),
        "scheduler": ("scheduler.name", "scheduler", "lr_schedule", "training.scheduler"),
        "device": ("device", "training.device"),
    }
    return printable(pick(run.config, *aliases[field_name]))


def metadata_rows(metadata: dict[str, Any]) -> list[list[str]]:
    queries = [
        ("运行设备", ("environment.gpu", "gpu", "environment.device", "device", "hardware.device")),
        ("Python", ("environment.python", "environment.python_version", "python_version", "python")),
        ("PyTorch", ("environment.torch", "environment.pytorch", "environment.torch_version", "torch_version", "pytorch_version", "torch")),
        ("CUDA", ("environment.cuda", "environment.cuda_version", "cuda_version", "cuda", "cuda_runtime")),
        ("划分随机种子", ("split.seed", "split_seed", "data.split_seed", "seed")),
        ("标准化均值", ("normalization.mean", "data.normalization.mean", "mean", "normalize_mean")),
        ("标准化标准差", ("normalization.std", "data.normalization.std", "std", "normalize_std")),
    ]
    rows = [["项目", "结果文件中的记录"]]
    for label, paths in queries:
        value = pick(metadata, *paths)
        if value is not None:
            if label == "Python":
                value = str(value).split()[0]
            rows.append([label, compact_json(value, 120)])
    # Unknown metadata schemas still remain fully accessible in the HTML appendix.
    return rows


def build_pages(results: Results, author: str, student_id: str, report_date: str) -> list[Page]:
    """Exactly five report pages; full logs remain in the submitted code package."""
    a, b, c, d = results.runs
    selected = results.selected
    total, correct = results.analysis["total"], results.analysis["correct"]
    top = sorted(results.analysis["top_confusions"], key=lambda item: -item["count"])
    samples = results.analysis["error_examples"]
    ranked = sorted(results.class_rows, key=lambda row: (-row["accuracy"], row["class_name"]))
    most, least = ranked[0], ranked[-1]
    pages: list[Page] = []

    page = Page("CIFAR-10 图像分类实验报告", f"作业三　|　{author}　{student_id}　|　{report_date}", repository_url=REPOSITORY_URL)
    page.paragraph(
        "本实验从自建 CNN 出发，以 A→B→C→D 三个局部对照检验数据增强、余弦学习率和 SE 通道注意力。"
        f"仅依据验证集选出 {selected.label}，最佳检查点为第 {selected.best_epoch} 轮。"
        f"最终测试准确率 {pct(results.test_accuracy)}，宏平均 F1 为 {results.macro_f1:.4f}。"
        "所有数字均来自保存的训练及测试结果，不预设改进必然有效。"
    )
    page.heading("1. 数据与评估隔离")
    page.table([
        ["子集", "图片数 / 每类", "用途"],
        ["官方训练集分层抽取", "45,000 / 4,500", "更新权重；仅本子集用于训练增强和统计量估计"],
        ["独立验证集", "5,000 / 500", "选择超参数、最佳轮次与最终方案"],
        ["官方测试集", "10,000 / 1,000", "方案冻结后仅评估选中模型"],
    ], [0.25, 0.24, 0.51])
    norm_mean = pick(results.metadata, "normalization.mean", "data.normalization.mean")
    norm_std = pick(results.metadata, "normalization.std", "data.normalization.std")
    normalization = (
        f"训练子集统计 mean={printable([round(float(x), 4) for x in norm_mean])}，std={printable([round(float(x), 4) for x in norm_std])}。"
        if isinstance(norm_mean, list) and isinstance(norm_std, list) else
        "标准化统计量及来源记录在 metadata.json。"
    )
    page.paragraph(
        "图像为32×32 RGB，共十类；全部对照复用同一分层索引。验证和测试使用确定性变换，不做随机裁剪与翻转。"
        + normalization + "运行内和运行间均按验证 accuracy 最高选型，平手取较低 val loss；测试结果不反向用于调参。"
    )
    page.heading("2. 自建网络与方法原理")
    channels = pick(selected.config, "channels", "model.channels", default=[32, 64, 128])
    require(isinstance(channels, (list, tuple)) and len(channels) == 3, "架构 channels 必须为三阶段通道数")
    ch = [integer(value, "channels") for value in channels]
    dropout = describe_config(selected, "dropout")
    require(dropout != "未记录", "config 缺少 dropout，无法如实描述模型")
    page.table([
        ["阶段", "结构", "输出 H×W×C"],
        ["Block 1", "两次3×3 Conv-BN-ReLU + 2×2 MaxPool", f"16×16×{ch[0]}"],
        ["Block 2", "两次3×3 Conv-BN-ReLU + 2×2 MaxPool", f"8×8×{ch[1]}"],
        ["Block 3", "两次3×3 Conv-BN-ReLU + 2×2 MaxPool", f"4×4×{ch[2]}"],
        ["分类头", f"GAP → Dropout({dropout}) → Linear", "10个 logits"],
    ], [0.17, 0.6, 0.23])
    page.paragraph(
        "卷积以局部连接和权重共享学习空间模式，ReLU 提供非线性，池化压缩空间；GAP 控制分类头参数量。"
        "分类采用自然对数交叉熵 L=-ln softmax(z)[y]，其中 z 为 logits，y 为真实类别。"
        "BN 使用训练批统计量并维护推理统计量，Dropout 在训练时随机屏蔽部分特征，验证与测试切换 eval 模式。"
        "D 仅在 C 的骨干中加入 SE：z=GAP(X)，s=sigmoid(W2 ReLU(W1 z+b1)+b2)，X_out=s*X（逐通道相乘），"
        "即从整幅特征估计通道权重并重标定。新增参数可能带来收益，也可能增加优化和过拟合风险。"
    )
    pages.append(page)

    page = Page("实验设置与验证对照", "三项改进分别比较 A/B、B/C、C/D；不比较各组测试表现")
    page.table([
        ["设置", "A", "B", "C", "D"],
        ["计划 / 实际轮数", *[f"{describe_config(run, 'epochs')} / {run.epochs}" for run in results.runs]],
        ["Batch size", *[describe_config(run, "batch") for run in results.runs]],
        ["初始学习率", *[describe_config(run, "lr") for run in results.runs]],
        ["Weight decay", *[describe_config(run, "wd") for run in results.runs]],
        ["随机种子", *[describe_config(run, "seed") for run in results.runs]],
    ], [0.28, 0.18, 0.18, 0.18, 0.18])
    page.paragraph(
        f"优化器为 {describe_config(selected, 'optimizer')}，损失为多类交叉熵。A：无随机增强、固定学习率；"
        "B：仅增加 padding=4 的随机裁剪和水平翻转；C：在 B 上仅改为余弦调度；D：在 C 上仅加入 SE。"
        "完整配置、逐轮日志和优化器恢复状态均随代码保存。每轮保存指标，按验证规则选择 best checkpoint。"
    )
    page.paragraph(
        f"补充设置：余弦最低学习率={printable(pick(c.config, 'min_lr'))}；SE 压缩率={printable(pick(d.config, 'se_reduction'))}；"
        f"AMP={printable(pick(selected.config, 'amp'))}。初始化记录：{printable(pick(selected.config, 'initialization'))}。"
    )
    page.table([
        ["方案", "最佳轮", "验证准确率", "验证 loss", "参数量", "耗时"],
        *[[run.label, str(run.best_epoch), pct(run.val_accuracy), f"{run.val_loss:.4f}", f"{run.parameters:,}", elapsed(run.training_seconds)] for run in results.runs],
    ], [0.22, 0.11, 0.18, 0.15, 0.16, 0.18])
    page.figure("comparison", "图1　四组最佳验证准确率；训练成本见上表，数据来自 metrics.json。", 180)
    page.heading("对照结果与成本权衡")
    page.paragraph(
        f"B 相对 A 的验证准确率变化为 {pp(b.val_accuracy-a.val_accuracy)}；C 相对 B 为 {pp(c.val_accuracy-b.val_accuracy)}；"
        f"D 相对 C 为 {pp(d.val_accuracy-c.val_accuracy)}。D 增加 {d.parameters-c.parameters:+,} 个参数，"
        f"训练耗时为 C 的 {d.training_seconds/c.training_seconds:.2f} 倍。最终选择 {selected.label}，"
        "依据的是实测验证指标，而不是方案复杂程度。每组仅一次运行，差值不等于统计显著性；"
        "训练耗时还受设备状态和数据加载影响。"
    )
    pages.append(page)

    page = Page("学习曲线与训练诊断", "同时检查损失、准确率及训练/验证差距")
    page.figure("loss", "图2　逐轮训练与验证损失，未平滑；A/B/C/D 对应四组。圆点为各组最佳验证准确率检查点。", 230)
    page.figure("accuracy", "图3　逐轮训练与验证准确率，未平滑；圆点为验证选出的检查点。数据来自 history.csv。", 230)
    best = selected.history[selected.best_epoch-1]
    last = selected.history[-1]
    page.paragraph(
        f"选中方案第 {selected.best_epoch} 轮的训练/验证准确率分别为 {pct(best['train_accuracy'])}/{pct(best['val_accuracy'])}，"
        f"差值 {pp(best['train_accuracy']-best['val_accuracy'])}；末轮验证准确率为 {pct(last['val_accuracy'])}。"
        "最终加载最佳验证检查点，而非默认末轮。训练指标在随机增强、Dropout 及参数更新过程中累计，"
        "验证使用确定性输入和 eval 模式，因此两条曲线差距不是纯粹的泛化误差估计。"
    )
    page.paragraph(
        "若训练 loss 下降而验证 loss 上升，应排查过拟合；若二者都停滞，则需检查学习率、模型容量与预处理。"
        "曲线与最佳轮次支持本次收敛诊断，但不能证明相同改进在其他种子下必然成立。"
    )
    pages.append(page)

    page = Page("最终测试：总体、逐类与混淆矩阵", f"固定评估 {selected.run_id}，不据此重新选择方案")
    page.paragraph(
        f"测试正确 {correct:,}/{total:,}，错误 {total-correct:,}，总体准确率 {pct(results.test_accuracy)}，宏平均 F1={results.macro_f1:.4f}。"
        "逐类准确率=该真实类别正确数/该类支持数，即 Recall；Precision 按预测类别计算，F1 为其与 Recall 的调和平均。"
    )
    page.table([
        ["类别", "正确/支持", "准确率/Recall", "Precision", "F1"],
        *[[row["class_name"], f"{row['correct']}/{row['support']}", pct(row["accuracy"]), pct(row["precision"]), f"{row['f1']:.4f}"] for row in results.class_rows],
    ], [0.23, 0.21, 0.23, 0.18, 0.15])
    page.figure("confusion_counts", "图4　原始计数混淆矩阵：行=真实类别，列=预测类别，对角线为正确预测。", 315)
    detail = f"最高/最低逐类准确率为 {most['class_name']} {pct(most['accuracy'])} / {least['class_name']} {pct(least['accuracy'])}。"
    if top:
        detail += "主要单向混淆：" + "；".join(f"{item['true_class']}→{item['predicted_class']} {item['count']}张" for item in top[:3]) + "。"
    page.paragraph(detail + "十类支持数相等，逐类准确率宏平均等于总体准确率；宏 F1 采用不同定义。归一化矩阵及完整逐类图另存结果目录。")
    pages.append(page)

    page = Page("误分类、解释、局限与复现", "真实测试样例用于诊断，不用于再次调参")
    has_gradcam = "gradcam" in results.figures
    selected_error_figure = getattr(results.figures["errors"], "name", "") == "report_error_examples.png"
    if selected_error_figure:
        error_caption = f"图5　精选4张较大误分类图像；完整{len(samples)}张样例另见 misclassified_examples.png。索引、标签与置信度可核查。"
    else:
        error_caption = f"图5　完整{len(samples)}张误分类样例：优先按真实类别选择高置信错误，再补足高置信样例；索引、标签与置信度可核查。"
    page.figure("errors", error_caption, 170 if has_gradcam else 235)
    high = sum(item["confidence"] >= 0.9 for item in samples)
    page.paragraph(
        f"保留的 {len(samples)} 个错误样例中有 {high} 个预测置信度≥90%；该统计仅描述展示子集，不能代表全部错误。"
        "高 Softmax 置信度不保证正确。"
    )
    observed_summary = str(results.error_observations.get("summary", "")).strip()
    page.paragraph(observed_summary or "低分辨率、主体不完整或背景相似是待检验解释，不能仅凭类别标签断言原因。")
    if has_gradcam:
        compact_cam = getattr(results.figures["gradcam"], "name", "") == "report_gradcam_examples.png"
        cam_caption = (
            "图6　正确与错误各1例，原图/热图成对排列；目标为已存预测类别的 logit。完整4例见 gradcam_examples.png。"
            if compact_cam else "图6　选中模型的完整4例 Grad-CAM（正确、错误各2例）；目标为已存预测类别的 logit。"
        )
        page.figure("gradcam", cam_caption, 140 if compact_cam else 130)
        page.paragraph(
            "Grad-CAM 以类别梯度加权卷积特征，提供预测关注区域的关联证据；末层低分辨率和插值限制定位精度，"
            "热图不能证明因果理解。该方法为额外学习，并非课件反卷积或遮挡实验。"
        )
    else:
        page.paragraph(
            "本次未生成 Grad-CAM，不以未实施的解释方法作为实验结果。后续可对同一类别对的正确/错误样本做遮挡对照，"
            "检查主体和背景依赖；可视化只能提供关联证据，不能直接证明因果。"
        )
    page.heading("局限与改进")
    seeds = sorted({describe_config(run, "seed") for run in results.runs})
    page.paragraph(
        f"记录的种子为 {', '.join(seeds)}，每种方案仅一次训练，无多种子均值、标准差或显著性检验。"
        "结论受当前划分和预算限制，微小差异不宜推广。后续优先多种子重复关键对照、诊断高置信错误与背景依赖；"
        "迁移学习应独立列组，避免将预训练收益混同架构收益。BN、SE、余弦调度是课件之外的补充；"
        "课件直接涉及卷积、Dropout、增强、验证选型和迁移学习。"
    )
    page.heading("复现与参考")
    env = metadata_rows(results.metadata)
    env_text = "；".join(f"{row[0]}={row[1]}" for row in env[1:] if row[0] in ("运行设备", "Python", "PyTorch", "CUDA"))
    if env_text:
        page.paragraph("运行环境摘要：" + env_text + "。")
    page.paragraph(
        "运行命令见 experiment3/README.md；metadata.json 保存环境、标准化及数据哈希，selection.json 保存选型，"
        "各运行 config/history 与逐类 CSV 支持核验。相同种子不保证跨硬件逐位一致。报告重建："
        "python experiment3/build_report.py --results-dir experiment3/results --output-dir output/experiment3。"
    )
    page.paragraph(
        "[1] CIFAR-10 官方：www.cs.toronto.edu/~kriz/cifar.html。"
        "[2] 课程 vision_07_cnns.pptx，83–117、129–137、146–152页。"
        "[3] Hu et al., Squeeze-and-Excitation Networks, CVPR 2018。"
        "[4] Loshchilov & Hutter, Decoupled Weight Decay Regularization, ICLR 2019。"
        + ("[5] Selvaraju et al., Grad-CAM, ICCV 2017。" if has_gradcam else "")
    )
    pages.append(page)
    require(len(pages) == 5, "报告不得超过五页")
    return pages


def copy_figures(results: Results, output: Path) -> dict[str, str]:
    target = output / "figures"
    target.mkdir(parents=True, exist_ok=True)
    copied = {}
    for role, source in results.figures.items():
        destination = target / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        copied[role] = f"figures/{destination.name}"
    return copied


def build_html(pages: list[Page], results: Results, figures: dict[str, str], destination: Path, author: str, student_id: str) -> None:
    esc = html.escape
    css = """
    :root { color-scheme: light; --ink:#171717; --muted:#555; --paper:#fff; }
    * { box-sizing:border-box; }
    body { margin:0; background:#eaeaea; color:var(--ink); font-family:'Microsoft YaHei','Noto Sans CJK SC','SimHei',sans-serif; font-size:14px; line-height:1.85; }
    main { width:min(100%, 1040px); margin:28px auto; }
    .page { background:var(--paper); margin:0 0 22px; padding:48px 58px; box-shadow:0 1px 8px #00000010; }
    h1 { color:#000; font-size:27px; line-height:1.45; font-weight:700; margin:0 0 9px; }
    .subtitle { color:var(--muted); margin:0 0 25px; font-size:14px; }
    .repository { margin:-12px 0 17px; font-size:12px; overflow-wrap:anywhere; }
    .repository a { color:#1558a6; text-decoration:underline; }
    h2 { font-size:17px; margin:23px 0 8px; color:#000; }
    p { margin:10px 0 15px; text-align:justify; overflow-wrap:anywhere; }
    table { width:100%; border-collapse:collapse; margin:17px 0; font-size:12px; line-height:1.65; table-layout:fixed; }
    th { background:#eeeeee; color:#151515; font-weight:700; }
    th,td { border:1px solid #dedede; padding:8px 9px; text-align:left; vertical-align:top; overflow-wrap:anywhere; }
    tr:nth-child(even) td { background:#fafafa; }
    thead { display:table-header-group; }
    figure { margin:18px 0; break-inside:avoid; }
    figure img { display:block; max-width:100%; height:auto; margin:0 auto; }
    figcaption { color:#525252; font-size:12px; line-height:1.6; margin-top:7px; }
    .figure-pair { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
    .figure-pair figure { margin-top:10px; }
    pre { white-space:pre-wrap; overflow-wrap:anywhere; font:12px/1.7 Consolas,'Microsoft YaHei',monospace; background:#f4f4f4; padding:14px; }
    .page-footer { margin-top:24px; color:#777; font-size:11px; }
    details { margin-top:20px; } summary { cursor:pointer; font-weight:700; }
    @media(max-width:700px) { main{margin:0 auto}.page{padding:28px 20px;box-shadow:none}.figure-pair{grid-template-columns:1fr}h1{font-size:23px} }
    @page { size:A4; margin:17mm 17mm 15mm; }
    @media print { body{background:white;font-size:9.5pt;line-height:1.65} main{width:auto;margin:0}.page{box-shadow:none;padding:0;margin:0;break-after:page}.page:last-child{break-after:auto}h1{font-size:19pt}h2{font-size:12pt}table{font-size:8pt}figure img{max-height:96mm;object-fit:contain}details{break-before:page} }
    """
    sections = []
    for index, page in enumerate(pages, 1):
        content = [f'<section class="page"><h1>{esc(page.title)}</h1>']
        if page.subtitle:
            content.append(f'<div class="subtitle">{esc(page.subtitle)}</div>')
        if page.repository_url:
            url = esc(page.repository_url, quote=True)
            content.append(f'<p class="repository">GitHub 仓库：<a href="{url}">{url}</a></p>')
        for block in page.blocks:
            if block.kind == "paragraph":
                content.append(f"<p>{esc(block.text)}</p>")
            elif block.kind == "heading":
                content.append(f"<h2>{esc(block.text)}</h2>")
            elif block.kind == "code":
                content.append(f"<pre>{esc(block.text)}</pre>")
            elif block.kind == "table":
                columns = "" if not block.widths else "<colgroup>" + "".join(f'<col style="width:{width * 100:.2f}%">' for width in block.widths) + "</colgroup>"
                head = "".join(f"<th>{esc(cell)}</th>" for cell in block.rows[0])
                body = "".join("<tr>" + "".join(f"<td>{esc(cell)}</td>" for cell in row) + "</tr>" for row in block.rows[1:])
                content.append(f"<table>{columns}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
            elif block.kind == "figure":
                if len(block.figures) > 1:
                    content.append('<div class="figure-pair">')
                for role, caption in block.figures:
                    content.append(f'<figure><img src="{esc(figures[role], quote=True)}" alt="{esc(caption, quote=True)}"><figcaption>{esc(caption)}</figcaption></figure>')
                if len(block.figures) > 1:
                    content.append("</div>")
        content.append(f'<div class="page-footer">{esc(author)} · {esc(student_id)}　|　第 {index} / {len(pages)} 节</div></section>')
        sections.append("\n".join(content))
    destination.write_text('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CIFAR-10 图像分类实验报告</title><style>' + css + "</style></head><body><main>" + "\n".join(sections) + "</main></body></html>\n", encoding="utf-8")


def register_fonts(explicit_font: str | None = None) -> tuple[str, str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    candidates = []
    if explicit_font:
        candidates.append((Path(explicit_font), None))
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates.extend([
        (font_dir / "msyh.ttc", font_dir / "msyhbd.ttc"),
        (font_dir / "simhei.ttf", None),
        (font_dir / "simsun.ttc", None),
        (Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), None),
        (Path("/usr/share/fonts/truetype/arphic/uming.ttc"), None),
    ])
    failures = []
    for regular, bold in candidates:
        if not regular.is_file():
            continue
        try:
            face = TTFont(FONT_NAME, str(regular), subfontIndex=0)
            # Failing loudly is preferable to a report containing missing-glyph boxes.
            required = "孟子阳图像分类实验报告准确率验证数据注意力"
            require(all(ord(char) in face.face.charToGlyph for char in required), f"字体缺少中文字符：{regular}")
            pdfmetrics.registerFont(face)
            bold_name = FONT_NAME
            if bold is not None and bold.is_file():
                pdfmetrics.registerFont(TTFont(FONT_BOLD, str(bold), subfontIndex=0))
                bold_name = FONT_BOLD
            pdfmetrics.registerFontFamily(FONT_NAME, normal=FONT_NAME, bold=bold_name, italic=FONT_NAME, boldItalic=bold_name)
            return FONT_NAME, bold_name, str(regular)
        except Exception as exc:
            failures.append(f"{regular}: {exc}")
    raise ReportInputError("找不到 reportlab 可嵌入的中文 TrueType 字体。请使用 --font 指定。" + "；".join(failures))


def build_pdf(pages: list[Page], results: Results, destination: Any, font_path: str | None, author: str, student_id: str) -> dict[str, Any]:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Image, KeepInFrame, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.lib.utils import ImageReader

    regular, bold, font_source = register_fonts(font_path)
    esc = html.escape
    paper_width, paper_height = A4
    margin_x, margin_top, margin_bottom = 48, 42, 42
    available_width = paper_width - 2 * margin_x
    available_height = paper_height - margin_top - margin_bottom - 12
    styles = {
        "title": ParagraphStyle("title", fontName=bold, fontSize=19, leading=28, spaceAfter=7, textColor=colors.black, wordWrap="CJK"),
        "subtitle": ParagraphStyle("subtitle", fontName=regular, fontSize=9.4, leading=15, spaceAfter=14, textColor=colors.HexColor("#555555"), wordWrap="CJK"),
        "repository": ParagraphStyle("repository", fontName=regular, fontSize=8.3, leading=13, spaceAfter=12, wordWrap="CJK"),
        "body": ParagraphStyle("body", fontName=regular, fontSize=9.2, leading=15.5, spaceAfter=10, wordWrap="CJK", textColor=colors.HexColor("#202020")),
        "heading": ParagraphStyle("heading", fontName=bold, fontSize=11.3, leading=18, spaceBefore=8, spaceAfter=6, wordWrap="CJK"),
        "cell": ParagraphStyle("cell", fontName=regular, fontSize=8.1, leading=12, wordWrap="CJK", splitLongWords=True),
        "header": ParagraphStyle("header", fontName=bold, fontSize=8.1, leading=12, wordWrap="CJK"),
        "caption": ParagraphStyle("caption", fontName=regular, fontSize=8, leading=12, spaceBefore=4, spaceAfter=10, textColor=colors.HexColor("#555555"), wordWrap="CJK"),
        "code": ParagraphStyle("code", fontName=regular, fontSize=8, leading=12.5, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=10, backColor=colors.HexColor("#f3f3f3"), borderPadding=7, wordWrap="CJK"),
    }
    pdf_target = str(destination) if isinstance(destination, (str, Path)) else destination
    document = SimpleDocTemplate(pdf_target, pagesize=A4, rightMargin=margin_x, leftMargin=margin_x, topMargin=margin_top, bottomMargin=margin_bottom, title="CIFAR-10 图像分类实验报告", author=f"{author} {student_id}", subject="作业三：自建卷积网络及受控改进实验", pageCompression=1)

    def footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(regular, 8)
        canvas.setFillColor(colors.HexColor("#6a6a6a"))
        canvas.drawString(margin_x, 23, f"{author}  |  {student_id}  |  CIFAR-10")
        canvas.drawRightString(paper_width - margin_x, 23, f"{doc.page} / {len(pages)}")
        canvas.restoreState()

    def picture(role: str, max_width: float, max_height: float) -> Image:
        path = results.figures[role]
        source = str(path) if isinstance(path, (str, Path)) else path
        width, height = ImageReader(source).getSize()
        require(width > 0 and height > 0, f"图像尺寸无效：{path}")
        scale = min(max_width / width, max_height / height)
        if hasattr(source, "seek"):
            source.seek(0)
        figure = Image(source, width=width * scale, height=height * scale)
        figure.hAlign = "CENTER"
        return figure

    story: list[Any] = []
    layout_checks = []
    for index, page in enumerate(pages):
        content: list[Any] = [Paragraph(esc(page.title), styles["title"])]
        if page.subtitle:
            content.append(Paragraph(esc(page.subtitle), styles["subtitle"]))
        if page.repository_url:
            url = esc(page.repository_url, quote=True)
            content.append(Paragraph(f'GitHub 仓库：<link href="{url}" color="#1558a6"><u>{url}</u></link>', styles["repository"]))
        for block in page.blocks:
            if block.kind in ("paragraph", "heading", "code"):
                style = styles["body" if block.kind == "paragraph" else block.kind]
                content.append(Paragraph(esc(block.text).replace("\n", "<br/>"), style))
            elif block.kind == "table":
                widths = block.widths or [1 / len(block.rows[0])] * len(block.rows[0])
                require(abs(sum(widths) - 1) < 0.001, f"表格列宽合计不为1：{page.title}")
                cells = [[Paragraph(esc(cell), styles["header" if row_index == 0 else "cell"]) for cell in row] for row_index, row in enumerate(block.rows)]
                table = Table(cells, colWidths=[available_width * width for width in widths], repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fafafa")]),
                    ("BOX", (0, 0), (-1, -1), 0.35, colors.HexColor("#dedede")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#dedede")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4 if page.title.startswith("最终测试") else 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4 if page.title.startswith("最终测试") else 6),
                ]))
                content.extend([Spacer(1, 3), table, Spacer(1, 10)])
            elif block.kind == "figure":
                if len(block.figures) == 1:
                    role, caption = block.figures[0]
                    content.extend([picture(role, available_width, block.max_height), Paragraph(esc(caption), styles["caption"])])
                else:
                    half_width = (available_width - 10) / 2
                    image_row = [picture(role, half_width, block.max_height) for role, _ in block.figures]
                    caption_row = [Paragraph(esc(caption), styles["caption"]) for _, caption in block.figures]
                    pair = Table([image_row, caption_row], colWidths=[available_width / 2] * 2, hAlign="CENTER")
                    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
                    content.extend([pair, Spacer(1, 8)])
        # Keep each semantic page together.  A measured shrink is allowed only
        # for small variations in metadata/figure proportions, never silently
        # reducing a dense section to illegible type.
        probe = KeepInFrame(available_width, available_height, content, mode="shrink", hAlign="LEFT", vAlign="TOP")
        probe.canv = __import__("reportlab.pdfgen.canvas", fromlist=["Canvas"]).Canvas(__import__("io").BytesIO())
        probe.wrap(available_width, available_height)
        shrink = float(getattr(probe, "_scale", 1))
        require(shrink <= 1.22, f"第 {index + 1} 页内容过密（压缩比 {shrink:.2f}），请调整报告版式后重建")
        layout_checks.append({"page": index + 1, "title": page.title, "shrink_factor": shrink})
        story.append(probe)
        if index + 1 < len(pages):
            story.append(PageBreak())
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    require(document.page == len(pages), f"PDF 实际页数 {document.page} 与预期 {len(pages)} 不一致")
    return {"pages": document.page, "font": font_source, "layout": layout_checks}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="用真实训练结果生成中文 PDF 和可编辑 HTML 实验报告")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "experiment3" / "results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "experiment3")
    parser.add_argument("--font", help="中文 TrueType 字体或 TTC 字体集路径")
    parser.add_argument("--author", default="孟子阳")
    parser.add_argument("--student-id", default="10245501476")
    parser.add_argument("--date", default="2026-12-01")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    # The desktop tool consumes UTF-8 even when Windows defaults to CP936.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    try:
        results = load_results(args.results_dir.resolve())
        pages = build_pages(results, args.author, args.student_id, args.date)
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        figures = copy_figures(results, output)
        pdf_path = output / "CIFAR10_实验报告_孟子阳_10245501476.pdf"
        html_path = output / "CIFAR10_实验报告_孟子阳_10245501476.html"
        require(len(pages) <= 5, "用户要求报告不超过五页")
        temporary_pdf = output / (pdf_path.stem + ".building.pdf")
        checks = build_pdf(pages, results, temporary_pdf, args.font, args.author, args.student_id)
        temporary_pdf.replace(pdf_path)
        build_html(pages, results, figures, html_path, args.author, args.student_id)
        manifest = {
            "pdf": pdf_path.name,
            "html": html_path.name,
            "selected_run": results.selected.run_id,
            "source_results": str(results.directory),
            "report_date": args.date,
            "repository_url": REPOSITORY_URL,
            "test_accuracy": results.test_accuracy,
            "macro_f1": results.macro_f1,
            "pdf_checks": checks,
            "visual_qa": "仍须渲染最终 PDF，逐页检查中文、图表和版式；本清单不代替视觉检查。",
        }
        (output / "report_build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"pdf": str(pdf_path), "html": str(html_path), "pages": checks["pages"], "selected_run": results.selected.run_id}, ensure_ascii=False))
        return 0
    except (ReportInputError, OSError, ValueError, ImportError) as exc:
        print(f"报告生成失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
