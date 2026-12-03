"""四组受控CIFAR-10实验；验证集选型后才评估官方测试集。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import CLASSES, channel_statistics, make_split, prepare_data
from models import build_model, parameter_count

ROOT = Path(__file__).resolve().parent
RUNS = {
    "A_baseline": {"name": "Baseline CNN", "augmentation": False, "scheduler": "constant", "attention": False},
    "B_augmentation": {"name": "CNN + augmentation", "augmentation": True, "scheduler": "constant", "attention": False},
    "C_cosine": {"name": "CNN + augmentation + cosine", "augmentation": True, "scheduler": "cosine", "attention": False},
    "D_se_attention": {"name": "CNN + augmentation + cosine + SE", "augmentation": True, "scheduler": "cosine", "attention": True},
}
HISTORY_FIELDS = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "epoch_seconds"]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class TensorCorpus:
    """公开数据在显存内以uint8缓存；按批次转换、增强及标准化。"""

    def __init__(self, images: np.ndarray, labels: np.ndarray, mean: list, std: list, device: torch.device):
        self.device = device
        self.images = torch.from_numpy(images).to(device)
        self.labels = torch.from_numpy(labels).to(device)
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def batch(self, indices: torch.Tensor, augment: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.images[indices].to(torch.float32).div_(255.0)
        if augment:
            # 对每张图独立做reflect-padding=4后的32x32随机裁剪及p=.5水平翻转。
            x = F.pad(x, (4, 4, 4, 4), mode="reflect")
            count = len(indices)
            row = torch.arange(32, device=self.device)[None, :] + torch.randint(0, 9, (count, 1), device=self.device)
            col = torch.arange(32, device=self.device)[None, :] + torch.randint(0, 9, (count, 1), device=self.device)
            batch_id = torch.arange(count, device=self.device)[:, None, None]
            x = x[batch_id, :, row[:, :, None], col[:, None, :]].permute(0, 3, 1, 2)
            flips = torch.rand(count, 1, 1, 1, device=self.device) < 0.5
            x = torch.where(flips, x.flip(-1), x)
        x = x.sub(self.mean).div(self.std)
        return x.contiguous(memory_format=torch.channels_last), self.labels[indices]


@torch.no_grad()
def evaluate(model: nn.Module, corpus: TensorCorpus, indices: torch.Tensor, batch_size: int, amp: bool,
             return_probabilities: bool = False):
    model.eval()
    loss_sum = torch.zeros((), device=corpus.device)
    correct = torch.zeros((), device=corpus.device, dtype=torch.int64)
    probabilities = []
    for start in range(0, len(indices), batch_size):
        x, y = corpus.batch(indices[start:start + batch_size], augment=False)
        with torch.autocast(device_type=corpus.device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
        loss_sum += loss.float()
        correct += (logits.argmax(1) == y).sum()
        if return_probabilities:
            probabilities.append(logits.float().softmax(1).cpu().numpy())
    result = {"loss": loss_sum.item() / len(indices), "accuracy": correct.item() / len(indices)}
    if return_probabilities:
        result["probabilities"] = np.concatenate(probabilities)
    return result


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train_one(run_id: str, config: dict, corpus: TensorCorpus, train_idx: torch.Tensor,
              val_idx: torch.Tensor, results_dir: Path) -> dict:
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing["config"] != config:
            raise ValueError(f"{run_id}已有不同配置结果；请另用results-dir。")
        print(f"{run_id}: already completed, reusing verified configuration.", flush=True)
        return existing
    seed_all(config["seed"])
    device, amp = corpus.device, config["amp"]
    model = build_model(config).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=config["min_lr"])
                 if config["scheduler"] == "cosine" else None)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_acc, best_loss, best_epoch = -1.0, float("inf"), 0
    start_epoch, elapsed_before = 1, 0.0
    last_path = run_dir / "last.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location=device, weights_only=False)
        if previous["config"] != config:
            raise ValueError("恢复训练配置与检查点不一致。")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        if scheduler is not None:
            scheduler.load_state_dict(previous["scheduler"])
        history = previous["history"]
        best_acc, best_loss, best_epoch = previous["best_accuracy"], previous["best_loss"], previous["best_epoch"]
        start_epoch = previous["epoch"] + 1
        elapsed_before = previous["elapsed_seconds"]
        torch.set_rng_state(previous["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in previous["cuda_rng"]])
        print(f"Resuming {run_id} at epoch {start_epoch}", flush=True)
    synchronize(device)
    started = time.perf_counter()
    for epoch in range(start_epoch, config["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.int64)
        lr = optimizer.param_groups[0]["lr"]
        for start in range(0, len(order), config["batch_size"]):
            x, y = corpus.batch(order[start:start + config["batch_size"]], augment=config["augmentation"])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {run_id}, epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().float() * len(y)
            correct += (logits.detach().argmax(1) == y).sum()
        validation = evaluate(model, corpus, val_idx, config["batch_size"] * 2, amp)
        synchronize(device)
        row = {"epoch": epoch, "train_loss": loss_sum.item() / len(train_idx),
               "train_accuracy": correct.item() / len(train_idx), "val_loss": validation["loss"],
               "val_accuracy": validation["accuracy"], "lr": lr,
               "epoch_seconds": time.perf_counter() - epoch_start}
        history.append(row)
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        if row["val_accuracy"] > best_acc or (row["val_accuracy"] == best_acc and row["val_loss"] < best_loss):
            best_acc, best_loss, best_epoch = row["val_accuracy"], row["val_loss"], epoch
            save_checkpoint(run_dir / "best.pt", {"model": model.state_dict(), "config": config,
                                                   "epoch": epoch, "val_accuracy": best_acc, "val_loss": best_loss})
        if scheduler is not None:
            scheduler.step()
        elapsed = elapsed_before + time.perf_counter() - started
        save_checkpoint(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                   "scaler": scaler.state_dict(), "scheduler": scheduler.state_dict() if scheduler else None,
                                   "epoch": epoch, "config": config, "history": history,
                                   "best_accuracy": best_acc, "best_loss": best_loss, "best_epoch": best_epoch,
                                   "elapsed_seconds": elapsed, "cpu_rng": torch.get_rng_state(),
                                   "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []})
        print(f"{run_id} {epoch:03d}/{config['epochs']} train={row['train_accuracy']:.4f} "
              f"val={row['val_accuracy']:.4f} loss={row['val_loss']:.4f} "
              f"lr={lr:.6f} {row['epoch_seconds']:.1f}s best={best_acc:.4f}@{best_epoch}", flush=True)
    metrics = {"run_id": run_id, "name": config["name"], "best_epoch": best_epoch,
               "best_val_accuracy": best_acc, "best_val_loss": best_loss, "parameters": parameter_count(model),
               "training_seconds": elapsed_before + time.perf_counter() - started,
               "config": config, "train_examples": len(train_idx), "validation_examples": len(val_idx),
               "train_metric_note": "online mini-batch, with training augmentation and dropout; not an eval-mode full-train metric"}
    write_json(metrics_path, metrics)
    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def freeze_selection(results_dir: Path) -> dict:
    metrics = []
    for run_id in RUNS:
        path = results_dir / "runs" / run_id / "metrics.json"
        if path.exists():
            metrics.append(json.loads(path.read_text(encoding="utf-8")))
    if len(metrics) != len(RUNS):
        raise ValueError("四组实验全部完成后才能冻结方案并测试。")
    ranked = sorted(metrics, key=lambda m: (-m["best_val_accuracy"], m["best_val_loss"], m["run_id"]))
    selection = {"selected_run": ranked[0]["run_id"], "selection_rule": "highest validation accuracy, then lower validation loss, then run_id",
                 "selected_epoch": ranked[0]["best_epoch"], "validation_accuracy": ranked[0]["best_val_accuracy"],
                 "validation_loss": ranked[0]["best_val_loss"], "candidate_metrics": metrics,
                 "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                 "test_used_for_selection": False, "retrain_on_train_and_val": False}
    path = results_dir / "selection.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["selected_run"] != selection["selected_run"] or old["selected_epoch"] != selection["selected_epoch"]:
            raise ValueError("冻结方案与现有记录不同；禁止覆盖已有测试选型。")
        return old
    write_json(path, selection)
    print("Frozen selection:", selection["selected_run"], selection["validation_accuracy"], flush=True)
    return selection


def test_selected(results_dir: Path, data_dir: Path, metadata: dict, device: torch.device) -> None:
    selection = freeze_selection(results_dir)
    predictions_path = results_dir / "test_predictions.csv"
    if predictions_path.exists():
        test_metrics_path = results_dir / "test_metrics.json"
        with predictions_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 10000 or [int(row["index"]) for row in rows] != list(range(10000)):
            raise ValueError("已有测试预测不完整，请保留证据并检查文件，不能直接跳过。")
        if not test_metrics_path.exists():
            raise ValueError("已有测试预测但缺少test_metrics.json，请检查上次运行是否中断。")
        previous_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        if previous_metrics["selected_run"] != selection["selected_run"]:
            raise ValueError("已有测试记录与冻结模型不一致。")
        print("Complete final test predictions already exist; leaving unchanged.", flush=True)
        return
    checkpoint = torch.load(results_dir / "runs" / selection["selected_run"] / "best.pt", map_location=device, weights_only=False)
    config = checkpoint["config"]
    if checkpoint["epoch"] != selection["selected_epoch"] or config["seed"] != metadata["seed"]:
        raise ValueError("测试检查点与冻结方案/数据划分不一致。")
    model = build_model(config).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    with np.load(data_dir / "cifar10.npz") as cache:
        test_images, test_labels = cache["test_images"], cache["test_labels"]
    corpus = TensorCorpus(test_images, test_labels, metadata["normalization"]["mean"], metadata["normalization"]["std"], device)
    evaluated = evaluate(model, corpus, torch.arange(len(test_labels), device=device), config["batch_size"] * 2,
                         config["amp"], return_probabilities=True)
    probabilities = evaluated.pop("probabilities")
    predicted = probabilities.argmax(1)
    temporary_predictions = predictions_path.with_suffix(".csv.tmp")
    with temporary_predictions.open("w", newline="", encoding="utf-8") as stream:
        fields = ["index", "true_label", "pred_label", "confidence"] + [f"p{i}" for i in range(10)]
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in range(len(test_labels)):
            writer.writerow([i, int(test_labels[i]), int(predicted[i]), float(probabilities[i, predicted[i]])] + probabilities[i].tolist())
    write_json(results_dir / "test_metrics.json", {**evaluated, "selected_run": selection["selected_run"],
                                                "examples": len(test_labels), "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
                                                "checkpoint_epoch": checkpoint["epoch"]})
    temporary_predictions.replace(predictions_path)
    print("Final independent test:", evaluated, flush=True)


def smoke_check(device: torch.device, batch_size: int) -> None:
    """只用合成输入检查维度、增强与梯度，不写入实验结果。"""
    x = np.random.default_rng(0).integers(0, 256, (16, 3, 32, 32), dtype=np.uint8)
    y = np.arange(16, dtype=np.int64) % 10
    corpus = TensorCorpus(x, y, [0.5] * 3, [0.25] * 3, device)
    for attention in [False, True]:
        model = build_model({"attention": attention}).to(device).to(memory_format=torch.channels_last)
        augmented, labels = corpus.batch(torch.arange(16, device=device), True)
        output = model(augmented)
        assert output.shape == (16, 10) and augmented.shape == (16, 3, 32, 32)
        loss = F.cross_entropy(output, labels)
        loss.backward()
        assert model.classifier.weight.grad.norm() > 0
        print(f"Smoke check: attention={attention}, params={parameter_count(model)}, device={device}", flush=True)
    del model, corpus
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--phase", choices=["train", "test", "all", "smoke"], default="all")
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用，请安装GPU版PyTorch或指定--device cpu。")
    torch.set_num_threads(4)
    seed_all(args.seed)
    if args.phase == "smoke":
        smoke_check(device, args.batch_size)
        return
    args.results_dir.mkdir(parents=True, exist_ok=True)
    if args.phase == "test":
        metadata = json.loads((args.results_dir / "metadata.json").read_text(encoding="utf-8"))
        test_selected(args.results_dir, args.data_dir, metadata, device)
        return
    provenance = prepare_data(args.data_dir)
    with np.load(args.data_dir / "cifar10.npz") as cache:
        images, labels = cache["train_images"], cache["train_labels"]
    train_idx, val_idx = make_split(labels, args.seed)
    mean, std = channel_statistics(images, train_idx)
    metadata = {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
                "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "seed": args.seed,
                "dataset": provenance, "normalization": {"mean": mean, "std": std, "computed_on": "45000 training subset only"},
                "split": {"train": 45000, "validation": 5000, "test": 10000,
                          "train_per_class": 4500, "validation_per_class": 500, "test_per_class": 1000,
                          "seed": args.seed, "disjoint": True},
                "class_names": CLASSES, "repeated_seeds": [args.seed],
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                   for name in ["data.py", "models.py", "train.py"]},
                "cudnn_deterministic": True, "cudnn_benchmark": False,
                "performance_note": "uint8 tensor cache on device, native torch per-image augmentation, AMP on CUDA; same for all runs",
                "train_metric_note": "online minibatch metrics; includes training-mode augmentation/dropout and parameter changes",
                "initial_protocol": {"epochs": args.epochs, "batch_size": args.batch_size, "runs": list(RUNS)}}
    metadata_path = args.results_dir / "metadata.json"
    if metadata_path.exists():
        previous_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for field in ["seed", "split", "normalization", "initial_protocol", "torch", "device"]:
            if previous_metadata.get(field) != metadata.get(field):
                raise ValueError(f"已有实验的{field}不同；拒绝覆盖元数据，请使用新results-dir。")
        if previous_metadata["dataset"]["cache_sha256"] != provenance["cache_sha256"]:
            raise ValueError("恢复训练的数据摘要不一致。")
        with np.load(args.results_dir / "split_indices.npz") as old_split:
            if not (np.array_equal(old_split["train_indices"], train_idx)
                    and np.array_equal(old_split["validation_indices"], val_idx)):
                raise ValueError("已有数据划分与当前协议不符。")
        # 保留首次运行的环境与划分记录，不因恢复或失败尝试覆盖证据。
        metadata = previous_metadata
    else:
        if any((args.results_dir / "runs").glob("*/last.pt")) or any((args.results_dir / "runs").glob("*/metrics.json")):
            raise ValueError("目录已有模型但缺少元数据，拒绝自动覆盖。")
        np.savez(args.results_dir / "split_indices.npz", train_indices=train_idx, validation_indices=val_idx)
        with (args.results_dir / "split_indices.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["index", "split", "label"])
            for split, indices in [("train", train_idx), ("validation", val_idx)]:
                writer.writerows((int(i), split, int(labels[i])) for i in indices)
        write_json(metadata_path, metadata)
    corpus = TensorCorpus(images, labels, mean, std, device)
    train_tensor = torch.from_numpy(train_idx).to(device)
    val_tensor = torch.from_numpy(val_idx).to(device)
    for run_id in args.runs:
        config = {**RUNS[run_id], "epochs": args.epochs, "batch_size": args.batch_size, "seed": args.seed,
                  "optimizer": "AdamW", "learning_rate": 0.001, "weight_decay": 0.0005,
                  "min_lr": 0.00001, "dropout": 0.2, "channels": [32, 64, 128], "se_reduction": 8,
                  "amp": device.type == "cuda" and not args.no_amp,
                  "initialization": "Kaiming normal conv; BN scale 1; linear normal std .01",
                  "augmentation_details": "reflect padding 4, independent 32x32 crop, horizontal flip p=.5" if RUNS[run_id]["augmentation"] else "none"}
        train_one(run_id, config, corpus, train_tensor, val_tensor, args.results_dir)
    del corpus
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if set(args.runs) == set(RUNS):
        freeze_selection(args.results_dir)
        if args.phase == "all":
            test_selected(args.results_dir, args.data_dir, metadata, device)


if __name__ == "__main__":
    main()
