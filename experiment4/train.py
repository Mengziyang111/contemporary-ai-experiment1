"""Train controlled Seq2Seq comparisons, select checkpoints using validation only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import sacrebleu
import torch
from torch.nn import functional as F

from data import decode, load_bundle, make_loader
from models import PAD, build_model, parameter_count

ROOT = Path(__file__).resolve().parent
FIELDS = ["epoch", "train_loss", "train_nll", "val_nll", "val_perplexity", "val_bleu4",
          "grad_norm_mean", "grad_norm_max", "grad_clip_fraction", "lr", "train_seconds", "validation_seconds", "epoch_seconds"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def autocast(device):
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16)


@torch.no_grad()
def validate(model, bundle, batch_size, device, max_len=80):
    model.eval()
    loss_sum, token_count, predictions = 0.0, 0, []
    for src, tgt in make_loader(bundle["valid"], batch_size=batch_size, shuffle=False):
        src, tgt = src.to(device), tgt.to(device)
        with autocast(device):
            logits = model(src, tgt[:, :-1])
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1),
                                  ignore_index=PAD, reduction="sum")
        loss_sum += float(nll)
        token_count += int(tgt[:, 1:].ne(PAD).sum())
        # Evaluation generation uses FP32 for every model and configuration.
        generated = model.generate(src, max_len=max_len).cpu().tolist()
        predictions.extend(decode(bundle["tokenizer"], ids) for ids in generated)
    references = [row["en"] for row in bundle["raw"]["valid"]]
    assert len(predictions) == len(references) == len(bundle["valid"])
    bleu = sacrebleu.corpus_bleu(predictions, [references]).score
    return {"val_nll": loss_sum / token_count,
            "val_perplexity": math.exp(min(loss_sum / token_count, 30)), "val_bleu4": bleu}, predictions


def train_epoch(model, bundle, optimizer, scaler, config, epoch, device):
    model.train()
    loss_sum, nll_sum, token_count, norms = 0.0, 0.0, 0, []
    for src, tgt in make_loader(bundle["train"], batch_size=config["batch_size"],
                                shuffle=True, seed=config["seed"] + epoch):
        src, tgt = src.to(device), tgt.to(device)
        target = tgt[:, 1:].contiguous()
        tokens = int(target.ne(PAD).sum())
        optimizer.zero_grad(set_to_none=True)
        with autocast(device):
            logits = model(src, tgt[:, :-1])
            flat = logits.reshape(-1, logits.shape[-1])
            flat_target = target.reshape(-1)
            loss = F.cross_entropy(flat, flat_target, ignore_index=PAD,
                                   label_smoothing=config["label_smoothing"])
            with torch.no_grad():
                nll = F.cross_entropy(flat, flat_target, ignore_index=PAD, reduction="sum")
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"])
        # GradScaler handles overflow by skipping an update; do not hide NaN norms.
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"Non-finite gradient norm at epoch {epoch}")
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach()) * tokens
        nll_sum += float(nll)
        token_count += tokens
        norms.append(float(norm))
    return {"train_loss": loss_sum / token_count, "train_nll": nll_sum / token_count,
            "grad_norm_mean": float(np.mean(norms)), "grad_norm_max": float(np.max(norms)),
            "grad_clip_fraction": float(np.mean(np.asarray(norms) > config["clip_norm"]))}


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_provenance(bundle):
    """Portable content identity: no data/results-directory paths are included."""
    return {"schema_version": 1, "dataset": bundle["metadata"],
            "vocab_size": bundle["vocab_size"],
            "source_sha256": {name: file_sha256(ROOT / name)
                              for name in ["models.py", "train.py", "data.py"]}}


def load_checked_checkpoint(path, config, provenance, model):
    """Reject stale or malformed checkpoints instead of treating them as completed."""
    try:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["config"] != config:
            raise ValueError("configuration differs")
        if saved.get("provenance") != provenance:
            raise ValueError("source/data identity is missing or differs")
        if saved["model_type"] != config["model_type"] or saved["vocab_size"] != provenance["vocab_size"]:
            raise ValueError("model identity differs")
        if not 1 <= saved["epoch"] <= config["epochs"]:
            raise ValueError("invalid checkpoint epoch")
        model.load_state_dict(saved["model_state"], strict=True)
        if any(not bool(torch.isfinite(value).all()) for value in saved["model_state"].values()
               if torch.is_floating_point(value)):
            raise ValueError("non-finite model weights")
        return saved
    except Exception as exc:
        raise ValueError(f"Cannot use checkpoint {path}: {exc}. Preserve this run and choose a fresh --results-dir.") from exc


def archive_records(folder, names, reason):
    """Keep historical outputs when a source-only submission has to be retrained."""
    existing = [folder / name for name in names if (folder / name).exists()]
    if not existing:
        return
    archive = folder / "record_archive" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive.mkdir(parents=True)
    for path in existing:
        path.replace(archive / path.name)
    write_json(archive / "archive_reason.json", {"reason": reason})
    print(f"ARCHIVE historical records: {archive} ({reason})", flush=True)


def record_environment(results_dir, environment):
    """Never silently replace the environment associated with earlier outputs."""
    path = results_dir / "environment.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous == environment:
            return
        if any((results_dir / "runs").glob("*/*.pt")):
            for key in ["source_sha256", "dataset"]:
                if previous.get(key) != environment[key]:
                    raise ValueError(f"Existing checkpoints have different {key}; choose a fresh --results-dir.")
        archive_records(results_dir, ["environment.json"], "environment changed; original record retained")
    write_json(path, environment)


def train_run(bundle, config, results_dir, device):
    results_dir = Path(results_dir)
    folder = results_dir / "runs" / config["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    provenance = run_provenance(bundle)
    seed_everything(config["seed"])
    model = build_model(config["model_type"], bundle["vocab_size"], dropout=config["dropout"]).to(device)
    metrics_path, best_path, last_path = (folder / name for name in ["metrics.json", "best.pt", "last.pt"])
    if metrics_path.exists() and best_path.exists():
        previous = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if previous["config"] != config:
            raise ValueError(f"Configuration differs from completed run: {folder}")
        if previous.get("provenance") != provenance:
            raise ValueError(f"Completed run has missing/different source or data identity: {folder}; use a fresh --results-dir")
        if previous.get("best_checkpoint_sha256") != file_sha256(best_path):
            raise ValueError(f"Completed checkpoint checksum missing or differs: {best_path}; use a fresh --results-dir")
        saved = load_checked_checkpoint(best_path, config, provenance, model)
        if (saved["epoch"] != previous["best_epoch"]
                or saved["validation"]["val_bleu4"] != previous["best_val_bleu4"]
                or saved["validation"]["val_nll"] != previous["best_val_nll"]):
            raise ValueError(f"Checkpoint and metrics disagree: {folder}")
        print(f"SKIP completed {config['run_id']}", flush=True)
        return previous
    if best_path.exists() and not last_path.exists():
        raise ValueError(f"Incomplete run has best.pt but no resumable last.pt: {folder}; use a fresh --results-dir")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], betas=(0.9, 0.999),
                                 weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config["lr"] * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024)
    history, best, bad_epochs, start_epoch = [], None, 0, 1
    if last_path.exists():
        saved = load_checked_checkpoint(last_path, config, provenance, model)
        # The best model may precede last.pt. Do not substitute last weights for it.
        if not best_path.exists():
            if saved["epoch"] != saved["best"]["epoch"]:
                raise ValueError(f"Cannot resume: earlier best checkpoint is missing in {folder}; use a fresh --results-dir")
            save_checkpoint(best_path, {key: saved[key] for key in ["model_state", "config", "vocab_size",
                            "model_type", "epoch", "validation", "parameters", "provenance"]})
        best_saved = load_checked_checkpoint(best_path, config, provenance, model)
        if best_saved["epoch"] != saved["best"]["epoch"]:
            raise ValueError(f"last.pt and best.pt disagree in {folder}")
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        scheduler.load_state_dict(saved["scheduler_state"])
        scaler.load_state_dict(saved["scaler_state"])
        history, best, bad_epochs = saved["history"], saved["best"], saved["bad_epochs"]
        start_epoch = saved["epoch"] + 1
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
        print(f"RESUME {config['run_id']} at epoch {start_epoch}", flush=True)
    else:
        archive_records(folder, ["metrics.json", "history.csv", "validation_predictions.json", "provenance.json"],
                        "no model checkpoints; retraining from scratch")
    if metrics_path.exists():
        archive_records(folder, ["metrics.json"], "recovering completion from last.pt")
    write_json(folder / "provenance.json", provenance)
    for epoch in range(start_epoch, config["epochs"] + 1):
        if bad_epochs >= config["patience"]:
            break
        synchronize(device)
        epoch_started = time.perf_counter()
        row = train_epoch(model, bundle, optimizer, scaler, config, epoch, device)
        synchronize(device)
        trained_at = time.perf_counter()
        validation, predictions = validate(model, bundle, config["eval_batch_size"], device, config["max_len"])
        synchronize(device)
        validated_at = time.perf_counter()
        row.update(validation)
        row.update(epoch=epoch, lr=optimizer.param_groups[0]["lr"],
                   train_seconds=trained_at - epoch_started,
                   validation_seconds=validated_at - trained_at,
                   epoch_seconds=validated_at - epoch_started)
        assert all(math.isfinite(float(value)) for value in row.values())
        history.append(row)
        improved = best is None or (-row["val_bleu4"], row["val_nll"]) < (-best["val_bleu4"], best["val_nll"])
        checkpoint = {"model_state": model.state_dict(), "config": config, "vocab_size": bundle["vocab_size"],
                      "model_type": config["model_type"], "epoch": epoch,
                      "validation": validation, "parameters": parameter_count(model), "provenance": provenance}
        if improved:
            best, bad_epochs = dict(row), 0
            save_checkpoint(folder / "best.pt", checkpoint)
            write_json(folder / "validation_predictions.json", [
                {"index": i, "prediction": prediction, "reference": bundle["raw"]["valid"][i]["en"]}
                for i, prediction in enumerate(predictions)])
        else:
            bad_epochs += 1
        scheduler.step()
        with (folder / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(history)
        checkpoint.update(optimizer_state=optimizer.state_dict(), scheduler_state=scheduler.state_dict(),
                          scaler_state=scaler.state_dict(), history=history, best=best, bad_epochs=bad_epochs,
                          python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                          torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        save_checkpoint(folder / "last.pt", checkpoint)
        print(f"{config['run_id']} epoch={epoch:02d} train_nll={row['train_nll']:.4f} "
              f"val_nll={row['val_nll']:.4f} BLEU4={row['val_bleu4']:.2f} "
              f"clip_fraction={row['grad_clip_fraction']:.3f} time={row['epoch_seconds']:.1f}s best={improved}", flush=True)
    assert best is not None
    metrics = {"run_id": config["run_id"], "model_type": config["model_type"], "config": config,
               "provenance": provenance, "best_checkpoint_sha256": file_sha256(best_path),
               "parameters": parameter_count(model), "best_epoch": best["epoch"],
               "best_val_bleu4": best["val_bleu4"], "best_val_nll": best["val_nll"],
               "epochs_completed": len(history), "early_stopped": len(history) < config["epochs"],
               "training_seconds": sum(row["train_seconds"] for row in history),
               "validation_seconds": sum(row["validation_seconds"] for row in history),
               "total_epoch_seconds": sum(row["epoch_seconds"] for row in history),
               "timing_note": "GPU-synchronized epoch timing includes training and full validation; excludes checkpoint file writes",
               "completed_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(folder / "metrics.json", metrics)
    del model, optimizer, scaler, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--models", default="rnn,transformer,rnn_attention")
    parser.add_argument("--lrs", default="0.001,0.0005")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    bundle = load_bundle(args.data_dir, vocab_size=args.vocab_size)
    assert [len(bundle[key]) for key in ["train", "valid", "test"]] == [29000, 1014, 1000]
    device = torch.device(args.device)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    environment = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
                   "numpy": np.__version__, "sacrebleu": sacrebleu.__version__, "device": str(device),
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   "cuda": torch.version.cuda, "threads": args.threads,
                   "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                     for name in ["models.py", "train.py", "data.py"]},
                   "dataset": bundle["metadata"], "selection_metric": "full validation greedy corpus BLEU-4; tie lower token NLL",
                   "generation_precision": "FP32", "training_precision": "CUDA AMP float16" if device.type == "cuda" else "FP32",
                   "cudnn_deterministic": True, "cudnn_benchmark": False,
                   "fixed_seed": args.seed, "cross_platform_bitwise_reproducibility_guaranteed": False}
    record_environment(args.results_dir, environment)
    runs = []
    for model_type in args.models.split(","):
        for lr in map(float, args.lrs.split(",")):
            config = {"run_id": f"{model_type}_lr{lr:g}", "model_type": model_type, "lr": lr,
                      "epochs": args.epochs, "batch_size": args.batch_size, "eval_batch_size": args.eval_batch_size,
                      "patience": args.patience, "seed": args.seed, "dropout": args.dropout,
                      "label_smoothing": args.label_smoothing, "weight_decay": 0.0001, "clip_norm": 1.0,
                      "max_len": args.max_len, "scheduler": "cosine, eta_min=0.1*initial_lr",
                      "teacher_forcing": 1.0, "vocab_size": bundle["vocab_size"]}
            runs.append(train_run(bundle, config, args.results_dir, device))
    selected = {}
    for model_type in sorted({run["model_type"] for run in runs}):
        chosen = sorted([run for run in runs if run["model_type"] == model_type],
                        key=lambda r: (-r["best_val_bleu4"], r["best_val_nll"], r["run_id"]))[0]
        selected[model_type] = chosen["run_id"]
    selection = {"selected_runs": selected, "candidates": runs, "test_used_for_selection": False,
                 "criterion": "highest full validation greedy BLEU-4; then lower validation token NLL; then run_id",
                 "frozen_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(args.results_dir / "selection.json", selection)
    print(json.dumps({"selected_runs": selected}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
