"""下载、校验并加载官方CIFAR-10；分层划分与训练子集统计量。"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
DATASET_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"


def hashes(path: Path) -> dict[str, str]:
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    return {"md5": md5.hexdigest(), "sha256": sha256.hexdigest()}


def prepare_data(data_dir: Path) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "cifar10.npz"
    provenance_path = data_dir / "provenance.json"
    if cache.exists() and provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("cache_sha256") != hashes(cache)["sha256"]:
            raise ValueError("数据缓存SHA-256不符，请检查文件是否被改动。")
        return provenance
    archive = data_dir / "cifar-10-python.tar.gz"
    if not archive.exists():
        partial = archive.with_suffix(archive.suffix + ".part")
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "CIFAR10-course-experiment/1.0"})
        print(f"Downloading official CIFAR-10: {DATASET_URL}", flush=True)
        with urllib.request.urlopen(request, timeout=90) as response, partial.open("wb") as target:
            received, last_log = 0, time.monotonic()
            while chunk := response.read(1024 * 1024):
                target.write(chunk)
                received += len(chunk)
                if time.monotonic() - last_log >= 10:
                    print(f"Downloaded {received / 1024**2:.1f} MiB", flush=True)
                    last_log = time.monotonic()
        partial.replace(archive)
    archive_hashes = hashes(archive)
    if archive_hashes["md5"] != ARCHIVE_MD5:
        raise ValueError(f"官方归档MD5校验失败：{archive_hashes['md5']}")
    # 仅从已核验的官方归档读取指定成员，不解压未知路径。
    with tarfile.open(archive, "r:gz") as bundle:
        def read_batch(name: str):
            member = bundle.extractfile("cifar-10-batches-py/" + name)
            if member is None:
                raise ValueError(name)
            batch = pickle.load(member, encoding="bytes")
            return batch[b"data"].reshape(-1, 3, 32, 32), np.asarray(batch[b"labels"], dtype=np.int64)
        train_batches = [read_batch(f"data_batch_{i}") for i in range(1, 6)]
        test_images, test_labels = read_batch("test_batch")
    train_images = np.concatenate([item[0] for item in train_batches])
    train_labels = np.concatenate([item[1] for item in train_batches])
    assert train_images.shape == (50000, 3, 32, 32)
    assert test_images.shape == (10000, 3, 32, 32)
    assert np.array_equal(np.bincount(train_labels), np.full(10, 5000))
    assert np.array_equal(np.bincount(test_labels), np.full(10, 1000))
    np.savez(cache, train_images=train_images, train_labels=train_labels,
             test_images=test_images, test_labels=test_labels)
    provenance = {
        "name": "CIFAR-10 Python version", "url": DATASET_URL,
        "reference": "Alex Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009",
        "archive_bytes": archive.stat().st_size, "archive_hashes": archive_hashes,
        "official_md5_verified": True, "cache_sha256": hashes(cache)["sha256"],
        "train_shape": list(train_images.shape), "test_shape": list(test_images.shape),
        "train_class_counts": np.bincount(train_labels).tolist(),
        "test_class_counts": np.bincount(test_labels).tolist(), "class_names": CLASSES,
    }
    provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CIFAR-10 downloaded, verified and cached.", flush=True)
    return provenance


def make_split(labels: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train, val = [], []
    for category in range(10):
        indices = np.flatnonzero(labels == category)
        rng.shuffle(indices)
        val.extend(indices[:500])
        train.extend(indices[500:])
    train, val = np.asarray(train), np.asarray(val)
    rng.shuffle(train)
    rng.shuffle(val)
    assert len(train) == 45000 and len(val) == 5000
    assert len(np.intersect1d(train, val)) == 0
    assert len(np.unique(np.concatenate([train, val]))) == 50000
    return train, val


def channel_statistics(images: np.ndarray, indices: np.ndarray) -> tuple[list[float], list[float]]:
    """只用45,000张训练子集，分块累加，避免使用验证/测试信息。"""
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    count = 0
    for start in range(0, len(indices), 1000):
        block = images[indices[start:start + 1000]].astype(np.float64) / 255.0
        total += block.sum(axis=(0, 2, 3))
        squares += np.square(block).sum(axis=(0, 2, 3))
        count += block.shape[0] * 32 * 32
    mean = total / count
    std = np.sqrt(squares / count - np.square(mean))
    return mean.tolist(), std.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    print(json.dumps(prepare_data(args.data_dir), indent=2))
