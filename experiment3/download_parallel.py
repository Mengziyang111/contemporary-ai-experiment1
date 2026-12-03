"""公开大文件的可恢复分段下载；逐段检查Content-Range，最后校验摘要。"""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import re
import time
import urllib.request
from pathlib import Path


def download(url: str, target: Path, workers: int = 12, chunk_size: int = 8 * 1024 * 1024,
             expected_md5: str | None = None, expected_sha256: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "CIFAR10-course/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes 0-0/(\d+)", content_range)
        if response.status != 206 or match is None:
            raise ValueError(f"Server did not honor byte range: {response.status}, {content_range}")
        total = int(match[1])
        response.read()
    parts_dir = target.with_name(target.name + ".parts")
    parts_dir.mkdir(exist_ok=True)
    parts = [(index, start, min(total - 1, start + chunk_size - 1))
             for index, start in enumerate(range(0, total, chunk_size))]
    started = time.monotonic()
    def fetch(part):
        index, start, end = part
        path = parts_dir / f"{index:05d}.part"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path.stat().st_size
        last_error = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "CIFAR10-course/1.0"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    expected_range = f"bytes {start}-{end}/{total}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Invalid range: {response.status}, {response.headers.get('Content-Range')}")
                    content = response.read()
                if len(content) != end - start + 1:
                    raise ValueError("Truncated range")
                temporary = path.with_suffix(".tmp")
                temporary.write_bytes(content)
                temporary.replace(path)
                return len(content)
            except Exception as error:
                last_error = error
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Failed part {index}: {last_error}")
    completed, last_print = 0, 0.0
    print(f"Parallel download: {target.name}, {total / 1024**2:.1f} MiB, {workers} connections", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch, part) for part in parts]
        for future in concurrent.futures.as_completed(futures):
            completed += future.result()
            now = time.monotonic()
            if now - last_print >= 10 or completed == total:
                print(f"{target.name}: {completed / total:.1%}, {completed / 1024**2:.1f} MiB, "
                      f"{completed / 1024**2 / max(now-started,.001):.1f} MiB/s", flush=True)
                last_print = now
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    assembled = target.with_name(target.name + ".assembling")
    with assembled.open("wb") as stream:
        for index, _, _ in parts:
            content = (parts_dir / f"{index:05d}.part").read_bytes()
            stream.write(content)
            md5.update(content)
            sha256.update(content)
    if expected_md5 is not None and md5.hexdigest() != expected_md5:
        raise ValueError("MD5 mismatch")
    if expected_sha256 is not None and sha256.hexdigest() != expected_sha256:
        raise ValueError("SHA256 mismatch")
    assembled.replace(target)
    print(json.dumps({"path": str(target), "bytes": total, "md5": md5.hexdigest(), "sha256": sha256.hexdigest(),
                      "seconds": time.monotonic()-started}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-mib", type=int, default=8)
    parser.add_argument("--md5")
    parser.add_argument("--sha256")
    args = parser.parse_args()
    download(args.url, args.target, args.workers, args.chunk_mib * 1024**2, args.md5, args.sha256)
