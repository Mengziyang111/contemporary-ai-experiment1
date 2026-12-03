"""只打包报告、源码、真实结果和最佳检查点，不包含环境和大数据缓存。"""
from __future__ import annotations
import hashlib
import json
import zipfile
from pathlib import Path

from pypdf import PdfReader


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parent
    workspace = project.parent
    reports = workspace / "output" / "experiment3"
    verification = json.loads((project / "results" / "verification.json").read_text(encoding="utf-8"))
    assert verification["passed"] is True
    pdfs = list(reports.glob("*.pdf"))
    assert len(pdfs) == 1 and len(PdfReader(pdfs[0]).pages) <= 5
    visual_qa = json.loads((reports / "visual_qa.json").read_text(encoding="utf-8"))
    assert visual_qa["all_pages_inspected"] is True and visual_qa["pages"] <= 5
    assert visual_qa["pdf_sha256"] == sha256(pdfs[0]), "视觉检查记录与当前PDF不一致"
    assert visual_qa["pages"] == len(PdfReader(pdfs[0]).pages)
    name = "10245501476_孟子阳_作业三"
    files = []
    for path in project.iterdir():
        if path.is_file() and (path.suffix in {".py", ".md", ".txt"} or path.name in {".gitignore", ".gitattributes"}):
            files.append((path, f"{name}/experiment3/{path.name}"))
    for path in (project / "results").rglob("*"):
        if path.is_file() and path.name != "last.pt" and not path.name.endswith(".tmp"):
            files.append((path, f"{name}/experiment3/{path.relative_to(project).as_posix()}"))
    files.append((project / "data" / "provenance.json", f"{name}/experiment3/data/provenance.json"))
    for path in reports.rglob("*"):
        if path.is_file() and not path.name.endswith(".building.pdf") and path.name != "submission_info.json":
            files.append((path, f"{name}/report/{path.relative_to(reports).as_posix()}"))
    manifest = {"student": "孟子阳", "student_id": "10245501476", "report_pages": len(PdfReader(pdfs[0]).pages),
                "verification": verification, "excluded": ["virtual environment", "download cache", "CIFAR images", "last recovery checkpoints"],
                "files": [{"path": arcname, "bytes": path.stat().st_size, "sha256": sha256(path)} for path, arcname in files]}
    destination = workspace / "output" / "submission" / (name + ".zip")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path, arcname in files:
            bundle.write(path, arcname)
        bundle.writestr(f"{name}/package_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(temporary) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(files) + 1
    temporary.replace(destination)
    result = {"zip": str(destination), "bytes": destination.stat().st_size, "files": len(files) + 1,
              "sha256": sha256(destination), "report_pages": manifest["report_pages"]}
    (reports / "submission_info.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
