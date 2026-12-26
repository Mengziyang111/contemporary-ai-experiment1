"""Build a deterministic ZIP from reviewed code, verified records and an approved report."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PREFIX = '10245501476_孟子阳_Seq2Seq'
PUBLIC = ('report.pdf', 'README.md', 'requirements.txt')
SOURCE = """
    analyze_results audit beam_width benchmark_cache bleu_breakdown build_report build_submission
    check_ablation check_averaging check_kv_cache check_models check_probes check_reproduction
    check_variants checkpoint_average data download_eval_model evaluate evaluate_variants
    inference keep_checkpoints kv_cache models prepare_data repeat_variants reproduce
    run_experiments train train_variants tune_decoding validation_probes variants verify_results warmup
""".split()
OTHER = (
    '.gitignore', '.gitattributes', 'protocol.md', 'report_content.tex', 'report_template.tex',
    'TeXGyreTermes.fontspec', 'report_analysis.json', 'training_replay.json',
)
FIGURES = ('curves.pdf', 'gradients.pdf', 'attention.pdf')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def collect(out):
    pdf = out / 'report.pdf'
    qa = read(out / 'visual_qa.json')
    assert qa['all_pages_inspected'] and qa['pdf_sha256'] == sha(pdf.read_bytes())
    assert qa['report_tex_sha256'] == sha((out / 'report.tex').read_bytes())
    assert qa['report_inputs'] == {
        f: sha((ROOT / f).read_bytes()) for f in
        ('build_report.py', 'bleu_breakdown.py', 'report_content.tex', 'report_template.tex', 'report_analysis.json')
    }
    assert qa['figure_sha256'] == {f: sha((out / 'figures' / f).read_bytes()) for f in FIGURES}
    pages = len(PdfReader(pdf).pages)
    assert 1 <= pages <= 8 and pages == qa['pages']
    results = ROOT / 'results'
    verification = results / 'verification.json'
    assert qa['verification_sha256'] == sha(verification.read_bytes())
    checks = read(verification)
    assert checks['passed']
    files = checks['verified_artifacts']
    for key in ('analysis.json', 'checkpoint_average.json', 'validation_probes.json', 'variants/summary.json',
                'variants/selection.json', 'five_model_stability.json', 'beam_width.json',
                'warmup/transformer/selection.json', 'warmup/pre_ln/selection.json'):
        assert key in files
    if read(results / 'environment.json')['device'] == 'cuda':
        assert 'cache_benchmark.json' in files

    # Only explicit sources and verified measurement files can enter the package.
    base = ROOT.parent if ROOT.name == 'code' else ROOT
    entries = {f: (base / f).read_bytes() for f in PUBLIC if f != 'report.pdf'}
    entries['report.pdf'] = pdf.read_bytes()
    for name in [*(s + '.py' for s in SOURCE), *OTHER]:
        entries['code/' + name] = (ROOT / name).read_bytes()
    entries['code/report.tex'] = (out / 'report.tex').read_bytes()
    for name in FIGURES:
        entries['code/figures/' + name] = (out / 'figures' / name).read_bytes()
    entries['code/results/verification.json'] = verification.read_bytes()
    for key, expected in files.items():
        rel = PurePosixPath(key)
        assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in key
        assert not set(rel.parts).intersection({'record_archive', 'cache', 'data', 'pool', 'weights'})
        assert rel.suffix in {'.csv', '.json'} and rel.name != 'validation_predictions.json'
        data = (results / key).read_bytes()
        assert sha(data) == expected, 'Result changed, verify again: ' + key
        entries['code/results/' + key] = data
    assert {f.split('/')[0] for f in entries} == set(PUBLIC) | {'code'}
    assert sum(f.endswith('/history.csv') for f in entries) == 20
    manifest = {
        'pages': pages,
        'excluded': ['datasets', 'tokenizer cache', 'all model weights', 'virtual environments'],
        'files': [{'path': k, 'sha256': sha(v), 'bytes': len(v)} for k, v in sorted(entries.items())],
    }
    entries['code/manifest.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
    return entries, pages


def package(dest, entries):
    dest.parent.mkdir(exist_ok=True, parents=True)
    staged = dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(staged, 'w') as z:
        for key, data in sorted(entries.items()):
            info = zipfile.ZipInfo(PREFIX + '/' + key, date_time=(2026, 12, 26, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
    with zipfile.ZipFile(staged) as z:
        assert z.testzip() is None and len(z.namelist()) == len(entries)
        for key, data in entries.items():
            assert z.read(PREFIX + '/' + key) == data
    staged.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--destination', type=Path, default=ROOT.parent / 'output' / 'submission')
    if not __debug__:
        parser.error('Run Python without -O to enable release checks.')
    args = parser.parse_args()
    entries, pages = collect(args.output_dir)
    dest = args.destination / (PREFIX + '.zip')
    package(dest, entries)
    print(json.dumps(dict(zip=str(dest), bytes=dest.stat().st_size, files=len(entries), pages=pages,
                          sha256=sha(dest.read_bytes())), ensure_ascii=False))


if __name__ == '__main__':
    main()
