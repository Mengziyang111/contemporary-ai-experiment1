"""Package source, measured outputs and the report; exclude datasets and weights."""
import argparse,hashlib,json,zipfile
from pathlib import Path
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    out=parser.parse_args().output_dir
    pdf=out/'report.pdf'
    qa=json.loads((out/'visual_qa.json').read_text(encoding='utf-8'))
    assert qa['all_pages_inspected'] and qa['pdf_sha256']==hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert qa['report_tex_sha256']==hashlib.sha256((out/'report.tex').read_bytes()).hexdigest()
    assert qa['verification_sha256']==hashlib.sha256((ROOT/'results'/'verification.json').read_bytes()).hexdigest()
    assert qa['report_inputs']=={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
        for f in ('build_report.py','report_content.tex','report_template.tex','report_analysis.json')}
    pages=len(PdfReader(pdf).pages);assert 1<=pages<=8 and pages==qa['pages']
    verification=json.loads((ROOT/'results'/'verification.json').read_text()); assert verification['passed']
    for name,digest in verification['verified_artifacts'].items():
        assert hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest()==digest, 'Results changed; verify again: '+name
    prefix='10245501476_孟子阳_Seq2Seq'; dest=ROOT.parent/'output'/'submission'/(prefix+'.zip')
    dest.parent.mkdir(exist_ok=True,parents=True)
    entries={p:p.name for p in ROOT.iterdir() if p.name!='report.tex' and p.is_file() and (p.suffix in ['.py','.txt','.md','.tex','.fontspec'] or p.name in ['.gitignore','.gitattributes'])}
    entries[ROOT/'report_analysis.json']='report_analysis.json'
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and p.suffix in ['.json','.csv'] and p.name!='validation_predictions.json' and 'record_archive' not in p.parts: entries[p]=p.relative_to(ROOT).as_posix()
    for name in ('analysis.json','variants/summary.json','variants/selection.json','five_model_stability.json','beam_width.json','warmup/transformer/selection.json','warmup/pre_ln/selection.json'):
        assert name in verification['verified_artifacts']
    assert {name[8:] for name in entries.values() if name.startswith('results/') and name!='results/verification.json'}==set(verification['verified_artifacts'])
    entries[pdf]='report.pdf';entries[out/'report.tex']='report.tex'
    for p in (out/'figures').glob('*.pdf'):entries[p]='figures/'+p.name
    # Only the three required files and code/ are visible at the submission root.
    public = {'report.pdf','README.md','requirements.txt'}
    if ROOT.name == 'code':
        for name in ('README.md', 'requirements.txt'):
            entries[ROOT.parent/name] = name
    entries = {path: name if name in public else 'code/'+name for path,name in entries.items()}
    assert {name.split('/')[0] for name in entries.values()} == public | {'code'}
    assert len(entries)==len(set(entries.values()))
    assert sum(name.endswith('/history.csv') for name in entries.values())==20
    assert set('code/'+name for name in ('reproduce.py','models.py','warmup.py','beam_width.py','repeat_variants.py')) <= set(entries.values())
    manifest={'pages':pages,'excluded':['datasets','tokenizer cache','all model weights','virtual environments'],'files':[]}
    staged=dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(staged,'w',zipfile.ZIP_DEFLATED) as z:
        for path,relative in entries.items():
            data=path.read_bytes();z.writestr(prefix+'/'+relative,data)
            manifest['files'].append({'path':relative,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
        z.writestr(prefix+'/code/manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(staged) as z:
        assert z.testzip() is None
        assert not any(Path(n).suffix in ['.pt','.bin','.safetensors','.jsonl'] or '/data/' in n or '/cache/' in n for n in z.namelist())
        for f in manifest['files']:assert hashlib.sha256(z.read(prefix+'/'+f['path'])).hexdigest()==f['sha256']
    staged.replace(dest)
    print(json.dumps({'zip':str(dest),'bytes':dest.stat().st_size,'files':len(entries),'pages':pages},ensure_ascii=False))
if __name__=='__main__':main()
