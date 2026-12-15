"""Package source, measured outputs and the report; exclude datasets and weights."""
import hashlib,json,zipfile
from pathlib import Path
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent
def main():
    out=ROOT.parent/'output'/'experiment4'; pdf=out/'report.pdf'
    qa=json.loads((out/'visual_qa.json').read_text(encoding='utf-8'))
    assert qa['all_pages_inspected'] and qa['pdf_sha256']==hashlib.sha256(pdf.read_bytes()).hexdigest()
    pages=len(PdfReader(pdf).pages);assert pages<=8
    verification=json.loads((ROOT/'results'/'verification.json').read_text()); assert verification['passed']
    prefix='10245501476_孟子阳_Seq2Seq'; dest=ROOT.parent/'output'/'submission'/(prefix+'.zip')
    entries={p:p.name for p in ROOT.iterdir() if p.is_file() and (p.suffix in ['.py','.txt','.md','.tex','.fontspec'] or p.name in ['.gitignore','.gitattributes'])}
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and p.suffix in ['.json','.csv'] and p.name!='validation_predictions.json': entries[p]=p.relative_to(ROOT).as_posix()
    entries[pdf]='report.pdf';entries[out/'report.tex']='report.tex'
    for p in (out/'figures').glob('*.pdf'):entries[p]='figures/'+p.name
    manifest={'pages':pages,'excluded':['datasets','tokenizer cache','all model weights','virtual environments'],'files':[]}
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for path,relative in entries.items():
            data=path.read_bytes();z.writestr(prefix+'/'+relative,data)
            manifest['files'].append({'path':relative,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)})
        z.writestr(prefix+'/manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert not any(Path(n).suffix in ['.pt','.bin','.safetensors','.jsonl'] or '/data/' in n or '/cache/' in n for n in z.namelist())
        for f in manifest['files']:assert hashlib.sha256(z.read(prefix+'/'+f['path'])).hexdigest()==f['sha256']
    print(json.dumps({'zip':str(dest),'bytes':dest.stat().st_size,'files':len(entries),'pages':pages},ensure_ascii=False))
if __name__=='__main__':main()
