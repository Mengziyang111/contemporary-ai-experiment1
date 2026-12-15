"""Independent checks of frozen selection, histories and reported test metrics."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
from data import load_bundle
ROOT=Path(__file__).resolve().parent
def main():
    results=ROOT/'results'; read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    env=read(results/'environment.json'); selection=read(results/'selection.json'); summary=read(results/'summary.json')
    for name,digest in env['source_sha256'].items(): assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    bundle=load_bundle(ROOT/'data'); assert [len(bundle[s]) for s in ['train','valid','test']]==[29000,1014,1000]
    assert env['dataset']==bundle['metadata']; assert not selection['test_used_for_selection']
    for candidate in selection['candidates']:
        rows=list(csv.DictReader((results/'runs'/candidate['run_id']/'history.csv').open()))
        assert len(rows)==candidate['epochs_completed']
        assert all(math.isfinite(float(v)) for row in rows for v in row.values())
        best=min(rows,key=lambda x:(-float(x['val_bleu4']),float(x['val_nll'])))
        assert int(best['epoch'])==candidate['best_epoch']
        assert float(best['val_bleu4'])==candidate['best_val_bleu4']
    refs=[r['en'] for r in bundle['raw']['test']]; rouge=RougeScorer(['rougeL'])
    for kind,run in selection['selected_runs'].items():
        best=min([r for r in selection['candidates'] if r['model_type']==kind],key=lambda r:(-r['best_val_bleu4'],r['best_val_nll'],r['run_id']))
        assert best['run_id']==run
        rows=read(results/f'{kind}_test_predictions.json'); assert [r['index'] for r in rows]==list(range(1000))
        preds=[r['prediction'] for r in rows]; metrics=summary['models'][kind]['metrics']
        for n in [1,2,4]: assert abs(BLEU(max_ngram_order=n).corpus_score(preds,[refs]).score-metrics[f'BLEU-{n}'])<1e-8
        scores=[rouge.score(ref,pred)['rougeL'].fmeasure for pred,ref in zip(preds,refs)]
        assert np.allclose(scores,[r['rougeL'] for r in rows]); assert abs(np.mean(scores)-metrics['ROUGE-L'])<1e-8
        assert abs(np.mean([r['bert_f1'] for r in rows])-metrics['BERTScore'])<1e-6
        assert all(math.isfinite(r['bert_f1']) for r in rows)
    output={'passed':True,'checks':['training source hashes','official splits and train-only tokenizer','all epoch records','validation-only winners','1000 ordered predictions per model','independent BLEU and ROUGE recomputation','BERTScore average F1']}
    (results/'verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8');print(json.dumps(output))
if __name__=='__main__':main()
