"""Evaluate frozen validation winners on the official test split."""
import csv, gc, hashlib, json, os, time
from pathlib import Path
import zoneinfo  # Initialize the Windows standard-library extension before CUDA DLLs.
import pandas  # Load BERTScore/NLTK dependencies before torch on Windows.
import numpy as np
import torch
from sacrebleu.metrics import BLEU
from rouge_score.rouge_scorer import RougeScorer
from bert_score import BERTScorer
from bert_score.utils import model2layers
from data import load_bundle, make_loader, decode
from models import build_model

ROOT=Path(__file__).resolve().parent
def save(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    print('Preparing frozen test evaluation',flush=True)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    results=ROOT/'results'; selection=json.loads((results/'selection.json').read_text(encoding='utf-8'))
    assert selection['test_used_for_selection'] is False
    bundle=load_bundle(ROOT/'data'); refs=[r['en'] for r in bundle['raw']['test']]
    print('Dataset loaded',flush=True)
    summary={'selection':selection,'models':{},'metric_protocol':{'BLEU':'case-sensitive corpus BLEU, tokenizer13a, exponential smoothing, max order1/2/4, scale0-100', 'ROUGE-L':'mean sentence F1, rouge_score default no stemming, scale0-1', 'BERTScore':'microsoft/deberta-large-mnli, default layer18, idf=False, rescale=False, slow tokenizer, float32; mean F1', 'decoding':'FP32 greedy, max80 tokens, EOS termination'}}
    for kind,run in selection['selected_runs'].items():
        print('Generating '+kind,flush=True)
        ckpt=torch.load(results/'runs'/run/'best.pt',map_location='cpu',weights_only=False)
        model=build_model(kind,bundle['vocab_size'],dropout=ckpt['config']['dropout']).to(device).eval(); model.load_state_dict(ckpt['model_state'])
        predictions=[]; sync(); started=time.perf_counter()
        for src,tgt in make_loader(bundle['test'],batch_size=64):
            generated=model.generate(src.to(device),max_len=80)
            predictions.extend(decode(bundle['tokenizer'],ids) for ids in generated.cpu().tolist())
        sync(); seconds=time.perf_counter()-started
        assert len(predictions)==1000
        rouge=RougeScorer(['rougeL'])
        metric={f'BLEU-{n}':BLEU(max_ngram_order=n).corpus_score(predictions,[refs]).score for n in [1,2,4]}
        scores=[rouge.score(ref,pred)['rougeL'].fmeasure for pred,ref in zip(predictions,refs)]
        metric.update({'ROUGE-L':float(np.mean(scores)),'test_generation_seconds':seconds})
        rows=[{'index':i,'prediction':pred,'rougeL':scores[i]} for i,pred in enumerate(predictions)]
        save(results/f'{kind}_test_predictions.json',rows)
        summary['models'][kind]={'run':run,'parameters':ckpt['parameters'],'epoch':ckpt['epoch'],'metrics':metric}
        summary['models'][kind]['length_groups']={}
        for label,lo,hi in [('short',0,15),('medium',16,25),('long',26,999)]:
            indices=[i for i,(src,tgt) in enumerate(bundle['test']) if lo<=len(src)-2<=hi]
            summary['models'][kind]['length_groups'][label]={'count':len(indices),'source_BPE_range':[lo,hi],
                'BLEU-4':BLEU().corpus_score([predictions[i] for i in indices],[[refs[i] for i in indices]]).score}
        del model,ckpt; gc.collect(); torch.cuda.empty_cache()
    save(results/'summary_lexical.json',summary)
    cache=ROOT/'cache'/'deberta-large-mnli'
    print('Loading official BERTScore model',flush=True)
    scorer=BERTScorer(model_type=str(cache), num_layers=model2layers['microsoft/deberta-large-mnli'],lang='en',device=str(device))
    for kind,item in summary['models'].items():
        path=results/f'{kind}_test_predictions.json'; rows=json.loads(path.read_text(encoding='utf-8'))
        p,r,f=scorer.score([row['prediction'] for row in rows],refs,verbose=True)
        item['metrics']['BERTScore']=float(f.mean()); item['bertscore_hash']=scorer.hash
        for row,pp,rr,ff in zip(rows,p.tolist(),r.tolist(),f.tolist()): row.update(bert_precision=pp,bert_recall=rr,bert_f1=ff)
        save(path,rows); print(kind,item['metrics'],flush=True)
    summary['evaluation_model']={'repository':'microsoft/deberta-large-mnli','revision':'7296194b9009373def4f7c5dad292651e4b5cf4e','sha256':hashlib.sha256((cache/'pytorch_model.bin').read_bytes()).hexdigest()}
    save(results/'summary.json',summary)

if __name__=='__main__': main()
