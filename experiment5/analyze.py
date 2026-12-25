"""Summarize outer predictions, paired resampling and fold-local image permutations."""
import argparse
import csv
import json
from pathlib import Path
import random
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits

from dataset import LABELS, ROOT
from compare import mix, entropy
from fusion import measures


def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def save(folder,name,data):
    (folder/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',
                                      encoding='utf8',newline='\n')


def paired(y,groups,pred):
    pairs=[('fusion',k) for k in ['text_only','image_only','fixed','early','no_prior','mlp','plain']]
    pairs.extend([('entropy','fixed'),('dual','fixed'),('mlp','first_rule'),('balanced','plain'),
                  ('cascade','plain'),('offset','entropy'),('views','center'),('clean_cls','texts_cls')])
    _,g=np.unique(groups,return_inverse=True)
    n=int(g.max()+1)
    blocks={}
    for k in sorted({k for pair in pairs for k in pair}):
        cm=np.zeros((n,9))
        np.add.at(cm,(g,y*3+pred[k]),1)
        blocks[k]=cm
    rng=np.random.default_rng(2027)
    samples={k:[] for k in blocks}
    for _ in range(20):
        ids=rng.integers(0,n,(100,n))
        w=np.array([np.bincount(i,minlength=n) for i in ids],dtype=float)
        for k,b in blocks.items():
            cm=(w@b).reshape(-1,3,3)
            tp=cm.diagonal(axis1=1,axis2=2)
            f1=2*tp/np.maximum(cm.sum(1)+cm.sum(2),1)
            samples[k].append(np.column_stack((tp.sum(1)/cm.sum((1,2)),f1.mean(1),f1[:,1])))
    samples={k:np.vstack(x) for k,x in samples.items()}
    rows={}
    for a,b in pairs:
        aa,bb=pred[a]==y,pred[b]==y
        rows[a+'-'+b]=dict(gain=int((aa&~bb).sum()),loss=int((~aa&bb).sum()),
                           different=int((pred[a]!=pred[b]).sum()),
                           ci=np.quantile(samples[a]-samples[b],[.025,.975],axis=0).tolist())
    return rows


def permutations(y,t,v,fold,models):
    # Shuffle only within the same evaluation fold. Recompute the image-dependent gate.
    rng=np.random.default_rng(2028)
    scores=[]
    for _ in range(200):
        hard=np.empty_like(y)
        for k in range(5):
            ix=np.flatnonzero(fold==k)
            model=models[str(k)]
            p=mix(t[ix],v[rng.permutation(ix)],np.asarray(model['prior']),model['selected']['cfg'])
            hard[ix]=p.argmax(1)
        m=measures(y,hard)
        scores.append([m['accuracy'],m['macro_f1']])
    return dict(mean=np.mean(scores,axis=0).tolist(),
                quantiles=np.quantile(scores,[.025,.975],axis=0).tolist())


def analyze(folder):
    ev=json.loads((folder/'evaluation.json').read_text(encoding='utf8'))
    models=json.loads((folder/'selection.json').read_text(encoding='utf8'))['models']
    va=read(folder,'validation')
    parts=read(folder,'split')
    assert [r['guid'] for r in va]==[r['guid'] for r in parts]
    def labels(k):
        return np.array([LABELS.index(r[k]) for r in va])
    def probs(k):
        return np.array([[float(r[k+'_'+c]) for c in LABELS] for r in va])
    g=np.array([int(r['group']) for r in parts])
    f=np.array([int(r['fold']) for r in va])
    y=labels('truth')
    t,v=probs('text'),probs('image')
    pred={k:labels(k) for k in ev['methods']}
    ev['metrics']={k:measures(y,h) for k,h in pred.items()}
    ev['fold_metrics']={str(i):{k:measures(y[f==i],h[f==i]) for k,h in pred.items()} for i in range(5)}
    ev['fold_stats']={}
    for k in pred:
        stats={}
        for metric in ('accuracy','macro_f1'):
            x=np.array([m[k][metric] for m in ev['fold_metrics'].values()])
            stats[metric]=dict(mean=float(x.mean()),sd=float(x.std(ddof=1)))
        ev['fold_stats'][k]=stats
    save(folder,'evaluation',ev)
    qt=[]
    for ix in np.array_split(np.argsort(entropy(t),kind='stable'),4):
        counts={k:[int(((pred[k][ix]==i)&(y[ix]==i)).sum()) for i in range(3)]
                for k in ('text_only','image_only','fusion','fixed','mlp')}
        qt.append(dict(n=len(ix),truth=np.bincount(y[ix],minlength=3).tolist(),correct=counts))
    test=read_text_results(folder) if 'full' in models else []
    random_ids=set(random.Random(42).sample(range(len(parts)),800))
    naive_train={r['group'] for i,r in enumerate(parts) if i not in random_ids}
    collisions=sum(parts[i]['group'] in naive_train for i in random_ids)
    stats=dict(quartiles=qt,paired=paired(y,g,pred),shuffle=permutations(y,t,v,f,models),
               random_overlap=collisions,mean_weight=float(np.mean([float(r['weight']) for r in va])),
               test_counts=Counter(r['tag'] for r in test),
               sorted_id_mismatches=sum(a!=b for a,b in zip([int(r['guid']) for r in test],
                                                            sorted(int(r['guid']) for r in test))))
    if not test:
        del stats['test_counts'],stats['sorted_id_mismatches']
    save(folder,'analysis',stats)
    for k,m in ev['metrics'].items():
        print(k,round(m['accuracy'],5),round(m['macro_f1'],5),round(m['f1'][1],5))
    print('Paired vs text',stats['paired']['fusion-text_only'])


def read_text_results(folder):
    with (folder/'test_without_label.txt').open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'reproduced')
    with threadpool_limits(2):
        root=parser.parse_args().out
        from stability import SEEDS, stability
        for seed in SEEDS:
            analyze(root/f'seed{seed}')
        analyze(root)
        stability(root)
