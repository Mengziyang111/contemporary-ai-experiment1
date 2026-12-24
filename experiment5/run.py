"""Rebuild grouped out-of-fold selection, holdout evaluation and test output."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '2'
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from dataset import ROOT, LABELS, load, write_predictions
from fusion import partitions, fit_oof, predict, measures, fuse


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def write_csv(path,head,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(head)
        writer.writerows(rows)


def diagnostics(y,group,t,v,prior,cfg):
    fused = fuse(t,v,prior,**cfg).argmax(1)
    blind = fuse(t,None,prior,**cfg).argmax(1)
    a,b = fused==y,blind==y
    rng = np.random.default_rng(2027)
    _,g = np.unique(group,return_inverse=True)
    n = int(g.max()+1)
    deltas = []
    for _ in range(2000):
        counts = np.bincount(rng.integers(0,n,n),minlength=n)
        idx = np.repeat(np.arange(len(y)),counts[g])
        left,right = measures(y[idx],fused[idx]),measures(y[idx],blind[idx])
        deltas.append([left[k]-right[k] for k in ('accuracy','macro_f1')])
    shuffled = []
    for _ in range(200):
        labels = fuse(t,v[rng.permutation(len(v))],prior,**cfg).argmax(1)
        row = measures(y,labels)
        shuffled.append([row['accuracy'],row['macro_f1']])
    def band(x):
        return np.quantile(x,[.025,.975],axis=0).tolist()
    return dict(rescued=int((a&~b).sum()),hurt=int((b&~a).sum()),both_right=int((a&b).sum()),
                both_wrong=int((~a&~b).sum()),paired_delta_ci=band(deltas),
                shuffled_mean=np.mean(shuffled,0).tolist(),shuffled_interval=band(shuffled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--tune-only',action='store_true')
    args = parser.parse_args()
    from encode import signature, FEATURES
    data = load(args.archive)
    with np.load(FEATURES,allow_pickle=False) as f:
        assert f['signature'].item()==signature(data) and np.array_equal(f['ids'],data['ids'])
        features = {k:f[k] for k in f.files if k not in ('ids','signature')}
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    y,g,ids = data['y'],data['groups'],data['ids']
    all_rows = np.arange(len(y))
    dev,val = next(partitions(y,g,all_rows,5,42))
    print('Development and validation',len(dev),len(val),np.bincount(y[dev]),np.bincount(y[val]))
    params,folds,ot,ov = fit_oof(data,features,dev)
    cfg = params['selected']
    params['dataset_sha256'] = data['digest']
    dump(out/'selection.json',params)
    write_csv(out/'split.csv',['guid','group','inner_fold'],zip(ids,g,folds))
    print('Frozen',params['C'],params['weights'],cfg,flush=True)
    probcols = ['text_'+k for k in LABELS]+['image_'+k for k in LABELS]
    write_csv(out/'oof.csv',['guid','truth']+probcols,
              ([ids[i],LABELS[y[i]],*ot[j],*ov[j]] for j,i in enumerate(dev)))
    if args.tune_only:
        return
    probs,t,v,prior = predict(data,features,dev,val,params,full=True)
    metrics = {k:measures(y[val],p.argmax(1)) for k,p in probs.items()}
    for k,m in metrics.items():
        print(k,round(m['accuracy'],4),round(m['macro_f1'],4),round(m['f1'][1],4))
    write_csv(out/'validation.csv',['guid','truth']+list(probs)+probcols,
              ([ids[i],LABELS[y[i]],*[LABELS[p[j].argmax()] for p in probs.values()],*t[j],*v[j]]
               for j,i in enumerate(val)))
    diag = diagnostics(y[val],g[val],t,v,prior,cfg)
    dump(out/'evaluation.json',dict(stats=data['stats'],labels=LABELS,dev=np.bincount(y[dev]).tolist(),
                                    validation=np.bincount(y[val]).tolist(),metrics=metrics,diagnostics=diag))
    query = np.arange(len(y),len(ids))
    final,ft,fv,fp = predict(data,features,all_rows,query,params)
    predictions = final['fusion'].argmax(1)
    write_predictions(data,predictions,out/'test_without_label.txt')
    write_csv(out/'test_scores.csv',['guid',*LABELS]+probcols,
              ([ids[i],*final['fusion'][j],*ft[j],*fv[j]] for j,i in enumerate(query)))
    print('Test counts',np.bincount(predictions,minlength=3))


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
