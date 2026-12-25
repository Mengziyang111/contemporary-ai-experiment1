"""Nested validation, diagnostics and deployment. Run from the experiment directory."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='2'
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits
from dataset import ROOT, LABELS, write_predictions
from nested_heads import plans, read_features, predict_heads, build, cached, fingerprint
from compare import select, compare, mix, stack
from stability import SEEDS, stability
from fusion import blend_text
from analyze import analyze


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8',newline='\n')


def write_csv(path,head,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def run(a):
    if a.out.resolve()==(ROOT/'results').resolve():
        raise ValueError('Use an output folder separate from the published results.')
    data,features=read_features(a.archive)
    a.out.mkdir(exist_ok=True,parents=True)
    if a.predict_only:
        deployment=json.loads((ROOT/'results/stability.json').read_text(encoding='utf8'))
    else:
        for seed in SEEDS:
            evaluate_seed(a,data,features,seed)
        deployment=stability(a.out)
    print('Deployment',deployment['deployed'],flush=True)
    evaluate_seed(a,data,features,42,deployment['deployed'])


def evaluate_seed(a,data,features,seed,deployed=None):
    sub=Path('.') if seed==42 else Path(f'seed{seed}')
    out=a.out/sub
    published=ROOT/'results'/sub
    print('Outer seed',seed,flush=True)
    y,ids=data['y'],data['ids']
    out.mkdir(exist_ok=True,parents=True)
    head_dir=ROOT/'cache'/('heads' if seed==42 else f'heads{seed}')
    if a.frozen:
        manifest=json.loads((published/'selection.json').read_text(encoding='utf8'))
        assert data['digest']==manifest['dataset_sha256']
        if not a.predict_only:
            shutil.copyfile(published/'oof.csv',out/'oof.csv')
    else:
        if not a.reuse_heads:
            build(data,features,head_dir,outer_seed=seed)
        stamp=fingerprint()
        manifest={'dataset_sha256':data['digest'],'models':{}}
    records,inner_rows=[],[]
    outer=np.full(len(y),-1)
    columns=[]
    probcols=[m+'_'+k for m in ['text','image'] for k in LABELS]
    for num,dev,q,inner in plans(data,seed):
        columns.append(inner)
        if num!='full':
            outer[q]=int(num)
            if a.predict_only:
                continue
        print('Evaluate',num,len(dev),len(q),flush=True)
        if a.frozen:
            info=manifest['models'][num]
            assert info['prior']==(np.bincount(y[dev])/len(dev)).tolist()
            heads=predict_heads(data,features,dev,q,info['C'])
        else:
            oo,heads,c,loss=cached(head_dir,num,dev,q,inner,stamp)
            info,ot,ov=select(oo,y[dev])
            info.update(C=c,brier=loss)
            manifest['models'][num]=info
            inner_rows.extend([num,ids[i],int(inner[i]),*ot[j],*ov[j]] for j,i in enumerate(dev))
        cfg=info['selected']['cfg']
        print('Selected',cfg,flush=True)
        if num=='full':
            t=blend_text(heads,info['weights'])
            v=heads['views']
            prior=np.asarray(info['prior'])
            assert deployed in ('plain','fusion')
            dist=stack(info['meta'],t,v,prior) if deployed=='plain' else mix(t,v,prior,cfg)
            write_predictions(data,dist.argmax(1),out/'test_without_label.txt')
            write_csv(out/'test_scores.csv',['guid',*LABELS,*probcols],
                      ([ids[i],*dist[j],*t[j],*v[j]] for j,i in enumerate(q)))
            print('Test counts',np.bincount(dist.argmax(1),minlength=3))
            continue
        scores,t,v,weights,mlp=compare(heads,info)
        if num=='0':
            methods=list(scores)
        assert list(scores)==methods
        preds=np.column_stack([p.argmax(1) for p in scores.values()])
        for j,i in enumerate(q):
            records.append((int(i),[ids[i],num,LABELS[y[i]],*[LABELS[k] for k in preds[j]],
                                    *t[j],*v[j],weights[j],mlp[j]]))
    if a.predict_only:
        return
    assert len(records)==len(y) and (outer>=0).all()
    dump(out/'selection.json',manifest)
    write_csv(out/'split.csv',['guid','group','outer',*[f'inner_{k}' for k in manifest['models']]],
              zip(ids[:len(y)],data['groups'],outer,*columns))
    if not a.frozen:
        write_csv(out/'oof.csv',['model','guid','fold',*probcols],inner_rows)
    write_csv(out/'validation.csv',['guid','fold','truth',*methods,*probcols,'weight','mlp_weight'],
              (row for _,row in sorted(records)))
    evaluation={'stats':data['stats'],'methods':methods,'labels':LABELS}
    dump(out/'evaluation.json',evaluation)
    analyze(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    parser.add_argument('--out',type=Path,default=ROOT/'reproduced')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--reuse-heads',action='store_true',help='Use results of the last full base classifier fits.')
    modes.add_argument('--frozen',action='store_true',help='Refit outer and deployment heads using published choices.')
    parser.add_argument('--predict-only',action='store_true',help='With --frozen, only regenerate the two test files.')
    args=parser.parse_args()
    if args.predict_only and not args.frozen:
        parser.error('--predict-only requires --frozen')
    with threadpool_limits(limits=2):
        run(args)
