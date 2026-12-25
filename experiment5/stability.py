"""Paired analysis of two predeclared repeat splits, excluding the exploratory seed."""
import json
import numpy as np
from analyze import read, save
from dataset import LABELS

SEEDS=(137,2027)


def decision(metrics):
    deltas=[]
    for seed in SEEDS:
        trial=metrics[str(seed)]
        a,b=trial['plain'],trial['fusion']
        deltas.append([a['accuracy']-b['accuracy'],a['macro_f1']-b['macro_f1'],
                       a['f1'][1]-b['f1'][1],a['score']-b['score']])
    means=[sum(c)/len(c) for c in zip(*deltas)]
    checks=[x>=0 for d in deltas for x in d[:2]]+[means[2]>=0,means[3]>=.003]
    return dict(deployed='plain' if all(checks) else 'fusion',checks=checks,
                delta_order=['accuracy','macro_f1','neutral_f1','score'],
                deltas=deltas,mean_delta=means)


def group_matrices(data,groups,method):
    codes=[3*LABELS.index(r['truth'])+LABELS.index(r[method]) for r in data]
    m=np.zeros((int(groups.max())+1,9))
    np.add.at(m,(groups,codes),1.)
    return m


def metrics_from_matrix(table):
    cm=table.reshape(-1,3,3)
    tp=cm.diagonal(axis1=1,axis2=2)
    f=2*tp/np.maximum(cm.sum(1)+cm.sum(2),1)
    a=tp.sum(1)/cm.sum((1,2))
    m=f.mean(1)
    return np.column_stack((a,m,f[:,1],.6*a+.4*m))


def stability(folder):
    dirs=[folder/f'seed{seed}' for seed in SEEDS]
    trials={str(s):json.loads((d/'evaluation.json').read_text(encoding='utf8'))['metrics']
            for s,d in zip(SEEDS,dirs)}
    outcome=decision(trials)
    outcome['seeds']=list(SEEDS)
    splits=[read(d,'split') for d in dirs]
    rows=[read(d,'validation') for d in dirs]
    ref=[(r['guid'],r['group']) for r in splits[0]]
    for split,data in zip(splits,rows):
        assert [(r['guid'],r['group']) for r in split]==ref
        assert [r['guid'] for r in data]==[k for k,_ in ref]
        assert [r['truth'] for r in data]==[r['truth'] for r in rows[0]]
    _,g=np.unique([int(k) for _,k in ref],return_inverse=True)
    n=int(g.max()+1)
    pairs=[('plain','fusion'),('plain','plain_text_only'),('plain','plain_image_only'),
           ('fusion','text_only'),('fusion','image_only'),('plain','text_tuned'),
           ('plain','image_tuned'),('cascade','plain'),('balanced','plain')]
    keys=sorted({k for p in pairs for k in p})
    blocks={k:[group_matrices(row,g,k) for row in rows] for k in keys}
    rng=np.random.default_rng(2029)
    samples={k:[] for k in keys}
    for _ in range(20):
        # A group gets exactly the same multiplicity across both seeds and all methods.
        draws=rng.integers(0,n,(100,n))
        weights=np.array([np.bincount(row,minlength=n) for row in draws],dtype=float)
        for k in keys:
            samples[k].append(sum(metrics_from_matrix(weights@b) for b in blocks[k])/len(dirs))
    samples={k:np.vstack(v) for k,v in samples.items()}
    outcome['paired_ci']={a+'-'+b:np.quantile(samples[a]-samples[b],[.025,.975],axis=0).tolist()
                          for a,b in pairs}
    outcome['means']={k:np.mean([metrics_from_matrix(b.sum(0))[0] for b in v],axis=0).tolist()
                      for k,v in blocks.items()}
    outcome['wins']={str(s):sum(m['plain']['accuracy']>m['fusion']['accuracy']
                            for m in json.loads((d/'evaluation.json').read_text(encoding='utf8'))['fold_metrics'].values())
                     for s,d in zip(SEEDS,dirs)}
    save(folder,'stability',outcome)
    return outcome
