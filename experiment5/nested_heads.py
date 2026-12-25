"""Build strictly separated inner-fold classifier outputs for five evaluations and one refit."""
import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
from fusion import partitions, fit_predict, C_GRID, HEADS, brier
from dataset import ROOT, load
from encode import signature, FEATURES


def read_features(archive):
    data = load(archive)
    with np.load(FEATURES, allow_pickle=False) as store:
        if store['signature'].item() != signature(data) or not np.array_equal(store['ids'], data['ids']):
            raise ValueError('Features do not match this dataset. Run encode.py again.')
        features = {k:store[k] for k in store if k not in ('signature','ids')}
    return data, features


def plans(data,outer_seed=42):
    y,g = data['y'],data['groups']
    rows = np.arange(len(y))
    splits = list(partitions(y,g,rows,5,outer_seed))
    assert np.array_equal(np.sort(np.concatenate([v for _,v in splits])), rows)
    if outer_seed==42:
        splits.append((rows, np.arange(len(y),len(data['ids']))))
    for i,(dev,query) in enumerate(splits):
        inner = np.full(len(y), -1)
        for k,(tr,va) in enumerate(partitions(y,g,dev,4,43)):
            assert np.all(inner[va] == -1)
            inner[va] = k
        assert np.array_equal(np.flatnonzero(inner>=0),dev)
        yield str(i) if i<5 else 'full',dev,query,inner


def inner_fit(data,features,dev,inner):
    y = data['y'][dev]
    scores = {(h,c):np.zeros((len(dev),3)) for h in HEADS for c in C_GRID}
    for k in range(4):
        val = inner[dev] == k
        print('  inner',k,'held out',val.sum(),flush=True)
        for key,p in fit_predict(data,features,dev[~val],dev[val]).items():
            scores[key][val] = p
    losses = {h:[brier(scores[h,c],y) for c in C_GRID] for h in HEADS}
    choices = {h:C_GRID[int(np.argmin(losses[h]))] for h in HEADS}
    return {h:scores[h,c] for h,c in choices.items()},choices,losses


def predict_heads(data,features,dev,query,choices):
    c = dict(choices)
    # Keep regularization identical inside the raw-clean and single-dual view comparisons.
    c.update(texts_cls=c['clean_cls'],center=c['views'])
    return {h:p for (h,_),p in fit_predict(data,features,dev,query,c).items()}


def fingerprint():
    h=hashlib.sha256()
    for path in (FEATURES, ROOT/'fusion.py', Path(__file__)):
        b=path.read_bytes()
        h.update(b.replace(b'\r\n',b'\n') if path.suffix=='.py' else b)
    h.update((np.__version__+sklearn.__version__).encode())
    return h.hexdigest()


def build(data,features,folder,limit=None,outer_seed=42):
    folder.mkdir(parents=True,exist_ok=True)
    stamp=fingerprint()
    for num,dev,query,inner in plans(data,outer_seed):
        print('Fit',num,len(dev),len(query),flush=True)
        oo,c,loss = inner_fit(data,features,dev,inner)
        pp=predict_heads(data,features,dev,query,c)
        assert all(np.isfinite(p).all() and np.allclose(p.sum(1),1) for p in [*oo.values(),*pp.values()])
        path=folder/(num+'.npz')
        np.savez(path,stamp=stamp,dev=dev,query=query,inner=inner,
                 info=json.dumps([c,loss]),**{'o_'+h:p for h,p in oo.items()},**pp)
        if num==limit:
            break


def cached(folder,num,dev,query,inner,stamp):
    with np.load(folder/(num+'.npz'),allow_pickle=False) as f:
        assert f['stamp'].item()==stamp
        assert all(np.array_equal(f[k],v) for k,v in [('dev',dev),('query',query),('inner',inner)])
        c,loss=json.loads(f['info'].item())
        return {h:f['o_'+h] for h in HEADS},{h:f[h] for h in HEADS},c,loss
