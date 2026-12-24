"""Offline audit of predictions and reported metrics. Only the Python standard library is needed."""
import argparse
import csv
import json
import math
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
LABELS = ['negative','neutral','positive']


def read(path):
    with path.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))


def metrics(truth, pred):
    mat = [[0]*3 for _ in range(3)]
    for a,b in zip(truth,pred,strict=True):
        mat[LABELS.index(a)][LABELS.index(b)]+=1
    def f1(i):
        return 2*mat[i][i]/max(1,sum(mat[i])+sum(row[i] for row in mat))
    return sum(mat[i][i] for i in range(3))/len(truth),sum(map(f1,range(3)))/3,mat


def decision(r,config,prior,mode='fusion'):
    t,v,u = [[float(r[m+'_'+k]) for k in LABELS] for m in ('text','image','joint')]
    for values in (t,v,u):
        assert min(values)>=0 and math.isclose(sum(values),1,abs_tol=1e-8)
    w = config['alpha']
    if config['gate']=='entropy':
        w *= -sum(x*math.log(max(x,1e-12)) for x in t)/math.log(3)
    z = config.get('gamma',0)
    mixed = [(1-z)*((1-w)*a+w*b)+z*c for a,b,c in zip(t,v,u)]
    p = {'fusion':mixed, 'text_only':t, 'image_only':v}[mode]
    adjusted = [x/(q**config['beta']) for x,q in zip(p,prior)]
    return LABELS[adjusted.index(max(adjusted))],[x/sum(adjusted) for x in adjusted]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,help='Check official template ordering and training labels')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('Do not run this verifier with python -O')
    d = a.out
    ev = json.loads((d/'evaluation.json').read_text(encoding='utf8'))
    params = json.loads((d/'selection.json').read_text(encoding='utf8'))
    cfg = params['selected']
    rows = read(d/'validation.csv')
    test = read(d/'test_without_label.txt')
    scores = read(d/'test_scores.csv')
    assert len(rows)==800 and len(test)==len(scores)==511
    assert len({r['guid'] for r in test})==len(test)
    assert list(test[0])==['guid','tag']
    ref = d if (d/'split.csv').exists() else ROOT/'results'
    parts = read(ref/'split.csv')
    oof = read(ref/'oof.csv')
    assert len(parts)==len({r['guid'] for r in parts})==4000
    assert {r['guid'] for r in test}.isdisjoint(r['guid'] for r in parts)
    assert [r['guid'] for r in parts if r['inner_fold']=='-1']==[r['guid'] for r in rows]
    assert [r['guid'] for r in parts if r['inner_fold']!='-1']==[r['guid'] for r in oof]
    groups = {}
    for r in parts:
        assert groups.setdefault(r['group'],r['inner_fold'])==r['inner_fold']
    assert len(groups)==ev['stats']['components'] and set(groups.values())=={'-1','0','1','2','3'}
    if a.archive:
        with zipfile.ZipFile(a.archive) as z:
            name, = [k for k in z.namelist() if k.endswith('test_without_label.txt') and '__MACOSX' not in k]
            raw = z.read(name)
            train = dict(list(csv.reader(z.read(name.replace('test_without_label','train')).decode().splitlines()))[1:])
        assert list(train)==[r['guid'] for r in parts]
        assert all(train[r['guid']]==r['truth'] for r in oof+rows)
        answers = iter(r['tag'].encode() for r in test)
        import re
        assert re.sub(b'null',lambda m:next(answers),raw)==(d/'test_without_label.txt').read_bytes()
    dev_prior = [sum(r['truth']==k for r in oof)/len(oof) for k in LABELS]
    assert dev_prior==params['prior']
    assert len(params['grid'])==90
    for item in params['grid']+params['hybrid']:
        setting = item if 'gate' in item else dict(cfg,gamma=item['gamma'])
        hard = [decision(r,setting,dev_prior)[0] for r in oof]
        acc,f1,_ = metrics([r['truth'] for r in oof],hard)
        assert abs(.6*acc+.4*f1-item['score'])<1e-10
    best = max(params['grid'],key=lambda x:x['score'])
    assert all(best[k]==cfg[k] for k in ('gate','alpha','beta'))
    winner = max(params['hybrid'],key=lambda x:x['score'])
    assert cfg['gamma']==(winner['gamma'] if winner['score']-best['score']>=.005 else 0.)
    for mode in ('fusion','text_only','image_only'):
        assert all(decision(r,cfg,dev_prior,mode)[0]==r[mode] for r in rows)
    for name,report in ev['metrics'].items():
        acc,f1,cm = metrics([r['truth'] for r in rows],[r[name] for r in rows])
        assert cm==report['cm'] and abs(acc-report['accuracy'])<1e-12 and abs(f1-report['macro_f1'])<1e-12
    full_prior = [ev['stats']['counts'][k]/4000 for k in LABELS]
    for r,s in zip(test,scores,strict=True):
        pred,proba = decision(s,cfg,full_prior)
        assert r['guid']==s['guid'] and pred==r['tag']
        assert all(abs(x-float(s[k]))<1e-8 for x,k in zip(proba,LABELS))
    print('PASS grouped split, 90 settings, 4 hybrid choices, validation metrics, missing modalities, 511 predictions')
    if a.archive:
        print('PASS exact original row order and byte-level replacement of null labels')


if __name__=='__main__':
    main()
