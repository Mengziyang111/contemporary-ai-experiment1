"""Post-hoc analysis. Does not fit models or change selection or test labels."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random

from verify import ROOT, LABELS


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def image_weight(row,alpha):
    probs = [float(row['text_'+lab]) for lab in LABELS]
    return -alpha*sum(p*math.log(max(p,1e-12)) for p in probs)/math.log(3)


def analyze(root):
    settings = json.loads((root/'selection.json').read_text(encoding='utf8'))
    cfg = settings['selected']
    parts = read(root/'split.csv')
    va = read(root/'validation.csv')
    test = read(root/'test_without_label.txt')
    # Simulate random holdout without modifying the actual split.
    random_ids = set(random.Random(42).sample(range(len(parts)),len(va)))
    naive_train = {r['group'] for i,r in enumerate(parts) if i not in random_ids}
    collisions = sum(parts[i]['group'] in naive_train for i in random_ids)
    order = sorted(va,key=lambda r:image_weight(r,cfg['alpha']))
    groups = []
    for start in range(0,len(va),200):
        q = order[start:start+200]
        counts = {k:sum(x[k]==x['truth'] for x in q) for k in ['text_only','image_only','fusion','fixed']}
        groups.append(dict(n=len(q),min_weight=image_weight(q[0],cfg['alpha']),
                           max_weight=image_weight(q[-1],cfg['alpha']),correct=counts))
    def contrast(rows):
        return dict(changed=sum(r['fusion']!=r['fixed'] for r in rows),
                    gain=sum(r['fusion']==r['truth']!=r['fixed'] for r in rows),
                    loss=sum(r['fixed']==r['truth']!=r['fusion'] for r in rows))
    return dict(random_overlap=collisions,quartiles=groups,gate_vs_fixed=contrast(va),
                mean_weight=sum(image_weight(r,cfg['alpha']) for r in va)/len(va),
                test_counts=Counter(r['tag'] for r in test),
                sorted_id_mismatches=sum(a!=b for a,b in zip([int(r['guid']) for r in test],
                                                            sorted(int(r['guid']) for r in test))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'results')
    folder=p.parse_args().out
    stats=analyze(folder)
    (folder/'analysis.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8',newline='\n')
    print(stats)
