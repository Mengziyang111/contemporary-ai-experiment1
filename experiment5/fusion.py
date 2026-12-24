"""Fold-local classifiers and missing-modality-aware probability fusion."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

C_GRID = (.25, 2., 16.)
BETA = (0., .15, .30, .45, .60)
TEXT = ('lexical', 'clean_cls', 'sentiment', 'clip_text')
HEADS = TEXT + ('texts_cls', 'center', 'views', 'early')


def partitions(y, groups, indices, count, seed):
    kfold = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    for a,b in kfold.split(indices,y[indices],groups[indices]):
        tr,va = indices[a],indices[b]
        assert not set(groups[tr]) & set(groups[va])
        assert len(np.unique(y[tr])) == 3
        yield tr,va


def matrices(data, features, train, pred, keys):
    idx = np.r_[train,pred]
    n = len(train)
    def center(x):
        x = x.astype(np.float64)
        return normalize(x-x[:n].mean(axis=0))
    if 'lexical' in keys:
        docs = [data['clean'][i] for i in idx]
        blocks = []
        for analyzer,ngram in [('word',(1,2)), ('char_wb',(3,5))]:
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2,
                                  max_features=35000, sublinear_tf=True)
            vec.fit(docs[:n])
            blocks.append(vec.transform(docs))
        yield 'lexical', normalize(hstack(blocks,format='csr'))
    for key in ('clean_cls','texts_cls','center'):
        if key in keys:
            yield key,center(features[key][idx])
    if 'sentiment' in keys:
        # Fixed tweet polarity scores are covariates, not the target labels.
        yield 'sentiment',center(features['clean_logits'][idx])
    txt = center(features['clip_text'][idx])
    img = center(normalize(features['center'][idx]+features['mirror'][idx]))
    if 'clip_text' in keys:
        yield 'clip_text',txt
    if 'views' in keys:
        yield 'views',img
    if 'early' in keys:
        yield 'early',normalize(np.column_stack((txt,img)))


def fit_predict(data, features, train, pred, choices=None, contributions=None):
    """Every candidate sees the same fold and the same labels."""
    keys = HEADS if choices is None else tuple(choices)
    y = data['y'][train]
    scores = {}
    for name,x in matrices(data,features,train,pred,keys):
        for c in C_GRID if choices is None else (choices[name],):
            clf = LogisticRegression(C=c,solver='lbfgs',max_iter=500,tol=1e-6)
            clf.fit(x[:len(train)],y)
            assert clf.n_iter_[0]<500 and list(clf.classes_)==[0,1,2]
            scores[name,c] = clf.predict_proba(x[len(train):])
            # Store the two linear logit contributions for the image permutation control.
            if name=='early' and contributions is not None:
                a,b = np.split(x[len(train):],2,axis=1)
                u,w = np.split(clf.coef_,2,axis=1)
                assert np.allclose((a*a).sum(1),.5) and np.allclose((b*b).sum(1),.5)
                contributions.extend([a@u.T+clf.intercept_,b@w.T])
                assert np.allclose(softmax(sum(contributions),axis=1),scores[name,c])
    return scores


def brier(p,y):
    return float(np.square(p-np.eye(3)[y]).sum(axis=1).mean())


def text_weights(heads,y):
    """Simplex-constrained least squares on out-of-fold probabilities."""
    a = np.stack([heads[h].ravel() for h in TEXT],axis=1)
    target = np.eye(3)[y].ravel()
    result = minimize(lambda w:np.sum((a@w-target)**2)/len(y), np.full(len(TEXT),1/len(TEXT)),
                      method='SLSQP',bounds=[(0.,1.)]*len(TEXT),
                      constraints={'type':'eq','fun':lambda w:w.sum()-1.},tol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    return dict(zip(TEXT,result.x.tolist()))


def blend_text(heads,weights):
    return sum(w*heads[h] for h,w in weights.items())


def fuse(text,image,prior,alpha=0.5,beta=0.,gate='fixed',joint=None,gamma=0.):
    """alpha is the image weight or, for entropy gating, the maximum image weight."""
    if text is None and image is None:
        raise ValueError('At least one input modality is required')
    if text is None:
        p = image
    elif image is None:
        p = text
    else:
        a = alpha
        if gate=='entropy':
            entropy = -(text*np.log(text.clip(1e-12))).sum(1,keepdims=True)/np.log(3.)
            a = alpha*entropy
        elif gate!='fixed':
            raise ValueError(gate)
        p = (1-a)*text+a*image
        if gamma:
            if joint is None:
                raise ValueError('Joint probabilities required when gamma is positive')
            p = (1-gamma)*p+gamma*joint
    adjusted = p / np.power(prior,beta)
    return adjusted/adjusted.sum(1,keepdims=True)


def measures(y,pred):
    cm = np.bincount(3*y+pred,minlength=9).reshape(3,3)
    tp = cm.diagonal()
    den = cm.sum(1)+cm.sum(0)
    f1 = 2*tp/np.maximum(den,1)
    acc,macro = float(tp.sum()/cm.sum()),float(f1.mean())
    return {'accuracy':acc,'macro_f1':macro,'f1':f1.tolist(),'cm':cm.tolist(),
            'score':.6*acc+.4*macro}


def grid_search(y,t,v,prior):
    records = []
    for gate in ('fixed','entropy'):
        for beta in BETA:
            for k in range(1,10):
                cfg = dict(alpha=k/10,beta=beta,gate=gate)
                p = fuse(t,v,prior,**cfg)
                m = measures(y,p.argmax(1))
                records.append({**cfg,**{n:m[n] for n in ('score','accuracy','macro_f1')}})
    return records


def choose(records):
    row = max(records,key=lambda r:r['score'])
    return {k:row[k] for k in ('alpha','beta','gate')}


def fit_oof(data,features,dev):
    y,g = data['y'],data['groups']
    folds = np.full(len(y),-1)
    oof = {}
    for fold,(tr,val) in enumerate(partitions(y,g,dev,4,43)):
        print('Inner fold',fold,len(tr),len(val),flush=True)
        assert (folds[val]==-1).all()
        folds[val] = fold
        for key,p in fit_predict(data,features,tr,val).items():
            if key not in oof:
                oof[key] = np.zeros((len(y),3))
            oof[key][val] = p
    assert np.all(folds[dev]>=0)
    y = y[dev]
    prior = np.bincount(y,minlength=3)/len(y)
    losses = {h:[brier(oof[h,c][dev],y) for c in C_GRID] for h in HEADS}
    choices = {h:C_GRID[np.argmin(losses[h])] for h in HEADS}
    heads = {h:oof[h,c][dev] for h,c in choices.items()}
    weights = text_weights(heads,y)
    t,v = blend_text(heads,weights),heads['views']
    rows = grid_search(y,t,v,prior)
    single = {}
    for name,p in [('text',t),('image',v)]:
        single[name] = max(BETA,key=lambda b:measures(y,fuse(p,None,prior,beta=b).argmax(1))['score'])
    params = dict(C=choices,brier=losses,weights=weights,grid=rows,selected=choose(rows),
                  single_beta=single,prior=prior.tolist())
    candidates = []
    for gamma in (0.,.25,.5,.75):
        p = fuse(t,v,prior,**params['selected'],joint=heads['early'],gamma=gamma)
        candidates.append(dict(gamma=gamma,**measures(y,p.argmax(1))))
    winner = max(candidates,key=lambda m:m['score'])
    params['hybrid'] = candidates
    params['selected']['gamma'] = winner['gamma'] if winner['score']-candidates[0]['score']>=.005 else 0.
    return params,folds,t,v,heads['early']


def predict(data,features,fit,query,params,full=False):
    parts = []
    heads = {h:p for (h,c),p in fit_predict(data,features,fit,query,params['C'],parts).items()}
    prior = np.bincount(data['y'][fit])/len(fit)
    t,v = blend_text(heads,params['weights']),heads['views']
    cfg = params['selected']
    out = {'fusion':fuse(t,v,prior,joint=heads['early'],**cfg)}
    if full:
        out.update(heads)
        # Compare models with the same penalty and inputs except for the stated intervention.
        c = params['C']['clean_cls']
        for head,c in [('texts_cls',c),('center',params['C']['views'])]:
            if c!=params['C'][head]:
                out[head]=fit_predict(data,features,fit,query,{head:c})[head,c]
        out['late_clip']=(heads['clip_text']+v)/2
        out['text_only']=fuse(t,None,prior,**cfg)
        out['image_only']=fuse(None,v,prior,**cfg)
        out['text_tuned']=fuse(t,None,prior,beta=params['single_beta']['text'])
        out['image_tuned']=fuse(None,v,prior,beta=params['single_beta']['image'])
        out['no_prior']=fuse(t,v,prior,joint=heads['early'],**dict(cfg,beta=0))
        out['late_selected']=fuse(t,v,prior,**dict(cfg,gamma=0))
        for gate in ('fixed','entropy'):
            local = choose([r for r in params['grid'] if r['gate']==gate])
            out[gate] = fuse(t,v,prior,**local)
        out['majority']=np.tile(prior,(len(query),1))
    return out,t,v,prior,parts
