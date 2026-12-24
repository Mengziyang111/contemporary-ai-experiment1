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
