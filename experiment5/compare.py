"""Nested selection rules. No outer labels are accepted by the prediction functions."""
import numpy as np
from fusion import HEADS, TEXT, BETA, text_weights, blend_text, measures
from gate_models import fit_models, predict_models, gate_weights


def entropy(p):
    return -(p*np.log(p.clip(1e-12))).sum(axis=1)/np.log(3)


def weight(t,v,cfg):
    alpha=cfg['alpha']
    if cfg['gate']=='fixed':
        return np.full(len(t),alpha)
    if cfg['gate']=='dual':
        a=alpha*(1-entropy(v)+1e-6)
        b=(1-alpha)*(1-entropy(t)+1e-6)
        return a/(a+b)
    if cfg['gate'] not in ('entropy','offset'):
        raise ValueError(cfg)
    return alpha*entropy(t)


def mix(t,v,prior,cfg):
    if t is None and v is None:
        raise ValueError('Need at least one modality')
    if t is None or v is None:
        raw=v if t is None else t
    else:
        a=weight(t,v,cfg)[:,None]
        raw=(1-a)*t+a*v
    adjusted=raw*np.asarray(cfg.get('mult',[1.,1.,1.]))/prior**cfg['beta']
    return adjusted/adjusted.sum(axis=1,keepdims=True)


def screen(records,baseline):
    eligible=[r for r in records if r['score']-baseline['score']>=.005
              and r['accuracy']>=baseline['accuracy']-.002]
    return max(eligible,key=lambda r:r['score'],default=baseline)


def select(oo,y):
    prior=np.bincount(y,minlength=3)/len(y)
    weights=text_weights(oo,y)
    t,v=blend_text(oo,weights),oo['views']

    def evaluate(cfg,a=t,b=v):
        m=measures(y,mix(a,b,prior,cfg).argmax(1))
        return dict(cfg=cfg,score=m['score'],accuracy=m['accuracy'],macro_f1=m['macro_f1'])

    def best(rows):
        return max(rows,key=lambda r:r['score'])

    grids={}
    for mode in ['fixed','entropy','dual']:
        grids[mode]=[evaluate(dict(gate=mode,alpha=i/10,beta=beta)) for beta in BETA for i in range(1,10)]
    baseline=best(grids['entropy'])
    grids['offset']=[evaluate(dict(gate='offset',alpha=baseline['cfg']['alpha'],beta=0.,
                                   mult=[a/10,b/10,1.]))
                     for a in range(10,19,2) for b in range(10,27,2)]
    selected=screen(grids['fixed']+grids['dual']+grids['offset'],baseline)
    singles={name:best([evaluate(dict(gate='fixed',alpha=.5,beta=k),p,None) for k in BETA])['cfg']
             for name,p in [('text',t),('image',v)]}
    info=dict(prior=prior.tolist(),weights=weights,
              best={mode:best(rows) for mode,rows in grids.items()},
              selected=selected,singles=singles,meta=fit_models(t,v,y))
    return info,t,v


def stack(meta,t,v,prior):
    """Missing probabilities are fixed to their training OOF means, not estimated on validation."""
    if t is None and v is None:
        raise ValueError('Need at least one modality')
    if t is None:
        t=np.broadcast_to(meta['mean'][:3],v.shape)
    if v is None:
        v=np.broadcast_to(meta['mean'][3:6],t.shape)
    return predict_models(meta,t,v,prior)['plain']


def compare(heads,info):
    prior=np.asarray(info['prior'])
    weights=info['weights']
    t,v=blend_text(heads,weights),heads['views']
    cfg=info['selected']['cfg']
    p={mode:mix(t,v,prior,entry['cfg']) for mode,entry in info['best'].items()}
    p.update(fusion=mix(t,v,prior,cfg),text_only=mix(t,None,prior,cfg),
             image_only=mix(None,v,prior,cfg),
             text_tuned=mix(t,None,prior,info['singles']['text']),
             image_tuned=mix(None,v,prior,info['singles']['image']),
             no_prior=mix(t,v,prior,dict(cfg,beta=0.,mult=[1.,1.,1.])),
             first_rule=mix(t,v,prior,dict(gate='entropy',alpha=.6,beta=.45)),
             fixed_rule=mix(t,v,prior,dict(gate='fixed',alpha=.5,beta=.45)),
             late_clip=(heads['clip_text']+v)/2,
             no_flip=mix(t,heads['center'],prior,cfg),
             majority=np.tile(prior,(len(t),1)))
    # The cached and refitted heads can arrive in different insertion orders.
    p.update({h:heads[h] for h in HEADS})
    p.update(predict_models(info['meta'],t,v,prior))
    for label,drop in [('tfidf',{'lexical'}),('roberta',{'clean_cls','sentiment'}),
                       ('clip_text',{'clip_text'}),('sentiment',{'sentiment'})]:
        keep={h:weights[h] for h in TEXT if h not in drop}
        u=blend_text(heads,keep)/sum(keep.values())
        p['no_'+label]=mix(u,v,prior,cfg)
    p['plain_text_only']=stack(info['meta'],t,None,prior)
    p['plain_image_only']=stack(info['meta'],None,v,prior)
    assert all(np.isfinite(x).all() and np.allclose(x.sum(1),1) for x in p.values())
    return p,t,v,weight(t,v,cfg),gate_weights(info['meta'],t,v)
