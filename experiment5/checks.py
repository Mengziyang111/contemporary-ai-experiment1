"""Small offline regression tests for the main leakage and fusion failure modes."""
import unittest
import json
from compare import mix, screen, weight
from gate_models import fit_models, predict_models

import numpy as np

from dataset import groups, clean
from fusion import fuse, measures, partitions


class Checks(unittest.TestCase):
    def test_transitive(self):
        keys = [('t','i'),('t','j'),('u','j'),('a','x'),('','b'),('','c')]
        self.assertEqual(groups(keys).tolist(),[0,0,0,3,4,5])

    def test_preserve_wording(self):
        self.assertEqual(clean('RT @a: @b NOT bad! #Wow  https://a.bc'), '@user NOT bad! #Wow http')

    def test_split(self):
        g = np.arange(360)//3
        y = np.arange(360)%3
        covered = []
        for a,b in partitions(y,g,np.arange(len(y)),4,43):
            self.assertFalse(set(g[a])&set(g[b]))
            covered.extend(b.tolist())
        self.assertEqual(sorted(covered), list(range(360)))

    def test_entropy_limits(self):
        t = np.array([[1/3]*3,[1.,0.,0.]])
        v = np.array([[0.,0.,1.]]*2)
        p = fuse(t,v,np.full(3,1/3),alpha=.6,gate='entropy')
        np.testing.assert_allclose(p[0],.4*t[0]+.6*v[0])
        np.testing.assert_allclose(p[1],t[1])

    def test_missing(self):
        prior = np.array([.3,.1,.6])
        t = np.array([[.3,.35,.35]])
        for left,right in [(t,None),(None,t)]:
            p = fuse(left,right,prior,alpha=.6,beta=.45,gate='entropy',gamma=.5)
            raw = t/prior**.45
            np.testing.assert_allclose(p,raw/raw.sum())
        with self.assertRaises(ValueError):
            fuse(None,None,prior)

    def test_macro_f1(self):
        r = measures(np.arange(3),np.array([0,1,1]))
        self.assertAlmostEqual(r['macro_f1'],(1+2/3)/3)
        self.assertAlmostEqual(r['accuracy'],2/3)


    def test_dual_confidence(self):
        t=np.array([[1/3]*3,[.8,.1,.1],[.9,.05,.05]])
        v=np.array([[.8,.1,.1],[1/3]*3,[.9,.05,.05]])
        cfg=dict(gate='dual',alpha=.5,beta=.45)
        w=weight(t,v,cfg)
        self.assertGreater(w[0],.999)
        self.assertLess(w[1],.001)
        self.assertAlmostEqual(w[2],.5)
        np.testing.assert_allclose(w+weight(v,t,cfg),1)

    def test_masked_adjustment(self):
        t=np.array([[.2,.3,.5]])
        prior=np.array([.25,.15,.6])
        cfg={'gate':'offset','alpha':.6,'beta':0.,'mult':[1.2,2.,1.]}
        for a,b in [(t,None),(None,t)]:
            np.testing.assert_allclose(mix(a,b,prior,cfg),np.array([[.24,.6,.5]])/1.34)
        with self.assertRaises(ValueError):
            mix(None,None,prior,cfg)

    def test_original_formula(self):
        rng=np.random.default_rng(43)
        t,v=rng.dirichlet(np.ones(3),(2,100))
        prior=np.array([.25,.15,.6])
        for gate in ['entropy','fixed']:
            cfg=dict(gate=gate,alpha=.6,beta=.45)
            np.testing.assert_allclose(mix(t,v,prior,cfg),fuse(t,v,prior,**cfg))

    def test_screen_before_ranking(self):
        baseline={'score':.70,'accuracy':.76}
        rejected={'score':.72,'accuracy':.75}
        accepted={'score':.71,'accuracy':.76}
        self.assertIs(screen([rejected],baseline),baseline)
        self.assertIs(screen([rejected,accepted],baseline),accepted)

    def test_estimators_roundtrip(self):
        rng=np.random.default_rng(42)
        t,v=rng.dirichlet(np.ones(3),(2,180))
        y=np.arange(180)%3
        prior=np.bincount(y)/len(y)
        p=fit_models(t,v,y)
        before=predict_models(p,t,v,prior)
        after=predict_models(json.loads(json.dumps(p)),t,v,prior)
        for key in ['mlp','plain','balanced','cascade']:
            np.testing.assert_array_equal(before[key],after[key])
            np.testing.assert_allclose(before[key].sum(axis=1),1)
            self.assertTrue((before[key]>=0).all())


    def test_canonical_columns(self):
        from fusion import HEADS, TEXT
        from compare import compare
        rng=np.random.default_rng(23)
        heads={h:rng.dirichlet(np.ones(3),120) for h in HEADS}
        cfg=dict(gate='entropy',alpha=.6,beta=.45)
        info=dict(weights={k:.25 for k in TEXT},prior=[.3,.2,.5],
                  best={'entropy':{'cfg':cfg}},selected={'cfg':cfg},
                  singles=dict(text=cfg,image=cfg),
                  meta=fit_models(heads['clean_cls'],heads['views'],np.arange(120)%3))
        a=compare(heads,info)[0]
        b=compare(dict(reversed(list(heads.items()))),info)[0]
        self.assertEqual(list(a),list(b))
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])


    def test_repeat_decision(self):
        from stability import decision
        def metric(a,m,n):
            return dict(accuracy=a,macro_f1=m,f1=[0,n,0],score=.6*a+.4*m)
        src={str(i):dict(fusion=metric(.75,.63,.38),plain=metric(.76,.64,.39)) for i in (137,2027)}
        src['42']=dict(fusion=metric(.9,.9,.9),plain=metric(.1,.1,.1))
        self.assertEqual(decision(src)['deployed'],'plain')
        for bad in [metric(.749,.8,.4),metric(.9,.629,.4),metric(.8,.7,.35)]:
            src['137']['plain']=bad
            self.assertEqual(decision(src)['deployed'],'fusion')
        for i in ('137','2027'):
            src[i]['plain']=metric(.752,.632,.38)
        self.assertEqual(decision(src)['deployed'],'fusion')

    def test_missing_stack(self):
        from compare import stack
        rng=np.random.default_rng(107)
        a,b=rng.dirichlet(np.ones(3),(2,210))
        meta=fit_models(a,b,np.arange(210)%3)
        prior=np.array([.33,.33,.34])
        np.testing.assert_allclose(stack(meta,None,b,prior),
                                   stack(meta,np.tile(a.mean(0),(len(b),1)),b,prior))
        np.testing.assert_allclose(stack(meta,a,None,prior),
                                   stack(meta,a,np.tile(b.mean(0),(len(a),1)),prior))
        with self.assertRaises(ValueError):
            stack(meta,None,None,prior)


if __name__=='__main__':
    unittest.main()
