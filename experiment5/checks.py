"""Small offline regression tests for the main leakage and fusion failure modes."""
import unittest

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


if __name__=='__main__':
    unittest.main()
