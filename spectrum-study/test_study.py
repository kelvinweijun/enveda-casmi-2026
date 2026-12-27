import unittest
from pathlib import Path
import numpy as np
from study import binned,metrics,split,win
from external import expected

class Tests(unittest.TestCase):
    def test_complete_frozen_scores(self):
        from compare import evaluate,finite
        m=np.ones((5,18),float)*2
        m[:,:2]=[[3,1],[1,3],[2,2],[1,-1],[0,2]]
        m[3,0]=np.nan
        m[4,-1]=np.inf
        np.testing.assert_array_equal(finite(m),[1,1,1,0,0])
        z=evaluate(m[finite(m)])
        np.testing.assert_allclose(z['raw'],.5)
        np.testing.assert_array_equal(z['order'],[1,0,.5])
        np.testing.assert_array_equal(z['corrected'],[1,0,.5])
        with self.assertRaises(ValueError):finite(m[:,:17])

    def test_aggregate_decisions(self):
        from compare import compress,KEYS,METHODS
        group={k:np.array([.5,.5,1/6]) for k in KEYS}
        rows=compress('A',np.array([0,0,1]),{k:group for k in METHODS})
        self.assertEqual([(r['count'],r['mlp_corrected']) for r in rows],[(2,6),(1,2)])

    def setUp(self):
        self.n=10
        self.donors=np.array([[(i+j)%self.n for j in range(1,9)] for i in range(self.n)])
        self.fp=np.tile(np.eye(2),(self.n,1)).astype('uint8')

    def test_signed_margin_and_ties(self):
        for a,b,acc,order in [(2,1,.5,1),(1,-2,1,1),(-1,1,0,0),(0,0,.5,.5),(1,0,.75,1)]:
            z=np.zeros_like(self.fp,dtype='f')
            z[0,0],z[1,0]=a,b
            m=metrics(z,self.fp,self.donors)
            self.assertEqual(m['raw'][0],acc)
            self.assertEqual(m['order'][0],order)
            self.assertEqual(m['adjusted'][0],acc)

    def test_always_same_choice(self):
        z=np.tile([7.,3.],(len(self.fp),1))
        m=metrics(z,self.fp,self.donors)
        for key in ['raw','adjusted','order','global_center']:
            np.testing.assert_allclose(m[key],.5)

    def test_removing_a_constant(self):
        z=self.fp.astype(float)+[5.,0.]
        m=metrics(z,self.fp,self.donors)
        np.testing.assert_allclose(m['raw'],.5)
        np.testing.assert_allclose(m['adjusted'],1)
        np.testing.assert_allclose(m['order'],1)

    def test_candidate_exchange_and_brute_force_donors(self):
        rng=np.random.default_rng(12)
        z=rng.normal(size=(self.n*2,2))
        a=metrics(z,self.fp,self.donors)
        b=metrics(z[np.arange(len(z))^1],self.fp[np.arange(len(z))^1],self.donors)
        for key in ['raw','adjusted','order','global_center']:
            np.testing.assert_allclose(a[key],b[key])
        for i in range(self.n):
            diff=self.fp[2*i].astype(float)-self.fp[2*i+1]
            controls=np.array([z[2*j+k]@diff for j in self.donors[i] for k in [0,1]])
            self.assertAlmostEqual(a['offset'][i],controls.mean())
            self.assertEqual(a['order'][i],win((z[2*i]-z[2*i+1])@diff))

    def test_training_splits(self):
        for seed in [19,43,71]:
            both,other,one,complement=split(10,seed)
            self.assertTrue((both!=other).all() and (one!=complement).all())
            self.assertTrue((both[::2]==both[1::2]).all())
            self.assertTrue((one[::2]!=one[1::2]).all())
            self.assertEqual(both.sum(),10)

    def test_rank_ties(self):
        np.testing.assert_allclose(expected(0,2),[.5,1,.75])
        np.testing.assert_allclose(expected(9,2),[0,.5,(.1+1/11)/2])

    def test_bins_exclude_precursor(self):
        d=dict(key=['x'],qlen=[2],qprec=[210.],qmz=np.array([100.,209.5]),qit=np.array([1.,2.]))
        x=binned(d,'q')[0]
        np.testing.assert_allclose(x[[100,1110]],1/np.sqrt(2))
        self.assertEqual(np.count_nonzero(x),2)

if __name__=='__main__':unittest.main()
