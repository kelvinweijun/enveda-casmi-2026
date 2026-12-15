import numpy as np
from casmi.iter17_agreement import family_features,propose
from casmi.spectral_isomers import rerank_isomers
from casmi.consensus_tail import dual_order


def test_consensus_requires_both_scorers_to_prefer_each_promotion():
    signal=[0.,0.,.75]
    assert dual_order(signal,signal,signal)==[0,2,1]
    assert dual_order(signal,[0.,.2,.2],signal)==[0,1,2]
    assert dual_order(signal,signal,[0.,1.,0.])==[0,1,2]
    assert dual_order(signal,[],signal)==[0,1,2]
    rng=np.random.default_rng(102)
    for n in (3,8,12,25):
        for _ in range(30):
            signal,old,new=rng.normal(size=(3,n))
            base=dual_order(signal,[],[])
            revised=dual_order(signal,old,new)
            assert revised[0]==0 and sorted(revised)==list(range(n))
            for j,a in enumerate(base):
                for b in base[j+1:]:
                    if revised.index(b)<revised.index(a):
                        assert old[b]>old[a] and new[b]>new[a]


def test_families_need_complete_and_finite_scores():
    x=np.ones((8,12))
    signal=np.zeros(8)
    assert family_features(x[:,:11],signal) is None
    x[1,5]=np.nan
    assert propose(x,signal,np.ones(7),'family')==list(range(8))


def test_family_agreement_and_veto():
    x=np.zeros((8,12))
    x[1,:]=3.
    signal=np.array([0.,3.,0.,0.,0.,0.,0.,0.])
    assert propose(x,signal,np.ones(7),'family')[0]==1
    x[1,4:6]=-2.
    assert propose(x,signal,np.ones(7),'family')[0]==0


def test_protected_guesses():
    rng=np.random.default_rng(13)
    for n in (3,8,12,25):
        x=rng.normal(size=(n,12))
        sig=rng.normal(size=n)
        for policy in ('control','residual','tail'):
            order=propose(x,sig,np.ones(7),policy)
            assert sorted(order)==list(range(n))
            assert order[0]==0
        formula=[str(i%3) for i in range(n)]
        for mode in ('guarded','weak','lead'):
            order=rerank_isomers(formula,sig,mode)
            assert sorted(order)==list(range(n))
            assert [formula[i] for i in order]==formula
            assert mode=='lead' or order[0]==0
