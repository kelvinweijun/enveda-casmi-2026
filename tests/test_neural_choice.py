import numpy as np

from casmi.neural_likelihood import shortlist_features,choice_order
from casmi.differential_neural import neural_proposals,move_guess


def scores():
    return np.array([[.15,.2,0.,-1.],[.90,.92,9.,6.],[.02,.1,-1.,-2.],[.1,.05,-2.,-3.]])


def test_missing_model_cannot_take_first():
    x=scores()
    x[1,2]=np.nan
    f=shortlist_features(x,['a','b','a','c'])
    assert f[1].tolist()==[True,False,True,True]
    assert choice_order(f,np.ones(11),1.,True)[0]==0
    x[0,1]=np.nan
    assert shortlist_features(x,['a','b','a','c']) is None


def test_origin_shift_invariance():
    f=shortlist_features(scores(),['a','b','b','c'])
    g=shortlist_features(scores()+[.07,.01,100.,-3.],['a','b','b','c'])
    np.testing.assert_allclose(f[0],g[0],atol=1.e-10)
    assert choice_order(f,np.ones(11),1.)==[1,0,2,3]
    assert choice_order(f,np.ones(11),np.inf)==[0,1,2,3]


def test_cross_formula_only_and_permutation():
    order=['a','b','c','d']
    p=neural_proposals(order,scores(),['A','B','A','C'])
    assert p['formula']==1 and p['isomer']==0
    assert move_guess(order,p['formula'])==['b','a','c','d']
    assert move_guess(order,3,2)==['a','d','b','c']
    assert move_guess(order,0)==order
    p=neural_proposals(order,scores(),['A','A','A','C'])
    assert p['formula']==0 and p['isomer']==1
