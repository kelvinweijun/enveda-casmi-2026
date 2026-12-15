from importlib import import_module
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from casmi.fingerprint_dependencies import split_scores
from casmi.joint_slots import joint_slots

backup=import_module('166_validate_outside_second')
balanced=import_module('168_validate_balanced_search')


def test_duplicate_and_complement_bits():
    x=np.array([[0,1,1,0],[1,0,1,0],[1,0,1,1]],dtype=np.uint8)
    z=[1,-1,1,1]
    scores,count=split_scores(x,z)
    assert count==2
    np.testing.assert_allclose(scores[:,0]-scores[0,0],[0,2,3])
    np.testing.assert_allclose(scores[:,2]-scores[0,2],[0,1,2])
    other,_=split_scores(x[::-1],z)
    np.testing.assert_allclose(other[::-1],scores)


def test_backup_gate():
    parent=list('ABCDE')
    assert backup.second(parent,['D'],'D',.89,1)==list('ADBCE')
    assert backup.second(parent,['D'],'D',.90,1)==parent
    assert backup.second(parent,['B','D'],'D',.75,1)==parent
    assert backup.second(parent,['D'],'B',.75,1)==parent
    assert backup.second(parent[:3],['D'],'D',.75,1)==parent[:3]


def test_model_units_do_not_change_the_balanced_order():
    a=np.random.default_rng(261212).normal(size=(100,3))
    before=balanced.balanced_scores(a)
    after=balanced.balanced_scores(a*[100.,.001,2.]+[11.,.1,73.])
    np.testing.assert_allclose(before,after,atol=1.e-10)
    np.testing.assert_allclose(balanced.balanced_scores(np.ones((1,3))),[0.])
    np.testing.assert_allclose(balanced.balanced_scores(np.ones((7,3))),np.zeros(7))


def test_joint_spacing_and_limit():
    parent=list(range(25))
    proposed=list(range(30,55))
    result=joint_slots(parent,proposed,set(proposed),.89,'sparse')
    assert len(set(result))==len(result)==25
    assert result[:2]==parent[:2]
    assert result[2::3]==proposed[:8]
    assert [k for k in result if k in parent]==parent[:17]
    assert joint_slots(parent,proposed,set(proposed),.90,'sparse')==parent
    assert joint_slots(parent,proposed,set(),.1,'sparse')==parent


def test_joint_reuses_existing_guesses():
    parent=list('ABCDEFGH')
    joint=list('HCG')
    result=joint_slots(parent,joint,set(joint),.2,'sparse')
    assert sorted(result)==parent
    assert result[:3]==list('ABH')
