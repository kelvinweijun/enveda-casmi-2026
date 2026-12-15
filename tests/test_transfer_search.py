from importlib import import_module
from types import SimpleNamespace
import numpy as np


def test_inserted_matches_explicit_lists():
    insert=import_module('scripts.226_test_database_slots').inserted
    parent=list(range(1,26))
    for slot,count in [(5,1),(12,1),(12,3),(21,5),(25,1)]:
        candidates=list(range(26,26+count))
        result=(parent[:slot-1]+candidates+parent[slot-1:])[:25]
        for answer in parent+candidates+[99]:
            old=answer if answer in parent else 0
            off=answer-25 if answer in candidates else 0
            expected=result.index(answer)+1 if answer in result else 0
            assert insert(old,slot,count,off)==expected


def test_training_is_invariant_to_query_offsets():
    model=import_module('scripts.224_cross_source_search')
    rng=np.random.default_rng(224)
    data=[(rng.normal(size=(35,len(model.FEATURES))),j) for j in range(6)]
    shifted=[(x+rng.normal(size=x.shape[1]),j) for x,j in data]
    assert np.allclose(model.fit(data),model.fit(shifted),atol=1e-5)


def test_reference_protects_first_match_and_requires_support():
    choose=import_module('scripts.223_reference_veto').choose
    def row(rank,score,hits=7):
        return SimpleNamespace(rank=rank,n=4,score=score,hits=hits)
    item=dict(forms=['F']*3,neural=[2,1,1])
    assert choose(item,[row(1,.8),row(2,.2),row(3,.9)],2,'positive')==2
    assert choose(item,[row(1,.7),row(2,.2),row(3,.9,5)],2,'positive')==2
    assert choose(item,[row(1,.7),row(2,.2),row(3,.9)],2,'positive')==3
    item['forms'][2]='G'
    assert choose(item,[row(1,.7),row(2,.2),row(3,.9)],2,'positive')==2
