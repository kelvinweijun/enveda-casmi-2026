from casmi.final_rules import select_index as choose, runner as run


def test_availability_requires_two_sources_and_identical_formula():
    base=(1,2,1,0)
    assert choose(['X','F','F'],[None,base,(6,2,1,1)])==2
    assert choose(['X','F','F'],[None,base,(6,3,2,0)])==2
    for veto in [None,(5,10,8,1),(20,2,2,0),(10,1,1,2)]:
        assert choose(['X','F','F'],[None,base,veto])==1
    assert choose(['F','F','X'],[None,base,(6,3,2,0)])==1
    assert choose(['F']*9,[base]*8+[(6,3,2,0)])==1
    assert choose(['F']*3,[base,None,(6,3,2,0)])==1


def test_runner_requires_neural_and_taxonomic_support():
    seq=['A','B','C','D']
    flags={'A':10.,'B':1.,'C':2.,'D':0.}
    assert run(seq,['F']*4,[2,1,3,4],flags)==['A','C','B','D']
    for f,d,x in [(['Y','F','F','F'],[2,1,3,4],flags),(['F']*4,[3,1,3,4],flags),
                  (['F']*4,[2,1,3,4],{}),(['F']*4,[2,1,3,4],dict(flags,C=float('nan'))),
                  (['F']*4,[2,1,3,4],dict(flags,C=1.))]:
        assert run(seq,f,d,x)==seq
    assert seq==['A','B','C','D']
