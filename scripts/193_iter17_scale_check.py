"""Match signal variance to distinguish stronger reweighting from new family evidence."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger

val=import_module('192_validate_iter17_agreement')
from casmi.iter17_agreement import family_features


def main():
    RDLogger.DisableLog('rdApp.*')
    w=np.asarray(json.loads((val.OUT/'agreement.json').read_bytes())['weights'])
    rows=[]
    for mid,stage,name,policy,y,x,s in val.rows():
        f=family_features(x,s)
        learned=.5*(f@w+.31*s)
        scaled=s*(learned.std()/max(s.std(),1e-6))
        r=dict(mid=mid,stage=stage,name=name,policy=policy,scale=learned.std())
        for mode,values in [('control',.31*s),('scaled',scaled),('family',learned)]:
            u=values-np.log1p(np.arange(len(s)))
            order=[0,*list(1+np.argsort(-u[1:],kind='stable'))]
            r[mode]=order.index(y)+1 if y>=0 else 0
        rows.append(r)
    df=pd.DataFrame(rows)
    df.to_csv(val.OUT/'scale_control.csv',index=False)
    for (policy,stage),g in df.groupby(['policy','stage']):
        print(policy,stage,len(g),round(g.scale.mean(),4),'scaled',round(val.paired(g.control,g.scaled)['delta'],6),
              'family',round(val.paired(g.control,g.family)['delta'],6),
              'family vs scaled',round(val.paired(g.scaled,g.family)['delta'],6))


if __name__=='__main__':
    main()
