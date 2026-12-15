"""Fit conditional candidate probabilities on one library and always test on the other."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from rdkit import RDLogger

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.scoring_identity import connectivity
DATA=ROOT/'analog_research'
DAY=DATA/'silver_dec14'
OUT=DAY/'cross_source'
FEATURES=['signal','residual','partial','balanced','disagreement','size','mass','deposition',
          'papers','natural','lotus','syn','curated']


def z(x):
    return (x-x.mean(axis=0))/np.maximum(x.std(axis=0),1e-7)


def features(f):
    # Remove the part of the logit sum explained by the number of active fingerprint bits.
    size=z(f.bit_count.to_numpy(float))
    signal=z(f.fz.to_numpy(float))
    residual=z(signal-size*(signal@size/len(f)))
    models=z(f[['A','B','fold0']].to_numpy(float))
    balanced=z(models.mean(axis=1))
    prior=f.prior.to_numpy(float)
    mass=np.abs(f.mass.to_numpy(float)/float(f.precursor.iloc[0])-1)*1e6
    X=np.column_stack([signal,residual,z(f.partial.to_numpy(float)),balanced,models.std(axis=1),
                       size,-mass/3,f.lsid,f.lpmid,(f['np']!=0),np.log1p(f.lotus_refs),
                       f.syn,(f.src_mask.astype(int)&1)!=0])
    assert np.isfinite(X).all()
    return np.clip(X,-6,6),dict(original=signal+.15*prior,balanced=balanced+.15*prior,
                              residual=residual+.15*prior)


def fit(data):
    def objective(w):
        cost=2.*(w@w)
        grad=4.*w
        for X,y in data:
            score=X@w
            total=logsumexp(score)
            cost+=total-score[y]
            grad+=np.exp(score-total)@X-X[y]
        return cost,grad
    result=minimize(objective,np.zeros(len(FEATURES)),method='L-BFGS-B',jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def read(r):
    src=DATA/'outside_pool'/('confirmation' if r.source=='confirmation' else '')
    f=pd.read_parquet(src/'scores'/(r.mid+'.parquet'))
    f=f[f.origin=='database'].reset_index(drop=True)
    X,control=features(f)
    return f[['inchikey14','smiles']],X,control


def main(raw_check=False):
    global OUT
    if raw_check:
        OUT=DAY/'cross_source/raw_check'
    OUT.mkdir(exist_ok=True,parents=True)
    audit=pd.read_csv(DAY/'recall/audit.csv')
    audit=audit[audit.source.isin(['GNPS','MassBank','confirmation'])]
    assert len(audit)==audit.identity.nunique()==158
    train={'GNPS':[],'MassBank':[]}
    samples={}
    for r in audit.itertuples():
        f,X,c=read(r)
        src='GNPS' if r.source=='GNPS' else 'MassBank'
        samples[r.mid]=(src,f,X,c)
        y=np.flatnonzero(f.inchikey14==r.identity)
        if len(y) and not r.in_pool:
            train[src].append((X,y[0]))
    print('Fit queries', {s:len(t) for s,t in train.items()},flush=True)
    weights={s:fit(t) for s,t in train.items()}
    pd.DataFrame(weights,index=FEATURES).to_csv(OUT/'coefficients.csv')
    records=[]
    proposed=[]
    for ix,r in enumerate(audit.itertuples()):
        src,f,X,c=samples[r.mid]
        if ix%20==0:
            print('Scored',ix,'of',len(audit),flush=True)
        other='GNPS' if src=='MassBank' else 'MassBank'
        c['transfer']=X@weights[other]
        saved=json.loads((DATA/'neural_replay/full'/(r.mid+'.json')).read_bytes())
        parent=saved['keys']
        assert len(parent)==len(set(parent))==25
        for method,v in c.items():
            missing=[]
            top=[]
            for j in np.argsort(-v,kind='stable'):
                k=f.inchikey14.iat[j] if raw_check else connectivity(f.smiles.iat[j])
                if not k or k in top:
                    continue
                top.append(k)
                if k not in parent:
                    missing.append(k)
                if len(missing)>=5 and len(top)>=10:
                    break
            proposed.append(dict(mid=r.mid,source=r.source,method=method,missing=missing[:5]))
            pos=top.index(r.identity)+1 if r.identity in top else 0
            row=dict(mid=r.mid,source=r.source,method=method,in_pool=r.in_pool,base=r.new_rank,
                     first=pos==1,top10=0<pos<=10,db_hit=r.db_raw_key_rank>0)
            for count in (1,3,5):
                row['added'+str(count)]=r.identity in missing[:count]
                order=parent[:25-count]+missing[:count]
                row['lost'+str(count)]=r.identity in parent and r.identity not in order
            records.append(row)
    (OUT/'proposals.json').write_text(json.dumps(proposed))
    df=pd.DataFrame(records)
    df.to_csv(OUT/'replay.csv',index=False)
    stats=df[~df.in_pool].groupby(['source','method'])[['db_hit','first','top10','added1','added3','added5']].sum()
    stats['lost5']=df.groupby(['source','method']).lost5.sum()
    stats.to_csv(OUT/'summary.csv')
    print(stats.to_string())


if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=1):
        main('--raw-check' in sys.argv)
