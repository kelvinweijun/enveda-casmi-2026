"""Measure how much of the isomer preference survives unrelated query spectra."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analog_research.outside_pool.code.casmi.chem import raw_fingerprint

D=ROOT/'analog_research'
OUT=D/'silver_dec15'
EXT=D/'outside_pool'
PATHS=dict(GNPS='external_structure_benchmark',MassBank='massbank_external_panel',
           confirmation='outside_pool/confirmation')


def inputs():
    panel=json.loads((D/'silver_dec14/availability/input.json').read_bytes())
    q=pd.concat([pd.read_parquet(D/p/'queries.parquet') for p in PATHS.values()])
    by=q.groupby('molecule_id')
    order=[r for r in panel if r['panel']=='mixed' and r['source'] in PATHS]
    assert len(order)==158
    logits=[]
    for r in order:
        mid=r['mid']
        x=by.get_group(mid)
        r['mass']=float(x.precursor_mz.median())
        r['mode']=tuple(sorted(set(x.adduct)))
        file=EXT/('confirmation' if r['source']=='confirmation' else '')/'logits'/(mid+'.npz')
        with np.load(file) as f:
            v=f['views']
            n=int(f['n'])
            parts=.75*(v[:,:n].mean(axis=1)+v[:,n:].mean(axis=1))
            assert np.allclose(parts.mean(axis=0),f['z'],atol=1.e-4)
            logits.append(parts)
    return order,np.stack(logits)


def fingerprints(r,bits):
    folder='full' if r['source'] in ('GNPS','MassBank','confirmation') else 'predictions'
    raw=json.loads((D/'neural_replay'/folder/(r['mid']+'.json')).read_bytes())
    smiles={Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]:s for s in raw['smiles']}
    assert all(k in smiles for k in r['keys']),r['mid']
    return np.stack([raw_fingerprint(smiles[k])[bits] for k in r['keys']]).astype(float)


def comparisons(i,rows,logits,bits,max_relative_mass=None):
    r=rows[i]
    neighbors=[j for j,x in enumerate(rows) if i!=j and x['mode']==r['mode']]
    if max_relative_mass is not None:
        neighbors=[j for j in neighbors if abs(rows[j]['mass']/r['mass']-1)<=max_relative_mass]
    neighbors.sort(key=lambda j:(abs(np.log(rows[j]['mass']/r['mass'])),rows[j]['mid']))
    neighbors=neighbors[:16]
    if len(neighbors)<8:
        return []
    X=fingerprints(r,bits)
    pred=logits[[i]+neighbors]@X.T
    result=[]
    for a in (0,1):
        if a>=len(X) or not r['forms'][a]:
            continue
        for b in range(a+1,len(X)):
            if r['forms'][a]!=r['forms'][b]:
                continue
            gap=pred[:,:,b]-pred[:,:,a]
            center=gap[1:].mean(axis=0)
            sd=gap[1:].std(axis=0,ddof=1)
            margin=(gap[0]-center)/np.maximum(sd,1e-6)
            result.append(dict(mid=r['mid'],source=r['source'],slot=a+1,dest=b+1,base=r['base'],
                    donors=len(neighbors),worst_relative_mass=abs(rows[neighbors[-1]]['mass']/r['mass']-1),
                    measured=gap[0].mean(),unrelated=center.mean(),null_preference=(gap[1:].mean(axis=1)>0).mean(),
                    centered=margin.mean(),lowest=margin.min(),votes=(gap[0]>0).sum(),
                    neural=r['neural'][b]-r['neural'][a]))
    return result


def evaluate(rows,d):
    # Hard comparison only where the true answer is one of the same-formula top two.
    a=d[(d.slot==1)&(d.dest==2)&d.base.isin([1,2])].copy()
    for col in ['measured','unrelated','centered','neural']:
        a[col+'_correct']=np.where(a[col]==0,.5,((a[col]>0)==(a.base==2)).astype(float))
    a['parent_correct']=a.base==1
    a['swapped_correct']=np.where(a.base==2,a.null_preference,1-a.null_preference)
    a.to_csv(OUT/'forced_choice.csv',index=False)
    metrics=[k for k in a.columns if k.endswith('_correct')]
    print(a.groupby('source')[metrics].mean().round(3).to_string())
    print('Matched pairs',len(a),a[metrics].mean().round(3).to_dict())
    # Swaps are chosen from evidence only. All untouched queries remain in the denominator.
    groups={(mid,slot):g for (mid,slot),g in d.groupby(['mid','slot'])}
    policies={'raw':lambda g:(g.votes==3),'adjusted':lambda g:(g.lowest>0)&(g.centered>1),
              'corroborated':lambda g:(g.lowest>0)&(g.centered>1)&(g.neural>0),
              'background':lambda g:(g.null_preference>=.875)}
    output=[]
    for r in rows:
        for slot in (1,2):
            g=groups.get((r['mid'],slot))
            for name,mask in policies.items():
                dest=slot
                if g is not None:
                    candidates=g[mask(g)]
                    if len(candidates):
                        dest=int(candidates.dest.iloc[0])
                old=r['base']
                new={slot:dest,dest:slot}.get(old,old)
                delta=(1/new if new else 0)-(1/old if old else 0)
                output.append(dict(mid=r['mid'],source=r['source'],slot=slot,policy=name,base=old,new=new,
                                   dest=dest,edit=dest!=slot,win=delta>0,loss=delta<0,delta=delta))
    out=pd.DataFrame(output)
    out.to_csv(OUT/'swap_ranks.csv',index=False)
    summary=out.groupby(['slot','policy']).agg(n=('mid','size'),edits=('edit','sum'),wins=('win','sum'),
                                               losses=('loss','sum'),delta=('delta','mean'))
    summary.to_csv(OUT/'spectrum_swap.csv')
    print(summary.to_string())


def main():
    RDLogger.DisableLog('rdApp.*')
    rows,logits=inputs()
    bits=np.load(EXT/'fp_bits.npy')
    d=pd.DataFrame([record for i in range(len(rows)) for record in comparisons(i,rows,logits,bits)])
    d.to_csv(OUT/'pair_margins.csv',index=False)
    evaluate(rows,d)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
