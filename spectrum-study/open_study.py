"""A fully independent path from public inputs to the controlled analysis. No competition inputs."""
from collections import defaultdict
from hashlib import sha256
import gzip,json,sys
from pathlib import Path
import numpy as np
from overlap import records,TABLE
from study import CACHE,OUT,SEEDS,split,fit,binned,predict,win,metrics
from summarize import values,combine,report,write

def digest(s):return sha256(s.encode()).hexdigest()

def prep():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    sources={'Orbitrap':('C','20.0','60.0'),'QTOF':('D','20.0','40.0')}
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
    RDLogger.DisableLog('rdApp.*')
    store=defaultdict(lambda:defaultdict(dict))
    for r in records(TABLE):
        ins=r[10].decode()
        if ins not in sources or r[12]!=b'train' or r[9]!=b'[M+H]+':continue
        panel,q,t=sources[ins]
        ce=r[11].decode()
        if ce not in (q,t) or len(r[4])<14 or r[1].count(b',')<4:continue
        p=float(r[8])
        if not 100<=p<=900:continue
        key=r[4].decode()[:14]
        formula=r[5].decode()
        if not formula:continue
        x=np.fromstring(r[1].decode(),sep=',',dtype='f')
        y=np.fromstring(r[2].decode(),sep=',',dtype='f')
        if len(x)!=len(y) or not np.isfinite(x+y).all() or not np.any((x>0)&(x<p-1.5)&(y>0)):continue
        store[panel,formula][key].setdefault(ce,(r[0].decode(),r[3].decode(),p,x,y))
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    for ins,(panel,q,t) in sources.items():
        def valid(row,k,f):
            m=Chem.MolFromSmiles(row[1])
            return (m is not None and '.' not in row[1] and Chem.GetFormalCharge(m)==0 and
                    Chem.MolToInchiKey(m)[:14]==k and rdMolDescriptors.CalcMolFormula(m)==f and
                    abs(rdMolDescriptors.CalcExactMolWt(m)+1.00727647-row[2])<=.02)
        pairs,cal=[],[]
        for source,f in sorted(store,key=lambda key:digest('/'.join(key))):
            if source!=panel:continue
            members=store[panel,f]
            group=[]
            hold=None
            for k in sorted(members,key=digest):
                d=members[k]
                if q not in d or not valid(d[q],k,f):continue
                if hold is None:hold=(k,d[q])
                if t not in d or not valid(d[t],k,f):continue
                if all(np.array_equal(d[t][j],d[q][j]) for j in [3,4]):continue
                group.append((k,d[q],d[t]))
                if len(group)==2:break
            if len(group)==2:pairs.append((f,group))
            elif hold:cal.append((f,hold))
        while True:
            masses=np.array([np.mean([e[1][2] for e in group]) for f,group in pairs])
            keep=[p for p,m in zip(pairs,masses) if np.sum(abs(masses/m-1)<=.10)>=9]
            if len(keep)%2:keep.pop()
            if len(keep)==len(pairs):break
            pairs=keep
        assert len(pairs)>=16
        def near(i):
            dif=abs(masses/masses[i]-1)
            dif[i]=np.inf
            ix=np.argsort(dif,kind='stable')[:8]
            assert dif[ix[-1]]<=.1
            return ix
        donors=np.array([near(i) for i in range(len(pairs))])
        def features(recs):
            return binned(dict(key=[e[0] for e in recs],qprec=np.array([e[2] for e in recs]),
                         qmz=np.concatenate([e[3] for e in recs]),qit=np.concatenate([e[4] for e in recs]),
                         qlen=np.array([len(e[3]) for e in recs])),'q')
        rows=[e for f,group in pairs for e in group]
        ids={e[0] for e in rows}
        assert len(ids)==len(rows)
        cal=[(f,hold) for f,hold in cal if hold[0] not in ids][:1024]
        assert not {f for f,_ in pairs}&{f for f,_ in cal}
        bits=np.stack([gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(v[1])) for k,v,t0 in rows])
        np.savez_compressed(CACHE/f'public_{panel}.npz',x=features([e[2] for e in rows]),
                 q=features([e[1] for e in rows]),cal=features([e[1][1] for e in cal]),fp=bits,
                 donors=donors,mass=masses,keys=[e[0] for e in rows])
        sel=dict(pairs=len(pairs),calibration=len(cal),sample=digest(json.dumps([(k,a[0],b[0]) for k,a,b in rows])),
                 calibration_digest=digest(json.dumps([e[1][1][0] for e in cal])))
        print(ins,sel,flush=True)
        (OUT/f'open_{panel}_selection.json').write_text(json.dumps(sel,indent=2)+'\n')

def run():
    import torch
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    results=[]
    for label in 'CD':
        with np.load(CACHE/f'public_{label}.npz') as d:
            x,q,cal,y=[torch.from_numpy(d[k].astype('f')) for k in ['x','q','cal','fp']]
            fp,nb=d['fp'],d['donors']
        full={}
        for seed in SEEDS:
            masks=split(len(nb),seed)[:2]
            scores=[]
            for mask in masks:
                model=fit(x,y,mask,seed)
                z=predict(model,q)
                r=metrics(z,fp,nb)
                diff=fp[::2].astype('d')-fp[1::2]
                offset=diff@predict(model,cal).mean(axis=0,dtype='d')
                r['cal']=(win(r['score0']-offset)+win(offset-r['score1']))/2
                scores.append(r)
            r=combine(*scores,~masks[0][::2])
            v=values(r)
            v['calibration']=r['cal']
            v['calibration_gain']=r['cal']-v['raw']
            v['local_minus_calibration']=v['corrected']-r['cal']
            full[seed]=v
        agg={k:np.mean([v[k] for v in full.values()],axis=0) for k in full[SEEDS[0]]}
        report(results,label,'public_replication',agg)
        np.savez_compressed(OUT/f'open_{label}_outcomes.npz',**agg)
    write('open_replication',results)

if __name__=='__main__':
    if '--fit' in sys.argv:run()
    else:prep()
