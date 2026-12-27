"""Construct balanced candidate panels without reading model outputs."""
from pathlib import Path
from collections import Counter, defaultdict
import sys, hashlib, json
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
SETTINGS = {'A': ('enveda-180','timsTOF','eV',('40',),('60',)),
            'B': ('pluskal_ms2','Orbitrap','NCE',('30.0','[30.0]'),('60.0','[60.0]'))}

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def metadata(pf, label, omit, stats):
    source,inst,unit,q,t=SETTINGS[label]
    cols=['ingest_lib','instrument_type','collision_energy_orig_units','adduct',
          'collision_energy_orig','inchikey14','molecular_formula','num_peaks','precursor_mz']
    by_key={}
    offset=0
    for b in pf.iter_batches(batch_size=32768,columns=cols,use_threads=False):
        mask=pc.equal(b[0],source)
        if pc.any(mask).as_py():
            for j,x in [(1,inst),(2,unit),(3,'[M+H]+')]:
                mask=pc.and_(mask,pc.equal(b[j],x))
            mask=pc.and_(mask,pc.is_in(b[4],value_set=pa.array(q+t)))
            mask=pc.and_(mask,pc.greater_equal(b[7],5))
            mask=pc.and_(mask,pc.and_(pc.greater_equal(b[8],100.),pc.less_equal(b[8],900.)))
            ix=pc.indices_nonzero(mask).to_numpy()
            sub=b.take(ix)
            stats['eligible_rows']+=len(ix)
            for i,ce,k,f in zip(ix,*(sub[j].to_pylist() for j in [4,5,6])):
                if not k or not f:continue
                key=by_key.setdefault(k,[f,None,None])
                if f!=key[0]:key[0]=None
                slot=1 if ce in q else 2
                if key[slot] is None:key[slot]=offset+int(i)
        offset+=len(b)
    assert offset==pf.metadata.num_rows
    exclude=set((ROOT/'excluded.sha256').read_text().split())
    groups=defaultdict(list)
    for k,(f,i,j) in by_key.items():
        if not f or i is None or j is None:continue
        stats['both_energies']+=1
        if digest(k) in exclude:
            stats['pilot_keys_removed']+=1
        elif f in omit:
            stats['other_panel_formula_keys_removed']+=1
        else:groups[f].append((k,i,j))
    formulas=sorted((f for f in groups if len(groups[f])>=2),key=lambda f:digest(label+f))
    stats['eligible_formulas']=len(formulas)
    return [(f,sorted(groups[f],key=lambda r:digest(label+r[0]))[:2]) for f in formulas[:4096]]

def read_rows(pf,indices):
    idx=np.array(sorted(indices))
    out={}
    offset=0
    cols=['normalized_smiles','precursor_mz','ms2_mzs','ms2_normalized_intensities','collision_energy_ev']
    for i in range(pf.num_row_groups):
        end=offset+pf.metadata.row_group(i).num_rows
        if np.any((idx>=offset)&(idx<end)):
            for batch in pf.iter_batches(row_groups=[i],batch_size=4096,columns=cols,use_threads=False):
                loc=idx[(idx>=offset)&(idx<offset+len(batch))]
                if len(loc):
                    b=batch.take(loc-offset)
                    for j,row in enumerate(loc):
                        mz=b[2][j].values.to_numpy().astype('f')
                        inten=b[3][j].values.to_numpy().astype('f')
                        ce=b[4][j].as_py()
                        out[row]=(b[0][j].as_py(),b[1][j].as_py(),mz,inten,float(np.mean(ce)) if ce else 25.)
                offset+=len(batch)
            assert offset==end
        else:offset=end
    assert len(out)==len(idx)
    return out

def build(pf,label,omit):
    stats=Counter()
    pairs=metadata(pf,label,omit,stats)
    print(label,stats,flush=True)
    rows=read_rows(pf,[i for f,pair in pairs for k,a,b in pair for i in (a,b)])
    checked=[]
    def validate(k,q,t,f):
        s,p,m,x,_=rows[q]
        h,r,n,y,_=rows[t]
        mol=Chem.MolFromSmiles(s)
        if mol is None or '.' in s or Chem.GetFormalCharge(mol) or rdMolDescriptors.CalcMolFormula(mol)!=f:return False
        if Chem.MolToInchiKey(mol)[:14]!=k or (s!=h and Chem.MolToInchiKey(Chem.MolFromSmiles(h))[:14]!=k):return False
        if max(abs(p-r),abs(p-rdMolDescriptors.CalcExactMolWt(mol)-1.00727647))>.02:return False
        if np.array_equal(m,n) and np.array_equal(x,y):return False
        return all(np.isfinite(z).all() and len(z)>=5 and z.min()>=0 and z.max()>0 for z in (m,x,n,y))
    for f,pair in pairs:
        if not all(validate(*rec,f) for rec in pair):
            stats['failed_pair_qc']+=1
            continue
        checked.append((f,pair))
    def mass(item):
        return np.mean([rows[q][1] for k,q,t in item[1]])
    while True:
        masses=np.asarray(list(map(mass,checked)))
        assert len(masses)>10
        valid=[]
        for i,p in enumerate(masses):
            if (np.abs(masses/p-1)<=.1).sum()>=9:valid.append(checked[i])
        stats['no_donors']+=len(checked)-len(valid)
        if len(valid)%2:
            valid.pop()
            stats['balance_trim']+=1
        if len(valid)==len(checked):break
        checked=valid
    neighbors=[]
    for i,m in enumerate(masses):
        distances=np.abs(masses/m-1)
        distances[i]=np.inf
        near=np.argsort(distances,kind='stable')[:8]
        assert distances[near[-1]]<=.1
        neighbors.append(near)
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=1024)
    data=defaultdict(list)
    for f,pair in checked:
        for k,q,t in pair:
            mol=Chem.MolFromSmiles(rows[q][0])
            data['key'].append(k)
            data['smiles'].append(rows[q][0])
            data['formula'].append(f)
            data['scaffold'].append(MurckoScaffoldSmiles(mol=mol,includeChirality=False))
            data['fp'].append(gen.GetFingerprintAsNumPy(mol))
            for role,idx in [('q',q),('t',t)]:
                _,prec,mz,it,ce=rows[idx]
                data[role+'row'].append(idx)
                data[role+'prec'].append(prec)
                data[role+'ce'].append(ce)
                data[role+'len'].append(len(mz))
                data[role+'mz'].append(mz)
                data[role+'it'].append(it)
    for k in ['qmz','qit','tmz','tit']:data[k]=np.concatenate(data[k])
    stats['pairs']=len(checked)
    stats['fp_ties']=int(np.all(np.diff(np.array(data['fp']).reshape(-1,2,1024),axis=1)==0,axis=2).sum())
    assert len(set(data['key']))==2*len(checked)
    assert not set(data['qrow'])&set(data['trow'])
    stats['selection_sha256']=digest(json.dumps([data['key'],data['qrow'],data['trow']]))
    np.savez_compressed(CACHE/(label+'.npz'),**data,donors=neighbors,mass=masses)
    print(label,stats,flush=True)
    (RESULTS/(label+'_selection.json')).write_text(json.dumps(stats,indent=2)+'\n')
    return set(data['formula'])

if __name__=='__main__':
    RDLogger.DisableLog('rdApp.*')
    CACHE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    path=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent/'data_comp/train.parquet'
    pf=pq.ParquetFile(path)
    used=build(pf,'A',set())
    build(pf,'B',used)
    with path.open('rb') as h:
        (RESULTS/'input.sha256').write_text(hashlib.file_digest(h,'sha256').hexdigest()+'  train.parquet\n')
