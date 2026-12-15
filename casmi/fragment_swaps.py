"""Build mass-compatible molecular hypotheses by swapping side chains on measured analogues."""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS, rdMolDescriptors

from .chemistry import neutral_mass


ZIP = Chem.MolzipParams()
ZIP.label = Chem.MolzipLabel.Isotope


def cuts(mol):
    if any(a.GetAtomicNum()==0 for a in mol.GetAtoms()):
        return
    for bond in BRICS.FindBRICSBonds(mol):
        try:
            cut = BRICS.BreakBRICSBonds(mol,[bond])
            pair = Chem.GetMolFrags(cut,asMols=True)
        except (RuntimeError,ValueError):
            continue
        if len(pair)==2:
            yield pair


def descriptor(mol):
    tag = next(a.GetIsotope() for a in mol.GetAtoms() if a.GetAtomicNum()==0)
    return Chem.MolToSmiles(mol,isomericSmiles=True),tag,rdMolDescriptors.CalcExactMolWt(mol),mol.GetNumHeavyAtoms()


def inventory(catalog,blocked,limit=115000):
    bank = catalog.loc[~catalog.identity_group.isin(blocked) & catalog.mono_mass.between(90,1200)]
    bank = bank.drop_duplicates('identity_group')
    if len(bank)>limit:
        bank = bank.sample(limit,random_state=261127)
    counts, attributes = Counter(), {}
    for i, text in enumerate(bank.smiles,1):
        mol = Chem.MolFromSmiles(text)
        if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol))!=1 or mol.GetNumAtoms()>66:
            continue
        Chem.RemoveStereochemistry(mol)
        from_parent = set()
        for pair in cuts(mol):
            for fragment in pair:
                if 2<=fragment.GetNumHeavyAtoms()<=15:
                    s,tag,mass,n = descriptor(fragment)
                    if tag!=7:  # BRICS double-bond attachments require a different bond-order treatment.
                        attributes[s]=(tag,mass,n)
                        from_parent.add(s)
        counts.update(from_parent)
        if i%20000==0:
            print(f'{i:,} catalog structures, {len(counts):,} distinct side chains',flush=True)
    records = [(s,*attributes[s],n) for s,n in counts.items()]
    frame = pd.DataFrame(records,columns=['smiles','tag','mass','atoms','count'])
    return frame.sort_values(['tag','mass','smiles']),dict(sampled=len(bank),side_chains=len(frame),blocked_groups=len(blocked))


@lru_cache(maxsize=8000)
def retained_cores(parent):
    mol = Chem.MolFromSmiles(parent)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol))!=1 or mol.GetNumAtoms()>66:
        return ()
    Chem.RemoveStereochemistry(mol)
    total = mol.GetNumHeavyAtoms()
    cores = set()
    for pair in cuts(mol):
        for core,side in (pair,pair[::-1]):
            n = core.GetNumHeavyAtoms()
            if n<max(7,.60*total) or side.GetNumHeavyAtoms()>17:
                continue
            s, _, mass, _ = descriptor(core)
            side_text,tag,_,_ = descriptor(side)
            if tag!=7:
                cores.add((s,side_text,tag,mass,n/total))
    return tuple(sorted(cores,key=lambda r:(-r[4],r[0])))


@lru_cache(maxsize=40000)
def rejoin(core,side):
    parts=[Chem.MolFromSmiles(s) for s in (core,side)]
    if any(m is None for m in parts):
        return '',np.nan
    for mol in parts:
        dummy=next(a for a in mol.GetAtoms() if a.GetAtomicNum()==0)
        dummy.SetIsotope(1)
    try:
        new=Chem.molzip(*parts,ZIP)
        Chem.SanitizeMol(new)
        return Chem.MolToSmiles(new,isomericSmiles=False),rdMolDescriptors.CalcExactMolWt(new)
    except (RuntimeError,ValueError):
        return '',np.nan


def propose(query,hits,catalog,side_chains):
    bank = {}
    for tag,frame in side_chains.sort_values('mass').groupby('tag'):
        bank[tag]=(frame.mass.to_numpy(),frame.smiles.to_numpy(),frame['count'].to_numpy())
    names = catalog.drop_duplicates('identity_group').set_index('identity_group').smiles.to_dict()
    neutral = pd.Series(neutral_mass(query.precursor_mz.to_numpy(),query.adduct.to_numpy()),index=query.index)
    targets = neutral.groupby(query.molecule_id).median()
    result = []
    for mid,table in hits.groupby('molecule_id',sort=False):
        target = targets[mid]
        tol = max(.004,target*12e-6)
        refs = table.groupby('reference').similarity.max().nlargest(22)
        proposals = defaultdict(dict)
        for group,similarity in refs.items():
            if similarity<.21:
                continue
            for core, old_side, tag, mass, retained in retained_cores(names[group])[:14]:
                if tag not in bank:
                    continue
                weights, parts, counts = bank[tag]
                low,high=np.searchsorted(weights,[target-mass-tol,target-mass+tol])
                if low==high:
                    continue
                top=np.argsort(-counts[low:high],kind='stable')[:16]+low
                for j in top:
                    if parts[j]==old_side:
                        continue
                    candidate,exact=rejoin(core,parts[j])
                    if not candidate or abs(exact-target)>tol:
                        continue
                    quality=(float(similarity)+.16*(retained-.6)+.014*min(8,np.log1p(counts[j]))
                             -.026*np.log2(high-low))
                    proposals[candidate][group]=max(quality,proposals[candidate].get(group,-np.inf))
        for candidate, values in proposals.items():
            quality=max(values.values())+.045*np.log2(len(values))
            result.append((mid,candidate,quality,len(values)))
    frame=pd.DataFrame(result,columns=['molecule_id','smiles','score','supporting_parents'])
    return frame.sort_values(['molecule_id','score','smiles'],ascending=[True,False,True])
