"""Measure pre-specified product ions, neutral losses and halogen isotope pairs."""
from functools import lru_cache

import numpy as np
from numba import njit
from rdkit import Chem

from .chemistry import ELECTRON,formula_mass

MOTIFS=('chlorine','bromine','sulfonyl','phosphorus','sugar_ring','carboxyl','chlorine_or_bromine')
SULFONYL=Chem.MolFromSmarts('[S;X4](=[O])(=[O])')
CARBOXYL=Chem.MolFromSmarts('[CX3](=[OX1])[OX1-,OX2H1]')
LOSSES=(('HCl',),('HBr',),('SO3','H2SO4'),('HPO3','H3PO4'),
        ('C6H10O5','C5H8O4','C6H10O4','C6H8O6'),('CO2',))
ANIONS=(('Cl',),('Br',),('HSO4','SO3'),('H2PO4','PO3'),(),())
CATIONS=((),(),(),(),('C6H11O5','C5H9O4','C6H11O4'),())


def targets():
    records=[]
    for kind,groups in enumerate((LOSSES,ANIONS,CATIONS)):
        for motif,terms in enumerate(groups):
            for term in terms:
                records.append((kind,motif,formula_mass(term)+(ELECTRON if kind==1 else -ELECTRON if kind==2 else 0.)))
    return np.asarray(records)


TEMPLATES=targets()


@lru_cache(maxsize=100000)
def motif_values(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    atoms=[a.GetAtomicNum() for a in mol.GetAtoms()]
    sugar=False
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) not in (5,6) or [atoms[i] for i in ring].count(8)!=1:
            continue
        if any(atoms[i] not in (6,8) or mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
            continue
        oxygens=sum(any(a.GetIdx() not in ring and a.GetAtomicNum()==8 for a in mol.GetAtomWithIdx(i).GetNeighbors())
                    for i in ring if atoms[i]==6)
        if oxygens>=3:
            sugar=True
            break
    return np.array([17 in atoms,35 in atoms,mol.HasSubstructMatch(SULFONYL),15 in atoms,sugar,
                     mol.HasSubstructMatch(CARBOXYL),17 in atoms or 35 in atoms])


@njit(cache=True)
def closest(mz,value):
    ix=np.searchsorted(mz,value)
    if ix==len(mz) or (ix>0 and value-mz[ix-1]<=mz[ix]-value):
        ix-=1
    return ix


@njit(cache=True)
def scan_sorted(mz,abundance,precursor,negative,decoy,templates):
    flags=np.zeros((7,2),dtype=np.uint8)
    if not len(mz):
        return flags
    shift=.033 if decoy else 0.
    for kind,motif,mass in templates:
        if (kind==1 and not negative) or (kind==2 and negative):
            continue
        value=precursor-mass-shift if kind==0 else mass+shift
        if value<15. or value>precursor-2.:
            continue
        tol=min(.004,max(.002,precursor*10.e-6)) if kind==0 else max(.0015,value*10.e-6)
        ix=closest(mz,value)
        if abs(mz[ix]-value)<=tol and abundance[ix]>=.025:
            flags[int(motif),int(kind!=0)]=1
    # The M+2 signature requires distinct fragment clusters. A +2 pair alone
    # can arise from unrelated peaks, or from sulfur in a sufficiently heavy ion.
    count=0
    previous=-100.
    for i in range(len(mz)):
        if mz[i]>precursor-4. or abundance[i]<.06 or mz[i]-previous<8.:
            continue
        target=mz[i]+1.99755+shift
        ix=closest(mz,target)
        if abs(mz[ix]-target)>min(.003,max(.0012,5.e-6*mz[i])):
            continue
        if .20<=abundance[ix]/abundance[i]<=1.45 and abundance[ix]>=.025:
            count+=1
            previous=mz[i]
            if count==2:
                flags[6,1]=1
                break
    return flags


def measure(adduct,precursor,mz,abundance):
    out=np.zeros((2,len(MOTIFS),2),dtype=np.uint8)
    if adduct not in ('[M+H]+','[M-H]-') or not np.isfinite(precursor):
        return out
    m,w=np.asarray(mz,dtype=float),np.asarray(abundance,dtype=float)
    if not len(m) or m.shape!=w.shape:
        return out
    valid=np.isfinite(m)&np.isfinite(w)&(w>0)&(m>14)
    m,w=m[valid],w[valid]
    if not len(m):
        return out
    ix=np.argsort(m)
    m,w=m[ix],w[ix]/w.max()
    for decoy in (0,1):
        out[decoy]=scan_sorted(m,w,precursor,adduct=='[M-H]-',bool(decoy),TEMPLATES)
    return out


def aggregate(measurements):
    values=np.asarray(measurements)
    if not len(values):
        return np.zeros((2,len(MOTIFS)),dtype=int)
    scans=values.any(axis=3).sum(axis=0)
    both=values.any(axis=0).all(axis=2)
    return (scans>0).astype(int)+(scans>=2).astype(int)+both.astype(int)


def evidence(order,levels,weights):
    if not len(order) or not np.any(levels):
        return list(order),list(order)
    log_ratio=weights[np.arange(len(MOTIFS)),levels]
    # Avoid counting the common M+2 evidence twice with a halogen-specific ion.
    if log_ratio[:2].max()>0:
        log_ratio[-1]=0.
    if not np.any(log_ratio):
        return list(order),list(order)
    flags=[motif_values(s) for s in order]
    if any(x is None for x in flags):
        return list(order),list(order)
    scores=np.minimum(np.stack(flags)@log_ratio,2.5)-np.log(np.arange(1,len(order)+1))
    full=[order[i] for i in np.argsort(-scores,kind='stable')]
    tail=[order[0],*[order[i] for i in 1+np.argsort(-scores[1:],kind='stable')]]
    return full,tail
