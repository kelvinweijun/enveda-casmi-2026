"""Search all mass-compatible PubChem structures, then cross-check the incumbent ranking."""
import hashlib

import numpy as np
from rdkit import Chem
from scipy import sparse

from .fingerprint_agreement import MORGAN, structure_bits
from .scoring_identity import connectivity


def bit_signature(bits):
    raw = np.asarray(bits,dtype='<u2').tobytes()
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'little')


def score_matrix(bits,acquisition):
    sizes = np.fromiter((len(x) for x in bits),dtype=np.int32,count=len(bits))
    idx = np.concatenate(bits)
    features = sparse.csr_matrix((np.ones(len(idx),dtype=np.float32),idx,np.r_[0,np.cumsum(sizes)]),
                                 shape=(len(bits),4096))
    values = (features @ acquisition.T) / np.sqrt(np.maximum(sizes,1))[:,None]
    # Screen by the mean while requiring support across the recorded conditions.
    mean = .70*values.mean(axis=1) + .30*np.quantile(values,.25,axis=1)
    mean[sizes==0] = -np.inf
    return mean


def search(smiles, projections):
    scores = {mode:np.full(len(smiles),-np.inf,dtype=np.float32) for mode in projections}
    signatures = np.zeros(len(smiles),dtype=np.uint64)
    for start in range(0,len(smiles),512):
        chunk = smiles[start:start+512]
        mols = [Chem.MolFromSmiles(s) for s in chunk]
        ids = np.flatnonzero([m is not None for m in mols])
        if not len(ids):
            continue
        fps = MORGAN.GetFingerprints([mols[i] for i in ids],numThreads=2)
        bits = [np.asarray(f.GetOnBits(),dtype=np.int32) for f in fps]
        signatures[start+ids] = [bit_signature(b) for b in bits]
        for mode,prediction in projections.items():
            scores[mode][start+ids] = score_matrix(bits,prediction)
    return signatures,scores


def shortlist(smiles,scores,limit=60):
    finite = np.isfinite(scores)
    if not finite.any():
        return []
    order = np.argsort(-scores,kind='stable')
    selected,seen = [],set()
    for index in order:
        if not finite[index]:
            break
        key = connectivity(smiles[index])
        if key and key not in seen:
            seen.add(key)
            selected.append((smiles[index],float(scores[index]),key))
            if len(selected) == limit:
                break
    return selected


def combine(anchor, shortlist, projection, window_scores, strong_reference, anchor_scores=None):
    if not anchor or not shortlist:
        return list(anchor)
    spread = max(.5,np.std(window_scores[np.isfinite(window_scores)]))
    order = list(anchor)
    keys = [connectivity(s) for s in order]
    if anchor_scores is None:
        anchor_scores = score_matrix([structure_bits(s) for s in order],projection)
    first,score,key = shortlist[0]
    # A head change needs independent agreement that the PubChem winner is one
    # of the incumbent's leading structures, as well as a clear spectral margin.
    if (not strong_reference and key in keys[1:5] and score >= anchor_scores[0]+.5*spread):
        pos = keys.index(key)
        order.insert(0,order.pop(pos))
        keys.insert(0,keys.pop(pos))
        anchor_scores = np.insert(np.delete(anchor_scores,pos),0,anchor_scores[pos])
    novel = [x for x in shortlist if x[2] not in keys]
    # Deeper slots admit previously unavailable structures if spectra favor
    # them over the incumbent at the corresponding position.
    inserted = 0
    for rank in (4,10,18):
        if inserted >= len(novel):
            break
        smi,value,_ = novel[inserted]
        reference_index = min(rank-1-inserted,len(anchor_scores)-1)
        if value >= anchor_scores[reference_index]+.5*spread:
            order.insert(min(rank-1,len(order)),smi)
            inserted += 1
    return order[:25]


def documentation_prior(annotations):
    return .12*np.minimum(annotations.lsid.to_numpy(float),np.log(201.)) + .30*np.minimum(
        annotations.lpmid.to_numpy(float),np.log(81.))


def supported_second(anchor, spectral, documented):
    """Admit the documented winner at rank two if its spectrum independently ranks in the top three."""
    if len(anchor)<2 or not documented or documented[0][2] not in {k for _,_,k in spectral[:3]}:
        return list(anchor)
    smi,_,key=documented[0]
    keys=[connectivity(s) for s in anchor]
    if key in keys[:4]:
        return list(anchor)
    return [anchor[0],smi,*[s for s,k in zip(anchor[1:],keys[1:]) if k!=key]][:25]


def documented_search(pool, annotations, raw_scores, projection, anchor, anchor_keys, strong_reference):
    finite = np.isfinite(raw_scores)
    if not finite.any():
        return [],list(anchor)
    center = np.median(raw_scores[finite])
    spread = max(.5,np.std(raw_scores[finite]))
    # Cap the contribution from well-studied compounds. A PubMed reference and
    # an additional depositor contribute distinct kinds of evidence.
    prior = documentation_prior(annotations)
    combined = (raw_scores-center)/spread + prior
    top = shortlist(pool,combined)
    if not top:
        return [],list(anchor)
    prior_lookup = dict(zip(annotations.inchikey14,prior))
    head_values = score_matrix([structure_bits(s) for s in anchor],projection)
    head_values = (head_values-center)/spread + [prior_lookup.get(k,0.) for k in anchor_keys]
    fused = combine(anchor,top,projection,combined,strong_reference,anchor_scores=head_values)
    first,high,key = top[0]
    index = int(np.flatnonzero((pool==first)&np.isfinite(combined))[0])
    if (not strong_reference and high-head_values[0]>=.8 and annotations.lpmid.iat[index]>=np.log(3.)
            and annotations.lsid.iat[index]>=np.log(11.) and raw_scores[index]>=np.quantile(raw_scores[finite],.98)):
        fused = [first,*[s for s in fused if connectivity(s)!=key]][:25]
    return [s for s,_,_ in top[:25]],fused
