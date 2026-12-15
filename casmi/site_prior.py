"""Learn which positional variants occur in observed molecular families on disjoint scaffolds."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zlib import crc32

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse

from .chemistry import neutral_mass
from .edit_localization import possible_sites
from .spectral_edits import PATTERNS, enumerate_products

SIZE = 32768
ENV = rdFingerprintGenerator.GetMorganGenerator(radius=3, includeRedundantEnvironments=True)
METHODS = [i for i, (name, delta, _) in enumerate(PATTERNS)
           if delta > 0 and name not in ('alkene_reduction', 'carbonyl_reduction')]


def canonical(s):
    mol = Chem.MolFromSmiles(s)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) > 1:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=False)


@lru_cache(maxsize=4000)
def environments(parent):
    mol = Chem.MolFromSmiles(parent)
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.AllocateBitInfoMap()
    ENV.GetSparseCountFingerprint(mol, additionalOutput=extra)
    tokens = defaultdict(list)
    for value, sites in extra.GetBitInfoMap().items():
        for atom, radius in sites:
            tokens[atom].append(f'{radius}/{value}')
    for a in mol.GetAtoms():
        edge = sorted((n.GetAtomicNum(),int(n.GetIsAromatic())) for n in a.GetNeighbors())
        tokens[a.GetIdx()].append(f'atom/{a.GetAtomicNum()}/{a.GetIsAromatic()}/{edge}')
    return tokens


def site_vectors(parent, method, products):
    env = environments(parent)
    vectors = {}
    for s, sites in products.items():
        weights = defaultdict(float)
        for atom in sites:
            for token in env[atom]:
                index = crc32(f'{method}|{token}'.encode()) % SIZE
                weights[index] += 1 / len(sites)
        vectors[s] = weights
    return vectors


def train_site_prior(mapping, blocked, out, device):
    import torch
    scaffold = set(mapping.loc[mapping.identity_group.isin(blocked), 'scaffold_group'])
    data = mapping.loc[~mapping.scaffold_group.isin(scaffold) & ~mapping.identity_group.isin(blocked)
                       & ~mapping.libs.isin(['enveda-180','enveda-np-examples','enveda-180;enveda-np-examples'])
                       & mapping.mono_mass.between(90,1100)].drop_duplicates('identity_group')
    data = data.assign(s=data.smiles.map(canonical)).dropna(subset=['s']).drop_duplicates('s')
    names = set(data.s)
    masses = np.sort(data.mono_mass.to_numpy())
    rng = np.random.default_rng(261127)
    children = data.iloc[rng.permutation(len(data))[:32000]]
    observed = set()
    for r in children.itertuples():
        for method in METHODS:
            mass = r.mono_mass - PATTERNS[method][1]
            if np.searchsorted(masses, mass-.003) == np.searchsorted(masses, mass+.003):
                continue
            for parent in enumerate_products(r.s, method + 1):
                if parent in names:
                    observed.add((parent, method))
    print(f'Found {len(observed)} parent and edit combinations among {len(data)} structures', flush=True)
    ind, val, ptr, case_weights = [], [], [0], []
    pairs = parents = 0
    stats = defaultdict(int)
    for parent, method in sorted(observed):
        sites = possible_sites(parent, method)
        yes = sorted(set(sites) & names)
        no = sorted(set(sites) - names)
        if not yes or not no:
            continue
        if len(no) > 12:
            no = sorted(rng.choice(no,size=12,replace=False))
        vecs = site_vectors(parent, method, sites)
        for positive in yes:
            for alternate in no:
                diff = defaultdict(float, vecs[positive])
                for j, v in vecs[alternate].items():
                    diff[j] -= v
                for j, v in sorted(diff.items()):
                    if abs(v) > 1e-8:
                        ind.append(j)
                        val.append(v)
                ptr.append(len(ind))
                case_weights.append(1. / (len(yes) * len(no)))
                pairs += 1
        parents += 1
        stats[PATTERNS[method][0]] += 1
    if pairs < 100 or parents < 30:
        raise ValueError(f'Insufficient positional evidence: {parents} families, {pairs} pairs')
    x = sparse.csr_matrix((np.asarray(val,np.float32),ind,ptr),shape=(pairs,SIZE)).tocoo()
    design = torch.sparse_coo_tensor(np.vstack([x.row,x.col]), x.data, x.shape, device=device).coalesce()
    w = torch.zeros(SIZE,1,device=device,requires_grad=True)
    weights = torch.tensor(case_weights,device=device,dtype=torch.float32)
    optimizer = torch.optim.LBFGS([w], max_iter=65, line_search_fn='strong_wolfe', tolerance_grad=1e-7)
    def objective():
        optimizer.zero_grad()
        logits = torch.sparse.mm(design,w).flatten()
        loss = (torch.nn.functional.softplus(-logits) @ weights + 1.5 * w.square().sum()) / weights.sum()
        loss.backward()
        return loss
    optimizer.step(objective)
    coef = w.detach().cpu().numpy().ravel()
    if not np.isfinite(coef).all() or not np.any(coef):
        raise ValueError('Invalid site coefficients')
    np.savez_compressed(Path(out)/'site_weights.npz', weights=coef)
    return dict(catalog=len(data), sampled_children=len(children), families=parents, comparisons=pairs,
                excluded_scaffolds=len(scaffold), by_edit=dict(stats), occupied_parameters=int(np.count_nonzero(coef)))


def rerank_sites(proposals, hits, query, catalog, coefficients):
    """Combine chemical preferences across supporting references only to resolve equally scored sites."""
    reference = catalog.drop_duplicates('identity_group').set_index('identity_group')
    mz = pd.Series(neutral_mass(query.precursor_mz.to_numpy(),query.adduct.to_numpy()), index=query.index)
    masses = mz.groupby(query.molecule_id).median()
    all_scores = defaultdict(list)
    for (mid, group), similarity in hits.groupby(['molecule_id','reference']).similarity.max().items():
        d = masses[mid] - reference.mono_mass.at[group]
        for i in METHODS:
            if abs(PATTERNS[i][1] - d) > max(.004,12e-6*masses[mid]):
                continue
            parent = reference.smiles.at[group]
            variants = possible_sites(parent,i)
            if len(variants) < 2:
                continue
            vectors = site_vectors(parent,i,variants)
            scores = {s:sum(coefficients[j] * v for j,v in vec.items()) for s,vec in vectors.items()}
            mean = np.mean(list(scores.values()))
            for s, v in scores.items():
                all_scores[mid,s].append((v - mean,similarity))
    result = proposals.copy()
    result['chemical_score'] = [np.average([v for v,_ in vals],weights=[w for _,w in vals]) if vals else 0.
                                for vals in (all_scores.get((m,s)) for m,s in zip(result.molecule_id,result.smiles))]
    return result.sort_values(['molecule_id','score','chemical_score','smiles'],ascending=[True,False,False,True])
