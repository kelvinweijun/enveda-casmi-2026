"""Independently search TargetMol spectra in pinned public database windows using identity-purged models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.chemistry import neutral_mass
from casmi.diagnostic_fingerprints import load_models, predict
from casmi.isomer_disagreement import donor_spectra
from casmi.pubchem_consensus import competing_pool, PRIOR_WEIGHTS
from casmi.pubchem_spectral_search import documentation_prior, search, shortlist
from casmi.pubchem_windows import candidates
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT / 'analog_research'
PANEL = DATA / 'targetmol_holdout'
OUT = DATA / 'targetmol_database'
extract = import_module('104_extract_pubchem_windows')
annotations = import_module('108_extract_pubchem_annotations')
paired = import_module('106_validate_reference_margins').paired


def retrieve(index, arrays, mass):
    pool = candidates(index,mass)
    tol = max(.004,mass*15.e-6)
    lo,hi = index.bounds(mass-tol,mass+tol)
    if len(pool) != hi-lo or not np.array_equal(index.mass[lo:hi],pool.mass.to_numpy()):
        raise ValueError('Structure and annotation mass rows disagree')
    keep = np.abs(pool.mass.to_numpy() - mass) <= mass * 10.e-6
    ann = pd.DataFrame({k:a[lo:hi][keep] for k,a in arrays.items()})
    ann['identity'] = ann.identity.astype(str)
    pool = pool.loc[keep].reset_index(drop=True)
    hits = count = 0
    for i in np.linspace(0,max(0,len(pool)-1),min(12,len(pool)),dtype=int):
        mol = Chem.MolFromSmiles(pool.smiles.iat[i])
        if mol is not None:
            count += 1
            hits += Chem.MolToInchiKey(mol)[:14] == ann.identity.iat[i]
    if count >= 6 and hits < .7 * count:
        raise ValueError('Raw structural identities do not match the pinned annotation rows')
    return pool,ann,hits,count


def rank_window(pool,ann,views,anchor):
    ranks = dict(parent=anchor, promote=anchor, absolute=anchor, tail=anchor)
    status = dict(compared=False,qualified=False)
    if pool.empty:
        return ranks,status
    smiles = pool.smiles.to_numpy()
    prior = documentation_prior(ann)
    def order(scores):
        return [s for s,_,_ in shortlist(smiles,scores,25)]
    ranks['documentation'] = order(prior)
    if not views:
        return ranks,status
    _, raw = search(smiles,views)
    signals = {}
    for name, spectrum in raw.items():
        good = np.isfinite(spectrum)
        if not good.any():
            continue
        z = (spectrum - np.median(spectrum[good])) / max(.001, spectrum[good].std())
        signals[name] = z
        ranks[name] = order(z + prior)
    measured = [signals[k] for k in ('library','native') if k in signals]
    if not measured:
        return ranks,status
    z = np.mean(measured,axis=0)
    combined = z + prior
    ranks['database'] = order(combined)
    if not anchor:
        ranks.update(promote=ranks['database'],absolute=ranks['database'],tail=ranks['database'])
        return ranks,status
    @lru_cache(maxsize=512)
    def key_at(index):
        return connectivity(smiles[index])
    keys = {connectivity(s) for s in anchor}
    challenger = next((i for i in np.argsort(-combined,kind='stable')
                       if np.isfinite(combined[i]) and key_at(int(i)) and key_at(int(i)) not in keys),None)
    if challenger is None:
        return ranks,status
    pop = prior / .15
    bounds = competing_pool(z,pop,key_at,keys)
    supported = any(k for k,_ in bounds.values())
    gaps = [z[challenger]+w*pop[challenger]-bounds[w][1] for w in PRIOR_WEIGHTS]
    documented = (ann.lpmid.iat[challenger] >= np.log(3.) and ann.lsid.iat[challenger] >= np.log(11.)
                  and z[challenger] >= np.quantile(z[np.isfinite(z)],.98))
    qualified = bool(documented and supported and min(gaps) > .75)
    status.update(compared=bool(supported),qualified=qualified)
    if documented:
        ranks['absolute'] = [smiles[challenger], *anchor][:25]
    if qualified:
        ranks['promote'] = ranks['absolute']
        ranks['tail'] = [*anchor[:1], smiles[challenger], *anchor[1:]][:25]
    return ranks,status


def main(prospective=False,instrument=False):
    panel = DATA/'tims_reference_validation' if instrument else (DATA/'prospective_natural_products' if prospective else PANEL)
    prospective = prospective or instrument
    output = panel/'database' if prospective else OUT
    anchors_path = panel/'anchors.json' if prospective else DATA/'diagnostic_fingerprints/TargetMol_rankings.json'
    output.mkdir(parents=True,exist_ok=True)
    q = pd.read_parquet(panel/'queries.parquet')
    answers = pd.read_parquet(panel/'truth.parquet')
    exclusion = set(json.loads((panel/'excluded_keys.json').read_bytes()))
    ids = pd.read_parquet(ROOT/'tools/_panel/casmi26-identity-disjoint-validation-folds/structures.parquet',
                          columns=['inchikey14','scorer_key','identity_group'])
    groups = set(ids.loc[ids.inchikey14.isin(exclusion) | ids.scorer_key.isin(exclusion),'identity_group'])
    del ids
    signals = {}
    for mode, directory in [('library','diagnostic_fingerprints'),('native','native_fingerprints')]:
        trained = pd.read_parquet(DATA/directory/'fitted_identities.parquet',columns=['identity_group'])
        if set(trained.identity_group) & groups:
            raise ValueError('An evaluation identity reached the fitted spectrum model')
        signals[mode] = predict(q,load_models(DATA/directory))
    donors = donor_spectra(q)
    q['target'] = neutral_mass(q.precursor_mz.to_numpy(),q.adduct.to_numpy())
    targets = q.groupby('molecule_id').target.median()
    # The prospective database searches and small-catalogue searches run
    # independently. Their ranked outputs meet only after both have finished.
    anchors = {} if prospective else json.loads(anchors_path.read_bytes())
    pending = [m for m in sorted(targets.index) if not (output/(m+'.json')).exists()]
    if pending:
        index = extract.RemoteIndex()
        arrays = {k:extract.RangeArray(file,annotations.BASE,annotations.VERSION) for k,file in
                  [('identity','pc_ik14.npy'),('lsid','pc_lsid.npy'),('lpmid','pc_lpmid.npy')]}
        if any(a.size != index.mass.size for a in arrays.values()):
            raise ValueError('The remote candidate and annotation inventories differ')
        def fetch(mid):
            return retrieve(index,arrays,targets.at[mid])
        # Overlap a single pending download with local fingerprint calculations.
        with ThreadPoolExecutor(max_workers=1) as pool:
            next_task = pool.submit(fetch,pending[0])
            for i,mid in enumerate(pending):
                candidates_,ann,hits,count = next_task.result()
                if i+1 < len(pending):
                    next_task = pool.submit(fetch,pending[i+1])
                views = {k:v[mid] for k,v in signals.items() if mid in v}
                donor = donors.get(mid)
                if donor in signals['library']:
                    views['substitute'] = signals['library'][donor]
                anchor = [] if prospective else anchors[mid].get('observed',[])
                rankings,flags = rank_window(candidates_,ann,views,anchor)
                if prospective:
                    rankings = {k:rankings.get(k,[]) for k in ('database','documentation','library','native','substitute')}
                # Grade membership only after predictions for this molecule are frozen.
                answer = answers.at[mid,'normalized_smiles']
                true_keys = {connectivity(answer),Chem.MolToInchiKey(Chem.MolFromSmiles(answer))[:14]}
                payload = dict(ranks=rankings,window=len(ann),hits=int(hits),sampled=int(count),
                               truth_in_window=bool(ann.identity.isin(true_keys).any()), **flags)
                path = output/(mid+'.json')
                partial = path.with_suffix('.partial')
                partial.write_text(json.dumps(payload),encoding='utf8')
                partial.replace(path)
                if (i+1)%12==0:
                    print(i+1,'of',len(pending),'new windows',flush=True)
    rows = []
    arms = ('parent','database','documentation','library','native','substitute')
    if prospective:
        if not anchors_path.exists():
            print('Database rankings are complete; catalogue rankings are still in progress',flush=True)
            return
        anchors = json.loads(anchors_path.read_bytes())
    else:
        arms += ('promote','absolute','tail')
    for mid, row in answers.iterrows():
        result = json.loads((output/(mid+'.json')).read_bytes())
        ranks = result.pop('ranks')
        if prospective:
            ranks['parent'] = anchors[mid].get('observed',[])
        rows.append(dict(molecule_id=mid,stratum=row.stratum,**result,
                         **{k:scored_rank(ranks.get(k,[]),row.normalized_smiles) for k in arms}))
    table = pd.DataFrame(rows).set_index('molecule_id')
    table.to_parquet(output/'ranks.parquet')
    report = dict(n=len(table),candidates=int(table.window.sum()),tag_matches=int(table.hits.sum()),
                  tag_checks=int(table.sampled.sum()),truth_in_window=int(table.truth_in_window.sum()),
                  compared=int(table.compared.sum()),qualified=int(table.qualified.sum()),
                  recovered=int((table.parent.eq(0) & table.database.gt(0)).sum()),
                  outcomes={k:paired(table.parent,table[k]) for k in arms if k!='parent'},
                  database_vs_documentation=paired(table.documentation,table.database),
                  measured_vs_substitute=paired(table.substitute,table.library))
    if prospective:
        report.pop('compared')
        report.pop('qualified')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(panel.name,report['n'],report['truth_in_window'],report['recovered'],
          {k:round(report['outcomes'][k]['delta'],5) for k in arms if k!='parent'},flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    select=cli.add_mutually_exclusive_group()
    select.add_argument('--prospective',action='store_true')
    select.add_argument('--instrument-panel',action='store_true')
    args = cli.parse_args()
    RDLogger.DisableLog('rdApp.*')
    with threadpool_limits(limits=2):
        main(args.prospective,args.instrument_panel)
