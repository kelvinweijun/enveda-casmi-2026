"""Rank mass windows without solutions, then assess PubChem retrieval and reciprocal rank."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem,RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.fingerprint_agreement import condition_predictions,structure_bits
from casmi.isomer_disagreement import donor_spectra
from casmi.pubchem_spectral_search import bit_signature,combine,search,shortlist
from casmi.scoring_identity import TAUTOMERS,connectivity,scored_rank

DATA = ROOT/'analog_research'
PANEL = DATA/'external_structure_benchmark'
WINDOWS = DATA/'full_pubchem/external'
OUT = DATA/'full_pubchem/external_ranked'


def rank():
    OUT.mkdir(exist_ok=True,parents=True)
    queries = pd.read_parquet(PANEL/'queries.parquet')
    anchors = json.loads((PANEL/'rankings.json').read_bytes())['baseline']
    features = pd.read_parquet(PANEL/'catalogue_features.parquet',columns=['molecule_id','smiles','reference'])
    direct = set(zip(features.loc[features.reference.ge(1.2),'molecule_id'],features.loc[features.reference.ge(1.2),'smiles']))
    acquired = condition_predictions(queries,DATA/'public_dec3/e112_code/model.pt')
    donors = donor_spectra(queries)
    if set(queries.molecule_id) != set(anchors):
        raise ValueError('Anchor and blind spectra identities differ')
    rankings = {}
    for n,mid in enumerate(sorted(anchors),1):
        pool = pd.read_parquet(WINDOWS/(mid+'.parquet')).smiles.to_numpy()
        views = {'observed':acquired[mid]} if mid in acquired else {}
        if mid in donors and donors[mid] in acquired:
            views['donor'] = acquired[donors[mid]]
        sig,scores = search(pool,views)
        # Save compact, label-free descriptors for the subsequent membership audit.
        stored = dict(scores)
        if 'observed' not in stored:
            stored['observed'] = np.full(len(pool),np.nan,dtype=np.float32)
        np.savez_compressed(OUT/(mid+'.npz'),signature=sig,**stored)
        result = {'baseline':anchors[mid],'observed_search':[],'observed_fusion':anchors[mid]}
        for kind,sc in scores.items():
            top = shortlist(pool,sc)
            result[kind+'_search'] = [s for s,_,_ in top[:25]]
            result[kind+'_fusion'] = combine(anchors[mid],top,views[kind],sc,(mid,anchors[mid][0]) in direct)
        rankings[mid] = result
        if n%10==0 or n==len(anchors):
            print(n,'of',len(anchors),'windows ranked',flush=True)
    (OUT/'rankings.json').write_text(json.dumps(rankings)+'\n',encoding='utf8')


def grade():
    truth = pd.read_parquet(PANEL/'truth.parquet')
    incumbent = pd.read_parquet(PANEL/'catalogue_membership.parquet')
    result = json.loads((OUT/'rankings.json').read_bytes())
    if set(truth.index)!=set(result):
        raise ValueError('Missing blind rankings')
    rows = []
    for mid,row in truth.iterrows():
        answer = row.normalized_smiles
        mol = Chem.MolFromSmiles(answer)
        canonical = Chem.MolToSmiles(TAUTOMERS.Canonicalize(mol),isomericSmiles=False)
        signed = [bit_signature(structure_bits(s)) for s in (answer,canonical)]
        pool = pd.read_parquet(WINDOWS/(mid+'.parquet')).smiles.to_numpy()
        ranks = {k:scored_rank(v,answer) for k,v in result[mid].items()}
        with np.load(OUT/(mid+'.npz'),allow_pickle=False) as cache:
            possible = np.flatnonzero(np.isin(cache['signature'],np.array(signed,dtype=np.uint64)))
            matches = [i for i in possible if connectivity(pool[i])==row.identity]
            scores = cache['observed']
            rank = min((1+int(np.count_nonzero(scores > scores[i])) for i in matches if np.isfinite(scores[i])),default=0)
        rows.append(dict(molecule_id=mid,stratum=row.stratum,candidates=len(pool),
                         confirmed_in_full=bool(matches) or ranks['observed_search']>0,
                         best_score_rank_in_full=rank,**ranks))
    table = pd.DataFrame(rows).set_index('molecule_id').join(incumbent[['baseline_pool','expanded_pool']])
    table.to_parquet(OUT/'grade.parquet')
    summary = {'compounds':len(table),'mass_compatible_records':int(table.candidates.sum()),
               'median_window':float(table.candidates.median()),'largest_window':int(table.candidates.max()),
               'confirmed_full':int(table.confirmed_in_full.sum()),
               'union_with_smaller_catalogues':int((table.confirmed_in_full | table.expanded_pool).sum()),
               'new_over_smaller_catalogues':int((table.confirmed_in_full & ~table.expanded_pool).sum()),
               'new_over_incumbent':int((table.confirmed_in_full & ~table.baseline_pool).sum())}
    arms = {}
    rng = np.random.default_rng(261204)
    for name in ('baseline','observed_search','donor_search','observed_fusion','donor_fusion'):
        use = table.loc[table[name].notna()]
        scores = 1/use[name].replace(0,np.inf)
        change = scores-1/use.baseline.replace(0,np.inf)
        ci = np.quantile(rng.choice(change,size=(5000,len(change)),replace=True).mean(axis=1),[.025,.975])
        arms[name] = dict(n=len(scores),mrr=scores.mean(),top1=int(use[name].eq(1).sum()),
            top25=int(use[name].gt(0).sum()),wins=int(change.gt(0).sum()),losses=int(change.lt(0).sum()),
            delta=change.mean(),ci95=ci.tolist(),
            newly_retrieved_top25=int((~use.baseline_pool & use[name].gt(0)).sum()))
    summary['arms'] = arms
    (OUT/'report.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['rank','grade','both'])
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    if args.action in ('rank','both'):
        rank()
    if args.action in ('grade','both'):
        grade()
