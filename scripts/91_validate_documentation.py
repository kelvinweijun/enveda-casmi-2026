"""Test public literature and organism counts against the team's fixed scored shortlists."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.catalogue_evidence import raw_key
from casmi.forward_spectrum import molecular_bits
from casmi.scoring_identity import scored_rank

catalog = import_module('86_validate_mass_catalog')
build = import_module('90_build_catalogue_submission')


def promote(group, slot, channel):
    """Promote documented same-formula isomers only with independent spectral support."""
    order = group.sort_values('rank').reset_index(drop=True)
    current = order.iloc[slot-1]
    others = order.iloc[slot:8]
    if not current.formula:
        return order.smiles.tolist()
    columns = [f'{name}_{channel}' for name in ('ridge','forward','direct')]
    delta = others[columns].sub(current[columns], axis='columns')
    documentation = others.prior-current.prior
    eligible = (others.formula.eq(current.formula) & (documentation >= 1.) & delta.gt(0.).all(axis=1)
                & delta.ge(.055).sum(axis=1).ge(2))
    if not eligible.any():
        return order.smiles.tolist()
    score = documentation.clip(upper=3.) + 3.*delta.mean(axis=1)
    choice = score.loc[eligible].idxmax()
    guesses = order.smiles.tolist()
    guesses.insert(slot-1,guesses.pop(choice))
    return guesses


def main():
    RDLogger.DisableLog('rdApp.*')
    research = ROOT/'analog_research'
    out = research/'documentation_replay'
    out.mkdir(exist_ok=True)
    counts = pd.read_parquet(research/'pubchemlite_reference/pubchemlite_popularity.parquet').set_index('key')
    literature = (.21*np.log1p(counts.pubmed_count.clip(0,3000))+.03*np.log1p(counts.patent_count.clip(0,1000))
                  +.09*np.log1p(counts.anno_type_count.clip(0,11)))
    coco = build.coconut_counts(research/'mass_catalog/coconut_csv-12-2026.zip')
    report = {}
    for name, folder, query, anchor in catalog.panels():
        truth = catalog.replay.indexed.resolve_smiles(catalog.replay.bench.TRAIN, query)
        baseline = pd.read_csv(folder/'shadow_query_ranks.csv').set_index('molecule_id')
        scores = pd.read_parquet(research/'mass_catalog'/f'{name}_model_scores.parquet')
        base = pd.DataFrame([(mid,pos,s) for mid,guesses in anchor.items() for pos,s in enumerate(guesses,1)],
                            columns=['molecule_id','rank','smiles'])
        base['formula'] = base.smiles.map(lambda s:molecular_bits(s)[1])
        base['key'] = base.smiles.map(raw_key)
        base['prior'] = base.key.map(literature).fillna(0.) + base.key.map(coco).fillna(0.)
        base = base.join(scores, on=['molecule_id','smiles'], validate='many_to_one')
        groups = dict(tuple(base.groupby('molecule_id', sort=False)))
        original = pd.Series({m:scored_rank(v, truth[m]) for m,v in anchor.items()})
        if not original.eq(baseline.anchor_rank).all():
            raise ValueError('Scorer or baseline mismatch on '+name)
        rec = pd.DataFrame({'source':baseline.source,'original':original})
        results = {}
        for slot in (1,2):
            for channel in ('analogue','control'):
                new = {mid:promote(g, slot, channel) for mid,g in groups.items()}
                ranks, perf = catalog.measure(anchor, baseline.anchor_rank, new, truth)
                arm = f'{channel}_rank{slot}'
                rec[arm] = ranks
                results[arm] = perf
        rec.to_csv(out/f'{name}_ranks.csv')
        report[name] = results
        print(name,{k:(v['changed'],v['wins'],v['losses'],round(v['delta'],6)) for k,v in results.items()},flush=True)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
