"""Test whether learned edit-site preferences complement forward spectral scores."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
bench = import_module('45_validate_analogue_neighbors')
RESEARCH = ROOT / 'analog_research'


def predicted_ranks(frame, labels, score):
    order = frame.sort_values(['molecule_id',score,'smiles'],ascending=[True,False,True])
    order = order.dropna(subset=['key']).drop_duplicates(['molecule_id','key'])
    order['position'] = order.groupby('molecule_id').cumcount()+1
    truth = order.molecule_id.map(labels)
    wins = order.loc[order.key.eq(truth) & (order.position<=25)].set_index('molecule_id').position
    return wins.reindex(labels.index,fill_value=0).astype('int64')


def panel(name):
    prospective = name == 'prospective'
    prefix = 'prospective' if prospective else 'incumbent'
    f = pd.read_parquet(RESEARCH/'forward_edits'/f'{name}_scores.parquet')
    energy = pd.read_parquet(RESEARCH/'energy_edits'/f'{name}_scores.parquet',
                             columns=['molecule_id','smiles','analogue','control'])
    energy = energy.rename(columns={'analogue':'conditioned_similarity','control':'conditioned_control'})
    s = pd.read_parquet(RESEARCH/'site_prior'/f'{prefix}_proposals.parquet',
                        columns=['molecule_id','smiles','chemical_score'])
    p = pd.read_parquet(RESEARCH/'localization'/f'{prefix}_proposals.parquet',
                        columns=['molecule_id','smiles','site_score'])
    combined = f.merge(s,on=['molecule_id','smiles'],validate='one_to_one')
    combined = combined.merge(p,on=['molecule_id','smiles'],validate='one_to_one')
    combined = combined.merge(energy,on=['molecule_id','smiles'],validate='one_to_one')
    if len({len(combined),len(f),len(s),len(p),len(energy)})!=1:
        raise ValueError('The same precursor edit proposals must be ranked by each method')
    expected = pd.read_csv(RESEARCH/'forward_edits'/f'{name}_ranks.csv').set_index('molecule_id')
    if not prospective:
        truth = pd.read_csv(bench.OUT/'evaluation_labels.csv').set_index('molecule_id').metric_identity
    else:
        independent = import_module('49_challenge_spectral_edits')
        catalog = pd.read_parquet(bench.CATALOG,columns=['identity_group','inchikey14','scorer_key','smiles','libs','mono_mass'])
        excluded = set(pd.read_csv(bench.OUT/'evaluation_labels.csv').identity_group)
        _, labels = independent.make_queries(catalog,excluded)
        truth = labels.set_index('molecule_id').truth
    combined['baseline'] = combined.score + .2*combined.analogue
    combined['site'] = combined.baseline + .028 * np.tanh(combined.chemical_score)
    combined['fragment'] = combined.baseline + .10 * combined.site_score
    combined['both'] = combined.site + .10 * combined.site_score
    combined['conditioned'] = combined.score + .20 * combined.conditioned_similarity
    combined['mean_forward'] = .5 * (combined.baseline + combined.conditioned)
    combined['mean_control'] = combined.score + .10 * (combined.control + combined.conditioned_control)
    paired = expected[['source']].copy()
    for mode in ('baseline','site','fragment','both','conditioned','mean_forward','mean_control'):
        paired[mode] = predicted_ranks(combined,truth,mode)
    if not paired.baseline.sort_index().equals(expected.real_blend.sort_index()):
        raise ValueError('Forward candidate ranks do not match the reference run')
    return paired


def main():
    output = RESEARCH/'edit_evidence'
    output.mkdir(exist_ok=True)
    for name in ('archive_and_shadow','prospective'):
        rows = panel(name)
        by_source = {}
        for src, subset in rows.groupby('source'):
            by_source[src] = {m:bench.validation.summarize(subset.baseline,subset[m],subset.baseline.ne(subset[m]))
                              for m in ('site','fragment','both','conditioned','mean_forward','mean_control')}
        rows.to_csv(output/f'{name}_ranks.csv')
        (output/f'{name}_report.json').write_text(json.dumps(by_source,indent=2)+'\n')
        print(name, {src:{m:round(d['delta'],5) for m,d in report.items()} for src,report in by_source.items()}, flush=True)


if __name__ == '__main__':
    main()
