"""Compare matched spectral encoders on true isomers in the original competition shortlists."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.compact_spectral import score_model
from casmi.forward_spectrum import molecular_bits
from casmi.fragment_differences import encode_spectra

catalog = import_module('86_validate_mass_catalog')
replay = catalog.replay


def main():
    torch.set_num_threads(2)
    RDLogger.DisableLog('rdApp.*')
    out = ROOT/'analog_research/fragment_difference_replay'
    out.mkdir(exist_ok=True)
    weights = ROOT/'analog_research/fragment_difference_fit'
    report = {}
    for name, folder, query, guesses in catalog.panels():
        matched, source = replay.find_matches(folder, query, guesses)
        frames = []
        for model in ('peaks_losses','with_differences'):
            rows = score_model(guesses, query, weights/f'{model}.npz', encoder=encode_spectra)
            rows['formula'] = rows.smiles.map(lambda s:molecular_bits(s)[1])
            rows['correct'] = [int(r.rank) in matched[r.molecule_id] for r in rows.itertuples()]
            rows['model'] = model
            frames.append(rows)
        both = pd.concat(frames, ignore_index=True)
        both.to_parquet(out/f'{name}_scores.parquet',index=False)
        results = {}
        for model, rows in both.groupby('model',sort=False):
            results[model] = {}
            contests = []
            for mid, group in rows.loc[rows.eligible].groupby('molecule_id', sort=False):
                correct = group.loc[group.correct]
                if correct.empty:
                    continue
                leader = correct.iloc[0]
                rivals = group.loc[~group.correct & group.formula.eq(leader.formula)]
                if not rivals.empty:
                    contests.append([mid,len(rivals),float((rivals.analogue < leader.analogue).mean()),
                                     float((rivals.control < leader.control).mean())])
            pairs = pd.DataFrame(contests,columns=['molecule_id','rivals','real','substituted'])
            pairs.to_csv(out/f'{name}_{model}_isomers.csv',index=False)
            results[model]['same_formula'] = {'molecules':len(pairs),'pairs':int(pairs.rivals.sum()),
                                               'molecule_mean_accuracy':float(pairs.real.mean()),
                                               'substituted':float(pairs.substituted.mean())}
            for channel in ('analogue','control'):
                for lock in (0,1):
                    ranks, perf = replay.evaluate(rows, matched, source, lock, .075, channel)
                    results[model][f'{channel}_rank{lock+1}'] = perf
        first, second = [pd.read_csv(out/f'{name}_{model}_isomers.csv').set_index('molecule_id')
                         for model in ('peaks_losses','with_differences')]
        if not first.index.equals(second.index):
            common = first.index.intersection(second.index)
        else:
            common = first.index
        delta = (second.real.loc[common]-first.real.loc[common]).to_numpy()
        rng = np.random.default_rng(726)
        if len(delta):
            bounds = np.quantile(rng.choice(delta,(4000,len(delta))).mean(axis=1),[.025,.975]).tolist()
            results['paired']={'common_molecules':len(delta),'accuracy_delta':float(delta.mean()),'interval':bounds}
        report[name] = results
        print(name, {m:(v['same_formula'],round(v['analogue_rank1']['delta'],6),round(v['analogue_rank2']['delta'],6))
                     for m,v in results.items() if m!='paired'}, flush=True)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
