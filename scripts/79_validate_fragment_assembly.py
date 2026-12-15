"""Benchmark fragment assembly without using the parent candidate lists to propose structures."""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.chemistry import neutral_mass
from casmi.fragment_assembly import FragmentBank
from casmi.fragment_evidence import SUPPORTED_ADDUCTS
from casmi.scoring_identity import scored_rank

replay = import_module('68_validate_isomer_ranker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=replay.PANELS, default='independent')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    out = ROOT / 'analog_research/fragment_assembly'
    out.mkdir(exist_ok=True)
    path, query, _ = replay.read_panel(args.panel)
    benchmark = pd.read_csv(path / 'shadow_query_ranks.csv').set_index('molecule_id')
    truth = replay.indexed.resolve_smiles(replay.bench.TRAIN, query)
    bank = FragmentBank(pd.read_parquet(ROOT / 'analog_research/sidechain/side_chains.parquet'))
    scans = query.loc[query.adduct.isin(SUPPORTED_ADDUCTS)].reset_index(drop=True)
    scans['target'] = neutral_mass(scans.precursor_mz.to_numpy(), scans.adduct.to_numpy())
    scan_rows = list(scans.itertuples(index=False))
    ids = scans.molecule_id.to_numpy()
    adduct = scans.adduct.to_numpy()
    masses = scans.precursor_mz.to_numpy()
    instruments = scans.instrument_type.to_numpy()
    real, wrong, sizes, proposals = {}, {}, {}, []
    for mid, ix in scans.groupby('molecule_id').indices.items():
        target = float(scans.target.iloc[ix].median())
        controls = []
        for i in ix:
            options = np.flatnonzero((ids != mid) & (adduct == adduct[i]))
            if len(options):
                distance = np.abs(masses[options] - masses[i]) + 5. * (instruments[options] != instruments[i])
                controls.append(scan_rows[options[np.argmin(distance)]])
        hypotheses = bank.proposals([scan_rows[i] for i in ix], target)
        placebo = bank.proposals(controls, target)
        sizes[mid] = len(hypotheses)
        real[mid] = scored_rank([s for s, _, _ in hypotheses[:25]], truth[mid])
        wrong[mid] = scored_rank([s for s, _, _ in placebo[:25]], truth[mid])
        proposals.extend((mid, *row) for row in hypotheses)
        if len(real) % 30 == 0:
            print(f'Scored {len(real)} measured molecules', flush=True)
    results = benchmark[['source', 'anchor_rank']].copy()
    results['real'] = pd.Series(real).reindex(results.index, fill_value=0)
    results['placebo'] = pd.Series(wrong).reindex(results.index, fill_value=0)
    results['candidates'] = pd.Series(sizes).reindex(results.index, fill_value=0)
    report = {}
    for source, group in [('all', results), *results.groupby('source')]:
        score = replay.bench.validation.summarize(group.placebo, group.real, group.placebo.ne(group.real))
        score.update(top25_real=int(group.real.gt(0).sum()), top25_control=int(group.placebo.gt(0).sum()),
                     top1_real=int(group.real.eq(1).sum()), proposed=int(group.candidates.gt(0).sum()))
        report[source] = score
    results.to_csv(out / f'{args.panel}_ranks.csv')
    pd.DataFrame(proposals, columns=['molecule_id', 'smiles', 'score', 'observed_fragments']).to_parquet(
        out / f'{args.panel}_proposals.parquet', index=False)
    (out / f'{args.panel}_report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
