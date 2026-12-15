"""Compare one-edit proposals against frozen database and native pipeline candidate lists."""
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
from casmi.analogue_fusion import insert_proposals
from casmi.scoring_identity import connectivity, scored_rank

retrieval = import_module('122_validate_conjugate_retrieval')
paired = import_module('106_validate_reference_margins').paired
DATA = ROOT / 'analog_research'
OUT = DATA / 'analogue_fusion'
POLICIES = ('fourth', 'evidence', 'coverage')


def sources(native):
    if native:
        confirmed = pd.read_parquet(DATA / 'catalogue_engine_replay/confirmed.parquet')
        for name, directory in [('archive', DATA / 'archive_replay/scored'),
                                ('development', ROOT / 'anchor_control_results/shadow509'),
                                ('independent', ROOT / 'anchor_control_results/shadow509_independent')]:
            head = pd.read_csv(directory / 'shadow_anchor.csv', dtype=str).set_index('molecule_id').smiles
            evidence = pd.read_parquet(directory / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
            strength = evidence.groupby('molecule_id').library_max.max()
            truth = confirmed.loc[confirmed.panel.eq(name), 'answer']
            yield name, truth, {name + '/' + m: s.split(';') for m, s in head.items()}, {name + '/' + m: v for m, v in strength.items()}
        return
    catalogs = [('GNPS', 'external_structure_benchmark', 'full_pubchem/documented/rankings.json', 'observed_search'),
                ('MassBank', 'massbank_external_panel', 'pubchem_confirmation/rankings.json', 'observed_documented'),
                ('TargetMol', 'targetmol_holdout', 'diagnostic_fingerprints/TargetMol_rankings.json', 'observed')]
    for name, folder, path, arm in catalogs:
        truth = pd.read_parquet(DATA / folder / 'truth.parquet').normalized_smiles
        parent = json.loads((DATA / path).read_bytes())
        yield name, truth, {m: parent[m][arm] for m in truth.index}, {}


def support(guess, refs, hits, gen):
    evidence = []
    for key in refs:
        group = hits.loc[hits.key.eq(key)].sort_values('cosine', ascending=False)
        best = group.iloc[0]
        if any(guess in retrieval.products(best.smiles, edit) for edit, in gen.edit_paths(best.delta, .006, max_steps=1)):
            evidence.append((connectivity(best.smiles), float(best.cosine), set(group.loc[group.cosine.ge(.65), 'scan'])))
    return dict(references=len({k for k, _, _ in evidence}), cosine=max((s for _, s, _ in evidence), default=0.),
                acquisitions=len(set().union(*(scans for _, _, scans in evidence))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    where = DATA / ('conjugate_retrieval_native' if args.native else 'conjugate_retrieval')
    _, gen = retrieval.public_modules()
    generated = json.loads((where / 'rankings.json').read_bytes())
    hits = pd.read_parquet(where / 'hits.parquet')
    by_id = {k: v for k,v in hits.groupby('molecule_id')}
    for name, truth, anchors, strength in sources(args.native):
        table = pd.DataFrame(index=truth.index)
        edits = {p: [] for p in POLICIES}
        for mid, answer in truth.items():
            parent = anchors[mid]
            picks = generated[mid]['cosine']
            candidates = picks['guesses'][:3]
            aux = [support(s, picks['references'], by_id[mid], gen) for s in candidates]
            table.at[mid, 'parent'] = scored_rank(parent, answer)
            table.at[mid, 'generated'] = scored_rank(picks['guesses'], answer)
            for policy in POLICIES:
                ranked = insert_proposals(parent, candidates, aux, strength.get(mid, 0.), policy)
                if ranked[:2] != parent[:2] or len(ranked) > 25:
                    raise ValueError('Analogue insertion broke protected positions')
                if ranked != parent:
                    edits[policy].append(mid)
                    table.at[mid, policy] = scored_rank(ranked, answer)
                else:
                    table.at[mid, policy] = table.at[mid, 'parent']
        report = {p: dict(paired(table.parent, table[p]), changed=len(edits[p]),
                    recovered=int((table.parent.eq(0) & table[p].gt(0)).sum()),
                    dropped=int((table.parent.gt(0) & table[p].eq(0)).sum())) for p in POLICIES}
        report['generator_only_top25'] = int((table.parent.eq(0) & table.generated.gt(0)).sum())
        table.to_parquet(OUT / (name + '_ranks.parquet'))
        (OUT / (name + '_report.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
        print(name, {p: (round(report[p]['delta'], 5), report[p]['recovered'], report[p]['dropped'],
                     report[p]['wins'], report[p]['losses']) for p in POLICIES}, flush=True)


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(parents=True, exist_ok=True)
    main()
