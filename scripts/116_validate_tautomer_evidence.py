"""Test marginalizing over chemical representations against the exact single-form reranker."""
import json
import sys
from importlib import import_module
from pathlib import Path

import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.fingerprint_agreement import condition_predictions
from casmi.isomer_disagreement import donor_spectra, rank_tail
from casmi.scoring_identity import scored_rank
from casmi.tautomer_evidence import marginal_scores

blind = import_module('103_validate_isomer_disagreement')
paired = import_module('106_validate_reference_margins').paired
out = ROOT / 'analog_research/tautomer_evidence'


def main():
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, query, original, _, truth, baseline in blind.panels():
        projected = condition_predictions(query, blind.DATA / 'public_dec3/e112_code/model.pt')
        report[name] = {}
        ranks = pd.DataFrame({'parent': baseline})
        for arm, sources in [('observed', None), ('substitute', donor_spectra(query))]:
            single = rank_tail(original, projected, sources)
            alternate = rank_tail(original, projected, sources, candidate_scores=marginal_scores)
            changes = []
            ranks[arm + '_single'] = [scored_rank(single[m], truth[m]) for m in ranks.index]
            ranks[arm] = ranks[arm + '_single'].copy()
            for mid, order in alternate.items():
                if order != single[mid]:
                    if order[:1] != original[mid][:1] or sorted(order) != sorted(original[mid]):
                        raise ValueError('The alternative changed the first guess or candidate set')
                    changes.append(mid)
                    ranks.at[mid, arm] = scored_rank(order, truth[mid])
            report[name][arm] = dict(paired(ranks[arm + '_single'], ranks[arm]), changed=len(changes))
        ranks.to_parquet(out / (name + '_ranks.parquet'))
        print(name, {k: (r['changed'], r['wins'], r['losses'], round(r['delta'], 6)) for k, r in report[name].items()}, flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
