"""Compare native timsTOF mass-matched and same-formula fragment models on identical held-out molecules."""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from casmi.diagnostic_fingerprints import corroborated_head, load_models, predict
from casmi.fingerprint_agreement import condition_predictions, structure_bits
from casmi.isomer_disagreement import donor_spectra, formula, rank_tail
from casmi.pubchem_spectral_search import score_matrix
from casmi.scoring_identity import connectivity, scored_rank

DATA = ROOT / 'analog_research'
OUT = DATA / 'native_fingerprints'
paired = import_module('106_validate_reference_margins').paired


def combined_scores(smiles, projections):
    pretrained, native = projections
    bits = [structure_bits(s) for s in smiles]
    neural = score_matrix(bits, pretrained)
    empirical = score_matrix(bits, native)
    valid = np.isfinite(neural) & np.isfinite(empirical)
    result = np.full(len(bits), -np.inf)
    if valid.any():
        x, y = neural[valid], empirical[valid]
        x = (x - x.mean()) / max(.5, x.std())
        y = (y - y.mean()) / max(1.e-7, y.std())
        result[valid] = (2. * x + y) / 3.
    return result


def formula_ranks(order, answer, predictions):
    wanted = formula(answer)
    candidates, seen = [], set()
    for s in order[:12]:
        key = connectivity(s) if wanted and formula(s) == wanted else None
        if key and key not in seen:
            seen.add(key)
            candidates.append(s)
    if len(candidates) < 2 or connectivity(answer) not in seen:
        return None
    bits = [structure_bits(s) for s in candidates]
    scores = {'parent': scored_rank(candidates, answer)}
    for method, spectrum in predictions.items():
        values = score_matrix(bits, spectrum)
        ranked = [candidates[i] for i in np.argsort(-values, kind='stable')]
        scores[method] = scored_rank(ranked, answer)
    return scores


def main():
    full_model = load_models(OUT)
    matched_model = load_models(OUT / 'formula')
    report = {}
    for name, query, anchor, protected, truth, _ in import_module('103_validate_isomer_disagreement').panels():
        acquired = query.loc[query.instrument_type.fillna('').str.contains('tims', case=False)].copy()
        if acquired.empty:
            continue
        base = condition_predictions(query, DATA / 'public_dec3/e112_code/model.pt')
        native = predict(acquired, full_model)
        matched = predict(acquired, matched_model)
        donors = donor_spectra(acquired)
        observed = rank_tail(anchor, base)
        initial = pd.Series({m: scored_rank(observed[m], s) for m, s in truth.items()})
        table = pd.DataFrame({'e112_tail': initial})
        results = {}
        for arm, predictions, identities in [('mass', native, {m: m for m in native}),
                                            ('formula', matched, {m: m for m in matched}),
                                            ('substitute', matched, donors)]:
            both = {m: (base[m], predictions[source]) for m, source in identities.items() if m in base and source in predictions}
            mixed = rank_tail({m: anchor[m] for m in both}, both, candidate_scores=combined_scores)
            tail_rank = initial.copy()
            head_rank = initial.copy()
            moves = 0
            for mid, (neural, empirical) in both.items():
                tail_rank.at[mid] = scored_rank(mixed[mid], truth[mid])
                if mid not in protected:
                    head = corroborated_head(observed[mid], neural, empirical)
                    moves += head[0] != observed[mid][0]
                    head_rank.at[mid] = scored_rank(head, truth[mid])
            results[arm + '_tail'] = paired(initial, tail_rank)
            results[arm + '_head'] = dict(paired(initial, head_rank), first_changed=moves)
            table[arm + '_tail'] = tail_rank
            table[arm + '_head'] = head_rank
        detail = {}
        for mid in sorted(set(base) & set(native) & set(matched) & set(donors)):
            if donors[mid] not in matched:
                continue
            ranks = formula_ranks(anchor[mid], truth[mid], dict(neural=base[mid], mass=native[mid],
                                 formula=matched[mid], substitute=matched[donors[mid]]))
            if ranks:
                detail[mid] = ranks
        conditional = pd.DataFrame.from_dict(detail, orient='index')
        if len(conditional):
            results['conditional_formula_vs_mass'] = paired(conditional.mass, conditional.formula)
            results['conditional_formula_vs_substitute'] = paired(conditional.substitute, conditional.formula)
            conditional.to_parquet(OUT / (name + '_conditional.parquet'))
        table.to_parquet(OUT / (name + '_paired.parquet'))
        report[name] = results
        print(name, {k: (round(v['delta'], 5), v['wins'], v['losses']) for k, v in results.items()}, flush=True)
    (OUT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)
    main()
