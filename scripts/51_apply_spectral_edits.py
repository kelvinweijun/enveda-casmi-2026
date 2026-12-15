"""Apply mass-constrained, measured analogue edits to a team's ranked structure lists."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import RDLogger, rdBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.edit_placement import apply, apply_fused, evidence, fused_proposals
from casmi.spectral_edits import propose, targeted_search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('input', 'query', 'train', 'catalog', 'output', 'audit'):
        parser.add_argument('--' + arg, required=True, type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--lock', required=True, type=int)
    parser.add_argument('--boost', required=True, type=float)
    parser.add_argument('--tail', action='store_true')
    parser.add_argument('--forward-dir', type=Path)
    parser.add_argument('--confidence', type=Path)
    parser.add_argument('--screening-reference',action='store_true')
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    parent = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    columns = ['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
    if args.screening_reference:
        columns.append('collision_energy_ev')
    query = pd.read_parquet(args.query, columns=columns)
    query['molecule_id'] = query.molecule_id.astype(str)
    if not parent.molecule_id.is_unique or set(parent.molecule_id) != set(query.molecule_id):
        raise ValueError('Parent and spectrum IDs differ')
    if args.limit:
        query = query.loc[query.molecule_id.isin(parent.molecule_id.head(args.limit))]
    table = pd.read_parquet(args.catalog, columns=['identity_group', 'inchikey14', 'smiles', 'mono_mass'])
    hits = targeted_search(args.train,table,query,(),energy_strata=args.screening_reference,
                           include_screen=args.screening_reference)
    generated = propose(query, hits, table)
    results = dict(tuple(generated.groupby('molecule_id', sort=False)))
    if bool(args.forward_dir) != bool(args.confidence):
        raise ValueError('Both coefficients and calibrated confidence are required')
    fused = {}
    if args.forward_dir and len(generated):
        from casmi.forward_spectrum import score_model
        candidates = {mid:frame.smiles.tolist() for mid,frame in results.items()}
        scores = score_model(candidates,query,args.forward_dir,with_control=False)
        ranked = fused_proposals(generated,scores)
        fused = dict(tuple(ranked.groupby('molecule_id',sort=False)))
        calibration = json.loads(args.confidence.read_text())
    updated = parent.copy()
    changes, reordered, new_rows, early_rows = 0, 0, 0, 0
    for i, (mid, joined) in enumerate(parent[['molecule_id', 'smiles']].itertuples(index=False, name=None)):
        if mid not in results:
            continue
        original = joined.split(';')
        if args.forward_dir:
            answer, early = apply_fused(original,results[mid],fused[mid],calibration,args.lock,args.boost,args.tail)
            early_rows += early
        else:
            support, additions = evidence(original, results[mid])
            answer = apply(original, support, additions, args.lock, args.boost, args.tail)
        if not 0 < len(answer) <= 25 or not all(answer) or answer[:args.lock] != original[:args.lock]:
            raise ValueError(f'Invalid ranked list for {mid}')
        if answer != original:
            updated.at[i, 'smiles'] = ';'.join(answer)
            changes += 1
            reordered += bool(args.boost and len(answer) > args.lock and answer[args.lock] != original[args.lock])
            new_rows += bool(set(answer) - set(original))
    report = dict(molecules=parent.molecule_id.nunique(), searched=query.molecule_id.nunique(),
                  supported_queries=len(results), generated=len(generated), changed=changes,
                  reordered=reordered, with_additions=new_rows, early_additions=early_rows,
                  forward_models=bool(args.forward_dir), screening_reference=args.screening_reference,
                  rdkit=rdBase.rdkitVersion)
    tmp = args.output.with_suffix('.edit_tmp')
    updated.to_csv(tmp, index=False)
    tmp.replace(args.output)
    args.audit.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
