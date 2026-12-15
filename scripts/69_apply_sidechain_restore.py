"""Restore independently supported candidates that moved down at the virtual-product stage."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import RDLogger, rdBase

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from casmi.analogue_neighborhood import search
from casmi.forward_spectrum import ADDUCTS, score_model
from casmi.fragment_swaps import inventory as build_inventory, propose
from casmi.rank_recovery import move_main_first, restore_supported


def lists(file):
    rows=pd.read_csv(file,dtype=str,keep_default_na=False)
    if list(rows)!=['molecule_id','smiles'] or rows.molecule_id.duplicated().any():
        raise ValueError('Invalid parent submission format')
    return rows.set_index('molecule_id').smiles.str.split(';')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('input','before','query','train','catalog','weights','output','audit'):
        parser.add_argument('--'+name,required=True,type=Path)
    inventory_input=parser.add_mutually_exclusive_group(required=True)
    inventory_input.add_argument('--inventory',type=Path)
    inventory_input.add_argument('--identity-exclusions',type=Path)
    parser.add_argument('--main-evidence',type=Path)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    anchor=lists(args.input)
    original=lists(args.before)
    query=pd.read_parquet(args.query,columns=['molecule_id','spectrum_id','adduct','precursor_mz',
                                               'ms2_mzs','ms2_normalized_intensities'])
    query['molecule_id']=query.molecule_id.astype(str)
    if set(anchor.index)!=set(original.index) or set(anchor.index)!=set(query.molecule_id):
        raise ValueError('Candidate stages do not describe the same measured spectra')
    main_leaders={}
    if args.main_evidence:
        stage=pd.read_parquet(args.main_evidence,columns=['molecule_id','smiles','main_rank'])
        main_leaders=stage.loc[stage.main_rank.eq(1)].groupby('molecule_id').smiles.agg(set).to_dict()
    if args.limit:
        query=query.loc[query.molecule_id.isin(anchor.index[:args.limit])]
    catalog=pd.read_parquet(args.catalog,columns=['identity_group','inchikey14','smiles','mono_mass'])
    if args.inventory:
        fragments=pd.read_parquet(args.inventory,columns=['smiles','tag','mass','count'])
        fit={'source':'existing index','side_chains':len(fragments)}
    else:
        withheld=json.loads(args.identity_exclusions.read_text(encoding='utf8'))
        if len(set(withheld))!=480:
            raise ValueError('The score-time reference index must use the tested partition')
        fragments,fit=build_inventory(catalog,set(withheld))
        fit['source']='competition reference inputs'
    bank_query=query.loc[query.adduct.isin(ADDUCTS.values())]
    if bank_query.empty:
        raise ValueError('No supported spectra for side-chain validation')
    hits, stats=search(args.train,catalog,bank_query,include_screen=True)
    candidates=propose(query,hits,catalog,fragments)
    leaders={}
    if not candidates.empty:
        values={mid:g.smiles.tolist() for mid,g in candidates.groupby('molecule_id',sort=False)}
        scored=score_model(values,query,args.weights,with_control=False)
        combined=candidates.merge(scored[['molecule_id','smiles','analogue']],on=['molecule_id','smiles'],
                                  validate='one_to_one')
        if len(combined)!=len(candidates):
            raise ValueError('Side-chain candidate failed the forward model')
        combined['priority']=combined.score+.20*combined.analogue
        combined=combined.sort_values(['priority','smiles'],ascending=[False,True])
        leaders=combined.drop_duplicates('molecule_id').set_index('molecule_id').smiles.to_dict()
    records,main_moves,sidechain_moves=[],0,0
    searched=set(query.molecule_id)
    for mid,prior in anchor.items():
        ranked, main_changed=move_main_first(prior,original[mid],main_leaders.get(mid) if mid in searched else None)
        sidechain_changed=False
        if not main_changed:
            ranked,sidechain_changed=restore_supported(prior,original[mid],leaders.get(mid))
        if (not main_changed and ranked[0]!=prior[0]) or not 0<len(ranked)<=25 or not all(ranked):
            raise ValueError('Side-chain placement failed the submission format or first-rank invariant')
        records.append((mid,';'.join(ranked)))
        main_moves+=int(main_changed)
        sidechain_moves+=int(sidechain_changed)
    temp=args.output.with_suffix('.sidechain_tmp')
    pd.DataFrame(records,columns=['molecule_id','smiles']).to_csv(temp,index=False)
    temp.replace(args.output)
    receipt=dict(molecules=len(anchor),searched=query.molecule_id.nunique(),inventory_size=len(fragments),
                 inventory=fit,
                 candidates=len(candidates),supported=len(leaders),changed=main_moves+sidechain_moves,
                 main_moves=main_moves,sidechain_moves=sidechain_moves,reference_search=stats,
                 rdkit=rdBase.rdkitVersion)
    args.audit.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    main()
