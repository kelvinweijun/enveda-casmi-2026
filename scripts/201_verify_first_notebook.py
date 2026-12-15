"""Replay the packaged fusion and isomer cells on CPU and verify every first swap."""
import hashlib
import json
import os
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analog_research/silver_dec13'
OUT=DATA/'first_place'
SOURCE=OUT/'native'


def main(matched=False,majority=False):
    out=DATA/'first_533' if matched else OUT
    notebook='kaggle_first_isomer_533' if matched else 'kaggle_iter17_first_isomer'
    if majority:
        matched=True
        out=DATA/'majority_533'
        notebook='kaggle_majority_first_533'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
    import torch
    torch.set_num_threads(4)
    raw=(ROOT/notebook/'notebook.ipynb').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    assert digest==json.loads((out/'packaged_replay.json').read_bytes())['entry_sha256']
    nb=json.loads(raw)
    work=out/'integrated'
    work.mkdir(exist_ok=True)
    prior=DATA/'iter17_cpu/native_first'
    (work/'submission.csv').write_bytes((prior/'submission_pre_neon17.csv').read_bytes())
    table=json.loads((SOURCE/'inventory.json').read_bytes())
    old={key:{} for key in ('v10','v9','cp','v11')}
    for mid,item in table.items():
        if not item['eligible']:
            continue
        r=json.loads((SOURCE/(mid+'.json')).read_bytes())
        for key in old:
            old[key][mid]=dict(zip(r['smiles'],r['scores'][key]))
    ns={'__name__':'first_check','_local_work':work}
    fusion=''.join(nb['cells'][-3]['source']).split('def _run_neon17_cell39(')[0]
    fusion=fusion.replace('weights_only=False','weights_only=True').replace("Path('/kaggle/working')",'_local_work')
    exec(compile(fusion,'fusion','exec'),ns)
    run=ns['run_neon17_e160_12arch_fdb_fusion']
    code=next((DATA/'model_code').rglob('fpnet6.py')).parent.parent
    audit=run(work,work/'submission.csv',old,prior/'query.parquet',assets_root=DATA/'neon',models_dir_override=DATA/'neon',
              device='cpu',lib_shield_override={mid:r['library'] for mid,r in table.items()},
              w_log=ns['NEON17_W_LOG'],casmi_code_override=code,
              fp_bits_override=DATA.parent/'outside_pool/fp_bits.npy',v2_pool_override=work)
    signals=ns['_pair_signal']
    assert audit['all_eight_self_ok'] and audit['w_log']==(.31 if matched else .87) and len(signals)==audit['n_jn4_full4']==59
    current=pd.read_csv(work/'submission.csv',dtype=str).set_index('molecule_id').smiles
    cell=''.join(nb['cells'][-2]['source']).split('try:\n    _isowork=')[0]
    exec(compile(cell,'isomers','exec'),ns)
    checks={}
    for name in ('archive','development','independent'):
        rows=[(mid,current.get(mid,';'.join(r['smiles']))) for mid,r in table.items() if r['panel']==name]
        path=work/'submission.csv'
        pd.DataFrame(rows,columns=['molecule_id','smiles']).to_csv(path,index=False)
        lotus=DATA/'lotus_structure_genus.parquet'
        ns['apply_genus'](work,lotus)
        before=pd.read_csv(path,dtype=str)
        info=ns['first_isomer'](work,lotus,signals)
        after=pd.read_csv(path,dtype=str)
        assert before.molecule_id.equals(after.molecule_id)
        changed=before.smiles.ne(after.smiles)
        if majority:
            truth=pd.read_csv(DATA/'first_risk/swaps.csv')
            expected=set(truth.loc[truth.panel.eq(name)&truth.scale.eq(.31)&truth.majority,'mid'])
        elif matched:
            truth=pd.read_csv(DATA/'parent_comparison/ranks.csv')
            expected=set(truth.loc[truth.panel.eq(name)&truth.direct_changed,'mid'])
        else:
            truth=pd.read_csv(SOURCE/(name+'_ranks.csv'))
            expected=set(truth.loc[truth.promote,'mid'])
        assert set(before.loc[changed,'molecule_id'])==expected
        for a,b in zip(before.smiles[changed],after.smiles[changed]):
            seq=a.split(';')
            assert b.split(';')==[seq[1],seq[0],*seq[2:]]
        checks[name]=info
        print(name,info,flush=True)
    (work/'verified.json').write_text(json.dumps(dict(sha256=digest,panels=checks),indent=2))


if __name__=='__main__':
    import sys
    main('--matched' in sys.argv,'--majority' in sys.argv)
