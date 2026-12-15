"""Add just the first-isomer rule to the measured 0.533 parent and verify both ancestors."""
from importlib import import_module
from pathlib import Path
import json
import hashlib

builder=import_module('196_build_scaled_isomers')
ROOT=builder.ROOT
DATA=builder.DATA


def build():
    nb,meta=builder.verified('kaggle_iter17_first_isomer','first_place')
    ref,previous=builder.verified('kaggle_iter17_isomer','isomer')
    receipt=json.loads((DATA/'isomer/scoring/status.json').read_bytes())
    assert str(receipt['submissions']['59786600']['score'])=='0.533'
    for key in ('dataset_sources','competition_sources','model_sources','kernel_sources'):
        assert meta[key]==previous[key]
    def code(book):
        return [''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
    assert code(nb)[:-3]==code(ref)[:-3] and code(nb)[-1]==code(ref)[-1]
    token='NEON17_W_LOG = 0.87  # Calibrated on 91 external lists'
    src=code(nb)[-3]
    assert src.count(token)==1
    src=src.replace(token,'NEON17_W_LOG = 0.31')
    # Only a signal cache and the final first-pair decision differ from 59786600.
    a=src.index('        if (work_dir==Path(')
    b=src.index('        reordered = [top25[i] for i in order]',a)
    assert (src[:a]+src[b:]).removeprefix('_pair_signal={}\n')==code(ref)[-3]
    assert code(nb)[-2].split('def first_isomer(')[0].strip()==code(ref)[-2].split('try:\n    _isowork=')[0].strip()
    compile(src,'fusion','exec')
    nb['cells'][-3]['source']=src.splitlines(True)
    nb['cells'][-4]['source']=ref['cells'][-4]['source']+[
        '\n\nThe measured 0.533 parent retains its 0.31 fusion weight. One additional decision permits a weak-library runner-up with the same formula to win when the 12-model score and LOTUS genus count both favor it.']
    meta.update(id='varianceofx/casmi26-first-isomer-533',title='CASMI26 First Isomer 533')
    raw=json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert meta['is_private'] and not meta['enable_internet'] and len(raw)<1048576
    dest=ROOT/'kaggle_first_isomer_533'
    dest.mkdir(exist_ok=True)
    (dest/'notebook.ipynb').write_bytes(raw)
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    out=DATA/'first_533'
    out.mkdir(exist_ok=True)
    entry=dict(entry_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),parent=59786600)
    (out/'packaged_replay.json').write_text(json.dumps(entry,indent=2))
    print(entry,flush=True)


if __name__=='__main__':
    build()
