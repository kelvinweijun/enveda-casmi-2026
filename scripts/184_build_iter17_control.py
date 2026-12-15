"""Reproduce Cosmorin's public Iter17 as a controlled addition to our exact parent."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'analog_research/silver_dec13'
PARENT = ROOT / 'kaggle_sanpier531_final'
OUT = ROOT / 'kaggle_iter17_control'
SHA = '205b3a94ddf7088b3a5b726b8ae65658cf7ba6eeb9b43c770ef748f51cb4a2ae'


def build():
    raw = next(PARENT.glob('*.ipynb')).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '266918c6cc6284dadb3c9c4c7dc36ff913508ca76e2efc615a132f3aef06d5e9'
    nb = json.loads(raw)
    meta = json.loads((PARENT/'kernel-metadata.json').read_bytes())
    def code(d):
        return [''.join(x['source']) for x in d['cells'] if x['cell_type']=='code']
    for name in ['rank1','rank2','rank3']:
        public = json.loads(next((DATA/name).glob('*.ipynb')).read_bytes())
        src = next(s for s in code(public) if hashlib.sha256(s.encode()).hexdigest()==SHA)
    assert code(nb)[:-1] + [src,code(nb)[-1]] == code(public)
    ref = json.loads((DATA/'rank3/kernel-metadata.json').read_bytes())
    meta['dataset_sources'].append('cosmorin/casmi26-neon-3neural-scorers')
    for field in ['dataset_sources','kernel_sources','competition_sources','model_sources']:
        assert sorted(meta[field]) == sorted(ref[field])
    meta.update(id='varianceofx/casmi26-iter17-control',title='CASMI26 Iter17 Control',
                code_file='notebook.ipynb',is_private=True,enable_internet=False,enable_gpu=True)
    nb['cells'].insert(-1,dict(cell_type='markdown',metadata={},source=[
        '## Iter17 control\nAdapted from [Cosmorin](https://www.kaggle.com/code/'+ref['id']+
        '). Uses the original fusion and checkpoint tests with a separate preview audit.']))
    needle = '        print("[neon17_cell39] commit dry run:"'
    assert src.count(needle)==1
    audited = src.replace(needle,'        _P("/kaggle/working/iter17_preview.json").write_text(_j.dumps(_aud, default=str))\n'+needle)
    compile(audited,'iter17','exec')
    nb['cells'].insert(-1,dict(cell_type='code',metadata={},execution_count=None,outputs=[],
                               source=audited.splitlines(True)))
    raw = json.dumps(nb,ensure_ascii=False,separators=(',',':')).encode()
    assert len(raw) < 1048576
    OUT.mkdir(exist_ok=True)
    (OUT/'notebook.ipynb').write_bytes(raw)
    (OUT/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    path = DATA/'control'
    path.mkdir(exist_ok=True)
    audit = dict(entry_sha256=hashlib.sha256(raw).hexdigest(),fusion_sha256=SHA,
                 bytes=len(raw),same_code_before_audit=True,source=ref['id'])
    (path/'packaged_replay.json').write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=='__main__':
    build()
