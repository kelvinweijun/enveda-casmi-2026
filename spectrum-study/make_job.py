"""Build a private Kaggle job. It installs RDKit from a pinned wheel and uses mounted data."""
from pathlib import Path
import hashlib,json,base64,zlib,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
JOB=ROOT/'cache'/'frozen_job'
def build(owner):
    JOB.mkdir(parents=True,exist_ok=True)
    meta=dict(id=owner+'/casmi26-paired-spectrum-audit',title='CASMI26 Paired Spectrum Audit',
              language='python',kernel_type='script',code_file='paired.py',is_private=True,
              enable_gpu=True,enable_internet=True,
              dataset_sources=['ahmedberatozer/casmi26-iceberg','ahmedberatozer/casmi26-mist-msg-v1'],
              competition_sources=['enveda-CASMI26-molecule-id-mass-spectra'],kernel_sources=[])
    def pack(a):
        return base64.b64encode(zlib.compress(a.astype('<i4').tobytes(),9)).decode('ascii')
    payload={}
    for panel in 'AB':
        with np.load(ROOT/'cache'/f'{panel}.npz') as d:
            payload[panel]=(pack(d['qrow']),pack(d['donors']),hashlib.sha256(''.join(d['key']).encode()).hexdigest())
    (JOB/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    source=(ROOT/'paired_job.py').read_text(encoding='utf8')
    text=source.replace('PAYLOAD = None','PAYLOAD = '+repr(payload))
    compile(text,'paired.py','exec')
    (JOB/'paired.py').write_bytes(text.encode('utf8'))
    expected=json.loads((ROOT/'results'/'gpu_provenance.json').read_text())['job_sha256']
    if hashlib.sha256(text.encode('utf8')).hexdigest()!=expected:
        raise ValueError('Generated source differs from the completed version 2 job')

if __name__=='__main__':build(sys.argv[1])
