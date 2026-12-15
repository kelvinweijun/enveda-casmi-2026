"""Read the public annotation arrays already attached to the notebook."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd

api=import_module('108_extract_pubchem_annotations')
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analog_research/silver_dec14/availability'


def download(field):
    name='pool_'+field+'.npy'
    dest=OUT/name
    if dest.exists():
        return
    raw=api.extract.RangeArray(name,api.BASE,api.VERSION)
    assert raw.size==710701
    data=raw[0:raw.size]
    assert data.shape==(710701,) and np.isfinite(data).all()
    np.save(dest,data,allow_pickle=False)
    print(name,raw.dtype,int((data>0).sum()),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download,['n_vendors','n_depositors','lpmid','lsid','lotus_refs','lmesh','lpatent','lsynonyms']))
