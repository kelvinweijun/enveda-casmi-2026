"""Fetch only the public prior rows corresponding to the frozen GNPS and MassBank windows."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd

api=import_module('108_extract_pubchem_annotations')
DATA=Path(__file__).resolve().parents[1]/'analog_research'
OUT=DATA/'outside_pool/priors'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cuts={}
    for name,prefix in [('full_pubchem/external_annotations','ext_'),('pubchem_confirmation/annotations','mb_')]:
        manifest=json.loads((DATA/name/'alignment.json').read_bytes())
        if manifest['annotation_version']!=api.VERSION or manifest['source_version']!=api.extract.VERSION:
            raise ValueError('Prior and structure versions differ')
        for mid,(lo,hi,_,_) in manifest['windows'].items():
            if mid.startswith(prefix):
                cuts[mid]=(DATA/name/(mid+'.parquet'),lo,hi)
    if len(cuts)!=104:
        raise ValueError('Expected both external panels')
    missing=[mid for mid in cuts if not (OUT/(mid+'.parquet')).exists()]
    if not missing:
        return
    arrays={k:api.extract.RangeArray('pc_'+k+'.npy',api.BASE,api.VERSION) for k in ('src_mask','np','lotus_refs')}
    synonyms=np.load(DATA.parent/'tools/_cov_arm/pop/pc_lsynonyms.npy',mmap_mode='r')
    if any(a.size!=len(synonyms) for a in arrays.values()):
        raise ValueError('Unaligned public prior inventories')
    def load(mid):
        path,lo,hi=cuts[mid]
        table=pd.read_parquet(path)
        if len(table)!=hi-lo:
            raise ValueError('Window length changed')
        for k,a in arrays.items():
            table[k]=a[lo:hi]
        table['syn']=synonyms[lo:hi].astype(float)
        target=OUT/(mid+'.parquet')
        tmp=target.with_suffix('.partial')
        table.to_parquet(tmp,index=False)
        tmp.replace(target)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,_ in enumerate(pool.map(load,sorted(missing)),1):
            if i%20==0 or i==len(missing):
                print(i,'of',len(missing),'additional prior windows',flush=True)


if __name__=='__main__':
    main()
