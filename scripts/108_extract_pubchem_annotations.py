"""Fetch aligned PubChem publication counts using only the frozen precursor windows."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
extract = import_module('104_extract_pubchem_windows')
WINDOWS = extract.WORK/'external'
OUT = extract.WORK/'external_annotations'
BASE = 'https://www.kaggle.com/api/v1/datasets/download/dmitriigluzdov/casmi26-pubchem-popularity-prior/'
VERSION = '/datasets/12284543/21320784/'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows',type=Path,default=WINDOWS)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    RDLogger.DisableLog('rdApp.*')
    manifest = json.loads((args.windows/'source.json').read_bytes())
    index = extract.RemoteIndex()
    names = ('pc_ik14.npy','pc_lsid.npy','pc_lpmid.npy')
    keys,substances,papers = arrays = [extract.RangeArray(n,BASE,VERSION) for n in names]
    if not all(x.size==index.mass.size for x in arrays):
        raise ValueError('Different PubChem candidate and annotation inventories')

    def retrieve(item):
        mid,mass = item
        pool = pd.read_parquet(args.windows/(mid+'.parquet'))
        tol = max(.004,mass*15e-6)
        lo,hi = index.bounds(mass-tol,mass+tol)
        if len(pool)!=hi-lo or not np.array_equal(pool.mass.to_numpy(),index.mass[lo:hi]):
            raise ValueError(f'Mass annotations have moved for {mid}')
        tag = keys[lo:hi].astype(str)
        hits = total = 0
        if len(pool):
            for i in np.unique(np.linspace(0,len(pool)-1,min(7,len(pool))).astype(int)):
                mol = Chem.MolFromSmiles(pool.smiles.iat[i])
                if mol is not None and tag[i]:
                    hits += Chem.MolToInchiKey(mol)[:14] == tag[i]
                    total += 1
        values = pd.DataFrame({'inchikey14':tag,'lsid':substances[lo:hi],'lpmid':papers[lo:hi]})
        target = args.out/(mid+'.parquet')
        temporary = target.with_suffix('.partial')
        values.to_parquet(temporary,index=False)
        temporary.replace(target)
        return mid,(int(lo),int(hi),int(hits),int(total))

    with ThreadPoolExecutor(max_workers=5) as workers:
        bounds = {}
        for mid,summary in workers.map(retrieve,sorted(manifest['masses'].items())):
            bounds[mid] = summary
            if len(bounds)%20==0:
                print(len(bounds),'windows checked',flush=True)
    hits,total = np.asarray(list(bounds.values()))[:,2:].sum(axis=0)
    if total < 10 or hits/total < .9:
        raise ValueError(f'Structure alignment failed ({hits}/{total} sampled rows matched)')
    (args.out/'alignment.json').write_text(json.dumps({'annotation_version':VERSION,'source_version':manifest['version'],
         'samples':int(total),'matching':int(hits),'windows':bounds},indent=2)+'\n',encoding='utf8')
    print(len(bounds),'windows;',hits,'of',total,'sampled structure identities match',flush=True)


if __name__=='__main__':
    main()
