"""Extract measured precursor windows from a fixed public PubChem release, without labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from casmi.catalogue_evidence import molecule_masses
from casmi.pubchem_windows import MountedIndex, candidates

BASE = 'https://www.kaggle.com/api/v1/datasets/download/ahmedberatozer/casmi26-pubchem-tier/'
VERSION = '/datasets/12151798/19916385/'
WORK = ROOT/'analog_research/full_pubchem'
SPECTRA = ROOT/'analog_research/external_structure_benchmark/queries.parquet'


class RangeArray:
    """Verify every HTTP range against the public immutable array version and header."""
    def __init__(self, name, base=BASE, version=VERSION):
        self.name = name
        self.version = version
        self.local = threading.local()
        self.url = base+name
        header,response = self.fetch(0,256)
        self.url = response.url
        stream = io.BytesIO(header)
        if np.lib.format.read_magic(stream) != (1,0):
            raise ValueError('Expected a NumPy v1 array')
        shape,fortran,self.dtype = np.lib.format.read_array_header_1_0(stream)
        if len(shape) != 1 or fortran or self.dtype.hasobject:
            raise ValueError('Expected a flat numeric PubChem array')
        self.size, self.start = shape[0],stream.tell()
        if self.size*self.dtype.itemsize+self.start != self.total_bytes:
            raise ValueError('PubChem object size differs from its NumPy header')

    def fetch(self, start, stop):
        if not hasattr(self.local,'client'):
            self.local.client = requests.Session()
        for attempt in range(4):
            try:
                r = self.local.client.get(self.url,headers={'Range':f'bytes={start}-{stop-1}',
                    'Accept-Encoding':'identity'},timeout=(12,45),stream=True)
                with r:
                    r.raise_for_status()
                    target = urlsplit(r.url)
                    if target.hostname != 'storage.googleapis.com' or not target.path.endswith(self.version+self.name):
                        raise ValueError('PubChem array release or object path changed')
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                    if r.status_code != 206 or not match or tuple(map(int,match.groups()[:2])) != (start,stop-1):
                        raise ValueError('Server did not return the requested byte range')
                    self.total_bytes = int(match[3])
                    payload = r.content
                    if len(payload) != stop-start:
                        raise ValueError('Incomplete PubChem byte range')
                    return payload,r
            except (requests.RequestException,ValueError) as exc:
                if attempt == 3:
                    raise RuntimeError(f'Could not verify {self.name} bytes {start}–{stop-1} ({type(exc).__name__})') from None
                time.sleep(2**attempt)

    def __getitem__(self, span):
        a,b = span.start,span.stop
        if not 0 <= a <= b <= self.size:
            raise IndexError('PubChem array range is outside the release')
        if a == b:
            return np.empty(0,dtype=self.dtype)
        payload,_ = self.fetch(self.start+a*self.dtype.itemsize,self.start+b*self.dtype.itemsize)
        return np.frombuffer(payload,self.dtype)


class RemoteIndex:
    def __init__(self):
        self.mass,self.offset,self.smiles = [RangeArray(p) for p in ('pc_mass.npy','pc_off.npy','pc_smiles.npy')]
        if self.offset.size != self.mass.size+1 or self.offset.dtype != '<i8' or self.mass.dtype != '<f8' or self.smiles.dtype != 'u1':
            raise ValueError('Unexpected PubChem array layout')

    @lru_cache(maxsize=768)
    def page(self,number):
        start = 8192*number
        return self.mass[start:min(self.mass.size,start+8192)]

    def insertion(self,target,side):
        left,right = 0,(self.mass.size+8191)//8192
        while left < right:
            page = (left+right)//2
            block = self.page(page)
            if block[-1] < target or (side == 'right' and block[-1] == target):
                left = page+1
            else:
                right = page
        if left*8192 >= self.mass.size:
            return self.mass.size
        return left*8192 + int(np.searchsorted(self.page(left),target,side=side))

    def bounds(self,lower,upper):
        return self.insertion(lower,'left'),self.insertion(upper,'right')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--queries',type=Path,default=SPECTRA)
    cli.add_argument('--out',type=Path,default=WORK/'external')
    cli.add_argument('--mounted',type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    query = pd.read_parquet(args.queries,columns=['molecule_id','adduct','precursor_mz','ionization_mode'])
    targets = molecule_masses(query)
    if set(targets) != set(query.molecule_id):
        raise ValueError('Could not derive all neutral masses')
    manifest = {'version':VERSION,'queries_sha256':hashlib.sha256(args.queries.read_bytes()).hexdigest(),
                'absolute_tolerance':.004,'ppm_tolerance':15,'masses':targets}
    stamp = args.out/'source.json'
    if stamp.exists() and json.loads(stamp.read_bytes()) != manifest:
        raise ValueError('Output directory contains a different query set or PubChem release')
    stamp.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    index = MountedIndex(args.mounted) if args.mounted else RemoteIndex()

    def extract(item):
        mid,mass = item
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',mid):
            raise ValueError('Molecule identifier cannot name a window file')
        path = args.out/(mid+'.parquet')
        if path.exists():
            import pyarrow.parquet as pq
            return mid,pq.ParquetFile(path).metadata.num_rows
        rows = candidates(index,mass)
        temp = path.with_suffix('.partial')
        rows.to_parquet(temp,index=False)
        temp.replace(path)
        return mid,len(rows)

    with ThreadPoolExecutor(max_workers=5) as pool:
        counts = {}
        for number,(mid,count) in enumerate(pool.map(extract,sorted(targets.items())),1):
            counts[mid] = count
            if number%10 == 0 or number == len(targets):
                print(number,'of',len(targets),'windows;',sum(counts.values()),'records',flush=True)
    (args.out/'window_sizes.json').write_text(json.dumps(counts,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    main()
