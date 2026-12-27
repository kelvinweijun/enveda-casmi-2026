"""Stream official MassSpecGym v1.5 files in order. Retain only relevant test records."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,requests,time,gzip
from pathlib import Path

CACHE=Path(__file__).resolve().parent/'cache'
REV='018a9542378725cf5620423f930608730c36dd8c'
BASE='https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/'+REV+'/data/'
TABLE=('MassSpecGym1.5.tsv',261197365,'50cfdd1d22f79543c59555f9ce43c6893bd788a19a42b21fb4e2e3a54673c06a')
POOL=('molecules/MassSpecGym1.5_retrieval_candidates_formula.json',370306399,
      '454636d2346aebb3cd87edc2efc3fa1bf91eb8e0219edff5880f02aa537ac954')

def chunk(url,i,j,total):
    buf=bytearray()
    for retry in range(16):
        start=i+len(buf)
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{j}'},stream=True,timeout=(15,55)) as r:
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{j}/{total}':
                    raise ValueError('Bad content range')
                for block in r.iter_content(32768):buf.extend(block)
            if len(buf)==j-i+1:return bytes(buf)
        except Exception as exc:
            print('Retry',start,type(exc).__name__,flush=True)
            time.sleep(min(8,1+retry))
    raise IOError(f'Range unavailable at {i}')

def stream(spec):
    name,size,expected=spec
    step=3*1024**2
    count=(size+step-1)//step
    h=hashlib.sha256()
    with ThreadPoolExecutor(max_workers=4) as pool:
        get=lambda k:pool.submit(chunk,BASE+name,k*step,min((k+1)*step,size)-1,size)
        todo={k:get(k) for k in range(4)}
        for k in range(count):
            block=todo.pop(k).result()
            if k+4<count:todo[k+4]=get(k+4)
            h.update(block)
            if k%10==0:print(name,k+1,'/',count,flush=True)
            yield block
    if h.hexdigest()!=expected:raise ValueError('Source digest mismatch')
    print(name,'digest verified',flush=True)

def queries():
    path=CACHE/'test.tsv.gz'
    if not path.exists():
        tmp=path.with_suffix('.partial')
        with gzip.open(tmp,'wb') as h:
            last=b''
            for block in stream(TABLE):
                *rows,last=(last+block).split(b'\n')
                for row in rows:
                    cells=row.rstrip(b'\r').split(b'\t')
                    if len(cells)==14 and cells[12]==b'test' and cells[9]==b'[M+H]+':h.write(row+b'\n')
            cells=last.rstrip(b'\r').split(b'\t')
            if len(cells)==14 and cells[12]==b'test' and cells[9]==b'[M+H]+':h.write(last+b'\n')
        tmp.replace(path)
    with gzip.open(path,'rt') as h:
        keys={line.split('\t')[3] for line in h}
    print('test smiles',len(keys),flush=True)
    assert keys
    return keys

def candidates(keys):
    path=CACHE/'test_pool.json.gz'
    dec=json.JSONDecoder()
    keep={}
    buf=''
    for b in stream(POOL):
        buf+=b.decode('ascii')
        pos=0
        while True:
            while pos<len(buf) and buf[pos] in ' \n\r\t,{':pos+=1
            try:
                key,j=dec.raw_decode(buf,pos)
                while j<len(buf) and buf[j] in ' :\n\r\t':j+=1
                v,end=dec.raw_decode(buf,j)
            except json.JSONDecodeError:break
            if key in keys:keep[key]=v
            pos=end
        buf=buf[pos:]
    assert buf.strip()=='}' and keep
    print('candidate lists',len(keep),'of',len(keys),flush=True)
    with gzip.open(path,'wt') as h:json.dump(keep,h)

if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    candidates(queries())
