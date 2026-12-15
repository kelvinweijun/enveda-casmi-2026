"""Account for truncated lists and locate alternate sources of missed candidates."""
from importlib import import_module
import json
import pandas as pd
from rdkit import RDLogger

neural=import_module('175_neural_shortlist_replay')
replay=import_module('191_replay_iter17')
DATA=neural.DATA
OUT=DATA/'silver_dec14'/'recall'


def rank(keys, y):
    return keys.index(y)+1 if y in keys else 0


def main():
    RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True,parents=True)
    old=pd.read_csv(DATA/'silver_dec13/second_slot/matched_ranks.csv')
    pool=set(pd.read_parquet(DATA/'outside_pool/pool_meta.parquet',columns=['key']).key)
    rows=[]
    for name,g in old.groupby('source'):
        known=name in neural.KNOWN
        root=DATA/replay.FOLDERS[name]
        truth=pd.read_parquet(root/'truth.parquet')
        if known:
            panels=json.loads(next(root.glob('scorer_lists*')).read_bytes())
        for item in g.itertuples():
            mid,y=item.mid,item.identity
            assert truth.at[mid,'identity']==y
            keys=json.loads((neural.ASSETS/('predictions' if known else 'full')/(mid+'.json')).read_bytes())['keys']
            assert (y in keys)==bool(item.lotus)
            if known:
                c=panels[mid]['channels']
                new=list(dict.fromkeys(k for k in c['parent'] if k))
                assert new[:len(keys)]==keys
                alt={k:rank(v,y) for k,v in c.items()}
            else:
                new=keys
                base=neural.FP/('confirmation' if name=='confirmation' else '')
                df=pd.read_parquet(base/'scores'/(mid+'.parquet'))
                main=df[df.origin=='pool'].sort_values('fz',ascending=False)
                db=df[df.origin=='database'].copy()
                db['prior_score']=(db.fz-db.fz.mean())/(db.fz.std(ddof=0)+1e-9)+.15*db.prior
                alt={'main_rank':rank(main.key.tolist(),y),
                     'db_raw_key_rank':rank(db.sort_values('prior_score',ascending=False).inchikey14.tolist(),y),
                     'main_size':len(main),'db_size':len(db)}
            rows.append(dict(mid=mid,source=name,identity=y,old_len=len(keys),new_len=len(new),
                             old_rank=rank(keys,y),new_rank=rank(new,y),in_pool=y in pool,**alt))
        print(name,'done',flush=True)
    d=pd.DataFrame(rows)
    assert len(d)==d.identity.nunique()==369
    d.to_csv(OUT/'audit.csv',index=False)
    d['truncated']=d.old_rank.eq(0)&d.new_rank.gt(0)
    d['missed']=d.new_rank.eq(0)
    d['pool_miss']=d.missed&d.in_pool
    d['database_miss']=d.missed&~d.in_pool&d.db_raw_key_rank.gt(0)
    d['alternative']=d.missed&d[['library','documentation','parent']].gt(0).any(axis=1)
    print(d.groupby('source')[['truncated','missed','pool_miss','database_miss','alternative']].sum().to_string())
    print(d.loc[d.missed & d.main_rank.gt(0),'main_rank'].describe())
    print(d.loc[d.database_miss,'db_raw_key_rank'].describe())


if __name__=='__main__':
    main()
