"""Estimate whether to promote rank two. Group the original and extra MassBank lists together."""
from importlib import import_module
import json
import numpy as np
import pandas as pd
from rdkit import RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

study=import_module('195_test_iter17_transfer')
from casmi.iter17_agreement import family_features
DATA=study.val.replay.SOURCE


def features():
    panels=study.inventory()
    t=pd.read_parquet(DATA/'lotus_structure_genus.parquet').dropna(subset=['genus'])
    t=t.loc[~t.genus.str.lower().isin(['unknown','unclassified','uncultured'])]
    links=t.groupby('ik14').genus.agg(frozenset).to_dict()
    expected=pd.read_csv(DATA/'scaled_isomers/mixed.csv').set_index('mid')
    records={}
    queries={}
    for name,group in panels.items():
        d=study.val.replay.DATA/study.val.replay.FOLDERS[name]
        queries.update(study.mass.observed(pd.read_parquet(d/'queries.parquet')))
        for mid,(record,keys) in group.items():
            orders,forms,masses,ik=study.permutations(record,'fused')
            records[mid]=(name,record,orders['scaled'],forms,masses,ik,keys)
    cohort=[(mid,[ik[i] for i in order[:8]],0) for mid,(_,_,order,_,_,ik,_) in records.items()]
    local={k:links.get(k,()) for _,keys,_ in cohort for k in keys}
    outputs=[]
    for (mid,top,_),votes in zip(cohort,study.bio.study.votes(cohort,local)):
        name,r,order,form,mass,keys,_=records[mid]
        degree=[len(local[k]) for k in top]
        adjusted=study.bio.guarded(top,[form[i] for i in order[:8]],degree,votes,'genus')
        j=adjusted[1]
        a,b=order[0],order[j]
        f=family_features(r['scores'],r['signal'])
        z=f[b]-f[a]
        scans=queries.get(mid,[])
        delta=0.
        if len(scans):
            median=np.median(scans)
            ppm=np.abs((mass[[a,b]]/median-1)*1.e6+1.5)
            delta=np.clip(ppm[0]-ppm[1],-10.,10.)
        outputs.append(dict(mid=mid,source=name,domain='MassBank' if name=='confirmation' else name,
            before=int(expected.at[mid,'combined']),signal=z[0],fp=z[1],graph=z[2],frag=z[3],old=z[4],
            consensus=z[5],vote=z[6],prior=np.log1p(b)-np.log1p(a),isomer=int(form[a]==form[b]),
            ppm=delta,degree=np.log1p(degree[j])-np.log1p(degree[0]),genus=np.log1p(votes[j])-np.log1p(votes[0])))
    return pd.DataFrame(outputs)


def main():
    RDLogger.DisableLog('rdApp.*')
    path=DATA/'first_place'
    path.mkdir(exist_ok=True)
    df=features()
    assert df.mid.nunique()==len(df)==369
    # Exclude the pre-simulation rank. It is unavailable after the full public pipeline.
    columns=['signal','fp','graph','frag','old','consensus','vote']
    reports={}
    for mode,cols in [('neural',columns),('joint',columns+['isomer','ppm','degree','genus'])]:
        for domain in df.domain.unique():
            train=df.loc[df.domain.ne(domain)&df.before.isin([1,2])]
            test=df.loc[df.domain.eq(domain)]
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            clf.fit(train[cols],train.before.eq(2))
            df.loc[test.index,mode]=clf.predict_proba(test[cols])[:,1]
        for tau in (.5,.75):
            edit=df[mode].gt(tau)
            result=df.before.where(~(edit & df.before.isin([1,2])),3-df.before)
            report=dict(study.val.paired(df.before,result),edits=int(edit.sum()))
            report['sources']={name:study.val.paired(g.before,result.loc[g.index]) for name,g in df.groupby('domain')}
            reports[mode+str(tau)]=report
            print(mode,tau,report['edits'],report['wins'],report['losses'],round(report['delta'],5),
                  {d:(v['wins'],v['losses']) for d,v in report['sources'].items()})
    # Transparent structural confirmation without fitted weights. No cross-formula jumps.
    for tag,edit in [('isomer_pair',df.isomer.eq(1)&df.degree.gt(0)&df.signal.gt(0)),
                     ('joint_isomer',df.isomer.eq(1)&df.degree.gt(0)&df.signal.gt(0)&df.joint.gt(.75))]:
        result=df.before.where(~(edit & df.before.isin([1,2])),3-df.before)
        report=dict(study.val.paired(df.before,result),edits=int(edit.sum()))
        report['sources']={name:study.val.paired(g.before,result.loc[g.index]) for name,g in df.groupby('domain')}
        reports[tag]=report
        print(tag,report['edits'],report['wins'],report['losses'],round(report['delta'],5),
              {d:(v['wins'],v['losses']) for d,v in report['sources'].items()})
    df.to_csv(path/'votes.csv',index=False)
    (path/'report.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':
    main()
