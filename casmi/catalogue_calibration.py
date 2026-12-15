"""A regularized residual for ranking mass-compatible structures on a per-molecule basis."""
import numpy as np
import pandas as pd


def design(frame):
    group=frame.groupby('molecule_id',sort=False)
    signals={}
    for name in ('ridge','forward','direct','fine'):
        if name not in frame:
            signals[name]=np.zeros(len(frame))
            continue
        spread=group[name].transform('std').clip(lower=.045)
        signals[name]=((frame[name]-group[name].transform('mean'))/spread).fillna(0.).clip(-3.,3.)
    spectral=np.column_stack([signals[name] for name in ('ridge','forward','direct','fine')])
    measured=frame.reference.to_numpy()
    signals.update(agreement=spectral.min(axis=1),reference=np.minimum(measured,6.)/2.,
                   repeat=np.maximum(measured-3.,0.)/2.,literature=frame.literature.clip(upper=2.),
                   catalogue=(frame.prior-frame.literature).clip(-.5,3.),
                   edits=frame.edit_evidence.clip(0,1)*2.,
                   error=frame.error.clip(0,4), measured_agreement=np.minimum(measured,3.)/3.*spectral.mean(axis=1))
    return pd.DataFrame(signals,index=frame.index)


def adjustments(frame, config):
    matrix=design(frame)
    if list(matrix) != config.get('columns') or len(config['coefficients'])!=matrix.shape[1]:
        raise ValueError('Scoring features do not match the fitted catalogue ranker')
    return matrix.to_numpy() @ np.asarray(config['coefficients'],float)


def fit_residual(ordered, positive, *, strength=.08):
    from scipy.optimize import minimize
    from scipy.special import expit
    ordered=ordered.reset_index(drop=True)
    x=design(ordered)
    matrix=x.to_numpy()
    baseline=ordered.evidence.to_numpy()
    y=np.asarray(positive,dtype=bool)
    rng=np.random.default_rng(261203)
    examples,offsets,weights=[],[],[]
    for indices in ordered.groupby('molecule_id',sort=False).indices.values():
        pos=indices[y[indices]]
        neg=indices[~y[indices]]
        if len(pos)==0 or len(neg)==0:
            continue
        top=neg[:32]
        if len(neg)>32:
            top=np.r_[top,rng.choice(neg[32:],min(12,len(neg)-32),replace=False)]
        # Each molecule contributes equally, including molecules with several equivalent SMILES.
        diff=(matrix[pos,None,:]-matrix[top][None,:,:]).reshape(-1,matrix.shape[1])
        examples.append(diff)
        offsets.append((baseline[pos,None]-baseline[top][None,:]).ravel())
        weights.append(np.full(len(diff),1./len(diff)))
    if not examples:
        raise ValueError('No positive structures with hard negatives in the fitting panels')
    pairs,offset,weight=np.vstack(examples),np.concatenate(offsets),np.concatenate(weights)
    weight/=weight.sum()
    def objective(coef):
        margin=offset+pairs@coef
        loss=weight@np.logaddexp(0.,-margin)+.5*strength*np.dot(coef,coef)
        gradient=-(pairs.T@(weight*expit(-margin)))+strength*coef
        return loss,gradient
    fitted=minimize(objective,np.zeros(matrix.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-2.5,2.5)]*matrix.shape[1])
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError('Pairwise fit failed: '+str(fitted.message))
    return {'columns':list(x),'coefficients':fitted.x.tolist(),'molecules':len(examples),
            'pairs':len(weight),'strength':strength}
