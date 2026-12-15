"""Learn two embedding functions for measured spectra and candidate structures."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .analogue_neighborhood import encode_spectra
from .energy_spectrum import POLARITY, SEED, conditions, formula_partners, observed_vectors, prepare_training
from .forward_spectrum import design, molecular_bits


class IsomerMatcher(nn.Module):
    def __init__(self, bins):
        super().__init__()
        self.spectrum_net = nn.Sequential(nn.Linear(bins+10,768),nn.LayerNorm(768),nn.SiLU(),nn.Dropout(.12),
                                          nn.Linear(768,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,256))
        self.structure_net = nn.Sequential(nn.Linear(2048,768),nn.LayerNorm(768),nn.SiLU(),nn.Dropout(.12),
                                            nn.Linear(768,384),nn.LayerNorm(384),nn.SiLU(),nn.Linear(384,256))

    def spectra(self, bins, context):
        if self.training:
            context = context.clone()
            instrument_mask=torch.rand(len(context),1,device=context.device)<.2
            context[:,6:]=context[:,6:].masked_fill(instrument_mask,0.)
        return F.normalize(self.spectrum_net(torch.cat((bins,context),dim=1)).float(),dim=1)

    def structures(self,bits):
        return F.normalize(self.structure_net(bits).float(),dim=1)


def batch_inputs(panel, indices, device):
    labels=panel.labels[indices]
    bits=torch.from_numpy(panel.structures[labels].toarray()).to(device)
    obs=torch.from_numpy(panel.observations[indices].toarray()).to(device)
    ctx=torch.from_numpy(panel.contexts[indices]).to(device)
    ids=torch.from_numpy(labels).to(device)
    weight=torch.from_numpy(panel.sample_weight[indices]).to(device)
    return bits,obs,ctx,ids,weight


def same_formula_gaps(network,panel,q,s,indices,partners,device):
    paired=partners[panel.labels[indices]]
    used=np.flatnonzero(paired>=0)
    if not len(used):
        return None
    bits=torch.from_numpy(panel.structures[paired[used]].toarray()).to(device)
    ix=torch.as_tensor(used,device=device)
    alternate=network.structures(bits)
    return (q[ix]*(s[ix]-alternate)).sum(dim=1)


def train_matcher(train_file,mapping,blocked,output,*,device='cuda',cap=460000,epochs=15):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    panel=prepare_training(train_file,mapping,blocked,cap,include_screen=True)
    formulas=[molecular_bits(s)[1] for s in panel.smiles]
    train_partners=formula_partners(panel.structures,formulas,panel.labels[panel.train])
    val_partners=formula_partners(panel.structures,formulas,panel.labels[panel.validation])
    n_pairs=int((train_partners[panel.labels[panel.train]]>=0).sum())
    n_valid=int((val_partners[panel.labels[panel.validation]]>=0).sum())
    if n_pairs < 100 or n_valid < 20:
        raise ValueError('Insufficient same-formula comparisons in the monitored split')
    print(f'{len(panel.train)} fit spectra, {n_pairs} same-formula training comparisons and {n_valid} validation comparisons',
          flush=True)
    model=IsomerMatcher(len(panel.bins)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.01)
    amp=device=='cuda'
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    history=[]
    best=-1.
    for epoch in range(epochs):
        model.train()
        order=rng.permutation(panel.train)
        for start in range(0,len(order),512):
            indices=order[start:start+512]
            bits,observed,ctx,keys,weight=batch_inputs(panel,indices,device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=amp):
                q,s=model.spectra(observed,ctx),model.structures(bits)
                pair=same_formula_gaps(model,panel,q,s,indices,train_partners,device)
            sim=24.*(q @ s.T)
            target=torch.arange(len(indices),device=device)
            duplicates=(keys[:,None]==keys[None,:]) & (target[:,None]!=target[None,:])
            sim=sim.masked_fill(duplicates,-1e4)
            loss=(.5*(F.cross_entropy(sim,target,reduction='none')+F.cross_entropy(sim.T,target,reduction='none'))*weight).mean()
            if pair is not None:
                loss += .6*F.softplus((.075-pair)*10).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        wins, count = 0, 0
        with torch.inference_mode():
            for start in range(0,len(panel.validation),512):
                indices=panel.validation[start:start+512]
                bits,observed,ctx,_,_=batch_inputs(panel,indices,device)
                q,s=model.spectra(observed,ctx),model.structures(bits)
                pair=same_formula_gaps(model,panel,q,s,indices,val_partners,device)
                if pair is not None:
                    wins+=int((pair>0).sum())
                    count+=len(pair)
        accuracy=wins/count
        history.append(accuracy)
        print(f'epoch {epoch+1:02d} held-out same-formula pair accuracy {accuracy:.4f}',flush=True)
        if accuracy>best:
            best=accuracy
            parameters={name:tensor.detach().cpu().half() for name,tensor in model.state_dict().items()}
            torch.save({'model':parameters,'bins':torch.from_numpy(panel.bins),'idf':torch.from_numpy(panel.idf)},
                       Path(output)/'isomer_matcher.pt')
        opt.param_groups[0]['lr']=.00014+.00076*(.5+.5*np.cos(np.pi*(epoch+1)/epochs))
    return dict(train_scans=len(panel.train),matched_training_scans=n_pairs,validation_pairs=n_valid,
                best_pair_accuracy=best,history=history,excluded_sources=list(panel.excluded_sources))


def score_model(candidates,query,checkpoint,*,device='cpu',with_control=True):
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
    bins,weights=saved['bins'].numpy(),saved['idf'].numpy()
    model=IsomerMatcher(len(bins)).to(device)
    model.load_state_dict(saved['model'])
    model.eval()
    spectra=query.loc[query.adduct.isin(POLARITY)].reset_index(drop=True)
    context,ce=conditions(spectra)
    negative=context[:,5]>0
    m=spectra.precursor_mz.to_numpy(np.float32)
    names=spectra.molecule_id.to_numpy()
    bank=encode_spectra(spectra[['ms2_mzs','ms2_normalized_intensities','precursor_mz']]
                        .itertuples(index=False,name=None))
    observed=observed_vectors(bank,bins,weights,negative)
    usable=observed.getnnz(axis=1)>=3
    positions=spectra.groupby('molecule_id',sort=False).indices
    result=[]
    with torch.inference_mode():
        fingerprint=model.spectra(torch.from_numpy(observed.toarray()).to(device),torch.from_numpy(context).to(device))
        for mid,smiles in candidates.items():
            ix=np.asarray(positions.get(mid,[]),dtype=np.int64)
            ix=ix[usable[ix]]
            left=model.structures(torch.from_numpy(design(smiles).toarray()).to(device))
            real=np.zeros(len(smiles))
            control=np.zeros(len(smiles))
            if len(ix):
                known=fingerprint[ix].mean(dim=0)
                real=(left @ known).cpu().numpy()
                if with_control:
                    donors=[]
                    for j in ix:
                        other=np.flatnonzero(usable & (names!=mid) & (negative==negative[j]))
                        if len(other):
                            relative=np.abs(m[other]-m[j])+.15*np.abs(ce[other]-ce[j])
                            donors.append(other[np.argmin(relative)])
                    if donors:
                        control=(left @ fingerprint[donors].mean(dim=0)).cpu().numpy()
            for j,text in enumerate(smiles):
                result.append((mid,j+1,text,molecular_bits(text)[1],bool(len(ix)),float(real[j]),float(control[j])))
    return pd.DataFrame(result,columns=['molecule_id','rank','smiles','formula','eligible','analogue','control'])
