"""Predict product ions and neutral losses conditional on collision energy and ion polarity."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F

from .analogue_neighborhood import BIN_WIDTH, BLOCK, DIM, HELD_SOURCES, encode_spectra, index_spectra, normalize
from .forward_spectrum import ADDUCTS, design, molecular_bits


CONDITIONS = ['adduct', 'precursor_mz', 'collision_energy_ev', 'instrument_type']
POLARITY = {adduct: i for i, adduct in enumerate(ADDUCTS.values())}
SEED = 261127


@dataclass
class TrainingPanel:
    structures: sparse.csr_matrix
    smiles: pd.Series
    observations: sparse.csr_matrix
    labels: np.ndarray
    contexts: np.ndarray
    precursor: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    bins: np.ndarray
    idf: np.ndarray
    sample_weight: np.ndarray
    excluded_sources: tuple[str, ...]


def conditions(table):
    energy = []
    for raw in table.collision_energy_ev:
        values = np.asarray(raw, dtype=float).reshape(-1)
        values = values[np.isfinite(values) & (values > 0) & (values <= 200)]
        energy.append((np.median(values), np.ptp(values), 1.) if len(values) else (0., 0., 0.))
    ev, width, known = np.array(energy, np.float32).reshape(-1, 3).T
    precursor = table.precursor_mz.to_numpy(dtype=np.float32).clip(20, 2000)
    negative = table.adduct.eq(ADDUCTS['neg']).to_numpy()
    instrument = table.instrument_type.fillna('').str.lower()
    tims = instrument.str.contains('tims', regex=False).to_numpy()
    tof = instrument.str.contains('tof|impact|maxis', regex=True).to_numpy()
    orbitrap = instrument.str.contains('orbitrap|qft|itft', regex=True).to_numpy()
    trap = instrument.str.contains('trap|lc-esi-it', regex=True).to_numpy() & ~orbitrap
    factors = np.column_stack((np.log(precursor / 300), (ev / 45).clip(0, 4),
                               (ev / np.sqrt(precursor / 200) / 45).clip(0, 4), width / 45, known,
                               negative, tof, orbitrap, trap, tims)).astype(np.float32)
    return factors, ev


def pick_scans(train, mapping, blocked, cap, include_screen=False):
    links = mapping[['inchikey14', 'identity_group']].drop_duplicates().set_index('inchikey14').identity_group
    if not links.index.is_unique:
        raise ValueError('The training alias table gives a raw key multiple labels')
    parts, offset = [], 0
    fields = ['inchikey14', 'ingest_lib', 'num_peaks'] + CONDITIONS
    held_sources = ('enveda-np-examples',) if include_screen else HELD_SOURCES
    held = pa.array(held_sources)
    for batch in pq.ParquetFile(train).iter_batches(columns=fields, batch_size=32768, use_threads=False):
        mask = pc.and_(pc.is_in(batch['adduct'], value_set=pa.array(list(POLARITY))),
                       pc.invert(pc.is_in(batch['ingest_lib'], value_set=held)))
        mask = pc.and_(mask, pc.greater_equal(batch['num_peaks'], 4))
        sub = batch.filter(mask).to_pandas()
        if not sub.empty:
            sub.index = offset + pc.indices_nonzero(mask).to_numpy()
            sub['identity_group'] = sub.inchikey14.map(links)
            sub = sub.dropna(subset=['identity_group', 'precursor_mz'])
            sub['identity_group'] = sub.identity_group.astype('int64')
            parts.append(sub.loc[~sub.identity_group.isin(blocked) & sub.precursor_mz.between(20, 2000)])
        offset += len(batch)
    pool = pd.concat(parts)
    _, energy = conditions(pool)
    pool['energy_group'] = np.digitize(energy, [1, 16, 30, 46, 66])
    pool['quality'] = -(pool.num_peaks - 45).abs()
    keep = pool.groupby(['identity_group', 'adduct', 'energy_group'], observed=True).quality.idxmax()
    out = pool.loc[keep]
    if len(out) > cap:
        out = out.sample(n=cap, random_state=SEED)
    return out.sort_index()


def select_bins(bank, negative):
    counts = [np.bincount(bank[mask].indices, minlength=DIM) for mask in (~negative, negative)]
    bins = []
    for start in (0, 2 * BLOCK):
        stop = start + BLOCK
        support = set()
        for occurrence in counts:
            eligible = np.flatnonzero(occurrence[start:stop] >= 8) + start
            support.update(eligible[np.argsort(-occurrence[eligible], kind='stable')[:1344]])
        bins.extend(sorted(support))
    bins = np.asarray(bins, dtype=np.int32)
    if len(bins) < 32:
        raise ValueError('The training set has too few populated spectrum bins')
    weights = np.stack([np.sqrt(np.clip(np.log((int(mask.sum()) + 1) / (df[bins] + 1)), 1., 8.))
                        for mask, df in zip((~negative, negative), counts)]).astype(np.float32)
    return bins, weights


def observed_vectors(bank, bins, weights, negative):
    pos, neg = (np.flatnonzero(mask) for mask in (~negative, negative))
    subset = bank[:, bins]
    processed = sparse.vstack([normalize(subset[ix], weights[i]) for i, ix in enumerate((pos, neg))], format='csr')
    return processed[np.argsort(np.concatenate((pos, neg)))]


class EnergyModel(nn.Module):
    def __init__(self, bins, width=1024):
        super().__init__()
        self.register_buffer('centers', torch.as_tensor((bins % BLOCK + .5) * BIN_WIDTH, dtype=torch.float32))
        self.stem = nn.Sequential(nn.Linear(2058, width), nn.LayerNorm(width), nn.SiLU())
        self.residual = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width),
                                      nn.SiLU(), nn.Dropout(.15), nn.Linear(width, width))
        self.out = nn.Linear(width, len(bins))

    def forward(self, bits, context, precursor):
        if self.training:
            # Shared acquisition dropout reduces dependence on instrument labels from a single library.
            context = context.clone()
            drop = torch.rand(len(context), 1, device=context.device) < .20
            context[:, 6:] = context[:, 6:].masked_fill(drop, 0.)
        hidden = self.stem(torch.cat((bits, context), dim=1))
        logits = self.out(hidden + self.residual(hidden)).float()
        allowed = self.centers[None, :] < precursor[:, None] - 1.5
        power = F.softplus(logits - 4.) * allowed
        return F.normalize(power, dim=1), logits


def tensors(indices, x, y, labels, contexts, precursors, device):
    return (torch.from_numpy(x[labels[indices]].toarray()).to(device),
            torch.from_numpy(y[indices].toarray()).to(device),
            torch.from_numpy(contexts[indices]).to(device),
            torch.from_numpy(precursors[indices]).to(device),
            torch.from_numpy(labels[indices]).to(device))


def spectral_loss(pred, logits, observed, context, precursor, labels, weight):
    matched = (pred * observed).sum(dim=1)
    present = observed > 0
    positive = -(F.logsigmoid(logits) * present).sum(dim=1) / present.sum(dim=1).clamp(min=1)
    negative = -(F.logsigmoid(-logits) * ~present).mean(dim=1)
    opponents = ((context[:, None, 5] == context[None, :, 5])
                 & (labels[:, None] != labels[None, :])
                 & ((precursor[:, None] - precursor[None, :]).abs() < 40.))
    alternative = (pred @ observed.T).masked_fill(~opponents, -1.).amax(dim=0)
    margin = F.relu(.065 + alternative - matched)
    return ((1. - matched + .055 * positive + .10 * negative + .17 * margin) * weight).mean()


def formula_partners(structure_x, formulas, allowed):
    """Find the nearest distinct fingerprint candidate with the identical molecular formula."""
    partners = np.full(len(formulas), -1, dtype=np.int64)
    formula_table = pd.Series(formulas).iloc[np.unique(allowed)].dropna()
    formula_table = formula_table.loc[formula_table.ne('')]
    for _, family in formula_table.groupby(formula_table,sort=False):
        if len(family)<2:
            continue
        ix = family.index.to_numpy()
        x = structure_x[ix]
        hits = (x @ x.T).toarray()
        counts = x.getnnz(axis=1)
        similarity = hits / np.maximum(counts[:,None]+counts[None,:]-hits,1.)
        np.fill_diagonal(similarity,-1.)
        # Identical fingerprints provide no structure-conditioned training gradient.
        similarity[similarity>=1.0]=-1.
        best = similarity.argmax(axis=1)
        valid = similarity[np.arange(len(ix)),best]>=0.
        partners[ix[valid]]=ix[best[valid]]
    return partners


def paired_comparison(model, predicted, observed, context, precursor, labels, partners, structure_x, device):
    counterpart = partners[labels]
    selected = np.flatnonzero(counterpart>=0)
    if not len(selected):
        return None
    other_bits = torch.from_numpy(structure_x[counterpart[selected]].toarray()).to(device)
    idx = torch.as_tensor(selected,device=device)
    with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda' and model.training):
        other, _ = model(other_bits,context[idx],precursor[idx])
    difference = ((predicted[idx]-other)*observed[idx]).sum(dim=1)
    return difference


def prepare_training(train_file, mapping, blocked, cap, include_screen, *, encoder=encode_spectra, select=select_bins):
    rng = np.random.default_rng(SEED)
    scans = pick_scans(train_file,mapping,blocked,cap,include_screen=include_screen)
    if scans.identity_group.isin(blocked).any():
        raise RuntimeError('A held-out identity entered the energy-model bank')
    held_sources = ('enveda-np-examples',) if include_screen else HELD_SOURCES
    if scans.ingest_lib.isin(held_sources).any():
        raise RuntimeError('A held-out source entered the energy-model bank')
    structures = mapping.drop_duplicates('identity_group').set_index('identity_group')[['smiles', 'scaffold_group']]
    groups, labels = np.unique(scans.identity_group, return_inverse=True)
    smiles=structures.smiles.loc[groups]
    structure_x = design(smiles)
    scaffold = structures.scaffold_group.loc[groups].to_numpy()
    contexts, _ = conditions(scans)
    negative = contexts[:, 5] > 0
    precursor = scans.precursor_mz.to_numpy(np.float32)
    validation = np.isin(scaffold, rng.choice(np.unique(scaffold), size=max(1, len(np.unique(scaffold)) // 28),
                                               replace=False))[labels]
    bank = index_spectra(train_file, scans, encoder=encoder)
    bins, weights = select(bank[~validation], negative[~validation])
    y = observed_vectors(bank, bins, weights, negative)
    del bank
    usable = (y.getnnz(axis=1) >= 3) & (structure_x.getnnz(axis=1)[labels] > 0)
    train_ix = np.flatnonzero(usable & ~validation)
    valid_ix = np.flatnonzero(usable & validation)
    if min(len(train_ix),len(valid_ix)) < 32:
        raise ValueError('Both training and scaffold validation require usable spectra')
    frequency = np.bincount(labels[train_ix], minlength=len(groups))
    sample_weight = (np.maximum(frequency[labels], 1.) ** -.45).astype(np.float32)
    sample_weight *= np.where(negative, 1.3, 1.).astype(np.float32)
    sample_weight /= sample_weight[train_ix].mean()
    return TrainingPanel(structure_x,smiles,y,labels,contexts,precursor,train_ix,valid_ix,bins,weights,sample_weight,held_sources)


def train(train_file, mapping, blocked, output, *, device='cuda', cap=330000, epochs=18, hard_isomers=False):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    panel=prepare_training(train_file,mapping,blocked,cap,hard_isomers)
    structure_x,y,labels=panel.structures,panel.observations,panel.labels
    contexts,precursor=panel.contexts,panel.precursor
    train_ix,valid_ix=panel.train,panel.validation
    bins,weights,sample_weight=panel.bins,panel.idf,panel.sample_weight
    negative_train = negative_val = None
    if hard_isomers:
        formulas = [molecular_bits(s)[1] for s in panel.smiles]
        negative_train = formula_partners(structure_x,formulas,labels[train_ix])
        negative_val = formula_partners(structure_x,formulas,labels[valid_ix])
        matched = int((negative_train[labels[train_ix]]>=0).sum())
        matched_validation = int((negative_val[labels[valid_ix]]>=0).sum())
        if matched < 100 or matched_validation < 20:
            raise ValueError('Insufficient scaffold-disjoint same-formula negatives')
        print(f'Same-formula opponents for {matched} training scans and {matched_validation} internal validation scans',
              flush=True)
    print(f'{len(train_ix)} training scans and {len(valid_ix)} internal scaffold-validation scans', flush=True)
    model = EnergyModel(bins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.012)
    mixed = device == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=mixed)
    history, pair_history, best = [], [], -1.
    output = Path(output)
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_ix)
        for start in range(0, len(order), 512):
            ix = order[start:start + 512]
            bits, obs, ctx, mz, label = tensors(ix, structure_x, y, labels, contexts, precursor, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=mixed):
                pred, logits = model(bits, ctx, mz)
            loss = spectral_loss(pred, logits, obs, ctx, mz, label, torch.from_numpy(sample_weight[ix]).to(device))
            if hard_isomers and epoch>=3:
                preference=paired_comparison(model,pred,obs,ctx,mz,labels[ix],negative_train,structure_x,device)
                if preference is not None:
                    loss += .07*F.softplus((.04-preference)/.075).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        quality, pair_wins, pair_total = 0., 0, 0
        with torch.inference_mode():
            for start in range(0, len(valid_ix), 512):
                ix = valid_ix[start:start + 512]
                bits, obs, ctx, mz, _ = tensors(ix, structure_x, y, labels, contexts, precursor, device)
                pred, _ = model(bits, ctx, mz)
                quality += float((pred * obs).sum())
                if hard_isomers:
                    delta = paired_comparison(model,pred,obs,ctx,mz,labels[ix],negative_val,structure_x,device)
                    if delta is not None:
                        pair_wins += int((delta>0).sum())
                        pair_total += len(delta)
        value = quality / len(valid_ix)
        if not np.isfinite(value):
            raise ValueError('Spectral model produced non-finite validation scores')
        history.append(value)
        pair_accuracy = pair_wins/pair_total if pair_total else 0.
        pair_history.append(pair_accuracy)
        criterion = value + .15 * pair_accuracy
        print(f'epoch {epoch + 1:02d} scaffold-validation cosine {value:.4f}, pair accuracy {pair_accuracy:.4f}', flush=True)
        if criterion > best and (not hard_isomers or epoch >= 3):
            best = criterion
            state = {name: tensor.detach().cpu().half() for name,tensor in model.state_dict().items()
                     if name != 'centers'}
            torch.save({'model': state, 'bins': torch.from_numpy(bins), 'idf': torch.from_numpy(weights)},
                       output / 'energy_forward.pt')
        if hard_isomers and epoch==2:
            warmup = {name:tensor.detach().cpu().half() for name,tensor in model.state_dict().items()
                      if name!='centers'}
            torch.save({'model':warmup,'bins':torch.from_numpy(bins),'idf':torch.from_numpy(weights)},
                       output/'energy_before_pairwise.pt')
        opt.param_groups[0]['lr'] = .00012 + .00088 * (.5 + .5 * np.cos(np.pi * (epoch + 1) / epochs))
    return dict(train_scans=len(train_ix), internal_validation_scans=len(valid_ix), bins=len(bins),
                represented_identities=len(panel.smiles),internal_best=best,internal_epochs=history,
                pairwise=hard_isomers,internal_pair_accuracy=pair_history,excluded_sources=list(panel.excluded_sources))


def score_model(candidates, query, artifact, *, device='cpu', with_control=True):
    data = torch.load(artifact, map_location='cpu', weights_only=True)
    bins, weights = data['bins'].numpy(), data['idf'].numpy()
    model = EnergyModel(bins)
    incompatible = model.load_state_dict(data['model'], strict=False)
    if incompatible.missing_keys != ['centers'] or incompatible.unexpected_keys:
        raise RuntimeError('Unexpected checkpoint tensors')
    model = model.to(device).eval()
    query = query.loc[query.adduct.isin(POLARITY)].reset_index(drop=True)
    ctx, energy = conditions(query)
    negative = ctx[:, 5] > 0
    names = query.molecule_id.to_numpy()
    masses = query.precursor_mz.to_numpy(np.float32)
    bank = encode_spectra(query[['ms2_mzs','ms2_normalized_intensities','precursor_mz']]
                          .itertuples(index=False,name=None))
    y = observed_vectors(bank, bins, weights, negative)
    valid = y.getnnz(axis=1) >= 3
    indexed = query.groupby('molecule_id',sort=False).indices
    records = []
    with torch.inference_mode():
        for mid, structures in candidates.items():
            indices = np.asarray(indexed.get(mid, []), dtype=np.int64)
            indices = indices[valid[indices]]
            # Check up to six measured conditions, preserving both polarities and their energy range.
            if len(indices) > 6:
                order = np.lexsort((energy[indices],negative[indices]))
                indices = indices[order[np.linspace(0,len(order)-1,6,dtype=int)]]
            bits = torch.from_numpy(design(structures).toarray()).to(device)
            values, placebo = np.zeros(len(structures)), np.zeros(len(structures))
            for idx in indices:
                factors = torch.from_numpy(ctx[idx:idx+1]).to(device).expand(len(structures),-1)
                prec = torch.full((len(structures),),float(masses[idx]),device=device)
                pred = np.concatenate([model(x,factors[:len(x)],prec[:len(x)])[0].cpu().numpy() for x in bits.split(384)])
                values += (y[idx] @ pred.T).ravel()
                if with_control:
                    alternatives = np.flatnonzero(valid & (names != mid) & (negative == negative[idx]))
                    if len(alternatives):
                        distance = (np.abs(masses[alternatives] - masses[idx])
                                    + .15 * np.abs(energy[alternatives] - energy[idx]))
                        donor = alternatives[np.argmin(distance)]
                        placebo += (y[donor] @ pred.T).ravel()
            denominator = max(1,len(indices))
            for i, s in enumerate(structures):
                records.append((mid,i + 1,s,molecular_bits(s)[1],bool(len(indices)),
                                values[i] / denominator,placebo[i] / denominator))
    return pd.DataFrame(records,columns=['molecule_id','rank','smiles','formula','eligible','analogue','control'])
