"""A matched contrastive experiment with product ions, neutral losses and inter-fragment gaps."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from torch.nn import functional as F

from .compact_spectral import CompactMatcher, candidate_pairs, load_quantized, save_quantized
from .energy_spectrum import SEED, formula_partners, prepare_training
from .forward_spectrum import molecular_bits


WIDTH = .02
LIMIT = 1300.
SIZE = int(LIMIT / WIDTH) + 1
LEFT, RIGHT = np.triu_indices(14, k=1)


def encode_spectra(rows):
    """Square-root weight the peaks and give each gap the weight of its weaker endpoint."""
    columns, values, pointers = [], [], [0]
    for masses, intensity, precursor in rows:
        mz, it = np.asarray(masses, float), np.asarray(intensity, float)
        usable = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 12.) & (mz < precursor - 1.5)
        mz, it = mz[usable], it[usable]
        if len(it) < 3:
            pointers.append(pointers[-1])
            continue
        keep = np.flatnonzero(it >= .005 * it.max())
        keep = keep[np.argsort(-it[keep], kind='stable')[:64]]
        mz, amp = mz[keep], np.sqrt(it[keep])
        pair = RIGHT < min(14, len(mz))
        left, right = LEFT[pair], RIGHT[pair]
        gaps = np.abs(mz[left] - mz[right])
        separated = gaps >= 6.
        tracks = ((mz, amp), (precursor - mz, amp),
                  (gaps[separated], np.minimum(amp[left], amp[right])[separated]))
        count = 0
        for channel, (mass, weight) in enumerate(tracks):
            good = (mass > 0.) & (mass < LIMIT)
            bins = np.floor(mass[good] / WIDTH + .5).astype(np.int32)
            columns.append(channel * SIZE + bins)
            values.append(weight[good].astype(np.float32))
            count += len(bins)
        pointers.append(pointers[-1] + count)
    cols = np.concatenate(columns) if columns else np.empty(0, np.int32)
    data = np.concatenate(values) if values else np.empty(0, np.float32)
    bank = sparse.csr_matrix((data, cols, np.asarray(pointers, np.int32)), shape=(len(pointers)-1, 3*SIZE))
    bank.sum_duplicates()
    return bank


def select_bins(bank, negative):
    counts = np.asarray([np.bincount(bank[mask].indices, minlength=bank.shape[1]) for mask in (~negative, negative)])
    totals = np.array([np.count_nonzero(~negative), np.count_nonzero(negative)])
    frequency = (counts / np.maximum(totals[:, None], 1)).sum(axis=0)
    bins = []
    for channel, limit in enumerate((512, 512, 256)):
        start = channel * SIZE
        present = np.flatnonzero(counts[:, start:start+SIZE].sum(axis=0) >= 8) + start
        bins.extend(present[np.argsort(-frequency[present], kind='stable')[:limit]])
    bins = np.asarray(bins, dtype=np.int32)
    weights = np.sqrt(np.clip(np.log((totals[:, None] + 1) / (counts[:, bins] + 1)), 1., 8.))
    return bins, weights.astype(np.float32)


def matched_features(bins):
    ions, losses, gaps = [np.flatnonzero(bins // SIZE == channel) for channel in range(3)]
    budget = min(len(ions), len(losses))
    replace = min(budget // 4, len(gaps) // 2)
    if replace < 1:
        raise ValueError('Too few fragment differences for a matched comparison')
    base = np.r_[ions[:budget], losses[:budget]]
    added = np.r_[ions[:budget-replace], losses[:budget-replace], gaps[:2*replace]]
    return {'peaks_losses': base, 'with_differences': added}


def comparison_loss(query, structure, alternatives, slots, labels, weight):
    similarities = 18. * query @ structure.T
    target = torch.arange(len(labels), device=labels.device)
    duplicates = (labels[:, None] == labels[None, :]) & (target[:, None] != target[None, :])
    logits = similarities.masked_fill(duplicates, -1e4)
    per_scan = .5 * (F.cross_entropy(logits, target, reduction='none') +
                     F.cross_entropy(logits.T, target, reduction='none'))
    loss = (per_scan * weight).sum() / weight.sum()
    if len(slots):
        margin = ((structure[slots] - alternatives) * query[slots]).sum(dim=1)
        loss = loss + .6 * (F.softplus((.05 - margin) * 10.) * weight[slots]).sum() / weight[slots].sum()
    return loss


def fit_arm(panel, peaks, columns, train, validation, partners, val_partners, artifact, epochs, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    spectra = panel.observations[:, peaks].tocsr()
    bits = panel.structures[:, columns].tocsr()
    model = CompactMatcher(len(columns), len(peaks)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0002)

    def tensor(x):
        return torch.from_numpy(x).to(device)

    def inputs(ids):
        observed = F.normalize(tensor(spectra[ids].toarray()), dim=1)
        return model.spectra(observed, tensor(panel.contexts[ids]))

    for epoch in range(epochs):
        order = rng.permutation(train)[:240000]
        total = 0.
        for start in range(0, len(order), 512):
            ix = order[start:start + 512]
            labels, slots, rivals = candidate_pairs(panel, ix, partners)
            query = inputs(ix)
            pos, neg = (model.structures(tensor(bits[idx].toarray())) for idx in (labels, rivals))
            loss = comparison_loss(query, pos, neg, tensor(slots), tensor(labels), tensor(panel.sample_weight[ix]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(ix)
        decay.step()
        print(artifact.stem, epoch+1, 'train loss', round(total/len(order), 4), flush=True)

    save_quantized(artifact, model, 'direct', columns, panel.bins[peaks], panel.idf[:, peaks])
    _, _, _, _, model = load_quantized(artifact, device)
    rows, advantage = [], []
    with torch.inference_mode():
        for start in range(0, len(validation), 512):
            ix = validation[start:start+512]
            labels, slots, rivals = candidate_pairs(panel, ix, val_partners)
            if not len(slots):
                continue
            rows.extend(ix[slots])
            query = inputs(ix[slots])
            pos, neg = (model.structures(tensor(bits[a].toarray())) for a in (labels[slots], rivals))
            advantage.extend(((pos-neg)*query).sum(dim=1).cpu().numpy())
    return pd.Series(advantage, index=pd.Index(rows, name='scan_index'), name=artifact.stem)


def train(train_file, mapping, blocked, output, *, cap=400000, epochs=9, device='cuda'):
    panel = prepare_training(train_file, mapping, blocked, cap=cap, include_screen=True,
                             encoder=encode_spectra, select=select_bins)
    arms = matched_features(panel.bins)
    usable = np.logical_and.reduce([panel.observations[:, ix].getnnz(axis=1) >= 3 for ix in arms.values()])
    train_ix, valid_ix = (ix[usable[ix]] for ix in (panel.train, panel.validation))
    if not len(train_ix) or not len(valid_ix):
        raise ValueError('Missing common training or validation scans')
    frequency = panel.structures[np.unique(panel.labels[train_ix])].getnnz(axis=0)
    columns = np.sort(np.argsort(-frequency, kind='stable')[:640])
    formulas = [molecular_bits(s)[1] for s in panel.smiles]
    partners, val_partners = (formula_partners(panel.structures, formulas, panel.labels[ix]) for ix in (train_ix, valid_ix))
    print('Common train and validation scans', len(train_ix), len(valid_ix), flush=True)
    results = []
    for name, peaks in arms.items():
        results.append(fit_arm(panel, peaks, columns, train_ix, valid_ix, partners, val_partners,
                               Path(output) / (name + '.npz'), epochs, device))
    if not results[0].index.equals(results[1].index) or len(results[0]) < 100:
        raise ValueError('The two arms require sufficient identical validation pairs')
    paired = pd.concat(results, axis=1)
    groups = panel.smiles.index.to_numpy()[panel.labels[paired.index.to_numpy()]]
    scaffolds = mapping.drop_duplicates('identity_group').set_index('identity_group').scaffold_group
    paired['identity_group'] = groups
    paired['scaffold'] = scaffolds.loc[groups].to_numpy()
    paired.to_parquet(Path(output)/'fragment_difference_pairs.parquet')
    wins = paired[list(arms)].gt(0)
    delta = wins.with_differences.astype(int) - wins.peaks_losses.astype(int)
    blocks = delta.groupby(paired.scaffold).agg(['sum','size']).to_numpy()
    rng = np.random.default_rng(SEED+1)
    sampled = blocks[rng.integers(len(blocks), size=(2000, len(blocks)))].sum(axis=1)
    return dict(train_scans=len(train_ix), validation_pairs=len(paired), validation_scaffolds=len(blocks),
                excluded_sources=list(panel.excluded_sources), withheld_identities=len(blocked),
                features_per_arm=len(next(iter(arms.values()))), epochs=epochs, accuracy=wins.mean().to_dict(),
                paired_delta=float(delta.mean()), paired_scaffold_ci95=np.quantile(sampled[:,0]/sampled[:,1],[.025,.975]).tolist(),
                wins=int((delta>0).sum()), losses=int((delta<0).sum()))
