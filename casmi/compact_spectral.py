"""Distill same-formula spectral evidence into small quantized scorers."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .analogue_neighborhood import BIN_WIDTH, BLOCK, encode_spectra
from .energy_spectrum import (POLARITY, SEED, EnergyModel, conditions, formula_partners,
                              observed_vectors, prepare_training)
from .forward_spectrum import design, molecular_bits
from .isomer_matcher import IsomerMatcher


class CompactMatcher(nn.Module):
    def __init__(self, structure_size, peak_size):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(peak_size + 10, 64), nn.SiLU(), nn.Linear(64, 48))
        self.candidate = nn.Sequential(nn.Linear(structure_size, 64), nn.SiLU(), nn.Linear(64, 48))

    def spectra(self, rows, context):
        return F.normalize(self.query(torch.cat((rows, context), dim=1)).float(), dim=1)

    def structures(self, rows):
        return F.normalize(self.candidate(rows).float(), dim=1)


class CompactForward(nn.Module):
    def __init__(self, structure_size, bins):
        super().__init__()
        self.register_buffer('centers', torch.as_tensor((bins % BLOCK + .5) * BIN_WIDTH, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(structure_size + 10, 64), nn.SiLU(), nn.Linear(64, len(bins)))

    def forward(self, rows, context, precursor):
        logits = self.net(torch.cat((rows, context), dim=1)).float()
        valid = self.centers[None, :] < precursor[:, None] - 1.5
        return F.normalize(F.softplus(logits - 3.) * valid, dim=1)


def make_student(kind, columns, bins):
    if kind == 'direct':
        return CompactMatcher(len(columns), len(bins))
    if kind == 'forward':
        return CompactForward(len(columns), bins)
    raise ValueError(f'Unrecognized compact model type {kind!r}')


def save_quantized(path, model, kind, columns, bins, idf):
    values = dict(kind=np.asarray(kind), columns=columns.astype(np.int32), bins=bins.astype(np.int32),
                  idf=idf.astype(np.float32))
    for name, parameter in model.named_parameters():
        data = parameter.detach().float().cpu().numpy()
        if data.ndim == 2:
            scale = np.maximum(np.abs(data).max(axis=1, keepdims=True) / 127., 1e-6)
            values[name] = np.clip(np.rint(data / scale), -127, 127).astype(np.int8)
            values[f'{name}_scale'] = scale.astype(np.float16)
        else:
            values[name] = data.astype(np.float16)
    np.savez_compressed(path, **values)


def load_quantized(path, device='cpu'):
    with np.load(path, allow_pickle=False) as record:
        kind, columns, bins, idf = str(record['kind'].item()), record['columns'], record['bins'], record['idf']
        network = make_student(kind, columns, bins)
        state = network.state_dict()
        for name, _ in network.named_parameters():
            tensor = record[name].astype(np.float32)
            if tensor.ndim == 2:
                tensor *= record[f'{name}_scale'].astype(np.float32)
            state[name] = torch.from_numpy(tensor)
        network.load_state_dict(state)
    return kind, columns, bins, idf, network.to(device).eval()


def make_teacher(path, kind, bins, idf, device):
    record = torch.load(path, map_location='cpu', weights_only=True)
    if not np.array_equal(record['bins'].numpy(), bins) or not np.array_equal(record['idf'].numpy(), idf):
        raise ValueError('The teacher checkpoint and training data selected different spectrum features')
    if kind == 'direct':
        teacher = IsomerMatcher(len(bins))
        teacher.load_state_dict(record['model'])
    else:
        teacher = EnergyModel(bins)
        keys = teacher.load_state_dict(record['model'], strict=False)
        if keys.missing_keys != ['centers'] or keys.unexpected_keys:
            raise ValueError('Unexpected tensors in the forward teacher checkpoint')
    return teacher.to(device).eval().requires_grad_(False)


def compact_columns(panel):
    structures = panel.structures[np.unique(panel.labels[panel.train])]
    frequency = np.asarray(structures.getnnz(axis=0))
    columns = np.sort(np.argsort(-frequency, kind='stable')[:512])
    order = set()
    for polarity in (False, True):
        subset = panel.train[(panel.contexts[panel.train, 5] > 0) == polarity]
        count = np.asarray(panel.observations[subset].getnnz(axis=0))
        order.update(np.argsort(-count, kind='stable')[:256])
    return columns, np.asarray(sorted(order), dtype=np.int64)


def candidate_pairs(panel, indices, partners):
    rows = panel.labels[indices]
    opponents = partners[rows]
    usable = np.flatnonzero(opponents >= 0)
    return rows, usable, opponents[usable]


def training_loss(kind, model, teacher, bits, actual, context, precursor, other, slots, columns, peaks, labels):
    compact_obs = F.normalize(actual[:, peaks], dim=1)
    if kind == 'direct':
        q, s = model.spectra(compact_obs, context), model.structures(bits[:, columns])
        with torch.no_grad():
            tq, ts = teacher.spectra(actual, context), teacher.structures(bits)
        logits = q @ s.T
        loss = F.mse_loss(logits, tq @ ts.T)
        differs = labels[:, None] != labels[None, :]
        target = torch.arange(len(bits), device=bits.device)
        valid = differs | torch.eye(len(bits), dtype=torch.bool, device=bits.device)
        loss = loss + .025 * F.cross_entropy((20. * logits).masked_fill(~valid, -1e4), target)
        if len(slots):
            gap = ((s[slots] - model.structures(other[:, columns])) * q[slots]).sum(dim=1)
            with torch.no_grad():
                expected = ((ts[slots] - teacher.structures(other)) * tq[slots]).sum(dim=1)
    else:
        predicted = model(bits[:, columns], context, precursor)
        with torch.no_grad():
            full = teacher(bits, context, precursor)[0][:, peaks]
            projected = F.normalize(full, dim=1)
        loss = (.70 * (1. - (predicted * projected).sum(dim=1))
                + .30 * (1. - (predicted * compact_obs).sum(dim=1))).mean()
        if len(slots):
            rival = model(other[:, columns], context[slots], precursor[slots])
            gap = ((predicted[slots] - rival) * compact_obs[slots]).sum(dim=1)
            with torch.no_grad():
                full_rival = teacher(other, context[slots], precursor[slots])[0][:, peaks]
                expected = ((projected[slots] - F.normalize(full_rival, dim=1)) * compact_obs[slots]).sum(dim=1)
    if len(slots):
        loss = loss + .45 * F.smooth_l1_loss(gap, expected) + .055 * F.softplus((.03 - gap) * 8.).mean()
    return loss


@torch.inference_mode()
def pair_accuracy(kind, model, panel, index, partners, columns, peaks, device):
    total, wins = 0, 0
    for start in range(0, len(index), 512):
        selected = index[start:start + 512]
        positive, slots, negative = candidate_pairs(panel, selected, partners)
        if not len(slots):
            continue
        positive, selected = positive[slots], selected[slots]
        matched = torch.from_numpy(panel.structures[positive][:, columns].toarray()).to(device)
        opponent = torch.from_numpy(panel.structures[negative][:, columns].toarray()).to(device)
        observed = F.normalize(torch.from_numpy(panel.observations[selected][:, peaks].toarray()).to(device), dim=1)
        context = torch.from_numpy(panel.contexts[selected]).to(device)
        if kind == 'direct':
            query = model.spectra(observed, context)
            advantage = model.structures(matched) - model.structures(opponent)
        else:
            precursor = torch.from_numpy(panel.precursor[selected]).to(device)
            query = observed
            advantage = model(matched, context, precursor) - model(opponent, context, precursor)
        wins += int(((advantage * query).sum(dim=1) > 0).sum())
        total += len(slots)
    return wins / max(1, total), total


def train_compact(train_file, mapping, blocked, output, teacher_path, kind, *, device='cuda', epochs=9):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    panel = prepare_training(train_file, mapping, blocked, cap=460000, include_screen=True)
    teacher = make_teacher(teacher_path, kind, panel.bins, panel.idf, device)
    columns, peaks = compact_columns(panel)
    bins, idf = panel.bins[peaks], panel.idf[:, peaks]
    formulas = [molecular_bits(s)[1] for s in panel.smiles]
    partners = formula_partners(panel.structures, formulas, panel.labels[panel.train])
    val_partners = formula_partners(panel.structures, formulas, panel.labels[panel.validation])
    col_tensor, peak_tensor = [torch.from_numpy(ix).to(device) for ix in (columns, peaks)]
    student = make_student(kind, columns, bins).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=.0012, weight_decay=.012)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=.0002)
    destination = Path(output) / f'compact_{kind}.npz'
    print(f'{kind} features {len(columns)} structure bits and {len(bins)} spectrum bins', flush=True)
    scores, best = [], -1.
    for epoch in range(epochs):
        student.train()
        order = rng.permutation(panel.train)[:240000]
        for start in range(0, len(order), 512):
            ix = order[start:start + 512]
            label, slots, alt = candidate_pairs(panel, ix, partners)
            bits, other = [torch.from_numpy(panel.structures[z].toarray()).to(device) for z in (label, alt)]
            actual = torch.from_numpy(panel.observations[ix].toarray()).to(device)
            ctx, prec, labels = [torch.from_numpy(x).to(device) for x in
                                 (panel.contexts[ix], panel.precursor[ix], label)]
            slots = torch.from_numpy(slots).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(kind, student, teacher, bits, actual, ctx, prec, other, slots,
                                 col_tensor, peak_tensor, labels)
            loss.backward()
            optimizer.step()
        decay.step()
        accuracy, comparisons = pair_accuracy(kind, student.eval(), panel, panel.validation, val_partners,
                                              columns, peaks, device)
        if comparisons < 100 or not np.isfinite(accuracy):
            raise ValueError('Missing or invalid validation comparison results')
        scores.append(accuracy)
        print(f'epoch {epoch + 1} held-out pair accuracy {accuracy:.4f}', flush=True)
        if accuracy > best:
            best = accuracy
            save_quantized(destination, student, kind, columns, bins, idf)
    _, _, _, _, quantized = load_quantized(destination, device=device)
    quantized_accuracy, _ = pair_accuracy(kind, quantized, panel, panel.validation, val_partners, columns, peaks, device)
    return dict(kind=kind, train_scans=len(panel.train), withheld_identities=len(blocked),
                validation_pairs=comparisons, full_precision_accuracy=best, quantized_accuracy=quantized_accuracy,
                quantized_bytes=destination.stat().st_size, history=scores)


@torch.inference_mode()
def score_model(candidates, query, artifact, *, device='cpu', with_control=True, encoder=encode_spectra):
    kind, columns, bins, idf, model = load_quantized(artifact, device=device)
    query = query.loc[query.adduct.isin(POLARITY)].reset_index(drop=True)
    context, energy = conditions(query)
    negative = context[:, 5] > 0
    ids = query.molecule_id.to_numpy()
    masses = query.precursor_mz.to_numpy(np.float32)
    bank = encoder(query[['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']]
                   .itertuples(index=False, name=None))
    observed = observed_vectors(bank, bins, idf, negative)
    usable = observed.getnnz(axis=1) >= 3
    sample_rows = query.groupby('molecule_id', sort=False).indices
    spectrum = torch.from_numpy(observed.toarray()).to(device)
    context = torch.from_numpy(context).to(device)
    if kind == 'direct':
        spectrum = model.spectra(spectrum, context)
    rows = []
    for mid, guesses in candidates.items():
        scan_ids = np.asarray(sample_rows.get(mid, ()), dtype=np.int64)
        scan_ids = scan_ids[usable[scan_ids]]
        if len(scan_ids) > 6:
            order = np.lexsort((energy[scan_ids], negative[scan_ids]))
            scan_ids = scan_ids[order[np.linspace(0, len(order) - 1, 6, dtype=int)]]
        bits = torch.from_numpy(design(guesses)[:, columns].toarray()).to(device)
        embedded = model.structures(bits) if kind == 'direct' else None
        real = np.zeros(len(guesses))
        placebo = np.zeros(len(guesses))
        for idx in scan_ids:
            predicted = embedded
            if kind == 'forward':
                precursor = torch.full((len(guesses),), float(masses[idx]), device=device)
                factors = context[idx:idx + 1].expand(len(guesses), -1)
                predicted = model(bits, factors, precursor)
            real += (predicted @ spectrum[idx]).cpu().numpy()
            if with_control:
                donors = np.flatnonzero(usable & (ids != mid) & (negative == negative[idx]))
                if len(donors):
                    distance = np.abs(masses[donors] - masses[idx]) + .15 * np.abs(energy[donors] - energy[idx])
                    placebo += (predicted @ spectrum[donors[np.argmin(distance)]]).cpu().numpy()
        normalizer = max(1, len(scan_ids))
        for rank, text in enumerate(guesses, 1):
            rows.append((mid, rank, text, bool(len(scan_ids)), real[rank - 1] / normalizer, placebo[rank - 1] / normalizer))
    return pd.DataFrame(rows, columns=['molecule_id', 'rank', 'smiles', 'eligible', 'analogue', 'control'])
