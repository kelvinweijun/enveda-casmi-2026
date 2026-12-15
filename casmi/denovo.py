"""De novo generation (channel 5): spectrum -> SMILES.

Class 3 is ~39% of the test and is the *only* group a generator can reach -
neither the library nor PubChem/COCONUT contain those structures.  The host's
pinned tutorial notebook is exactly this architecture (sinusoidal peak
embedder, Transformer encoder, BPE SMILES decoder with temperature sampling),
so it is reproduced here.

Honest status from the public discussions: adding generated candidates to the
final list "has not yet paid off on the leaderboard", because a generated SMILES
only scores when its tautomer-canonical InChIKey block matches exactly.  Keep
it as a tail filler behind the retrieval channels, and validate it on molecules
that are genuinely absent from every database - deleting a structure from the
database and asking a generator to recover it overstates reach about 3x.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import Config
from .spectrum import peaks_for_model


def train_tokenizer(smiles: Sequence[str], vocab_size: int, alphabet: Optional[Sequence[str]] = None):
    from tokenizers import Tokenizer, models, trainers
    from tokenizers.processors import TemplateProcessing

    full_alphabet = sorted(set("".join(smiles)) | set(alphabet or []))
    tokenizer = Tokenizer(models.BPE())
    special = [("<pad>", 0), ("<s>", 1), ("</s>", 2)]
    tokenizer.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=special)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=full_alphabet,
                                  special_tokens=["<pad>", "<s>", "</s>"], show_progress=False)
    tokenizer.train_from_iterator(smiles, trainer)
    return tokenizer


def build_denovo_model(cfg: Config, vocab_size: int):
    import torch
    import torch.nn as nn

    dcfg = cfg.denovo
    dim = dcfg.d_model

    class PeakEmbedder(nn.Module):
        def __init__(self, d, dropout=0.1):
            super().__init__()
            wavelength = torch.pow(10.0, (3.0 - (-2.0)) * torch.pow(torch.linspace(0, 1, d), 1.0) + (-2.0))
            self.register_buffer("freq", (2 * np.pi / wavelength), persistent=False)
            self.ff1 = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))
            self.ff2 = nn.Sequential(nn.Linear(d + 1, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))

        def forward(self, mz, inten):
            omega = self.freq.view(1, 1, -1) * mz.unsqueeze(-1)
            mz_vec = torch.cat([torch.sin(omega), torch.cos(omega)], -1)
            mz_emb = self.ff1(mz_vec)
            return self.ff2(torch.cat([mz_emb, inten.unsqueeze(-1)], -1))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerEncoderLayer(dim, dcfg.heads, 4 * dim, dropout=dcfg.dropout,
                                               activation="gelu", batch_first=True)
            self.stack = nn.TransformerEncoder(layer, dcfg.layers)

        def forward(self, x, mask):
            return self.stack(x, src_key_padding_mask=(mask == 0))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            layer = nn.TransformerDecoderLayer(dim, dcfg.heads, 4 * dim, dropout=dcfg.dropout,
                                               activation="gelu", batch_first=True)
            self.stack = nn.TransformerDecoder(layer, dcfg.layers)
            self.wte = nn.Embedding(vocab_size, dim, padding_idx=0)
            self.head = nn.Linear(dim, vocab_size, bias=False)

        def forward(self, tokens, memory, mem_mask, target=None):
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tokens.shape[1])
            x = self.stack(self.wte(tokens), memory, tgt_mask=tgt_mask,
                           memory_key_padding_mask=(mem_mask == 0))
            logits = 15.0 * torch.tanh(self.head(x) / 15.0)
            if target is None:
                return logits
            import torch.nn.functional as F

            return F.cross_entropy(logits.reshape(-1, vocab_size), target.reshape(-1),
                                   ignore_index=0)

        @torch.no_grad()
        def generate(self, memory, mem_mask, n_samples: int, max_new_tokens: int,
                     temperature: float = 1.0):
            B, S, D = memory.shape
            memory = memory.unsqueeze(1).expand(-1, n_samples, -1, -1).reshape(B * n_samples, S, D)
            mem_mask = mem_mask.unsqueeze(1).expand(-1, n_samples, -1).reshape(B * n_samples, S)
            tokens = torch.full((B * n_samples, 1), 1, dtype=torch.long, device=memory.device)
            score = torch.zeros(B * n_samples, device=memory.device)
            finished = torch.zeros(B * n_samples, dtype=torch.bool, device=memory.device)
            for _ in range(max_new_tokens):
                logits = self.forward(tokens, memory, mem_mask)[:, -1, :] / temperature
                logits[finished] = -1e9
                logits[:, 0] = -1e9          # never emit <pad>
                prob = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(prob, 1)
                score += torch.log(prob.gather(1, nxt).squeeze(1) + 1e-12)
                finished |= (nxt.squeeze(1) == 2)
                tokens = torch.cat([tokens, nxt], 1)
                if bool(finished.all()):
                    break
            return tokens.reshape(B, n_samples, -1), score.reshape(B, n_samples)

    class DeNovo(nn.Module):
        def __init__(self):
            super().__init__()
            self.peaks = PeakEmbedder(dim)
            self.encoder = Encoder()
            self.decoder = Decoder()

        def forward(self, batch):
            x = self.peaks(batch["mz"], batch["inten"])
            memory = self.encoder(x, batch["mask"])
            return self.decoder(batch["tokens"], memory, batch["mask"], target=batch["target"])

        @torch.no_grad()
        def generate(self, batch, n_samples, max_new_tokens, temperature=1.0):
            x = self.peaks(batch["mz"], batch["inten"])
            memory = self.encoder(x, batch["mask"])
            return self.decoder.generate(memory, batch["mask"], n_samples, max_new_tokens, temperature)

    return DeNovo()


class DeNovoRunner:
    """Thin wrapper: load a checkpoint, sample 25 SMILES per molecule."""

    def __init__(self, cfg: Config, checkpoint: str, tokenizer_path: str):
        import torch
        from tokenizers import Tokenizer

        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.model = build_denovo_model(cfg, blob["vocab_size"])
        self.model.load_state_dict(blob["model"])
        self.model.to(self.device).eval()
        self.max_len = blob.get("max_len", 128)

    @property
    def available(self) -> bool:
        return True

    def sample(self, molecule_rows: List[dict], n_samples: Optional[int] = None) -> List[List[str]]:
        import torch

        n_samples = n_samples or self.cfg.denovo.n_samples
        prepared = []
        for row in molecule_rows:
            mz, inten = peaks_for_model(row["ms2_mzs"], row["ms2_normalized_intensities"],
                                        float(row["precursor_mz"]), max_peaks=self.cfg.denovo.max_peaks)
            prepared.append((mz, inten))
        B = len(prepared)
        N = max((len(m) for m, _ in prepared), default=1)
        mz = np.zeros((B, N), np.float32)
        inten = np.zeros((B, N), np.float32)
        mask = np.ones((B, N), dtype=bool)
        for i, (m, s) in enumerate(prepared):
            mz[i, :len(m)] = m
            inten[i, :len(s)] = s
            mask[i, :len(m)] = False
        batch = dict(mz=torch.as_tensor(mz, device=self.device),
                     inten=torch.tensor(inten, device=self.device),
                     mask=torch.as_tensor(mask, device=self.device))
        tokens, scores = self.model.generate(batch, n_samples, self.cfg.denovo.max_new_tokens,
                                              self.cfg.denovo.temperature)
        out = []
        for row_tokens in tokens.cpu().numpy():
            decoded = []
            for seq in row_tokens:
                try:
                    text = self.tokenizer.decode(list(seq)).replace(" ", "")
                except Exception:
                    text = ""
                decoded.append(text)
            out.append(decoded)
        return out


def train_denovo(cfg: Config, holdout_keys: Optional[set] = None) -> Tuple[str, str]:
    """Train the generator on labelled spectra (identity-disjoint split)."""
    import torch
    import torch.nn.functional as F

    dcfg = cfg.denovo
    from .library import structure_table
    import pyarrow.parquet as pq

    structures = structure_table(cfg.paths.train,
                                 cache=os.path.join(cfg.paths.artifacts, "structures.parquet"),
                                 workers=cfg.num_threads)
    columns = ["inchikey14", "precursor_mz", "normalized_smiles",
               "ms2_mzs", "ms2_normalized_intensities"]
    frame = pq.read_table(cfg.paths.train, columns=columns).to_pandas().dropna(subset=["inchikey14"])
    ik2key = dict(zip(structures.inchikey14, structures.key))
    frame["key"] = frame.inchikey14.map(ik2key)
    frame = frame.dropna(subset=["key", "normalized_smiles"])
    if holdout_keys:
        frame = frame[~frame.key.isin(holdout_keys)]
    if len(frame) > dcfg.max_train_spectra:
        frame = frame.sample(n=dcfg.max_train_spectra, random_state=cfg.seed)

    smiles = sorted(frame.normalized_smiles.unique())
    tokenizer = train_tokenizer(smiles, dcfg.vocab_size)
    vocab_size = tokenizer.get_vocab_size()

    tokens = []
    keep = []
    for i, smi in enumerate(frame.normalized_smiles):
        ids = tokenizer.encode(smi).ids
        if 0 < len(ids) <= dcfg.max_peaks:
            tokens.append(ids)
            keep.append(i)
    frame = frame.iloc[keep].reset_index(drop=True)
    frame["tokens"] = tokens

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_denovo_model(cfg, vocab_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=dcfg.lr)
    batch_size = 64
    for epoch in range(dcfg.epochs):
        order = np.random.RandomState(cfg.seed + epoch).permutation(len(frame))
        losses = []
        for start in range(0, len(order), batch_size):
            rows = frame.iloc[order[start:start + batch_size]]
            seqs = [list(t) for t in rows.tokens]
            max_len = max(len(s) for s in seqs)
            padded = np.zeros((len(seqs), max_len), dtype=np.int64)
            for i, s in enumerate(seqs):
                padded[i, :len(s)] = s
            padded_t = torch.as_tensor(padded, device=device)
            mzs, ints, masks = [], [], []
            peak_len = 1
            for row in rows.itertuples():
                mz, inten = peaks_for_model(row.ms2_mzs, row.ms2_normalized_intensities,
                                            float(row.precursor_mz), max_peaks=dcfg.max_peaks)
                mzs.append(mz)
                ints.append(inten)
                peak_len = max(peak_len, len(mz))
            mz_arr = np.zeros((len(rows), peak_len), np.float32)
            int_arr = np.zeros((len(rows), peak_len), np.float32)
            mask_arr = np.ones((len(rows), peak_len), dtype=bool)
            for i, (m, s) in enumerate(zip(mzs, ints)):
                mz_arr[i, :len(m)] = m
                int_arr[i, :len(s)] = s
                mask_arr[i, :len(m)] = False
            batch = dict(mz=torch.as_tensor(mz_arr, device=device),
                         inten=torch.as_tensor(int_arr, device=device),
                         mask=torch.as_tensor(mask_arr, device=device),
                         tokens=padded_t[:, :-1], target=padded_t[:, 1:])
            loss = model(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        print(f"[denovo] epoch {epoch + 1}/{dcfg.epochs} loss {np.mean(losses):.4f}", flush=True)

    os.makedirs(cfg.paths.artifacts, exist_ok=True)
    ckpt = os.path.join(cfg.paths.artifacts, "denovo.pt")
    torch.save({"model": model.state_dict(), "vocab_size": vocab_size, "max_len": dcfg.max_peaks}, ckpt)
    tok_path = os.path.join(cfg.paths.artifacts, "denovo_tokenizer.json")
    tokenizer.save(tok_path)
    return ckpt, tok_path
