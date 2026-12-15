"""Unit tests for the pieces that do not need the competition data.

Run with:  python tests/test_core.py
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_metric_identity():
    from casmi.chemistry import metric_key, metric_key_cached

    # stereo is free: both glucose spellings reduce to the same key
    a = metric_key("OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O")
    b = metric_key("OCC1OC(O)C(O)C(O)C1O")
    assert a and a == b, (a, b)
    assert metric_key("") is None
    assert metric_key("not_a_smiles") is None
    # memoised path returns the same thing
    assert metric_key_cached("OCC1OC(O)C(O)C(O)C1O") == b
    # keto/enol tautomers share one metric key
    keto = metric_key("CC(=O)CC(=O)C")
    enol = metric_key("CC(O)=CC(=O)C")
    assert keto == enol, (keto, enol)


def test_neutral_mass():
    from casmi.chemistry import PROTON, neutral_mass

    mz = np.array([100.0, 100.0, 100.0])
    adducts = ["[M+H]+", "[M-H]-", "[M+Na]+"]
    nm = neutral_mass(mz, adducts)
    assert abs(nm[0] - (100.0 - PROTON)) < 1e-9
    assert abs(nm[1] - (100.0 + PROTON)) < 1e-9
    assert nm[0] < 100.0 < nm[1]
    # every test adduct resolves
    from casmi.chemistry import TEST_ADDUCTS

    assert np.all(np.isfinite(neutral_mass(np.full(len(TEST_ADDUCTS), 250.0), TEST_ADDUCTS)))


def test_formula_mass():
    from casmi.chemistry import formula_mass

    assert abs(formula_mass("H2O") - 18.0105646863) < 1e-6
    assert np.isnan(formula_mass("Xx"))


def test_clean_and_merge():
    from casmi.spectrum import clean, merge_spectra

    mz = np.array([100.0, 100.002, 200.0, 300.0], np.float32)
    inten = np.array([0.5, 0.4, 0.0001, 1.0], np.float32)
    cm, ci = clean(mz, inten, floor=0.002, topk=256, power=1.0, ent_weight=False)
    assert cm.size == 3  # the 0.0001 peak dies at floor
    assert abs(ci.sum() - 1.0) < 1e-5 or ci.max() > 0

    fused_mz, fused_i = merge_spectra([(mz, inten)], mz_tol=0.01)
    assert fused_mz.size == 3  # 100.0 and 100.002 sit inside the 0.01 Da tolerance
    near, _ = merge_spectra([(mz, inten), (mz * 1.000001, inten)], mz_tol=0.01)
    assert near.size < 8  # near-duplicates collapsed


def test_similarity_and_window():
    from casmi.library import SpectralLibrary
    from casmi.similarity import entropy_similarity

    a_mz = np.array([100.0, 200.0, 300.0], np.float32)
    a_i = np.array([0.5, 0.3, 0.2], np.float32)
    same = entropy_similarity(a_mz, a_i, a_mz, a_i, 0.01)
    assert same > 0.99, same
    b_mz = np.array([101.0, 201.0], np.float32)
    b_i = np.array([0.6, 0.4], np.float32)
    diff = entropy_similarity(a_mz, a_i, b_mz, b_i, 0.01)
    assert diff < same

    # molecule_target = median of finite masses
    t = SpectralLibrary.molecule_target([100.0, 101.0, np.nan, 102.0])
    assert t == 101.0


def test_features_matrix():
    from casmi.features import N_FEATURES, build_features

    assert N_FEATURES == 33
    rng = np.random.RandomState(0)
    n = 40
    bits = (rng.rand(n, 2215) < 0.05).astype(np.uint8)
    lib = rng.rand(n).astype(np.float32)
    analog = [(3, 0.8), (17, 0.5), (n + 5, 0.9)]   # out-of-range entry must be ignored
    frag = rng.rand(n).astype(np.float32)
    logits = rng.randn(2048).astype(np.float32)
    X = build_features(bits, lib, analog, frag, logits)
    assert X.shape == (n, N_FEATURES), X.shape
    assert np.isfinite(X).all()
    # no analogs / no logits still works
    X0 = build_features(bits, lib, [], frag, None)
    assert X0.shape == (n, N_FEATURES)
    assert np.isfinite(X0).all()
    # empty window
    assert build_features(bits[:0], lib[:0], [], frag[:0], None).shape == (0, N_FEATURES)


def test_fallback_and_shortlist():
    from casmi.pipeline import Pipeline

    n = 60
    lib = np.zeros(n, np.float32)
    lib[7] = 0.9
    analog = {11: 0.7}
    frag = np.zeros(n, np.float32)
    frag[7] = 0.2
    cfg = SimpleNamespace(fusion=SimpleNamespace(
        alpha_library=1.0, alpha_analog=0.8, alpha_fpnet=0.9, alpha_frag=0.4,
        lib_gate=0.9, topn=60))
    bits = np.zeros((n, 8), np.uint8)
    score = Pipeline._fallback_scores(SimpleNamespace(cfg=cfg), lib, analog, bits, None, frag)
    assert score.shape == (n,)
    # library hit at position 7 must beat the analog-only position 11
    assert score[7] > score[11] > 0, (score[7], score[11])

    # shortlist honours the cap and prefers the library hit
    fcfg = SimpleNamespace(frag=SimpleNamespace(max_candidates=10))
    top = Pipeline._frag_shortlist(n, lib, list(analog.items()), None, bits, fcfg)
    assert top.size == 10
    assert 7 in top and 11 in top
    # cap disabled -> everything
    fcfg2 = SimpleNamespace(frag=SimpleNamespace(max_candidates=0))
    assert Pipeline._frag_shortlist(n, lib, [], None, bits, fcfg2).size == n


def test_fallback_fpnet_width():
    """FPNet predicts the Morgan block only (nbits=2048) while the pool rows are
    Morgan+MACCS (2215). The fallback fpnet term must align the widths - the
    training kernel crashed on exactly this matmul when fpnet switched on."""
    from casmi.pipeline import Pipeline

    rng = np.random.RandomState(1)
    n = 30
    lib = np.zeros(n, np.float32)
    frag = np.zeros(n, np.float32)
    cfg = SimpleNamespace(fusion=SimpleNamespace(
        alpha_library=1.0, alpha_analog=0.8, alpha_fpnet=0.9, alpha_frag=0.4,
        lib_gate=0.9, topn=60))
    morgan = (rng.rand(n, 8) < 0.4).astype(np.uint8)
    wide = np.concatenate([morgan, np.zeros((n, 3), np.uint8)], axis=1)  # +MACCS tail

    # narrower logits: zero-padded tail must not poison the score
    logits = np.full(5, 2.0, np.float32)
    score = Pipeline._fallback_scores(SimpleNamespace(cfg=cfg), lib, {},
                                      wide, logits, frag)
    assert score.shape == (n,) and np.isfinite(score).all()
    assert (score > 0).any(), "fpnet term contributed nothing"
    # exact width and wider-than-pool logits both survive
    score2 = Pipeline._fallback_scores(SimpleNamespace(cfg=cfg), lib, {},
                                       morgan, np.full(8, 2.0, np.float32), frag)
    score3 = Pipeline._fallback_scores(SimpleNamespace(cfg=cfg), lib, {},
                                       morgan, rng.randn(11).astype(np.float32), frag)
    assert score2.shape == score3.shape == (n,)
    assert np.isfinite(score2).all() and np.isfinite(score3).all()


def test_ranker_roundtrip(tmp_path=None):
    import tempfile

    from casmi.ranker import RankerEnsemble, load_rows, save_rows, train_ranker
    from casmi.config import Config

    rng = np.random.RandomState(0)
    X = rng.randn(600, 33).astype(np.float32)
    X[:, 0] += rng.rand(600)            # a feature that actually separates
    Y = (X[:, 0] > np.median(X[:, 0])).astype(np.int8)
    M = (rng.rand(600) < 0.16).astype(np.int8)
    cfg = Config()
    cfg.ranker.seeds = (0,)
    cfg.ranker.priors = (0.30,)
    cfg.ranker.gbm = dict(max_depth=3, max_iter=50, learning_rate=0.1,
                          min_samples_leaf=20, l2_regularization=1.0)
    ens = train_ranker(X, Y, M, cfg)
    assert ens.is_ready and len(ens.models) == 1
    probs = ens.predict(X)
    assert probs.shape == (600,) and 0.0 <= probs.min() and probs.max() <= 1.0
    acc = float(((probs > 0.5) == Y).mean())
    assert acc > 0.7, acc

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "rows.npz")
        save_rows(X, Y, M, p)
        X2, Y2, M2 = load_rows(p)
        assert X2.shape == X.shape and np.array_equal(Y2, Y) and np.array_equal(M2, M)
        rp = os.path.join(d, "ranker.joblib")
        ens.save(rp)
        ens2 = RankerEnsemble.load(rp)
        assert np.allclose(ens2.predict(X), probs)


def test_mrr_and_submission():
    import pandas as pd

    from casmi.metric import mrr_at_k, rank_report, validate_submission

    assert mrr_at_k([["A", "B"]], ["A"], k=25) == 1.0
    assert mrr_at_k([["B", "A"]], ["A"], k=25) == 0.5
    assert mrr_at_k([["A"]], ["Z"], k=25) == 0.0
    assert abs(mrr_at_k([["B", "C", "A"]], ["A"]) - 1 / 3) < 1e-12
    # k truncates
    assert mrr_at_k([["x"] * 25 + ["A"]], ["A"], k=25) == 0.0

    sub = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "CCO;CCC"]})
    sample = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "CCO"]})
    assert validate_submission(sub, sample) == []
    bad = sub.copy()
    bad.loc[0, "molecule_id"] = "m2"
    assert any("duplicated" in p for p in validate_submission(bad, sample))
    assert any("missing" in p for p in validate_submission(sub.iloc[:1], sample))

    from casmi.chemistry import metric_key

    rep = rank_report(pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCC;CCO"]}),
                      {"m1": metric_key("CCO")})
    assert rep["rank"].iloc[0] == 2 and abs(rep["rr"].iloc[0] - 0.5) < 1e-12
    duplicate_and_invalid = pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCC;C(CC);broken;CCO"]})
    rep = rank_report(duplicate_and_invalid, {"m1": metric_key("CCO")})
    assert rep.loc[0, "rank"] == 4
    assert rep.loc[0, "rr"] == 0.25


def test_submission_padding():
    import pandas as pd

    from casmi.config import InferenceCfg
    from casmi.pipeline import finish_submission

    sample = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["", ""]})
    sub = pd.DataFrame({"molecule_id": ["a", "b"], "smiles": ["CCO;CCC", ""]})
    out = finish_submission(sub, sample, InferenceCfg())
    assert len(out) == 2
    for cell in out.smiles:
        assert len(cell.split(";")) == 25
    assert out.smiles.iloc[1].startswith("CCO")   # fallback padding


def test_config_and_workers():
    from casmi.config import Config, load_config, resolve_workers

    assert resolve_workers(4) == 4
    assert 2 <= resolve_workers(0) <= 12
    cfg = load_config(overrides={"library.max_per_structure": 5, "ranker.enabled": False})
    assert cfg.library.max_per_structure == 5
    assert cfg.ranker.enabled is False
    assert cfg.library.max_spectra is None
    try:
        cfg.update({"nope.nope": 1})
        raise AssertionError("unknown keys must raise")
    except KeyError:
        pass


def test_config_yaml_load():
    """load_config must merge a YAML file (this path crashed on scalar fields)."""
    from casmi.config import load_config

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(root, "configs", "default.yaml"),
                      {"library.max_per_structure": 5, "validation.n_sim_holdout": 150})
    assert cfg.library.max_per_structure == 5
    assert cfg.validation.n_sim_holdout == 150
    assert cfg.validation.seed == 0 and cfg.validation.sim_seed == 1
    assert list(cfg.ranker.priors) == [0.3, 0.6]
    assert cfg.library.ppm_window == 8.5
    assert cfg.paths.train.endswith("train.parquet")
    # path=None keeps working (dataclass defaults only)
    cfg2 = load_config(None, {"frag.max_candidates": 42})
    assert cfg2.frag.max_candidates == 42


def test_validation_shapes():
    from casmi.validation import TEST_COLUMNS

    assert "molecule_id" in TEST_COLUMNS and "ms2_mzs" in TEST_COLUMNS
    assert len(TEST_COLUMNS) == 12


def main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            import traceback

            print(f"FAIL {name}: {exc}")
            traceback.print_exc()
    print(f"{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
