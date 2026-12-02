"""Unit tests that need no data: metrics, fusion invariances, two-bond enumeration and the forward likelihood."""
import os
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twoexpert import controls, fusion, metrics  # noqa: E402


def test_tie_credit():
    s = np.array([[1., 1., 0., -np.inf]])
    y = np.array([[True, False, False, False]])
    assert metrics.hit1(s, y)[0] == .5
    assert metrics.hitk(s, y, 2)[0] == 1.


def test_fusion_is_order_invariant():
    rng = np.random.default_rng(0)
    n = 40
    valid = np.zeros((n, 256), bool)
    for i in range(n):
        valid[i, :rng.integers(2, 30)] = True
    a, b, f = (np.where(valid, rng.normal(size=valid.shape), -np.inf) for _ in range(3))
    y = np.zeros_like(valid)
    y[np.arange(n), 0] = True
    sodium = rng.random(n) < .3
    keys = np.array([f"M{i // 2}" for i in range(n)])
    X, floors = fusion.features(a, b, f, valid)
    W = fusion.fit(X.astype(np.float32), valid, y, sodium, keys)
    s = fusion.score(X, valid, sodium, W)
    p, perm = controls.permute_lists(dict(a=a, b=b, f=f, y=y), valid, 1)
    Xp, _ = fusion.features(p["a"], p["b"], p["f"], valid, floors)
    sp = fusion.score(Xp, valid, sodium, W)
    assert np.allclose(np.take_along_axis(sp, np.argsort(perm, 1), 1)[valid], s[valid], atol=1e-5)
    assert np.allclose(metrics.hit1(sp, p["y"]), metrics.hit1(s, y))


def test_shortlist_size():
    s = np.where(np.arange(256) < 100, np.random.default_rng(1).normal(size=(3, 256)), -np.inf)
    assert (fusion.shortlist(s).sum(1) == 32).all()
    narrow = np.array([[1., -np.inf, 2.], [-np.inf, 4., 5.]])
    np.testing.assert_array_equal(fusion.shortlist(narrow), np.isfinite(narrow))


def test_cascade_fit_excludes_outer_fold(monkeypatch):
    from twoexpert.validation import stage1_plan, stage2_oof

    keys = np.repeat(np.array(list("abcdef")), 2)
    shape = (len(keys), 4)
    rng = np.random.default_rng(84)
    d = dict(keys=keys, sodium=np.zeros(len(keys), bool))
    for name in ("mist_balanced", "mist_whiten", "forward1"):
        d[name] = rng.normal(size=shape)
    d["labels"] = np.zeros(shape, bool)
    d["labels"][:, 0] = True

    def predict(data):
        fold_ids, scores = stage1_plan(data)
        shortlists = np.array([fusion.shortlist(s, 3) for s in scores])
        return fold_ids, scores, stage2_oof(data, fold_ids, shortlists, data["forward1"])

    def fit(X, mask, labels, sodium, keys):
        return np.tile(X[labels].mean(0), (2, 1))

    monkeypatch.setattr(fusion, "fit", fit)
    fold_ids, first, final = predict(d)
    held = fold_ids == 0
    altered = dict(d, labels=d["labels"].copy())
    altered["labels"][held] = np.roll(altered["labels"][held], 1, axis=1)
    _, other_first, other_final = predict(altered)
    np.testing.assert_array_equal(first[0], other_first[0])
    np.testing.assert_array_equal(final[held], other_final[held])


def test_two_bond_middle_product():
    """Chain C-C-C-O: cutting the two bonds around the middle carbon gives a CH2 product."""
    from twoexpert.library import _numba_tokens, CODE_MASS, H_MASS
    enum = _numba_tokens()
    elem = np.array([1, 1, 1, 3], np.int64)
    nh = np.array([3., 2., 2., 1.])
    bu, bv = np.array([0, 1, 2]), np.array([1, 2, 3])
    om, ok, oa = np.empty(100), np.empty(100, np.uint8), np.empty((100, 4), np.int64)
    k = enum(elem, nh, bu, bv, np.ones(3, bool), np.zeros(3, bool), H_MASS, CODE_MASS, om, ok, oa)
    assert k > 0
    assert np.isclose(om[:k], CODE_MASS[1] + 2 * H_MASS).any()


def test_forward_likelihood_prefers_explained_peaks():
    """One spectrum, two toy candidates: the one whose hypotheses sit on the peaks scores higher."""
    import torch
    from twoexpert import model as M
    from twoexpert.matching import pair_bundle
    from twoexpert.spectra import measurements

    class Lib:
        pass
    lib = Lib()
    lib.ids = np.array([0, 1])
    lib.hyp = np.array([0, 2, 4])
    lib.atom_off = np.array([0, 2, 4])
    lib.edge_off = np.array([0, 2, 4])
    lib.mass = np.array([50., 80., 60., 90.], np.float32)
    lib.kind = np.array([1, 1, 1, 1], np.uint8)
    lib.ret = np.array([0, 1, 0, 1], np.uint16)
    lib.lost = np.array([1, 0, 1, 0], np.uint16)
    lib.atom = np.ones((4, 8), np.uint8)
    lib.edge = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], np.uint16)
    lib.bond = np.zeros((4, 3), np.uint8)
    peaks = np.zeros((1, 61, 2), np.float32)
    peaks[0, 0] = (150., 1.1)
    peaks[0, 1:3, 0] = np.array([50., 80.]) + 1.00727647
    peaks[0, 1:3, 1] = 1.
    cond = np.array([5])
    b = pair_bundle(np.array([0, 0]), np.array([0, 1]), cond, measurements(peaks, cond), lib)
    torch.manual_seed(0)
    m = M.build(np.zeros((20, 30), np.float32), np.full(20, -3., np.float32)).eval()
    s = M.score_bundle([m], b, lib)
    assert s[0] > s[1]
