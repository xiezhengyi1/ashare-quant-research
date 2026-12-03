from types import SimpleNamespace

import numpy as np

from quantlab.alpha import core_runner, v2data


def test_same_shape_different_pool_does_not_reuse_preprocessed_features(tmp_path, monkeypatch):
    monkeypatch.setattr(v2data, "ALPHA_CACHE", tmp_path)
    cfg = {"features": {"winsor_mad": None, "cs_norm": "none", "neutralize": "none", "ts_norm": "none", "extra": []}}
    original = np.ones((4, 2), dtype=np.float32)
    changed = original * 7
    first = SimpleNamespace(meta={"base_key": "pool_a"})
    second = SimpleNamespace(meta={"base_key": "pool_b"})
    core_runner.shared_preprocess(first, original, cfg, verbose=False)
    actual, _ = core_runner.shared_preprocess(second, changed, cfg, verbose=False)
    np.testing.assert_array_equal(actual, changed)
