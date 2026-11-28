import numpy as np
import pytest

from rs_embed.core.errors import ModelError
from rs_embed.core.specs import OutputSpec, PointBuffer, TemporalSpec
from rs_embed.embedders import onthefly_prithvi as pr

# pretrained_cfg.mean/std of the released Prithvi-EO-2.0 HF config.json files.
_HF_MEAN = [1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]
_HF_STD = [2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0]


def test_standardize_matches_upstream_formula():
    mean, std = np.array(_HF_MEAN), np.array(_HF_STD)
    k = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    raw = np.broadcast_to((mean + k * std)[:, None, None], (6, 4, 4)).astype(np.float32)
    np.testing.assert_allclose(pr._prithvi_standardize(raw)[:, 0, 0], k, atol=1e-5)
    # Same per-band transform for a [T,6,H,W] series, and no clipping above 10000.
    series = np.stack([raw, np.full((6, 4, 4), 12000.0, dtype=np.float32)])
    out = pr._prithvi_standardize(series)
    np.testing.assert_allclose(out[0, :, 0, 0], k, atol=1e-5)
    np.testing.assert_allclose(out[1, :, 0, 0], (12000.0 - mean) / std, rtol=1e-5)


def test_nodata_pixels_get_upstream_nodata_value():
    raw = np.full((6, 2, 2), 1500.0, dtype=np.float32)
    raw[:, 0, 0] = 0.0  # provider fill (all bands 0)
    raw[2, 0, 1] = np.nan  # one non-finite band
    raw[0, 1, 0] = 0.0  # a dark band in a valid pixel stays real data
    out = pr._prithvi_standardize(raw)
    assert np.all(out[:, 0, 0] == np.float32(0.0001))
    assert np.all(out[:, 0, 1] == np.float32(0.0001))
    assert out[0, 1, 0] == pytest.approx(-_HF_MEAN[0] / _HF_STD[0], rel=1e-5)


def test_loaded_config_stats_are_checked():
    pr._check_prithvi_norm_stats({"mean": _HF_MEAN, "std": _HF_STD}, "config.json")
    with pytest.raises(ModelError, match="standardizes with"):
        pr._check_prithvi_norm_stats({"mean": _HF_MEAN, "std": [1.0] * 6}, "config.json")
    with pytest.raises(ModelError):
        pr._check_prithvi_norm_stats({}, "config.json")


def test_single_and_batch_paths_feed_the_same_standardized_input(monkeypatch):
    emb = pr.PrithviEOV2S2_6B_Embedder()
    spatial = PointBuffer(lon=10.0, lat=20.0, buffer_m=256)
    temporal = TemporalSpec.range("2022-06-01", "2022-09-01")
    raw = np.random.default_rng(0).uniform(0, 6000, size=(6, 16, 16)).astype(np.float32)
    raw[:, 0, 0] = 0.0
    seen = {}

    monkeypatch.setenv("RS_EMBED_PRITHVI_PREP", "pad")
    monkeypatch.setattr(pr, "_load_prithvi", lambda *a, **k: (object(), {"repo_id": "r"}, "cpu"))

    def _single(model, x_chw, **kw):
        seen["single"] = x_chw.copy()
        return np.zeros((2, 4), dtype=np.float32)

    def _batch(model, x_bchw, **kw):
        seen["batch"] = x_bchw[0].copy()
        return [np.zeros((2, 4), dtype=np.float32) for _ in range(len(x_bchw))]

    monkeypatch.setattr(pr, "_prithvi_forward_tokens", _single)
    monkeypatch.setattr(pr, "_prithvi_forward_tokens_batch", _batch)
    cfg = {"temporal_mode": "single"}

    out = emb.get_embedding(
        spatial=spatial,
        temporal=temporal,
        sensor=None,
        output=OutputSpec.pooled(),
        backend="gee",
        input_chw=raw,
        model_config=cfg,
    )
    emb.get_embeddings_batch_from_inputs(
        spatials=[spatial], input_chws=[raw], temporal=temporal, model_config=cfg
    )

    expected = pr._prithvi_standardize(raw)
    np.testing.assert_allclose(seen["single"], expected, rtol=1e-6)
    np.testing.assert_allclose(seen["batch"], expected, rtol=1e-6)
    assert out.meta["normalization"] == "pretrain_mean_std"
