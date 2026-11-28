import numpy as np
import pytest

from rs_embed.embedders import onthefly_galileo as gal


def test_official_stats_matches_upstream_normalizer():
    # Upstream nasaharvest/galileo Normalizer(std=True), built from
    # config/normalization.json as train.py does, maps B2 = 1000 to this value.
    x = np.full((1, 10, 2, 2), 1000.0, dtype=np.float32)
    out = gal._galileo_pretrain_normalize_s2(x)
    assert out[0, 0, 0, 0] == pytest.approx(0.39230165417785884, rel=1e-6)


def test_official_stats_maps_band_mean_to_half():
    mean = np.asarray([gal._GALILEO_S2_PRETRAIN_MEAN_STD[b][0] for b in gal._S2_10_BANDS])
    x = np.broadcast_to(mean.reshape(1, -1, 1, 1), (2, 10, 3, 3)).astype(np.float32)
    out = gal._galileo_pretrain_normalize_s2(x)
    np.testing.assert_allclose(out, 0.5, atol=1e-6)


def test_official_stats_is_the_default():
    assert gal._DEFAULT_NORM_MODE == "official_stats"
    assert gal.GalileoEmbedder().describe()["defaults"]["normalization"] == "official_stats"


def test_encoder_inputs_place_normalized_s2_bands():
    pytest.importorskip("torch", exc_type=ImportError)
    pytest.importorskip("einops", exc_type=ImportError)
    mod = gal._load_galileo_module()
    # The stats are indexed in rs-embed's band order; the encoder places bands by
    # the vendored module's order. They must agree.
    assert list(mod.S2_BANDS) == gal._S2_10_BANDS

    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 6000, size=(2, 10, 16, 16)).astype(np.float32)
    data, meta = gal._prepare_galileo_encoder_inputs(
        raw,
        image_size=16,
        patch_size=8,
        months_seq=np.array([0, 6]),
        norm_mode=gal._DEFAULT_NORM_MODE,
        mod=mod,
        device="cpu",
    )

    assert meta["normalization"] == "official_stats"
    s_t_x = data["s_t_x"].numpy()[0]  # [H,W,T,C]
    s2_idx = [list(mod.SPACE_TIME_BANDS).index(b) for b in mod.S2_BANDS]
    expected = np.transpose(gal._galileo_pretrain_normalize_s2(raw), (2, 3, 0, 1))
    np.testing.assert_allclose(s_t_x[..., s2_idx], expected, rtol=1e-6)
    other = [i for i in range(s_t_x.shape[-1]) if i not in s2_idx]
    assert not s_t_x[..., other].any()
