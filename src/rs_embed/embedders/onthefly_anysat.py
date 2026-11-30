from __future__ import annotations

import importlib
import math
import os
from datetime import date
from functools import lru_cache
from typing import Any

import numpy as np

from ..core.embedding import Embedding
from ..core.errors import ModelError
from ..core.registry import register
from ..core.specs import (
    ModelInputSpec,
    OutputSpec,
    SensorSpec,
    SpatialSpec,
    TemporalSpec,
)
from ..core.types import EmbedderCapabilities
from ..providers import ProviderBase
from ..providers.fetch import (
    count_distinct_frames,
    frame_diversity_meta,
    sensor_fetch_kwargs,
)
from ..providers.fetch import (
    fetch_multiframe_patch_raw_tchw as _fetch_multiframe_patch_raw_tchw,
)
from ..providers.resolution import (
    is_provider_backend,
)
from ..tools.normalization import (
    coerce_input_to_tchw as _coerce_input_to_tchw,
)
from ..tools.runtime import (
    load_cached_with_device as _load_cached_with_device,
)
from ..tools.runtime import (
    move_model_to_device as _move_model_to_device,
)
from ..tools.shape import (
    crop_grid_for_output,
    geo_roi_from_meta,
    pool_for_output,
    prepare_square,
    roi_fetch_meta,
    roi_is_full,
    square_fetch_batch,
)
from ..tools.spatial import square_spatial
from ..tools.temporal import (
    FramePlan,
    TemporalRegime,
    check_frame_timeline,
    equal_frame_plan,
    resolve_frame_timeline,
)
from .base import EmbedderBase
from .config import model_config_value, resolve_config_positive_int
from .meta import build_meta, temporal_to_range
from .onthefly_clay import _CLAY_S2_STATS_BY_BAND
from .shared import grid_to_dataarray, hf_hub_download_cache_first, verify_loaded_params


def ensure_torch() -> None:
    try:
        import torch  # noqa: F401
    except Exception as e:
        raise ModelError("This embedder requires torch installed.") from e


_S2_10_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# AnySat's own ``patch_size`` argument is in meters at its nominal S2 resolution
# (``AnySat.res["s2"]``): ``patch_size // 10`` is the patch side in pixels.
_ANYSAT_S2_RES_M = 10
_DEFAULT_PATCH_SIZE = 1  # pixels per patch side → AnySat patch_size=10


def _resize_tchw(x_tchw: np.ndarray, *, out_hw: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Make a [T,C,H,W] stack square ``out_hw`` without aspect-ratio distortion.

    A rectangular ROI is reflect-padded to square before resizing (see
    :mod:`rs_embed.tools.shape`) rather than stretched. Returns ``(out,
    shape_prep)``; the record maps ROI windows into the model's frame.
    """
    if x_tchw.ndim != 4:
        raise ModelError(f"Expected [T,C,H,W], got {x_tchw.shape}")
    out, meta = prepare_square(x_tchw, size=int(out_hw), shape_adjust="pad")
    return out, meta["shape_prep"]


# AnySat standardizes every dataset, in pretraining and downstream alike, with
# fixed per-band mean/std computed on that dataset's raw DN (upstream
# compute_norm_vals in TreeSAT.py, Pastis.py). rs-embed's inputs are global GEE
# S2 L2A composites, so the default uses Clay v1.5's published global S2 L2A
# statistics as that dataset's estimate.
_GLOBAL_L2A_S2_MEAN = np.array(
    [_CLAY_S2_STATS_BY_BAND[b][0] for b in _S2_10_BANDS], dtype=np.float32
)
_GLOBAL_L2A_S2_STD = np.array(
    [_CLAY_S2_STATS_BY_BAND[b][1] for b in _S2_10_BANDS], dtype=np.float32
)

# The only S2 statistics upstream publishes: TreeSatAI-TS (demo.ipynb; German
# forests, 2020, cloudy scenes included), in _S2_10_BANDS order.
_TREESATAI_S2_MEAN = np.array(
    [
        4304.330,
        4159.267,
        4057.777,
        4328.951,
        4571.221,
        4644.871,
        4837.247,
        4700.258,
        2823.264,
        2319.970,
    ],
    dtype=np.float32,
)
_TREESATAI_S2_STD = np.array(
    [
        3537.998,
        3324.235,
        3270.070,
        3250.530,
        2897.391,
        2754.497,
        2821.521,
        2625.952,
        1731.563,
        1549.303,
    ],
    dtype=np.float32,
)

_FIXED_STATS_NORM_MODES = {
    "global_l2a_stats": (_GLOBAL_L2A_S2_MEAN, _GLOBAL_L2A_S2_STD),
    "treesatai_stats": (_TREESATAI_S2_MEAN, _TREESATAI_S2_STD),
}
_DEFAULT_NORM_MODE = "global_l2a_stats"


def _normalize_series(x_tchw: np.ndarray, *, mode: str) -> np.ndarray:
    mode_l = str(mode).lower().strip()
    x = x_tchw.astype(np.float32, copy=False)
    if mode_l in ("none", "off", "raw"):
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    stats = _FIXED_STATS_NORM_MODES.get(mode_l)
    if stats is not None:
        mean, std = stats
        if x.ndim != 4 or x.shape[1] != mean.shape[0]:
            raise ModelError(
                f"AnySat normalization '{mode_l}' expects TCHW with C={mean.shape[0]} "
                f"({', '.join(_S2_10_BANDS)}), got shape {tuple(x.shape)}."
            )
        x = (x - mean[None, :, None, None]) / std[None, :, None, None]
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if mode_l in ("unit", "unit_scale", "reflectance"):
        x = np.clip(x / 10000.0, 0.0, 1.0)
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if mode_l in ("per_tile_zscore", "zscore", "tile_zscore"):
        mu = np.nanmean(x, axis=(0, 2, 3), keepdims=True)
        sigma = np.nanstd(x, axis=(0, 2, 3), keepdims=True)
        sigma = np.where(np.isfinite(sigma), sigma, 0.0)
        sigma = np.maximum(sigma, 1e-6)
        x = (x - mu) / sigma
        return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    raise ModelError(
        f"Unknown AnySat normalization mode '{mode}'. "
        "Use one of: global_l2a_stats, treesatai_stats, per_tile_zscore, unit_scale, none."
    )


def _doy0_from_iso(iso_date: str) -> int:
    d = date.fromisoformat(str(iso_date))
    # AnySat docs: 01/01 -> 0 ; 31/12 -> 364
    doy0 = int(d.timetuple().tm_yday) - 1
    return max(0, min(364, doy0))


def _normalize_anysat_model_size(model_size: Any) -> str:
    raw = str(model_size).strip().lower()
    aliases = {
        "b": "base",
        "base": "base",
    }
    resolved = aliases.get(raw)
    if resolved is None:
        raise ModelError(
            f"Unknown AnySat variant='{model_size}'. rs-embed currently exposes only "
            "variant='base' because the published Hugging Face weights wired by this "
            "adapter are base-only."
        )
    return resolved


def _normalize_anysat_grid_feature_mode(value: Any) -> str:
    raw = str(value).strip().lower()
    aliases = {
        "dense": "dense",
        "subpatch": "dense",
        "subpatches": "dense",
        "patch": "patch",
        "patches": "patch",
    }
    resolved = aliases.get(raw)
    if resolved is None:
        raise ModelError(
            f"Unknown AnySat grid_feature_mode={value!r} (expected one of: dense, patch)."
        )
    return resolved


def _normalize_anysat_pooled_source(value: Any) -> str:
    raw = str(value).strip().lower()
    aliases = {
        "patch": "patch",
        "grid": "patch",
        "tile": "tile",
        "native": "tile",
        "model": "tile",
    }
    resolved = aliases.get(raw)
    if resolved is None:
        raise ModelError(f"Unknown AnySat pooled_source={value!r} (expected one of: patch, tile).")
    return resolved


def _resolve_anysat_frames(default_frames: int) -> int:
    """Frames per series: ``RS_EMBED_ANYSAT_FRAMES``, else *default_frames*."""
    return max(1, int(os.environ.get("RS_EMBED_ANYSAT_FRAMES", str(default_frames))))


def _resolve_anysat_runtime_config(
    *,
    model_config: dict[str, Any] | None,
    default_frames: int,
) -> dict[str, Any]:
    model_size_v = model_config_value(model_config, "variant")
    if model_size_v is None:
        model_size_v = os.environ.get("RS_EMBED_ANYSAT_MODEL_SIZE", "base")
    model_size = _normalize_anysat_model_size(model_size_v)

    flash_attn = os.environ.get("RS_EMBED_ANYSAT_FLASH_ATTN", "0").strip() in {
        "1",
        "true",
        "True",
    }

    pretrained = os.environ.get("RS_EMBED_ANYSAT_PRETRAINED", "1").strip() not in {
        "0",
        "false",
        "False",
    }

    image_size = int(os.environ.get("RS_EMBED_ANYSAT_IMG", "24"))

    # The S2 projector unfolds patch_size x patch_size pixel blocks and drops a
    # remainder silently, which would shift the grid against the ROI window.
    patch_size = resolve_config_positive_int(
        model_config,
        "patch_size",
        env_var="RS_EMBED_ANYSAT_PATCH_SIZE",
        default=_DEFAULT_PATCH_SIZE,
        model_name="AnySat",
    )
    if image_size > 0 and image_size % patch_size != 0:
        raise ModelError(
            f"AnySat image_size ({image_size}) must be divisible by patch_size ({patch_size})."
        )

    n_frames = _resolve_anysat_frames(default_frames)

    norm_mode = os.environ.get("RS_EMBED_ANYSAT_NORM", _DEFAULT_NORM_MODE).strip()

    grid_feature_mode_v = model_config_value(model_config, "grid_feature_mode")
    if grid_feature_mode_v is None:
        grid_feature_mode_v = os.environ.get("RS_EMBED_ANYSAT_GRID_MODE", "dense")
    grid_feature_mode = _normalize_anysat_grid_feature_mode(grid_feature_mode_v)

    pooled_source_v = model_config_value(model_config, "pooled_source")
    if pooled_source_v is None:
        pooled_source_v = os.environ.get("RS_EMBED_ANYSAT_POOLED_SOURCE", "patch")
    pooled_source = _normalize_anysat_pooled_source(pooled_source_v)

    ckpt_path = os.environ.get("RS_EMBED_ANYSAT_CKPT")
    ckpt_path = ckpt_path or None

    hf_repo = os.environ.get("RS_EMBED_ANYSAT_HF_REPO", "g-astruc/AnySat").strip()

    hf_filename = os.environ.get("RS_EMBED_ANYSAT_HF_FILE", "models/AnySat.pth").strip()

    hf_cache_dir = os.environ.get(
        "RS_EMBED_ANYSAT_CACHE_DIR",
        os.path.join("~", ".cache", "rs_embed", "anysat"),
    )

    hf_min_bytes = int(os.environ.get("RS_EMBED_ANYSAT_CKPT_MIN_BYTES", str(50 * 1024 * 1024)))

    return {
        "model_size": model_size,
        "flash_attn": bool(flash_attn),
        "pretrained": bool(pretrained),
        "image_size": int(image_size),
        "patch_size": int(patch_size),
        "patch_size_m": _ANYSAT_S2_RES_M * int(patch_size),
        "n_frames": int(n_frames),
        "norm_mode": norm_mode,
        "grid_feature_mode": grid_feature_mode,
        "pooled_source": pooled_source,
        "ckpt_path": ckpt_path,
        "hf_repo": hf_repo,
        "hf_filename": hf_filename,
        "hf_cache_dir": hf_cache_dir,
        "hf_min_bytes": int(hf_min_bytes),
    }


def _doy0_from_dates(dates: tuple[str, ...]) -> np.ndarray:
    """AnySat 0-based day of year of each frame date."""
    return np.array([_doy0_from_iso(d) for d in dates], dtype=np.int64)


def _fetch_s2_10_raw_tchw(
    provider: ProviderBase,
    spatial: SpatialSpec,
    temporal: TemporalSpec,
    *,
    sensor: SensorSpec,
    n_frames: int = 8,
) -> np.ndarray:
    raw = _fetch_multiframe_patch_raw_tchw(
        provider,
        spatial=spatial,
        temporal=temporal,
        n_frames=int(n_frames),
        **sensor_fetch_kwargs(sensor),
    )
    return np.clip(raw, 0.0, 10000.0).astype(np.float32)


@lru_cache(maxsize=8)
def _load_anysat_hub_module():
    try:
        mod = importlib.import_module("rs_embed.embedders._vendor.anysat.hubconf")
        _ = mod.AnySat
    except Exception as e:
        raise ModelError(
            "Failed to import vendored AnySat runtime. Install missing dependencies: torch, einops."
        ) from e
    return mod


@lru_cache(maxsize=4)
def _download_anysat_ckpt(
    *,
    hf_repo: str,
    filename: str,
    cache_dir: str | None,
    min_bytes: int,
) -> str:
    p = hf_hub_download_cache_first(repo_id=hf_repo, filename=filename, cache_dir=cache_dir)
    if not os.path.exists(p):
        raise ModelError(f"Failed to download AnySat checkpoint: {hf_repo}/{filename}")
    sz = os.path.getsize(p)
    if sz < int(min_bytes):
        raise ModelError(f"Downloaded AnySat checkpoint looks too small ({sz} bytes): {p}")
    return p


def _load_ckpt_state_dict(ckpt_path: str) -> dict[str, Any]:
    ensure_torch()
    import torch

    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        return obj["state_dict"]
    if isinstance(obj, dict):
        return obj
    raise ModelError(f"Unsupported checkpoint format at {ckpt_path}")


@lru_cache(maxsize=6)
def _load_anysat_cached(
    *,
    model_size: str,
    flash_attn: bool,
    pretrained: bool,
    ckpt_path: str | None,
    hf_repo: str,
    hf_filename: str,
    hf_cache_dir: str | None,
    hf_min_bytes: int,
    dev: str,
) -> tuple[Any, dict[str, Any]]:
    ensure_torch()

    hub = _load_anysat_hub_module()
    if not hasattr(hub, "AnySat"):
        raise ModelError("Vendored AnySat runtime does not expose class AnySat.")

    if ckpt_path:
        ckpt_local = os.path.expanduser(ckpt_path)
        if not os.path.exists(ckpt_local):
            raise ModelError(f"AnySat checkpoint not found: {ckpt_local}")
        if os.path.getsize(ckpt_local) < 50 * 1024 * 1024:
            raise ModelError(f"AnySat checkpoint seems too small: {ckpt_local}")
        model = hub.AnySat(model_size=model_size, flash_attn=bool(flash_attn), device=dev)
        sd = _load_ckpt_state_dict(ckpt_local)
        model.model.load_state_dict(sd, strict=True)
        loaded_from = ckpt_local
    else:
        if pretrained:
            ckpt_local = _download_anysat_ckpt(
                hf_repo=hf_repo,
                filename=hf_filename,
                cache_dir=hf_cache_dir,
                min_bytes=hf_min_bytes,
            )
            model = hub.AnySat(model_size=model_size, flash_attn=bool(flash_attn), device=dev)
            sd = _load_ckpt_state_dict(ckpt_local)
            model.model.load_state_dict(sd, strict=True)
            loaded_from = f"hf://{hf_repo}/{hf_filename}"
        else:
            model = hub.AnySat(model_size=model_size, flash_attn=bool(flash_attn), device=dev)
            loaded_from = "random_init"

    model = _move_model_to_device(model, dev, model_name="AnySat")

    wstats = verify_loaded_params(
        model,
        model_name="AnySat",
        no_params_msg="AnySat model has no parameters; cannot verify load.",
        nonfinite_msg="AnySat parameters contain NaN/Inf; checkpoint load likely failed.",
    )

    meta = {
        "model_size": str(model_size),
        "flash_attn": bool(flash_attn),
        "pretrained": bool(pretrained),
        "loaded_from": loaded_from,
        "model_source": "vendored_rs_embed_runtime",
        "device": dev,
        **wstats,
    }
    return model, meta


def _load_anysat(
    *,
    model_size: str,
    flash_attn: bool,
    pretrained: bool,
    ckpt_path: str | None,
    hf_repo: str,
    hf_filename: str,
    hf_cache_dir: str | None,
    hf_min_bytes: int,
    device: str,
) -> tuple[Any, dict[str, Any], str]:
    (loaded, dev) = _load_cached_with_device(
        _load_anysat_cached,
        device=device,
        model_size=str(model_size),
        flash_attn=bool(flash_attn),
        pretrained=bool(pretrained),
        ckpt_path=(os.path.expanduser(ckpt_path) if ckpt_path else None),
        hf_repo=str(hf_repo),
        hf_filename=str(hf_filename),
        hf_cache_dir=(os.path.expanduser(hf_cache_dir) if hf_cache_dir else None),
        hf_min_bytes=int(hf_min_bytes),
    )
    model, meta = loaded
    return model, meta, dev


def _prepare_anysat_s2_input(
    raw_tchw: np.ndarray,
    *,
    image_size: int,
    patch_size: int,
    doy0_values: np.ndarray,
    norm_mode: str,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Model inputs for AnySat's S2 branch, plus the squaring record (``None``
    when the input is fed at its own size)."""
    ensure_torch()
    import torch

    if raw_tchw.ndim != 4 or int(raw_tchw.shape[1]) != 10:
        raise ModelError(f"AnySat s2 expects [T,10,H,W], got shape={raw_tchw.shape}")
    x_tchw = raw_tchw.astype(np.float32, copy=False)

    shape_prep = None
    if image_size > 0 and (x_tchw.shape[-1] != image_size or x_tchw.shape[-2] != image_size):
        x_tchw, shape_prep = _resize_tchw(x_tchw, out_hw=image_size)
    # Only reachable when fed at its own size (image_size <= 0): a resize target
    # is checked against patch_size when the runtime config is resolved.
    h, w = (int(v) for v in x_tchw.shape[-2:])
    if h % int(patch_size) or w % int(patch_size):
        raise ModelError(
            f"AnySat input ({h}x{w}) must be divisible by patch_size ({patch_size}); "
            "set RS_EMBED_ANYSAT_IMG to a multiple of it."
        )

    x_tchw = _normalize_series(x_tchw, mode=norm_mode)
    t = int(x_tchw.shape[0])
    doy = np.asarray(doy0_values, dtype=np.int64).reshape(-1)
    if doy.size == 0:
        doy = np.full((t,), 182, dtype=np.int64)
    if doy.size < t:
        doy = np.concatenate([doy, np.full((t - doy.size,), int(doy[-1]), dtype=np.int64)], axis=0)
    elif doy.size > t:
        doy = doy[:t]
    dates = doy[None, :]

    return {
        "s2": torch.from_numpy(x_tchw[None, ...]).to(device),  # [1,T,10,H,W]
        "s2_dates": torch.from_numpy(dates).to(device),  # [1,T]
    }, shape_prep


def _anysat_spatial_features(
    model: Any,
    s2_input: dict[str, Any],
    *,
    patch_size_m: int,
    feature_mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    ensure_torch()
    import torch

    native_output = str(feature_mode).strip().lower()
    if native_output not in {"patch", "dense"}:
        raise ModelError(
            f"Unknown AnySat feature_mode={feature_mode!r} (expected 'patch' or 'dense')."
        )

    with torch.no_grad():
        out = model(s2_input, patch_size=int(patch_size_m), output=native_output)

    if not hasattr(out, "ndim") or int(out.ndim) != 4:
        raise ModelError(
            "AnySat output="
            f"{native_output!r} returned unexpected shape/type: {type(out)} {getattr(out, 'shape', None)}"
        )

    # AnySat spatial outputs are [B,H,W,D] for both patch and dense.
    if int(out.shape[0]) != 1:
        raise ModelError(f"AnySat embedder expects B=1 per call, got {tuple(out.shape)}")
    arr = out[0].detach().float().cpu().numpy().astype(np.float32)  # [H,W,D]
    grid = np.transpose(arr, (2, 0, 1)).astype(np.float32)  # [D,H,W]
    meta = {
        "feature_mode": native_output,
        "native_output_hw": (int(arr.shape[0]), int(arr.shape[1])),
        "feature_dim": int(arr.shape[2]),
        "patch_size_m": int(patch_size_m),
    }
    if native_output == "patch":
        meta["patch_output_hw"] = meta["native_output_hw"]
    else:
        meta["dense_output_hw"] = meta["native_output_hw"]
    return grid, meta


def _anysat_tile_features(
    model: Any,
    s2_input: dict[str, Any],
    *,
    patch_size_m: int,
    with_patch_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """AnySat's tile vector, plus its patch-token grid ``(D, H, W)`` when asked.

    The tile vector is the transformer's CLS token. ``with_patch_grid`` runs
    ``output="all"`` instead, whose tokens are that CLS token followed by the
    patch tokens in row-major order, so one forward gives both.
    """
    ensure_torch()
    import torch

    native_output = "all" if with_patch_grid else "tile"
    with torch.no_grad():
        out = model(s2_input, patch_size=int(patch_size_m), output=native_output)

    want_ndim = 3 if with_patch_grid else 2
    if not hasattr(out, "ndim") or int(out.ndim) != want_ndim:
        raise ModelError(
            f"AnySat output={native_output!r} returned unexpected shape/type: "
            f"{type(out)} {getattr(out, 'shape', None)}"
        )
    if int(out.shape[0]) != 1:
        raise ModelError(f"AnySat embedder expects B=1 per call, got {tuple(out.shape)}")

    arr = out[0].detach().float().cpu().numpy().astype(np.float32)
    grid = None
    if with_patch_grid:
        vec, patch = arr[0], arr[1:]
        side = int(round(math.sqrt(patch.shape[0])))
        if side * side != patch.shape[0]:
            raise ModelError(
                f"AnySat output='all' has {patch.shape[0]} patch tokens, not a square."
            )
        grid = patch.reshape(side, side, -1).transpose(2, 0, 1)
    else:
        vec = arr
    meta = {
        "pooled_source": "tile",
        "feature_dim": int(vec.shape[0]),
        "patch_size_m": int(patch_size_m),
    }
    return vec, grid, meta


@register("anysat")
class AnySatEmbedder(EmbedderBase):
    # AnySat needs a square token grid → base.fetch_input enlarges a rectangular
    # ROI to a square of real imagery; the output is cropped back to the ROI.
    _requires_square_input = True
    _fixed_input_bands = True
    # Frames are dated by day of year (bin midpoints when derived from a window).
    _temporal_regime = TemporalRegime(anchor="mid")
    DEFAULT_FETCH_WORKERS = 8
    DEFAULT_FRAMES = 8
    _allow_auto_backend = True

    input_spec = ModelInputSpec.from_product(
        "s2_l2a",
        bands=tuple(_S2_10_BANDS),
        scale_m=10,
        cloudy_pct=30,
        temporal_mode="multi",
        n_frames=8,
        image_size=24,
        expected_channels=10,
    )

    # Explicit pipeline-routing capabilities; the contract test asserts these
    # match the actual method signatures (tests/test_capabilities_contract.py).
    capabilities = EmbedderCapabilities(
        input_chw=True,
        fetch_meta=True,
        batch_fetch_metas=True,
        model_config_single=True,
        model_config_batch=True,
        model_config_batch_inputs=True,
    )

    def describe(self) -> dict[str, Any]:
        return {
            "type": "on_the_fly",
            "backend": ["provider"],
            "inputs": self.input_spec.describe_inputs(),
            "temporal": {"mode": "range"},
            "output": ["pooled", "grid"],
            "defaults": {
                "model_size": "base",
                "variant": "base",
                "patch_size": _DEFAULT_PATCH_SIZE,
                "image_size": self.input_spec.image_size,
                "n_frames": self.DEFAULT_FRAMES,
                "scale_m": self.input_spec.scale_m,
                "cloudy_pct": self.input_spec.cloudy_pct,
                "composite": self.input_spec.composite,
                "normalization": _DEFAULT_NORM_MODE,
                "grid_feature_mode": "dense",
                "pooled_source": "patch",
            },
            "model_config": {
                "variant": {
                    "type": "string",
                    "default": "base",
                    "choices": ["base"],
                },
                "patch_size": {
                    "type": "int",
                    "default": _DEFAULT_PATCH_SIZE,
                    "description": (
                        "Patch side in pixels (AnySat's own patch_size = 10 m x this). "
                        "image_size must be divisible by it. Larger = fewer, coarser patch tokens."
                    ),
                },
                "grid_feature_mode": {
                    "type": "string",
                    "default": "dense",
                    "choices": ["dense", "patch"],
                },
                "pooled_source": {
                    "type": "string",
                    "default": "patch",
                    "choices": ["patch", "tile"],
                },
            },
            "notes": [
                "AnySat expects S2 time-series + day-of-year dates.",
                "This adapter builds T frames by splitting TemporalSpec.range into equal sub-windows.",
                "Loads AnySat from a vendored local runtime and optional Hugging Face checkpoint.",
                "grid output defaults to AnySat output='dense'; pooled defaults to patch-grid pooling but can opt into native tile output.",
                "patch_size sets the patch-token grid (image_size / patch_size per side); the dense grid stays at pixel resolution.",
            ],
        }

    @staticmethod
    def _default_sensor() -> SensorSpec:
        return AnySatEmbedder.input_spec.to_sensor_spec()

    def sample_frames(
        self, temporal: TemporalSpec, model_config: dict[str, Any] | None = None
    ) -> FramePlan:
        """``RS_EMBED_ANYSAT_FRAMES`` (default 8) equal sub-windows of the window."""
        return equal_frame_plan(temporal, _resolve_anysat_frames(self.DEFAULT_FRAMES))

    @staticmethod
    def _resolve_fetch_workers(n_items: int) -> int:
        v = int(
            os.environ.get(
                "RS_EMBED_ANYSAT_FETCH_WORKERS",
                str(AnySatEmbedder.DEFAULT_FETCH_WORKERS),
            )
        )
        return max(1, min(int(n_items), v))

    def get_embedding(
        self,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        sensor: SensorSpec | None,
        output: OutputSpec,
        backend: str,
        device: str = "auto",
        input_chw: np.ndarray | None = None,
        model_config: dict[str, Any] | None = None,
        fetch_meta: dict[str, Any] | None = None,
    ) -> Embedding:
        if not is_provider_backend(backend, allow_auto=True):
            raise ModelError("anysat expects a provider backend (or 'auto').")

        ss = self.resolve_input_sensor(sensor)
        t = temporal_to_range(temporal)
        # Fetch-square ROI window: from the direct fetch, or carried in fetch_meta
        # when the API prefetched a square. The output grid is cropped back to it.
        geo_roi = geo_roi_from_meta(fetch_meta)
        runtime_cfg = _resolve_anysat_runtime_config(
            model_config=model_config,
            default_frames=self.DEFAULT_FRAMES,
        )
        n_frames = int(runtime_cfg["n_frames"])
        plan = self.plan_frames(t, model_config)
        model_size = str(runtime_cfg["model_size"])
        flash_attn = bool(runtime_cfg["flash_attn"])
        image_size = int(runtime_cfg["image_size"])
        norm_mode = str(runtime_cfg["norm_mode"])
        grid_feature_mode = str(runtime_cfg["grid_feature_mode"])
        pooled_source = str(runtime_cfg["pooled_source"])
        patch_size = int(runtime_cfg["patch_size"])
        patch_size_m = int(runtime_cfg["patch_size_m"])

        if input_chw is None:
            provider = self._get_provider(backend)
            spatial, geo_roi = square_spatial(spatial)  # enlarge rectangle to square
            raw_tchw = _fetch_s2_10_raw_tchw(
                provider,
                spatial,
                t,
                sensor=ss,
                n_frames=plan.n_frames,
            )
            source_frames = int(raw_tchw.shape[0])
        else:
            # Preserve a provided time series' own T (the prefetch may have
            # fetched a different frame count than the runtime config): the
            # date encodings below follow raw_tchw.shape[0], so truncating to
            # n_frames here would misalign frames against their dates.
            raw = np.asarray(input_chw)
            source_frames = int(raw.shape[0]) if raw.ndim == 4 else 1
            raw_tchw = _coerce_input_to_tchw(
                input_chw,
                expected_channels=10,
                n_frames=source_frames if raw.ndim == 4 else n_frames,
                model_name="anysat",
            )

        # Frame diversity of the series actually fed to the encoder (tiles preserve
        # the back-filled duplicates), so it lands on the tiled path too.
        diversity_meta = frame_diversity_meta(
            n_requested=int(raw_tchw.shape[0]),
            n_distinct=count_distinct_frames(raw_tchw),
        )

        # Date the frames the input holds; a single frame repeated into a series
        # keeps its one date on every copy.
        timeline = resolve_frame_timeline(
            t, n_frames=source_frames, regime=self._temporal_regime, bins=plan.bins
        )
        timeline_meta = check_frame_timeline(timeline, self._temporal_regime, model="AnySat")
        if source_frames != int(raw_tchw.shape[0]):
            timeline = timeline.repeated(int(raw_tchw.shape[0]))
        doy0_values = _doy0_from_dates(timeline.dates)

        model, lmeta, dev = _load_anysat(
            model_size=model_size,
            flash_attn=flash_attn,
            pretrained=bool(runtime_cfg["pretrained"]),
            ckpt_path=runtime_cfg["ckpt_path"],
            hf_repo=str(runtime_cfg["hf_repo"]),
            hf_filename=str(runtime_cfg["hf_filename"]),
            hf_cache_dir=str(runtime_cfg["hf_cache_dir"]),
            hf_min_bytes=int(runtime_cfg["hf_min_bytes"]),
            device=device,
        )

        s2_input, shape_prep = _prepare_anysat_s2_input(
            raw_tchw,
            image_size=image_size,
            patch_size=patch_size,
            doy0_values=doy0_values,
            norm_mode=norm_mode,
            device=dev,
        )
        feature_mode = grid_feature_mode if output.mode == "grid" else "patch"
        pooled_vec = None
        if output.mode == "pooled" and pooled_source == "tile":
            # An ROI sub-window mean-pools the ROI's patch tokens: the tile
            # vector is a CLS token, which cannot be restricted to the ROI.
            pooled_vec, grid, fmeta = _anysat_tile_features(
                model,
                s2_input,
                patch_size_m=patch_size_m,
                with_patch_grid=not roi_is_full(geo_roi),
            )
        else:
            grid, fmeta = _anysat_spatial_features(
                model,
                s2_input,
                patch_size_m=patch_size_m,
                feature_mode=feature_mode,
            )

        # Crop the token grid back to the ROI in the model's frame, dropping
        # padding; pooled output pools the ROI's cells for a sub-window.
        if output.mode == "grid":
            grid = crop_grid_for_output(grid, geo_roi=geo_roi, shape_prep=shape_prep)

        meta = build_meta(
            model=self.model_name,
            kind="on_the_fly",
            backend=str(backend).lower(),
            source=ss.collection,
            sensor={
                "collection": ss.collection,
                "bands": tuple(ss.bands),
                "scale_m": int(ss.scale_m),
                "cloudy_pct": int(ss.cloudy_pct),
                "composite": str(ss.composite),
                "fill_value": float(ss.fill_value),
            },
            temporal=t,
            image_size=image_size,
            extra={
                "model_size": model_size,
                "flash_attn": bool(flash_attn),
                "normalization": norm_mode,
                "grid_feature_mode": grid_feature_mode,
                "pooled_source": pooled_source,
                "patch_size": patch_size,
                **({"shape_prep": shape_prep} if shape_prep is not None else {}),
                "start": t.start,
                "end": t.end,
                "n_frames": int(raw_tchw.shape[0]),
                **diversity_meta,
                "doy0_values": tuple(int(v) for v in doy0_values.tolist()),
                **timeline.meta(),
                **timeline_meta,
                "device": dev,
                "hf_repo": str(runtime_cfg["hf_repo"]),
                "hf_filename": str(runtime_cfg["hf_filename"]),
                **lmeta,
                **fmeta,
            },
        )

        if output.mode == "pooled":
            tile = pooled_vec is not None
            vec, pmeta = pool_for_output(
                pooled_vec,
                grid,
                geo_roi=geo_roi,
                shape_prep=shape_prep,
                pooling=output.pooling,
                native_reduce="mean" if tile else None,
                native_pooling="tile_native" if tile else f"{feature_mode}_{output.pooling}",
                model_label="AnySat",
            )
            return Embedding(data=vec, meta={**meta, **pmeta, "pooled_shape": tuple(vec.shape)})

        if output.mode == "grid":
            gmeta = {
                **meta,
                "grid_kind": "dense_subpatch" if feature_mode == "dense" else "patch_tokens",
                "grid_hw": (int(grid.shape[1]), int(grid.shape[2])),
                "grid_shape": tuple(grid.shape),
            }
            da = grid_to_dataarray(grid.astype(np.float32), meta=gmeta)
            return Embedding(data=da, meta=gmeta)

        raise ModelError(f"Unknown output mode: {output.mode}")

    def get_embeddings_batch(
        self,
        *,
        spatials: list[SpatialSpec],
        temporal: TemporalSpec | None = None,
        sensor: SensorSpec | None = None,
        model_config: dict[str, Any] | None = None,
        output: OutputSpec = OutputSpec.pooled(),
        backend: str = "auto",
        device: str = "auto",
    ) -> list[Embedding]:
        if not spatials:
            return []

        if not is_provider_backend(backend, allow_auto=True):
            raise ModelError("anysat expects a provider backend (or 'auto').")

        t = temporal_to_range(temporal)
        ss = self.resolve_input_sensor(sensor)
        provider = self._get_provider(backend)
        # Validate the runtime config before fetching anything.
        _resolve_anysat_runtime_config(
            model_config=model_config, default_frames=self.DEFAULT_FRAMES
        )
        plan = self.plan_frames(t, model_config)

        # Square-fetch each ROI, then re-feed get_embedding with the ROI window so
        # the output is cropped back. square_fetch_batch handles square + parallel.
        raws, geo_rois = square_fetch_batch(
            spatials,
            lambda sq: _fetch_s2_10_raw_tchw(
                provider,
                sq,
                t,
                sensor=ss,
                n_frames=plan.n_frames,
            ),
            max_workers=self._resolve_fetch_workers(len(spatials)),
        )
        return [
            self.get_embedding(
                spatial=sp,
                temporal=t,
                sensor=ss,
                output=output,
                backend=backend,
                device=device,
                input_chw=raw,
                model_config=model_config,
                fetch_meta=roi_fetch_meta(gr),
            )
            for sp, raw, gr in zip(spatials, raws, geo_rois, strict=True)
        ]
