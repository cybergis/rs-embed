"""Shared numeric/output helpers for embedder implementations.

Verbatim-extracted from the on-the-fly embedders (M10-a): ViT token pooling
and grid reshaping, loaded-weight sanity stats, Hugging Face cache-dir
resolution, Sentinel-2 reflectance normalization, and xarray grid output
construction. Behavior is intentionally identical to the previous per-file
copies; model-specific wording is parameterized, never rewritten.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..core.embedding import Embedding
from ..core.errors import ModelError
from ..core.products import get_product
from ..core.specs import OutputSpec, SensorSpec
from ..providers import fetch as _provider_fetch
from ..providers.gee_utils import resolve_band_aliases
from ..tools.shape import crop_grid_for_output, pool_for_output, roi_is_full
from ..tools.spatial import FULL_WINDOW


def reduce_tokens(tokens, pooling):
    """Mean- or max-reduce tokens [N,D] over N -> float32 [D]."""
    if pooling == "mean":
        return tokens.mean(axis=0).astype("float32")
    if pooling == "max":
        return tokens.max(axis=0).astype("float32")
    raise ModelError(f"Unknown pooling={pooling!r} (expected 'mean' or 'max').")


def pool_from_tokens(tokens, pooling):
    """Pool ViT patch tokens [N,D] -> (vec [D], cls_removed). Excludes CLS if present."""
    n = len(tokens)
    h2 = int((n - 1) ** 0.5)
    has_cls = n > 1 and h2 * h2 == n - 1
    patch = tokens[1:] if has_cls else tokens
    if len(patch) == 0:
        return tokens[0].astype("float32"), has_cls
    return reduce_tokens(patch, pooling), has_cls


def build_vit_patch_embedding(
    tokens_nd: np.ndarray,
    pooled_d: np.ndarray,
    *,
    geo_roi: tuple[float, float, float, float] | None,
    shape_prep: dict[str, Any] | None,
    output: OutputSpec,
    base_meta: dict[str, Any],
    patch_size: int,
    model_label: str,
    native_pooling: str = "model_pooled",
    roi_head: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Embedding:
    """Turn square ViT patch tokens [N,D] + a pooled vector [D] into an Embedding.

    The ROI is cropped in the model's frame: grid output is cropped to it,
    dropping padding (``crop_grid_for_output``). Pooled output is *pooled_d*
    (labelled *native_pooling*), a CLS token or fixed mean, so an ROI sub-window
    mean-pools the ROI's tokens and passes the mean through *roi_head*, the head
    that turns a token mean into *pooled_d*'s space (``pool_for_output``).
    """
    geo_roi = tuple(geo_roi or FULL_WINDOW)

    def _grid() -> np.ndarray:
        n, d = tokens_nd.shape
        side = int(round(math.sqrt(n)))
        if side * side != n:
            raise ModelError(f"{model_label} tokens N={n} not square; cannot reshape to grid.")
        return tokens_nd.reshape(side, side, d).transpose(2, 0, 1).astype(np.float32)

    if output.mode == "pooled":
        vec, pmeta = pool_for_output(
            pooled_d,
            None if roi_is_full(geo_roi) else _grid(),
            geo_roi=geo_roi,
            shape_prep=shape_prep,
            pooling=output.pooling,
            native_reduce="mean",
            native_pooling=native_pooling,
            model_label=model_label,
            head=roi_head,
        )
        meta = {**base_meta, **pmeta, "pooled_shape": tuple(vec.shape)}
        return Embedding(data=vec, meta=meta)

    if output.mode == "grid":
        grid = crop_grid_for_output(_grid(), geo_roi=geo_roi, shape_prep=shape_prep)
        meta = {
            **base_meta,
            "grid_type": "vit_patch_tokens",
            "grid_shape": tuple(grid.shape),
            "grid_hw_tokens": (int(grid.shape[1]), int(grid.shape[2])),
            "patch_size": int(patch_size),
        }
        return Embedding(data=grid_to_dataarray(grid, meta=meta), meta=meta)

    raise ModelError(f"Unknown output mode: {output.mode}")


def module_vector_head(*get_modules: Callable[[], Any]) -> Callable[[np.ndarray], np.ndarray]:
    """A ``pool_for_output`` head that runs torch modules, in order, on one vector [D].

    Each of *get_modules* is called on use, so a model only pays for (or needs)
    the modules when an ROI sub-window is actually pooled.
    """

    def head(vec: np.ndarray) -> np.ndarray:
        import torch

        modules = [get_module() for get_module in get_modules]
        param = next((p for module in modules for p in module.parameters()), None)
        x = torch.from_numpy(np.asarray(vec, dtype=np.float32))[None]
        if param is not None:
            x = x.to(device=param.device, dtype=param.dtype)
        with torch.no_grad():
            for module in modules:
                x = module(x)
        return x[0].detach().float().cpu().numpy()

    return head


def build_token_embedding(
    tokens: np.ndarray,
    *,
    geo_roi: tuple[float, float, float, float] | None,
    output: OutputSpec,
    meta: dict[str, Any],
    model_label: str,
    grid_kind: str = "patch_tokens",
) -> Embedding:
    """Turn ViT tokens [N,D] (CLS optional) of an as-is or stretched input into an Embedding.

    Pooled output pools the patch tokens (``patch_<pooling>``), or the ROI's
    cells for an ROI sub-window; grid output is cropped to the ROI. The model
    sees the fetched input's full frame, so the ROI needs no frame mapping.
    *meta* is updated in place.
    """
    geo_roi = tuple(geo_roi or FULL_WINDOW)
    if output.mode == "pooled":
        vec, cls_removed = pool_from_tokens(tokens, output.pooling)
        vec, pmeta = pool_for_output(
            vec,
            None if roi_is_full(geo_roi) else tokens_to_grid_dhw(tokens)[0],
            geo_roi=geo_roi,
            shape_prep=None,
            pooling=output.pooling,
            native_pooling=f"patch_{output.pooling}",
            model_label=model_label,
        )
        meta.update({**pmeta, "cls_removed": bool(cls_removed)})
        return Embedding(data=vec, meta=meta)

    if output.mode == "grid":
        grid, _hw, cls_removed = tokens_to_grid_dhw(tokens)
        grid = crop_grid_for_output(grid, geo_roi=geo_roi, shape_prep=None)
        meta.update(
            {
                "grid_hw": (int(grid.shape[1]), int(grid.shape[2])),
                "grid_kind": grid_kind,
                "cls_removed": bool(cls_removed),
            }
        )
        return Embedding(data=grid_to_dataarray(grid, meta=meta), meta=meta)

    raise ModelError(f"Unknown output mode: {output.mode}")


def tokens_to_grid_dhw(tokens):
    """Reshape ViT patch tokens [N,D] -> (grid [D,h,w], (h,w), cls_removed)."""
    n = len(tokens)
    h2 = int((n - 1) ** 0.5)
    has_cls = n > 1 and h2 * h2 == n - 1
    patch = tokens[1:] if has_cls else tokens
    p, d = patch.shape
    hw = int(p**0.5)
    if hw * hw != p:
        raise ModelError(f"Patch token count {p} is not a perfect square.")
    return patch.reshape(hw, hw, d).transpose(2, 0, 1).astype("float32"), (hw, hw), has_cls


def verify_loaded_params(
    model: Any,
    *,
    model_name: str,
    no_params_msg: str | None = None,
    nonfinite_msg: str | None = None,
    check_near_zero: bool = False,
) -> dict[str, float]:
    """Sanity stats over the first non-empty parameter of a freshly loaded model.

    Returns ``{"param_mean", "param_std", "param_absmax"}``. Raises ModelError when
    the model has no parameters, the parameter contains NaN/Inf, or (with
    ``check_near_zero``) the stats look uninitialized. Message overrides exist so
    each caller keeps its historical wording exactly.
    """
    import torch

    p0 = None
    for _, p in model.named_parameters():
        if p is not None and p.numel() > 0:
            p0 = p.detach()
            break
    if p0 is None:
        raise ModelError(
            no_params_msg or f"{model_name} model has no parameters; cannot verify weights."
        )
    if not torch.isfinite(p0).all():
        raise ModelError(
            nonfinite_msg or f"{model_name} parameters contain NaN/Inf; load likely failed."
        )

    p0f = p0.float()
    stats = {
        "param_mean": float(p0f.mean().cpu()),
        "param_std": float(p0f.std().cpu()),
        "param_absmax": float(p0f.abs().max().cpu()),
    }
    if check_near_zero and stats["param_std"] < 1e-6 and stats["param_absmax"] < 1e-5:
        raise ModelError(f"{model_name} parameters look uninitialized (near-zero stats).")
    return stats


def resolve_hf_cache_dir() -> str | None:
    """Hugging Face cache dir from the env chain HUGGINGFACE_HUB_CACHE > HF_HOME > HUGGINGFACE_HOME."""
    return (
        os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.environ.get("HF_HOME")
        or os.environ.get("HUGGINGFACE_HOME")
    )


def import_hf_hub():
    """Import huggingface_hub or raise ModelError with an install hint."""
    try:
        import huggingface_hub
    except Exception as e:
        raise ModelError(
            "Downloading model assets from Hugging Face requires huggingface_hub. "
            "Install: pip install huggingface_hub"
        ) from e
    return huggingface_hub


def hf_hub_download_cache_first(**kwargs: Any) -> str:
    """``hf_hub_download`` that tries the local cache before touching the network.

    A plain ``hf_hub_download`` issues a HEAD request to huggingface.co even on a
    warm cache (to resolve a branch revision to a commit), so every fresh process
    blocks on Hub availability, rate limits, and cache file locks. Trying
    ``local_files_only=True`` first makes warm-cache loads fully offline; the
    network path only runs on a cache miss, where any real error surfaces as
    before. Cached files are never re-checked against the Hub — delete the cached
    file (or pass ``force_download=True`` at a call site) to force a re-download.
    """
    hub = import_hf_hub()
    try:
        return str(hub.hf_hub_download(local_files_only=True, **kwargs))
    except Exception:
        return str(hub.hf_hub_download(local_files_only=False, **kwargs))


def snapshot_download_cache_first(
    *, validate: Any = None, local_files_only: bool = False, **kwargs: Any
) -> str:
    """``snapshot_download`` with the same cache-first behavior as ``hf_hub_download_cache_first``.

    With ``local_files_only=True`` the Hub returns a cached snapshot dir without
    verifying it is complete, so callers that need specific files pass
    ``validate`` (snap_dir -> bool); a snapshot failing validation falls back to
    the network download. ``local_files_only=True`` keeps the offline-only
    contract of the underlying call: cache miss raises instead of downloading.
    """
    hub = import_hf_hub()
    try:
        snap = str(hub.snapshot_download(local_files_only=True, **kwargs))
    except Exception:
        if local_files_only:
            raise
        snap = None
    if snap is not None and (validate is None or validate(snap)):
        return snap
    if local_files_only:
        raise ModelError(
            f"Cached Hugging Face snapshot is incomplete for {kwargs.get('repo_id')!r} "
            "and auto-download is disabled."
        )
    return str(hub.snapshot_download(local_files_only=False, **kwargs))


def resolve_pretrained_source_cache_first(model_id: str, *, weight_names: tuple = ()) -> str:
    """Map a HF repo id to its cached snapshot dir so ``from_pretrained`` stays offline.

    ``Mixin.from_pretrained(repo_id)`` re-resolves config and weights against the
    Hub on every fresh process even when cached. If a cached snapshot exists and
    holds ``config.json`` plus one of ``weight_names`` (default:
    ``model.safetensors`` only — huggingface_hub >= 1.0 loads a local directory
    exclusively from safetensors with no ``pytorch_model.bin`` fallback, so
    handing it a bin-only snapshot raises FileNotFoundError), return its path —
    ``from_pretrained`` accepts a local dir and skips the network entirely. On
    any miss return ``model_id`` unchanged so the caller keeps the exact
    previous online behavior, where the Hub code path does fall back to bin.
    """
    if os.path.exists(model_id):
        return model_id
    try:
        hub = import_hf_hub()
        snap = str(hub.snapshot_download(repo_id=model_id, local_files_only=True))
    except Exception:
        return model_id
    names = weight_names or ("model.safetensors",)
    if os.path.isfile(os.path.join(snap, "config.json")) and any(
        os.path.isfile(os.path.join(snap, n)) for n in names
    ):
        return snap
    return model_id


def normalize_s2(
    raw: np.ndarray,
    *,
    mode: str,
    model_name: str,
    modes_hint: str,
    allow_tchw: bool = False,
) -> np.ndarray:
    """Clip S2 SR values to [0, 10000] and apply unit_scale / per_tile_minmax / none.

    ``allow_tchw`` enables the TCHW input guard and per-frame minmax axes; without
    it the input is treated as CHW (minmax over the trailing two axes of a 3D array).
    """
    x = np.asarray(raw, dtype=np.float32)
    if allow_tchw and x.ndim not in {3, 4}:
        raise ModelError(f"{model_name} normalization expects CHW or TCHW, got {x.shape}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, 0.0, 10000.0)

    m = str(mode).lower().strip()
    if m in {"unit", "unit_scale", "reflectance"}:
        x = x / 10000.0
    elif m in {"per_tile_minmax", "minmax", "tile_minmax"}:
        x = x / 10000.0
        if allow_tchw and x.ndim == 4:
            lo = np.min(x, axis=(2, 3), keepdims=True)
            hi = np.max(x, axis=(2, 3), keepdims=True)
        else:
            lo = np.min(x, axis=(1, 2), keepdims=True)
            hi = np.max(x, axis=(1, 2), keepdims=True)
        den = np.maximum(hi - lo, 1e-6)
        x = (x - lo) / den
    elif m in {"none", "raw"}:
        pass
    else:
        raise ModelError(
            f"Unknown {model_name} normalization mode '{mode}'. Use one of: {modes_hint}."
        )
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def require_sensor_bands(sensor: SensorSpec, expected: Sequence[str], *, model: str) -> None:
    """Refuse a sensor whose bands differ from the bands ``model`` takes.

    The encoder reads channels by position, so the order counts. Names compare
    after alias resolution (``BLUE`` and ``B2`` are the same band) and are
    otherwise exact, since the fetch sends them to the provider as written.
    """
    got = resolve_band_aliases(sensor.collection, tuple(str(b) for b in sensor.bands))
    want = resolve_band_aliases(sensor.collection, tuple(str(b) for b in expected))
    if got != want:
        raise ModelError(
            f"{model} takes the bands ({', '.join(expected)}) in this order, but the sensor "
            f"has ({', '.join(sensor.bands)}). Keep the model's bands; to change only how "
            "they are fetched, pass fetch=FetchSpec(...)."
        )


def s2_dn_to_rgb_u8(chw: np.ndarray, *, model_name: str = "model") -> np.ndarray:
    """Render a raw Sentinel-2 RGB patch ``[3,H,W]`` (DN) as uint8 ``[H,W,3]``.

    Linear: DN 0..10000 maps to 0..255 and values outside are clipped.
    """
    x = np.asarray(chw)
    if x.ndim != 3 or int(x.shape[0]) != 3:
        raise ModelError(
            f"{model_name} expects a 3-band RGB CHW patch, got {getattr(chw, 'shape', None)}"
        )
    x = np.clip(x.astype(np.float32) / 10000.0, 0.0, 1.0)
    return (x.transpose(1, 2, 0) * 255.0).astype(np.uint8)


# ESA codes the S2 L1C true-colour image (TCI, B4/B3/B2) as 8-bit with 255 at
# L1C DN 3558, i.e. reflectance 0.3558 (Sentinel-2 product definitions; the
# L2A TCI saturates at 2000 instead).
S2_L1C_TCI_SATURATION_DN = 3558.0
_S2_TCI_BANDS = frozenset({"B2", "B3", "B4"})


def s2_l1c_tci_u8(dn: np.ndarray) -> np.ndarray:
    """Raw S2 L1C DN of B2/B3/B4 on ESA's 8-bit TCI scale (float32, 0..255)."""
    x = np.asarray(dn, dtype=np.float32) * 255.0 / S2_L1C_TCI_SATURATION_DN
    return np.clip(x, 0.0, 255.0)


def satlas_s2_u8(raw_chw: np.ndarray, bands: list[str] | tuple[str, ...]) -> np.ndarray:
    """Raw S2 DN ``[C,H,W]`` on SatlasPretrain's 8-bit scale (float32, 0..255).

    SatlasPretrain stores B2/B3/B4 as ESA's L1C TCI image and every other
    band as ``clip(DN / 32, 0, 255)``.
    """
    x = np.asarray(raw_chw, dtype=np.float32)
    if x.ndim != 3 or int(x.shape[0]) != len(bands):
        raise ModelError(
            f"satlas_s2_u8 expects [C,H,W] with C={len(bands)} for bands={list(bands)}, "
            f"got {getattr(raw_chw, 'shape', None)}"
        )
    l1c = get_product("s2_l1c")
    names = resolve_band_aliases(l1c.collections["gee"], tuple(str(b) for b in bands))
    unknown = [b for b in names if b not in l1c.canonical_bands]
    if unknown:
        raise ModelError(f"satlas_s2_u8 takes Sentinel-2 bands; got {unknown}.")
    out = np.empty_like(x)
    for i, band in enumerate(names):
        if band in _S2_TCI_BANDS:
            out[i] = s2_l1c_tci_u8(x[i])
        else:
            out[i] = np.clip(x[i] / 32.0, 0.0, 255.0)
    return out


def reject_normalized_dn(x: np.ndarray, *, input_name: str, model: str) -> None:
    """Refuse input that looks already scaled to ``[0,1]`` instead of raw S2 DN.

    All-zero input passes: a tile or window without imagery is filled with 0
    and carries no scale to judge.
    """
    max_v = float(np.nanmax(x)) if x.size else 0.0
    min_v = float(np.nanmin(x)) if x.size else 0.0
    if min_v >= 0.0 and 0.0 < max_v <= 2.0:
        raise ModelError(
            f"{input_name} appears already normalized (min={min_v:.4f}, max={max_v:.4f}). "
            f"{model} expects raw Sentinel-2 DN in approximately [0,10000]."
        )


def resize_rgb_u8(rgb_u8: np.ndarray, out_size: int, *, bilinear: bool = False) -> np.ndarray:
    """Resize a uint8 ``[H,W,3]`` image to ``out_size`` squared (bicubic by default).

    ``bilinear=True`` matches torchvision's default ``Resize``, which, unlike
    bicubic, never overshoots below the darkest or above the brightest pixel.
    """
    from PIL import Image

    if rgb_u8.shape[0] == out_size and rgb_u8.shape[1] == out_size:
        return rgb_u8
    im = Image.fromarray(rgb_u8, mode="RGB")
    resample = Image.BILINEAR if bilinear else Image.BICUBIC
    return np.array(im.resize((out_size, out_size), resample=resample), dtype=np.uint8)


def fetch_sensor_chw(provider: Any, *, spatial: Any, temporal: Any, sensor: Any) -> np.ndarray:
    """Fetch the resolved sensor's collection and bands as raw CHW float32."""
    return _provider_fetch.fetch_collection_patch_chw(
        provider,
        spatial=spatial,
        temporal=temporal,
        **_provider_fetch.sensor_fetch_kwargs(sensor),
    )


def fetch_s2_rgb_u8_from_provider(
    provider: Any,
    *,
    spatial: Any,
    temporal: Any,
    sensor: Any,
    out_size: int | None,
) -> np.ndarray:
    """Fetch the sensor's RGB bands and render them as uint8 ``[H,W,3]``.

    The image is resized to ``out_size`` squared unless it is ``None``.
    """
    rgb_u8 = s2_dn_to_rgb_u8(
        fetch_sensor_chw(provider, spatial=spatial, temporal=temporal, sensor=sensor)
    )
    return rgb_u8 if out_size is None else resize_rgb_u8(rgb_u8, int(out_size))


def import_xarray():
    """Import xarray lazily; grid output is the only path that needs it."""
    try:
        import xarray as xr
    except Exception as e:
        raise ModelError("grid output requires xarray. Install: pip install xarray") from e
    return xr


def grid_to_dataarray(grid: np.ndarray, *, meta: dict[str, Any], coords_d=None):
    """Wrap a [D,y,x] grid as the standard embedding DataArray (arange coords)."""
    xr = import_xarray()
    if coords_d is None:
        coords_d = np.arange(grid.shape[0])
    return xr.DataArray(
        grid,
        dims=("d", "y", "x"),
        coords={
            "d": coords_d,
            "y": np.arange(grid.shape[1]),
            "x": np.arange(grid.shape[2]),
        },
        name="embedding",
        attrs=meta,
    )
