"""Embedder runtime primitives.

This module owns embedder lifecycle concerns: instance caching, capability
introspection, and request dispatch for single/batch embedding calls.
Provider selection/management lives in ``providers.resolution``.
Provider fetch helpers live in ``providers.fetch``.
"""

from __future__ import annotations

import inspect
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from threading import RLock
from typing import Any, TypeVar

import numpy as np

from ..core import registry as _runtime_registry
from ..core.embedding import Embedding
from ..core.errors import ModelError
from ..core.registry import get_embedder_cls
from ..core.specs import InputPrepSpec, OutputSpec, SensorSpec, SpatialSpec, TemporalSpec
from ..core.types import FetchResult, declared_capability
from ..core.validation import assert_supported
from ..providers import ProviderBase, get_provider, has_provider
from ..providers.fetch import fetch_sensor_patch_chw as _fetch_sensor_patch_chw
from ..providers.resolution import default_provider_backend_name
from .model_defaults import default_sensor_for_model
from .normalization import (
    _resolve_embedding_api_backend,
    normalize_backend_name,
    normalize_device_name,
    normalize_model_name,
)
from .output import normalize_embedding_output

_T = TypeVar("_T")

# A flexible-size model consuming a user input natively beyond this side
# length gets a UserWarning: ViT attention cost grows quadratically with
# token count, so very large native passes can be slow or exhaust GPU memory.
_FLEX_NATIVE_WARN_PX = 512


def resolve_device_auto_torch(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception as exc:
        warnings.warn(
            f"device='auto' resolution failed ({exc!r}); falling back to 'cpu'. "
            "A broken torch/CUDA install would otherwise be indistinguishable "
            "from a CPU-only machine.",
            UserWarning,
            stacklevel=2,
        )
        return "cpu"


def move_model_to_device(model: _T, dev: str, *, model_name: str) -> _T:
    """Move *model* to *dev* and switch to eval mode, warning on failure.

    A failed device move keeps the model usable on its current device but must
    be loud: silently passing left meta claiming the requested device while
    inference actually ran elsewhere.
    """
    try:
        return model.to(dev).eval()
    except Exception as exc:
        warnings.warn(
            f"{model_name}: failed to move model to device {dev!r} ({exc!r}); "
            "continuing on the model's current device.",
            UserWarning,
            stacklevel=2,
        )
        return model


def load_cached_with_device(
    cached_loader: Callable[..., _T],
    *,
    device: str,
    **kwargs: Any,
) -> tuple[_T, str]:
    """Resolve device once and call a cached loader that accepts `dev=...`."""
    dev = resolve_device_auto_torch(device)
    loaded = cached_loader(dev=dev, **kwargs)
    return loaded, dev


@dataclass(frozen=True)
class _EmbeddingRequestContext:
    model_n: str
    backend_n: str
    device: str
    sensor_eff: SensorSpec | None
    model_config: dict[str, Any] | None
    input_prep: Any | None
    input_prep_resolved: Any
    input_prep_requested_mode: str
    input_prep_model_policy: str | None
    embedder: Any
    lock: Any


def _embedder_cls_flag(model_n: str, flag: str) -> bool:
    """Read a boolean model-policy flag from the registered embedder class.

    Unknown model names resolve to ``False`` (matching the old name-set
    behavior); the invalid name itself is reported by the embedder lookup on
    the request path proper.
    """
    try:
        cls = get_embedder_cls(normalize_model_name(model_n))
    except ModelError:
        return False
    return bool(getattr(cls, flag, False))


@lru_cache(maxsize=64)
def _is_image_level_vit_grid_model(model_n: str) -> bool:
    return _embedder_cls_flag(model_n, "_image_level_vit_patch_grid")


@lru_cache(maxsize=64)
def model_manages_own_input_prep(model_n: str) -> bool:
    """True when the model's embedder manages spatial tiling itself (input_prep ignored)."""
    return _embedder_cls_flag(model_n, "_manages_own_input_prep")


def _warn_image_level_vit_tiled_grid_seam(model_l: str) -> None:
    warnings.warn(
        f"{model_l} grid output stitches image-level ViT patch tokens into a tiled "
        "mosaic, which can show seams at tile boundaries. Pass input_prep='resize' for "
        "a seamless (downsampled) grid.",
        UserWarning,
        stacklevel=4,
    )


def resolve_model_aware_input_prep(
    *,
    model_n: str,
    input_prep: Any | None,
    output: OutputSpec,
) -> tuple[Any | None, Any, str, str | None]:
    """Resolve input prep with a uniform tile default.

    Image-level ViT adapters expose patch-token grids. Like every other model,
    they tile by default so on-the-fly inputs keep native resolution. Tiled
    grids can show stitching seams at tile boundaries, but that is an inherent
    property of mosaicking independent patch-token tiles rather than a bug in a
    particular adapter, so we surface a lightweight heads-up (pointing at
    ``resize`` for a seamless, downsampled grid) instead of overriding the
    caller's prep. ``resize`` is the only seam-free path and stays silent.
    """
    from .tiling import _resolve_input_prep_spec

    resolved = _resolve_input_prep_spec(input_prep)
    requested_mode = "default" if input_prep is None else str(resolved.mode)
    model_l = str(model_n).strip().lower()
    if not _is_image_level_vit_grid_model(model_l):
        return input_prep, resolved, requested_mode, None

    if input_prep is None or str(resolved.mode) == "auto":
        # Resolve the unset/auto default to an explicit tile so this model
        # behaves like the package-wide default rather than running auto's
        # long-axis-tile/short-axis-resize heuristic. Only the mode is
        # overridden — the user's tile_size/max_tiles/... survive.
        if isinstance(input_prep, InputPrepSpec):
            from dataclasses import replace as _dc_replace

            effective = _dc_replace(input_prep, mode="tile")
        else:
            effective = InputPrepSpec.tile()
        effective_resolved = _resolve_input_prep_spec(effective)
        policy = "tile_default_for_image_level_vit_patch_grid"
        if output.mode == "grid":
            _warn_image_level_vit_tiled_grid_seam(model_l)
        return effective, effective_resolved, requested_mode, policy

    if str(resolved.mode) == "tile" and output.mode == "grid":
        _warn_image_level_vit_tiled_grid_seam(model_l)
        return input_prep, resolved, requested_mode, "explicit_tile_for_image_level_vit_patch_grid"

    return input_prep, resolved, requested_mode, None


@lru_cache(maxsize=64)
def describe_model_cached(model_n: str) -> dict[str, Any]:
    """Return cached ``describe()`` output for a model class (no weights loaded)."""
    cls = get_embedder_cls(model_n)
    return cls().describe()


@lru_cache(maxsize=32)
def get_embedder_bundle_cached(model: str, backend: str, device: str):
    """Return (embedder instance, instance lock).

    Instances are constructed bare — no sensor state — so the cache keys on
    (model, backend, device) only.  Sensor identity is deliberately excluded:
    keying on it multiplied embedder instances (each holding its own
    lazily-loaded state) per sensor variation, including fields like
    check_save_dir that cannot affect the instance.
    """
    cls = get_embedder_cls(model)
    return cls(), RLock()


def _clear_loaded_embedder_module_caches() -> int:
    """Clear ``lru_cache`` wrappers found on already-imported embedder modules."""
    cleared = 0
    seen: set[int] = set()
    for module_name, module in tuple(sys.modules.items()):
        if module is None or not module_name.startswith("rs_embed.embedders."):
            continue
        for obj in vars(module).values():
            cache_clear = getattr(obj, "cache_clear", None)
            if not callable(cache_clear):
                continue
            obj_id = id(obj)
            if obj_id in seen:
                continue
            cache_clear()
            seen.add(obj_id)
            cleared += 1
    return cleared


def reset_runtime() -> dict[str, int]:
    """Clear embedder runtime caches without dropping registered classes.

    This is a notebook-friendly escape hatch for recovering from stale runtime
    state after failed lazy imports or cached loader state.  It preserves any
    custom classes already registered in ``core.registry`` while clearing
    instance caches and lazy-loader bookkeeping.
    """
    import_errors_cleared = len(_runtime_registry._REGISTRY_IMPORT_ERRORS)
    _runtime_registry._REGISTRY_IMPORT_ERRORS.clear()

    runtime_caches = (
        get_embedder_bundle_cached,
        describe_model_cached,
        _embedder_method_accepts_parameter,
        embedder_accepts_input_chw,
        embedder_accepts_model_config,
        _is_image_level_vit_grid_model,
        model_manages_own_input_prep,
    )
    for cache in runtime_caches:
        cache.cache_clear()
    embedder_module_caches_cleared = _clear_loaded_embedder_module_caches()

    return {
        "import_errors_cleared": int(import_errors_cleared),
        "runtime_caches_cleared": len(runtime_caches),
        "embedder_module_caches_cleared": int(embedder_module_caches_cleared),
    }


def _overrides_base_method(embedder: Any, method_name: str) -> bool:
    """Return True when *embedder* overrides *method_name* from EmbedderBase."""
    fn = getattr(type(embedder), method_name, None)
    if fn is None:
        return False
    from ..embedders.base import EmbedderBase

    return fn is not getattr(EmbedderBase, method_name, None)


def supports_batch_api(embedder: Any) -> bool:
    """Return True when embedder overrides EmbedderBase.get_embeddings_batch."""
    return _overrides_base_method(embedder, "get_embeddings_batch")


def supports_prefetched_batch_api(embedder: Any) -> bool:
    """Return True when embedder overrides batch-from-inputs fast path."""
    return _overrides_base_method(embedder, "get_embeddings_batch_from_inputs")


@lru_cache(maxsize=128)
def _embedder_method_accepts_parameter(
    embedder_cls: type,
    method_name: str,
    param_name: str,
) -> bool:
    declared = declared_capability(embedder_cls, method_name, param_name)
    if declared is not None:
        return declared
    fn = getattr(embedder_cls, method_name, None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except Exception as _e:
        return False
    if param_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


@lru_cache(maxsize=128)
def embedder_accepts_input_chw(embedder_cls: type) -> bool:
    return _embedder_method_accepts_parameter(embedder_cls, "get_embedding", "input_chw")


@lru_cache(maxsize=256)
def embedder_accepts_model_config(
    embedder_cls: type,
    method_name: str = "get_embedding",
) -> bool:
    return _embedder_method_accepts_parameter(embedder_cls, method_name, "model_config")


def _display_model_name(embedder: Any) -> str:
    return str(getattr(embedder, "model_name", type(embedder).__name__))


def require_model_config_support(
    *,
    embedder: Any,
    model_config: dict[str, Any] | None,
    method_name: str = "get_embedding",
) -> None:
    if model_config is None:
        return
    if embedder_accepts_model_config(type(embedder), method_name):
        return
    keys = sorted(str(k) for k in model_config.keys())
    raise ModelError(
        f"Model {_display_model_name(embedder)} does not accept model-specific"
        f" keyword arguments for {method_name}(); got keys {keys}."
    )


def tiled_dispatch_config(
    embedder: Any,
    model_config: dict[str, Any] | None,
    *,
    tile_size: int,
) -> dict[str, Any] | None:
    """Let the embedder adapt ``model_config`` for a dispatch at *tile_size*.

    Delegates to ``EmbedderBase.tiled_dispatch_model_config``; embedders that
    do not override the hook get the config back unchanged.
    """
    hook = getattr(embedder, "tiled_dispatch_model_config", None)
    if hook is None:
        return model_config
    return hook(model_config, tile_size=int(tile_size))


def native_input_size(
    embedder: Any,
    model_config: dict[str, Any] | None,
    input_hw: tuple[int, int] | None = None,
) -> int | None:
    """The input size the embedder resolves for this request, else ``None``.

    Asks ``resolve_input_image_size``: with *input_hw*, a flexible-size
    embedder answers with the size it consumes that input at; fixed-size
    embedders (the base hook) and embedders without the hook give ``None``.
    Errors from the hook propagate.
    """
    hook = getattr(embedder, "resolve_input_image_size", None)
    if not callable(hook):
        return None
    if input_hw is None:
        v = hook(model_config)
    else:
        v = hook(model_config, input_hw=(int(input_hw[0]), int(input_hw[1])))
    return int(v) if v is not None and int(v) > 0 else None


def whole_input_config(
    embedder: Any,
    model_config: dict[str, Any] | None,
    *,
    native: int | None,
) -> tuple[dict[str, Any] | None, str]:
    """``(model_config, resolved_mode)`` for an input dispatched whole, untiled.

    A flexible-size embedder consumes it at the size from
    :func:`native_input_size`, injected through ``tiled_dispatch_model_config``
    (``"native"``); any other embedder gets the caller's config, exactly as in
    resize mode (``"resize"``). Shared by the single-point and batch tilers and
    the user-data dispatch, so an input that needs no tiling is treated the
    same way on every path.
    """
    if native is None:
        return model_config, "resize"
    return tiled_dispatch_config(embedder, model_config, tile_size=native), "native"


def call_embedder_get_embedding(
    *,
    embedder: Any,
    spatial: SpatialSpec,
    temporal: TemporalSpec | None,
    sensor: SensorSpec | None,
    output: OutputSpec,
    backend: str,
    device: str,
    input_chw: np.ndarray | None = None,
    model_config: dict[str, Any] | None = None,
    fetch_meta: dict[str, Any] | None = None,
) -> Embedding:
    require_model_config_support(
        embedder=embedder,
        model_config=model_config,
        method_name="get_embedding",
    )
    kwargs: dict[str, Any] = {
        "spatial": spatial,
        "temporal": temporal,
        "sensor": sensor,
        "model_config": model_config,
        "output": output,
        "backend": backend,
        "device": device,
    }
    if model_config is None:
        kwargs.pop("model_config", None)
    if input_chw is not None and embedder_accepts_input_chw(type(embedder)):
        kwargs["input_chw"] = input_chw
    if fetch_meta is not None and _embedder_method_accepts_parameter(
        type(embedder),
        "get_embedding",
        "fetch_meta",
    ):
        kwargs["fetch_meta"] = fetch_meta
    out = embedder.get_embedding(**kwargs)
    return normalize_embedding_output(emb=out, output=output)


def run_with_retry(
    fn: Callable[[], _T],
    *,
    retries: int = 0,
    backoff_s: float = 0.0,
) -> _T:
    """Run a callable with bounded retries and optional exponential backoff."""
    tries = max(0, int(retries))
    backoff = max(0.0, float(backoff_s))
    for attempt in range(tries + 1):
        try:
            return fn()
        except Exception:  # pragma: no cover - exercised by call-sites
            if attempt >= tries:
                raise
            if backoff > 0:
                time.sleep(backoff * (2**attempt))
    # Loop always returns on success or raises on last attempt; this is unreachable.
    raise AssertionError("unreachable")


def _create_default_gee_provider() -> ProviderBase:
    return get_provider("gee", auto_auth=True)


def provider_factory_for_backend(
    backend: str,
) -> Callable[[], ProviderBase] | None:
    b = normalize_backend_name(backend)
    if b == "auto":
        b = default_provider_backend_name() or "gee"
    if not has_provider(b):
        return None
    if b == "gee":
        return _create_default_gee_provider
    return lambda: get_provider(b)


def _prepare_embedding_request_context(
    *,
    model: str,
    temporal: TemporalSpec | None,
    sensor: SensorSpec | None,
    model_config: dict[str, Any] | None,
    output: OutputSpec,
    backend: str,
    device: str,
    input_prep: Any | None,
) -> _EmbeddingRequestContext:
    model_n = normalize_model_name(model)
    backend_n = _resolve_embedding_api_backend(model_n, normalize_backend_name(backend))
    device_n = normalize_device_name(device)
    (
        input_prep_eff,
        input_prep_resolved,
        input_prep_requested_mode,
        input_prep_model_policy,
    ) = resolve_model_aware_input_prep(
        model_n=model_n,
        input_prep=input_prep,
        output=output,
    )

    sensor_eff = sensor
    if input_prep_resolved.mode == "tile" and sensor_eff is None:
        sensor_eff = default_sensor_for_model(model_n)

    embedder, lock = get_embedder_bundle_cached(model_n, backend_n, device_n)
    assert_supported(embedder, backend=backend_n, output=output, temporal=temporal)

    return _EmbeddingRequestContext(
        model_n=model_n,
        backend_n=backend_n,
        device=device_n,
        sensor_eff=sensor_eff,
        model_config=model_config,
        input_prep=input_prep_eff,
        input_prep_resolved=input_prep_resolved,
        input_prep_requested_mode=input_prep_requested_mode,
        input_prep_model_policy=input_prep_model_policy,
        embedder=embedder,
        lock=lock,
    )


def _annotate_image_level_vit_grid_embedding(
    *,
    emb: Embedding,
    ctx: _EmbeddingRequestContext,
    output: OutputSpec,
) -> Embedding:
    if not _is_image_level_vit_grid_model(ctx.model_n):
        return emb
    meta = getattr(emb, "meta", None)
    if not isinstance(meta, dict):
        return emb
    from .tiling import INPUT_PREP_VERSION

    prep = meta.setdefault(
        "input_prep",
        {
            "prep_version": INPUT_PREP_VERSION,
            "requested_mode": str(ctx.input_prep_requested_mode),
            "resolved_mode": str(getattr(ctx.input_prep_resolved, "mode", "tile")),
        },
    )
    if isinstance(prep, dict):
        prep.setdefault("prep_version", INPUT_PREP_VERSION)
        prep.setdefault("requested_mode", str(ctx.input_prep_requested_mode))
        prep.setdefault("resolved_mode", str(getattr(ctx.input_prep_resolved, "mode", "tile")))
        if ctx.input_prep_model_policy is not None:
            prep["model_policy"] = str(ctx.input_prep_model_policy)
            prep["resolved_by_model_policy"] = (
                str(ctx.input_prep_model_policy) == "tile_default_for_image_level_vit_patch_grid"
            )
        if output.mode == "grid":
            prep["tiled_grid_seam_risk"] = "high"
            prep["tiled_grid_recommended"] = False

    if output.mode == "grid":
        meta.setdefault("grid_semantics", "vit_patch_tokens")
        meta.setdefault("grid_tile_recommended", False)
        meta.setdefault("preferred_output", "pooled")
    return emb


def _annotate_embedding_list(
    *,
    embs: list[Embedding],
    ctx: _EmbeddingRequestContext,
    output: OutputSpec,
) -> list[Embedding]:
    return [
        _annotate_image_level_vit_grid_embedding(emb=emb, ctx=ctx, output=output) for emb in embs
    ]


def embedder_honors_fetch_meta(embedder_cls: type) -> bool:
    """True when ``get_embedding`` accepts ``fetch_meta`` (the crop-back window).

    This is THE gate for generic fetch-squaring: enlarging a rectangular ROI
    to a square fetch is only safe when the embedder will crop the output back
    via ``fetch_meta['roi_window_geo']``.  Every pipeline path (API prefetch,
    per-item sync fallback, PrefetchManager planning) must use this predicate.
    """
    return _embedder_method_accepts_parameter(embedder_cls, "get_embedding", "fetch_meta")


def embedder_fetch_semantics(embedder: Any) -> str:
    """Fingerprint of the temporal semantics of an embedder's provider fetch.

    Two models may share one prefetched input (sensor dedup / band-union
    merging) only when their fetch semantics are identical — a whole-window
    composite is not derivable from a binned series or vice versa. Sensor
    identity alone cannot express this (e.g. clay/agrifm/galileo resolve to
    the same SensorSpec but need single / equal-division / custom-binned
    fetches), so cache and plan keys must include this fingerprint.

    - ``"custom:<Class>"`` — overrides ``fetch_input`` (own binning/band contract);
    - ``"series:<Class>"`` — own frame sampling (overrides ``sample_frames``,
      e.g. a frame count from the model's env), so its series is its own;
    - ``"multi:<n>"`` — spec-driven equal-division series (``[T,C,H,W]``);
    - ``"single"`` — whole-window composite (``[C,H,W]``, the generic default).
    """
    if _overrides_base_method(embedder, "fetch_input"):
        return f"custom:{type(embedder).__name__}"
    if _overrides_base_method(embedder, "sample_frames"):
        return f"series:{type(embedder).__name__}"
    spec = getattr(embedder, "input_spec", None)
    if spec is not None and str(getattr(spec, "temporal_mode", "single")) == "multi":
        return f"multi:{int(getattr(spec, 'n_frames', None) or 8)}"
    return "single"


@lru_cache(maxsize=128)
def fetch_semantics_for_model(model_n: str) -> str:
    """Cached :func:`embedder_fetch_semantics` by canonical model name."""
    return embedder_fetch_semantics(get_embedder_cls(model_n)())


def fetch_input_extras_from_model_config(
    embedder_cls: type,
    model_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """``fetch_input`` kwargs that carry the request's *model_config*.

    ``fetch_input`` receives the whole ``model_config`` (frame count, temporal
    mode, ...) when its signature takes one, as ``EmbedderBase.fetch_input``
    does, so every prefetch path fetches the same frames as the direct
    ``get_embedding`` path (``EmbedderBase.plan_frames``). An override without
    the parameter gets nothing.
    """
    if model_config and _embedder_method_accepts_parameter(
        embedder_cls, "fetch_input", "model_config"
    ):
        return {"model_config": model_config}
    return {}


def fetch_embedder_input(
    *,
    embedder: Any,
    provider: Any,
    spatial: SpatialSpec,
    temporal: TemporalSpec | None,
    sensor: SensorSpec,
    model_config: dict[str, Any] | None = None,
    fetch_fn: Callable[..., np.ndarray] | None = None,
) -> FetchResult:
    """The single "embedder ``fetch_input``, else generic square fetch" path.

    Every pipeline that fetches provider input on behalf of an embedder goes
    through here so the fetch geometry is identical everywhere: the embedder's
    own ``fetch_input`` wins; the generic fallback enlarges the ROI to a
    fetch-square exactly when :func:`embedder_honors_fetch_meta` says the
    crop-back window will be honored.
    """
    from .shape import square_fetch_request

    fr = embedder.fetch_input(
        provider,
        spatial=spatial,
        temporal=temporal,
        sensor=sensor,
        **fetch_input_extras_from_model_config(type(embedder), model_config),
    )
    if fr is not None:
        return fr
    if embedder_honors_fetch_meta(type(embedder)):
        fetch_spatial, fmeta = square_fetch_request(spatial)
    else:
        fetch_spatial, fmeta = spatial, {}
    fn = fetch_fn or _fetch_sensor_patch_chw
    raw = fn(provider, spatial=fetch_spatial, temporal=temporal, sensor=sensor)
    return FetchResult(data=raw, meta=fmeta)


def fetch_api_side_inputs(
    *,
    spatials: list[SpatialSpec],
    temporal: TemporalSpec | None,
    backend_n: str,
    sensor_eff: SensorSpec | None,
    input_prep_resolved: Any,
    embedder: Any,
    model_n: str,
    model_config: dict[str, Any] | None = None,
) -> list[FetchResult] | None:
    """Prefetch provider inputs for API-side input prep.

    Returns a list of ``FetchResult`` (one per spatial) when API-side
    input prep is active and a provider backend is available, or ``None``
    to let the embedder fetch internally.
    """
    mode = str(getattr(input_prep_resolved, "mode", "resize")).strip().lower()
    use_api_side_input_prep = mode in {"tile", "auto"}
    if not use_api_side_input_prep:
        return None

    # Precomputed models manage their own fetch/tiling internally.
    if getattr(type(embedder), "_is_precomputed", False):
        return None

    # API-side tiling needs a provider backend, a sensor, and an embedder that
    # accepts prefetched CHW input. When any prerequisite is missing we degrade
    # gracefully (let the embedder fetch internally and resize) rather than
    # raising — ``tile`` is the package default, so it must never hard-fail basic
    # usage. The embedding's meta["input_prep"] records the resolved mode so the
    # fallback stays auditable. This applies to both ``tile`` and ``auto``.
    factory = provider_factory_for_backend(backend_n)
    if factory is None:
        return None
    if sensor_eff is None:
        return None
    if not embedder_accepts_input_chw(type(embedder)):
        return None

    provider = factory()
    ensure_ready = getattr(provider, "ensure_ready", None)
    if callable(ensure_ready):
        run_with_retry(lambda: ensure_ready(), retries=0, backoff_s=0.0)

    results: list[FetchResult] = []
    for idx, spatial in enumerate(spatials):
        try:
            results.append(
                fetch_embedder_input(
                    embedder=embedder,
                    provider=provider,
                    spatial=spatial,
                    temporal=temporal,
                    sensor=sensor_eff,
                    model_config=model_config,
                )
            )
        except Exception as exc:
            raise ModelError(
                f"Failed to fetch API-side input for spatial[{idx}] ({spatial}): {exc}"
            ) from exc
    return results


# Transport-only fetch_meta keys consumed by the embedder (a crop target etc.),
# not meant to surface in the output embedding's metadata.
_INTERNAL_FETCH_META_KEYS = frozenset({"roi_window_geo"})


def stamp_prefetch_fetch_meta(emb: Embedding, fetch_meta: dict[str, Any] | None) -> Embedding:
    """Preserve fetch_input meta on the prefetch path so it is never silently lost.

    On the direct ``get_embedding`` path the embedder keeps its own fetch meta; on
    the API prefetch path the input is handed back as ``input_chw`` and that meta
    would otherwise vanish. This stamps it (diagnostic only) under
    ``meta['prefetch_fetch_meta']`` without overwriting anything the embedder set,
    so every model behaves the same regardless of which path ran. Transport-only
    keys (e.g. the fetch-square crop window) are excluded.
    """
    if not fetch_meta or not isinstance(getattr(emb, "meta", None), dict):
        return emb
    diag = {k: v for k, v in fetch_meta.items() if k not in _INTERNAL_FETCH_META_KEYS}
    if diag:
        emb.meta.setdefault("prefetch_fetch_meta", diag)
    return emb


def run_embedding_request(
    *,
    spatials: list[SpatialSpec],
    temporal: TemporalSpec | None,
    output: OutputSpec,
    ctx: _EmbeddingRequestContext,
) -> list[Embedding]:
    """Run a single/batch embedding request.

    ``ctx.sensor_eff`` is the single source of the effective sensor — the
    same value keys the prefetch, the embedder call, and the request meta.
    """
    sensor = ctx.sensor_eff
    from .tiling import _call_embedder_get_embedding_with_input_prep

    prefetched_inputs = fetch_api_side_inputs(
        spatials=spatials,
        temporal=temporal,
        backend_n=ctx.backend_n,
        sensor_eff=ctx.sensor_eff,
        input_prep_resolved=ctx.input_prep_resolved,
        embedder=ctx.embedder,
        model_n=ctx.model_n,
        model_config=ctx.model_config,
    )
    if prefetched_inputs is not None:
        out: list[Embedding] = []
        for spatial, fr in zip(spatials, prefetched_inputs, strict=True):
            with ctx.lock:
                emb = _call_embedder_get_embedding_with_input_prep(
                    embedder=ctx.embedder,
                    spatial=spatial,
                    temporal=temporal,
                    sensor=ctx.sensor_eff,
                    model_config=ctx.model_config,
                    output=output,
                    backend=ctx.backend_n,
                    device=ctx.device,
                    input_chw=fr.data,
                    input_prep=ctx.input_prep,
                    fetch_meta=fr.meta if fr.meta else None,
                )
            out.append(stamp_prefetch_fetch_meta(emb, fr.meta))
        return _annotate_embedding_list(embs=out, ctx=ctx, output=output)

    if len(spatials) == 1:
        with ctx.lock:
            emb = call_embedder_get_embedding(
                embedder=ctx.embedder,
                spatial=spatials[0],
                temporal=temporal,
                sensor=sensor,
                model_config=ctx.model_config,
                output=output,
                backend=ctx.backend_n,
                device=ctx.device,
            )
        return _annotate_embedding_list(embs=[emb], ctx=ctx, output=output)

    if ctx.model_config is not None and not embedder_accepts_model_config(
        type(ctx.embedder),
        "get_embeddings_batch",
    ):
        out: list[Embedding] = []
        for spatial in spatials:
            with ctx.lock:
                emb = call_embedder_get_embedding(
                    embedder=ctx.embedder,
                    spatial=spatial,
                    temporal=temporal,
                    sensor=sensor,
                    model_config=ctx.model_config,
                    output=output,
                    backend=ctx.backend_n,
                    device=ctx.device,
                )
            out.append(emb)
        return _annotate_embedding_list(embs=out, ctx=ctx, output=output)

    with ctx.lock:
        kwargs: dict[str, Any] = {
            "spatials": spatials,
            "temporal": temporal,
            "sensor": sensor,
            "output": output,
            "backend": ctx.backend_n,
            "device": ctx.device,
        }
        if ctx.model_config is not None and embedder_accepts_model_config(
            type(ctx.embedder),
            "get_embeddings_batch",
        ):
            kwargs["model_config"] = ctx.model_config
        embs = ctx.embedder.get_embeddings_batch(**kwargs)
    return _annotate_embedding_list(
        embs=[normalize_embedding_output(emb=emb, output=output) for emb in embs],
        ctx=ctx,
        output=output,
    )


def run_user_input_request(
    *,
    model_n: str,
    spatials: list[SpatialSpec],
    input_arrays: list[np.ndarray],
    temporal: TemporalSpec | None,
    sensor: SensorSpec,
    model_config: dict[str, Any] | None,
    output: OutputSpec,
    device: str,
    input_metas: list[dict[str, Any]] | None = None,
    batch_size: int | None = None,
    input_prep: Any | None = None,
) -> list[Embedding]:
    """Run an embedding request over user-provided inputs (no provider fetch).

    *input_arrays* must already be matched and sliced to the model's band
    order for *sensor* (see ``tools.user_data.match_user_data_to_sensor``);
    this function only dispatches them through the embedder's prefetched-input
    path. ``backend="auto"`` is passed through so the cached embedder instance
    is shared with the default fetch path, but with an input array present no
    embedder resolves a provider, so no provider auth is required.

    Input prep follows the package default: under ``"tile"`` (the default),
    arrays larger than the model's tile size go through the shared tiler
    (native-resolution tiles + stitched grids — the same fairness semantics as
    the fetch path), while arrays that cannot tile keep the efficient batched
    dispatch. ``"resize"`` sends every array straight to the embedder, which
    downsamples to its fixed input size.

    Parameters
    ----------
    model_n : str
        Canonical model name.
    spatials : list[SpatialSpec]
        Spatial metadata per input (location context for models that condition
        on geometry, and for embedding meta).
    input_arrays : list[np.ndarray]
        Model-band-order arrays aligned with *spatials*.
    temporal : TemporalSpec or None
        Temporal metadata for models that condition on time.
    sensor : SensorSpec
        The model's resolved input sensor (band order authority).
    model_config : dict or None
        Optional model-specific settings.
    output : OutputSpec
        Requested output layout.
    device : str
        Target inference device.
    input_metas : list of dict or None
        Optional per-item provenance recorded as ``meta['user_input']``.
    batch_size : int or None
        Upper bound on how many items reach one embedder batch call: the
        dispatch is chunked to this size. Embedders with a smaller internal
        per-device forward batch still split further, so this caps GPU memory
        but cannot raise a model's own default. ``None`` dispatches all items
        in one call (the embedder's internal chunking applies). Items routed
        through the tiler are processed one at a time regardless (their tiles
        are batched by the embedder internally).
    input_prep : InputPrepSpec or str or None
        API-side input preprocessing policy; ``None`` uses the package
        default ``"tile"``. See the function description.

    Returns
    -------
    list[Embedding]
        Embeddings aligned with *spatials*.

    Raises
    ------
    ModelError
        If lengths mismatch, ``batch_size`` is invalid, or the embedder
        cannot take prefetched inputs.
    """
    if len(spatials) != len(input_arrays):
        raise ModelError(
            f"spatials/input arrays length mismatch: {len(spatials)} != {len(input_arrays)}"
        )
    if batch_size is not None and int(batch_size) < 1:
        raise ModelError(f"batch_size must be >= 1, got {batch_size}.")
    device_n = normalize_device_name(device)
    embedder, lock = get_embedder_bundle_cached(model_n, "auto", device_n)
    if not embedder_accepts_input_chw(type(embedder)):
        raise ModelError(
            f"Model '{model_n}' does not accept prefetched inputs (input_chw); "
            "it cannot embed user-provided data."
        )
    assert_supported(embedder, backend="auto", output=output, temporal=temporal)

    if model_config is not None:
        require_model_config_support(
            embedder=embedder,
            model_config=model_config,
            method_name="get_embeddings_batch_from_inputs",
        )

    from .tiling import (
        _call_embedder_get_embedding_with_input_prep,
        _resolve_tile_params,
        _stamp_input_prep_meta,
    )

    (
        input_prep_eff,
        input_prep_resolved,
        requested_mode,
        _model_policy,
    ) = resolve_model_aware_input_prep(model_n=model_n, input_prep=input_prep, output=output)

    # Route per item. Fixed-size models: arrays larger than the model's tile
    # size go through the shared tiler (native resolution preserved via
    # tiles), everything else keeps the efficient batched dispatch.
    # Flexible-size models (resolve_input_image_size adapts to input_hw)
    # consume any array as one seamless native pass instead — no tiling, with
    # a warning above _FLEX_NATIVE_WARN_PX since attention cost grows
    # quadratically with token count. An explicitly configured size restores
    # fixed-size behavior.
    tiled_set: set[int] = set()
    native_sizes: dict[int, int | None] = {}
    if str(getattr(input_prep_resolved, "mode", "tile")) != "resize":
        params = _resolve_tile_params(embedder, input_prep_resolved, model_config)
        for i, x in enumerate(input_arrays):
            h, w = int(x.shape[-2]), int(x.shape[-1])
            native = native_input_size(embedder, model_config, (h, w))
            threshold = native if native is not None else params.tile_size
            if threshold > 0 and (h > threshold or w > threshold):
                tiled_set.add(i)
            else:
                native_sizes[i] = native
    else:
        native_sizes = dict.fromkeys(range(len(input_arrays)))

    max_native = max((v for v in native_sizes.values() if v is not None), default=0)
    if max_native > _FLEX_NATIVE_WARN_PX:
        warnings.warn(
            f"Model '{model_n}' will consume a {max_native}px input as one "
            f"native pass (> {_FLEX_NATIVE_WARN_PX}px). Attention cost grows "
            "quadratically with token count; expect high GPU memory/time. "
            "Pass input_prep=InputPrepSpec(mode='tile', tile_size=...) to "
            "tile instead, or 'resize' to downsample.",
            UserWarning,
            stacklevel=3,
        )

    results: list[Embedding | None] = [None] * len(input_arrays)

    # Direct items grouped by native size: one embedder batch call per group,
    # configured by the same whole-input rule as the tilers (a flexible model
    # consumes the group's inputs at exactly that size).
    direct_groups: dict[int | None, list[int]] = {}
    for i in sorted(native_sizes):
        direct_groups.setdefault(native_sizes[i], []).append(i)
    for native, indices in direct_groups.items():
        group_config, resolved_mode = whole_input_config(embedder, model_config, native=native)
        if group_config is not None and group_config is not model_config:
            require_model_config_support(
                embedder=embedder,
                model_config=group_config,
                method_name="get_embeddings_batch_from_inputs",
            )
        step = int(batch_size) if batch_size is not None else max(1, len(indices))
        for s0 in range(0, len(indices), step):
            chunk = indices[s0 : s0 + step]
            kwargs: dict[str, Any] = {
                "spatials": [spatials[i] for i in chunk],
                "input_chws": [input_arrays[i] for i in chunk],
                "temporal": temporal,
                "sensor": sensor,
                "output": output,
                "backend": "auto",
                "device": device_n,
            }
            if group_config is not None:
                kwargs["model_config"] = group_config
            with lock:
                out = embedder.get_embeddings_batch_from_inputs(**kwargs)
            for i, emb in zip(chunk, out, strict=True):
                emb = normalize_embedding_output(emb=emb, output=output)
                results[i] = _stamp_input_prep_meta(
                    emb, requested_mode=requested_mode, resolved_mode=resolved_mode
                )

    for i in sorted(tiled_set):
        with lock:
            results[i] = _call_embedder_get_embedding_with_input_prep(
                embedder=embedder,
                spatial=spatials[i],
                temporal=temporal,
                sensor=sensor,
                output=output,
                backend="auto",
                device=device_n,
                input_chw=input_arrays[i],
                input_prep=input_prep_eff,
                model_config=model_config,
            )

    embs = [emb for emb in results if emb is not None]
    if len(embs) != len(input_arrays):
        raise ModelError("Internal error: user-input dispatch lost items.")
    if input_metas is not None:
        for emb, item_meta in zip(embs, input_metas, strict=False):
            if item_meta and isinstance(getattr(emb, "meta", None), dict):
                emb.meta.setdefault("user_input", item_meta)
    return embs
