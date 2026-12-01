from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np

from ..core.embedding import Embedding
from ..core.errors import ModelError
from ..core.specs import ModelInputSpec, OutputSpec, SensorSpec, SpatialSpec, TemporalSpec
from ..core.types import EmbedderCapabilities, FetchResult, declared_capability
from ..providers.base import ProviderBase
from ..tools.shape import parallel_indexed_fetch
from ..tools.spatial import FULL_WINDOW, square_spatial
from ..tools.temporal import FramePlan, TemporalRegime, declared_frame_plan, equal_frame_plan
from .meta import temporal_to_range
from .shared import require_sensor_bands


def _method_accepts_parameter(obj: Any, method_name: str, param_name: str) -> bool:
    declared = declared_capability(type(obj), method_name, param_name)
    if declared is not None:
        return declared
    fn = getattr(type(obj), method_name, None)
    if fn is None:
        return False
    try:
        sig = inspect.signature(fn)
    except Exception:
        return False
    if param_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


class EmbedderBase:
    """Base interface for all embedder implementations.

    Subclasses implement model-specific inference while keeping a common call
    signature used by higher-level API and pipeline code.
    """

    model_name: str = "base"
    input_spec: ModelInputSpec | None = None
    _allow_auto_backend: bool = True

    # Explicit routing capabilities (see ``EmbedderCapabilities``).  ``None``
    # falls back to signature introspection for third-party subclasses; every
    # in-tree embedder must declare this, enforced by a contract test.
    capabilities: EmbedderCapabilities | None = None

    # Model-policy flags consumed by generic layers.  Subclasses opt in by
    # overriding; generic code must branch on these, never on model names.
    #
    # Image-level ViT adapters whose "grid" output is a patch-token grid of a
    # single image-level encoder pass (tiled mosaics of it can show seams).
    _image_level_vit_patch_grid: bool = False
    # The embedder performs its own spatial tiling based on request size;
    # API-side ``input_prep`` has no effect and a non-resize request warns.
    _manages_own_input_prep: bool = False
    # The forward pass conditions on request geometry (e.g. lat/lon or GSD
    # encodings derived from ``spatial``); requests without a spatial (such as
    # ungeoreferenced user-provided data) must be refused, never fabricated.
    _requires_georef: bool = False
    # Serves precomputed embeddings (looked up by year) instead of running an
    # encoder on fetched imagery: no provider input, no per-frame dates.
    _is_precomputed: bool = False
    # The forward pass encodes acquisition time (month, day of year, ...).
    # Such models take every frame date from ``resolve_frame_timeline`` and
    # declare how their pretraining dated frames; ``None`` = no time encoding.
    _temporal_regime: TemporalRegime | None = None
    # The encoder takes a fixed band list, by position (``input_bands_for``):
    # ``resolve_input_sensor`` refuses a sensor with other bands instead of
    # letting them reach the encoder.
    _fixed_input_bands: bool = False
    # Bumped whenever this model's embeddings of an unchanged request change
    # (its inputs, preprocessing or frame sampling). A non-zero revision enters
    # the export fingerprint, so ``resume=True`` re-runs outputs made before.
    _output_revision: int = 0

    def __init__(self) -> None:
        self._providers: dict[str, ProviderBase] = {}

    def _get_provider(self, backend: str) -> ProviderBase:
        from ..providers.resolution import get_cached_provider

        return get_cached_provider(
            self._providers, backend=backend, allow_auto=self._allow_auto_backend
        )

    def describe(self) -> dict[str, Any]:
        """Return model capabilities and input/output requirements.

        Returns
        -------
        dict[str, Any]
            Metadata describing supported backends, outputs, and temporal hints.

        Raises
        ------
        NotImplementedError
            Must be implemented by concrete embedder subclasses.
        """
        raise NotImplementedError

    @property
    def has_custom_fetch(self) -> bool:
        """Whether this embedder provides its own fetch logic.

        Returns ``True`` when the embedder has an ``input_spec`` (spec-driven
        auto-fetch) or overrides ``fetch_input()`` (behavioral override).
        Used by the export pipeline to decide whether to delegate fetching
        to the embedder rather than using the generic provider path.
        """
        return self.input_spec is not None or type(self).fetch_input is not EmbedderBase.fetch_input

    def resolve_input_sensor(
        self, sensor: SensorSpec | None, *, check_bands: bool = True
    ) -> SensorSpec:
        """Return the sensor that every fetch path of this embedder uses.

        A given ``sensor`` (the API resolves user overrides into it) is used
        as is. Without one, the model's default applies: ``_default_sensor()``
        when the embedder defines it, else ``input_spec.to_sensor_spec()``.
        Fetch helpers take the collection and bands from this sensor, so the
        direct, batch and prefetch paths fetch the same data. With
        ``_fixed_input_bands`` and ``check_bands``, a given sensor must carry
        ``input_bands_for``. Overrides validate the sensor and call ``super()``.
        """
        if sensor is None:
            default_sensor = getattr(self, "_default_sensor", None)
            if callable(default_sensor):
                return default_sensor()
            if self.input_spec is None:
                raise ModelError(
                    f"{type(self).__name__} has no input_spec to derive a default sensor from."
                )
            return self.input_spec.to_sensor_spec()
        if check_bands and self._fixed_input_bands:
            require_sensor_bands(sensor, self.input_bands_for(sensor), model=self.model_name)
        return sensor

    def input_bands_for(self, sensor: SensorSpec) -> tuple[str, ...]:
        """The bands, in order, that the encoder takes for ``sensor``.

        Embedders with one input modality take ``input_spec.bands``; embedders
        that route by ``sensor.modality`` return that modality's bands.
        """
        if self.input_spec is None:
            raise ModelError(f"{type(self).__name__} has no input_spec bands.")
        return tuple(self.input_spec.bands)

    def input_spec_for_sensor(self, sensor: SensorSpec) -> ModelInputSpec | None:
        """The input contract that serves ``sensor``: its product and the products accepted instead.

        ``input_spec`` by default; an embedder that hands some modalities to
        another input branch returns that branch's spec.
        """
        return self.input_spec

    def plan_frames(
        self, temporal: TemporalSpec | None, model_config: dict[str, Any] | None = None
    ) -> FramePlan:
        """The sub-windows this model fetches for *temporal*, one per frame.

        Every path that fetches or dates frames (direct fetch, batch, API and
        export prefetch) calls this with the request's *model_config*, so they
        all fetch the same frames. A window is sampled by :meth:`sample_frames`.
        Declared acquisition dates (``TemporalSpec.at``) are the frames, one day
        each: window sampling options (``temporal_mode``, frame counts) do not
        apply to them, though they are still validated.

        Not meant to be overridden: override :meth:`sample_frames`.
        """
        t = temporal_to_range(temporal)
        window_plan = self.sample_frames(t, model_config)  # also validates the config
        if t.dates is None:
            return window_plan
        return declared_frame_plan(t)

    def sample_frames(
        self, temporal: TemporalSpec, model_config: dict[str, Any] | None = None
    ) -> FramePlan:
        """How this model samples a window (a range ``TemporalSpec``) into frames.

        Override to express the model's pretraining cadence (frame count,
        stride, single vs. multi). The default follows ``input_spec``: a
        ``"multi"`` spec splits the window into ``n_frames`` (default 8) equal
        bins, anything else fetches the whole window as one composite.
        """
        spec = self.input_spec
        if spec is not None and spec.temporal_mode == "multi":
            return equal_frame_plan(temporal, spec.n_frames or 8)
        return FramePlan(((str(temporal.start), str(temporal.end)),))

    def fetch_input(
        self,
        provider: ProviderBase,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        sensor: SensorSpec,
        model_config: dict[str, Any] | None = None,
        square_input: bool = True,
    ) -> FetchResult | None:
        """Fetch model input with model-specific or spec-driven logic.

        When ``input_spec`` is set and the method is not overridden, the
        default implementation performs a generic provider fetch using the
        spec's collection, bands, scale, and compositing parameters.  The
        returned array contains raw provider values (DN / native units);
        normalization to model input range is the embedder's responsibility
        and must be applied in ``get_embedding()``.  This ensures both
        ``get_embedding()`` and ``export_batch()`` use identical fetch
        semantics.

        Subclasses may override this for custom behavior (fallback chains,
        multi-sensor routing, fetch-time metadata).

        Parameters
        ----------
        provider : ProviderBase
            Ready provider instance.
        spatial : SpatialSpec
            Spatial request definition.
        temporal : TemporalSpec or None
            Optional temporal filter.
        sensor : SensorSpec
            Sensor/source definition.
        model_config : dict or None
            The request's model config, so the frames fetched are the ones
            :meth:`plan_frames` gives the direct path.
        square_input : bool
            Whether a ``_requires_square_input`` model should enlarge a
            rectangular ROI to a square fetch. Every pipeline path keeps the
            ``True`` default (the canonical fetch-square rule): tiled paths
            tile the square and crop the stitched output back to the ROI via
            ``meta['roi_window_geo']``. ``False`` is an escape hatch for
            callers that manage ROI geometry themselves.

        Returns
        -------
        FetchResult or None
            Fetched input data and metadata, or ``None`` to fall back to
            the generic provider fetch path.
        """
        spec = self.input_spec
        if spec is None:
            return None

        # Square-input models (``_requires_square_input``) enlarge a rectangular
        # ROI to a square of real imagery so the encoder gets a square,
        # in-distribution input. The ROI's window within that square travels in
        # meta['roi_window_geo'] for the embedder (or the tiled stitcher) to
        # crop the output back to.
        geo_roi = FULL_WINDOW
        if square_input and getattr(self, "_requires_square_input", False):
            spatial, geo_roi = square_spatial(spatial)

        # API-side prefetch must honor the resolved SensorSpec so tile/auto
        # input prep uses the same fetch overrides as the direct embedder path.
        # The bands are not checked here: the export plan may pass a band union
        # shared by several models (providers.prefetch_plan), and each model
        # checks its own sensor when it embeds.
        fetch_sensor = self.resolve_input_sensor(sensor, check_bands=False)

        from ..providers.fetch import (
            fetch_collection_patch_chw,
            fetch_planned_frames,
            sensor_fetch_kwargs,
        )
        from ..tools.shape import roi_fetch_meta

        # Embedder entry points resolve temporal via temporal_to_range (None ->
        # package default window). The prefetch path must fetch the same window,
        # so normalize here too instead of raising on None / fetching unfiltered.
        temporal = temporal_to_range(temporal)

        # The spec's temporal_mode selects single-composite vs. equal-divided
        # time-series fetch; both are collection-agnostic and fully driven by
        # the resolved SensorSpec.
        frame_dates: tuple[str, ...] | None = None
        if spec.temporal_mode == "multi":
            # The model's own frame plan (sample_frames), as on its direct path.
            plan = self.plan_frames(temporal, model_config)
            if plan.frames == "scene" and fetch_sensor.cloudy_pct != spec.cloudy_pct:
                warnings.warn(
                    f"{self.model_name} takes the least cloudy scene of each frame bin "
                    f"with no cloud threshold: cloudy_pct={fetch_sensor.cloudy_pct} is not "
                    "applied.",
                    UserWarning,
                    stacklevel=2,
                )
            raw, frame_dates = fetch_planned_frames(
                provider,
                spatial=spatial,
                temporal=temporal,
                plan=plan,
                **sensor_fetch_kwargs(fetch_sensor),
            )
        else:
            raw = fetch_collection_patch_chw(
                provider,
                spatial=spatial,
                temporal=temporal,
                **sensor_fetch_kwargs(fetch_sensor),
            )

        meta = dict(roi_fetch_meta(geo_roi) or {})
        if frame_dates is not None:
            # The dates of the frames travel with them (JSON-native), never on
            # self: one embedder instance serves concurrent export fetches.
            meta["frame_dates"] = list(frame_dates)
        return FetchResult(data=raw, meta=meta)

    def _fetch_own_input(
        self,
        backend: str,
        *,
        spatial: SpatialSpec,
        temporal: TemporalSpec | None,
        sensor: SensorSpec,
        model_config: dict[str, Any] | None = None,
        provider: ProviderBase | None = None,
    ) -> FetchResult:
        """This model's input for one ROI through :meth:`fetch_input`.

        For an embedder's own fetch (``get_embedding`` without ``input_chw``,
        batch paths), so it fetches what the API and export prefetch fetch and
        gets the same fetch meta (ROI window, picked scene dates).
        """
        fr = self.fetch_input(
            provider if provider is not None else self._get_provider(backend),
            spatial=spatial,
            temporal=temporal,
            sensor=sensor,
            model_config=model_config,
        )
        if fr is None:
            raise ModelError(f"{self.model_name} has no input_spec to fetch with.")
        return fr

    def _get_embeddings_batch_via_fetch_input(
        self,
        *,
        spatials: list[SpatialSpec],
        temporal: TemporalSpec | None,
        sensor: SensorSpec,
        model_config: dict[str, Any] | None,
        output: OutputSpec,
        backend: str,
        device: str,
        max_workers: int,
    ) -> list[Embedding]:
        """Fetch each ROI with :meth:`_fetch_own_input` (in parallel), then embed
        the inputs with their fetch meta via :meth:`get_embeddings_batch_from_inputs`."""
        provider = self._get_provider(backend)
        fetched = parallel_indexed_fetch(
            len(spatials),
            lambda i: self._fetch_own_input(
                backend,
                spatial=spatials[i],
                temporal=temporal,
                sensor=sensor,
                model_config=model_config,
                provider=provider,
            ),
            max_workers=max_workers,
        )
        return self.get_embeddings_batch_from_inputs(
            spatials=spatials,
            input_chws=[fr.data for fr in fetched],
            temporal=temporal,
            sensor=sensor,
            model_config=model_config,
            output=output,
            backend=backend,
            device=device,
            fetch_metas=[fr.meta for fr in fetched],
        )

    def resolve_input_image_size(
        self,
        model_config: dict[str, Any] | None,
        *,
        input_hw: tuple[int, int] | None = None,
    ) -> int | None:
        """The input size the encoder will consume for this request, or ``None``.

        Generic layers (the tiler's tile-size resolution and the user-data
        routing) consult this before falling back to the static
        ``describe().defaults.image_size``. Flexible-size embedders
        (FlexiViT-style models) override it: an explicitly configured
        ``model_config`` size wins, and otherwise — when *input_hw* is given —
        they adapt to the input itself, so any input runs as one native pass
        instead of being tiled at the training tile size. The default returns
        ``None`` (fixed-size model; use the static default).
        """
        return None

    def tiled_dispatch_model_config(
        self,
        model_config: dict[str, Any] | None,
        *,
        tile_size: int,
    ) -> dict[str, Any] | None:
        """Adapt ``model_config`` when the generic tiler dispatches pre-tiled inputs.

        The batch tiler slices each image into ``tile_size`` tiles before
        calling ``get_embeddings_batch_from_inputs``.  Embedders whose forward
        pass must know this (e.g. to disable internal resizing of the already
        tile-sized inputs) override this hook and return an augmented config.
        The default returns *model_config* unchanged.
        """
        return model_config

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
    ) -> Embedding:
        """Compute a single embedding.

        Parameters
        ----------
        spatial : SpatialSpec
            Spatial request definition.
        temporal : TemporalSpec or None
            Optional temporal filter.
        sensor : SensorSpec or None
            Optional sensor override for provider-backed models.
        model_config : dict[str, Any] or None
            Optional model-specific settings such as architecture variant.
        output : OutputSpec
            Requested output layout.
        backend : str
            Backend/provider selector.
        device : str
            Target inference device.
        input_chw : np.ndarray or None
            Optional prefetched CHW input to bypass provider fetch.

        Returns
        -------
        Embedding
            Embedding payload and metadata.

        Raises
        ------
        NotImplementedError
            Must be implemented by concrete embedder subclasses.
        """

        raise NotImplementedError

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
        """Default batch implementation: loop over spatials.

        Embedders that can do true batching (e.g. torch models) should override.

        Parameters
        ----------
        spatials : list[SpatialSpec]
            Spatial requests to process.
        temporal : TemporalSpec or None
            Optional temporal filter applied to all inputs.
        sensor : SensorSpec or None
            Optional sensor override.
        model_config : dict[str, Any] or None
            Optional model-specific settings.
        output : OutputSpec
            Requested output layout.
        backend : str
            Backend/provider selector.
        device : str
            Target inference device.

        Returns
        -------
        list[Embedding]
            Embeddings in the same order as ``spatials``.
        """
        out: list[Embedding] = []
        for s in spatials:
            kwargs: dict[str, Any] = {
                "spatial": s,
                "temporal": temporal,
                "sensor": sensor,
                "output": output,
                "backend": backend,
                "device": device,
            }
            if model_config is not None:
                self._require_model_config_support(model_config)
                kwargs["model_config"] = model_config
            out.append(self.get_embedding(**kwargs))
        return out

    def _require_model_config_support(self, model_config: dict[str, Any]) -> None:
        """Raise unless ``get_embedding`` accepts model-specific settings.

        The batch paths previously dropped an unsupported ``model_config``
        silently while the single path raised — the same request behaved
        differently depending on which path served it.
        """
        if not _method_accepts_parameter(self, "get_embedding", "model_config"):
            from ..core.errors import ModelError

            keys = sorted(str(k) for k in model_config)
            raise ModelError(
                f"Model {self.model_name} does not accept model-specific keyword "
                f"arguments; got keys {keys}."
            )

    def get_embeddings_batch_from_inputs(
        self,
        *,
        spatials: list[SpatialSpec],
        input_chws: list[np.ndarray],
        temporal: TemporalSpec | None = None,
        sensor: SensorSpec | None = None,
        model_config: dict[str, Any] | None = None,
        output: OutputSpec = OutputSpec.pooled(),
        backend: str = "auto",
        device: str = "auto",
        fetch_metas: list[dict[str, Any] | None] | None = None,
    ) -> list[Embedding]:
        """Batch inference with prefetched CHW inputs.

        Default implementation keeps existing behavior by looping through
        get_embedding(..., input_chw=...).
        Embedders that can do true batched model forward should override.

        Parameters
        ----------
        spatials : list[SpatialSpec]
            Spatial requests aligned with ``input_chws``.
        input_chws : list[np.ndarray]
            Prefetched CHW arrays, one per spatial.
        temporal : TemporalSpec or None
            Optional temporal filter.
        sensor : SensorSpec or None
            Optional sensor override.
        model_config : dict[str, Any] or None
            Optional model-specific settings.
        output : OutputSpec
            Requested output layout.
        backend : str
            Backend/provider selector.
        device : str
            Target inference device.
        fetch_metas : list of dict or None
            Per-item fetch metadata aligned with ``input_chws`` (e.g. the
            ``roi_window_geo`` window of a square-fetched input). Forwarded to
            ``get_embedding(fetch_meta=...)`` when that method accepts it.

        Returns
        -------
        list[Embedding]
            Embeddings in the same order as inputs.

        Raises
        ------
        ValueError
            If ``spatials`` and ``input_chws`` lengths differ.
        """
        if len(spatials) != len(input_chws):
            raise ValueError(
                f"spatials/input_chws length mismatch: {len(spatials)} != {len(input_chws)}"
            )
        accepts_fetch_meta = _method_accepts_parameter(self, "get_embedding", "fetch_meta")
        out: list[Embedding] = []
        for k, (s, x) in enumerate(zip(spatials, input_chws, strict=False)):
            kwargs: dict[str, Any] = {
                "spatial": s,
                "temporal": temporal,
                "sensor": sensor,
                "output": output,
                "backend": backend,
                "device": device,
                "input_chw": x,
            }
            if model_config is not None:
                self._require_model_config_support(model_config)
                kwargs["model_config"] = model_config
            if fetch_metas is not None and k < len(fetch_metas) and accepts_fetch_meta:
                kwargs["fetch_meta"] = fetch_metas[k]
            out.append(self.get_embedding(**kwargs))
        return out
