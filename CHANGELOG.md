# Changelog

All notable changes to `rs-embed` will be documented in this file.

The project keeps this changelog as the canonical release record. GitHub Releases should summarize the same versioned changes rather than introducing a second source of truth.

The format is based on Keep a Changelog, and the project follows Semantic Versioning with extra care around model and embedding semantics.

## [Unreleased]

### Added

- **`ProviderBase.list_acquisitions(spatial=, temporal=, collection=)`** lists the UTC days a collection imaged the ROI as `Acquisition(date, cloud_pct, coverage)`: scene cloud cover and the fraction of the ROI the day's footprints cover (GEE implements it). `FramePlan(frames="scene")` and `providers.fetch.fetch_planned_frames` fetch one picked scene per frame bin and return the scenes' dates, which travel to the model as `fetch_meta["frame_dates"]` (frame date source `"selected"`). A provider serves `anysat` and `agrifm` only if it implements `list_acquisitions`.
- **`EmbedderBase._output_revision`** is bumped when a model's embeddings of an unchanged request change; a non-zero revision enters the export fingerprint, so `resume=True` re-runs outputs made before the change. `agrifm`, `anysat`, `clay`, `dofa`, `galileo`, `prithvi`, `terrafm`, `thor` and `wildsat`, whose embeddings change in this release, are at revision 1. Exports written with `save_manifest=False` have no fingerprint to compare: delete their outputs before re-running.
- **`TemporalSpec.at(*dates)` declares when each frame of your own imagery was acquired.** `UserData(temporal=TemporalSpec.at("2022-04-03", "2022-04-13", ...))` takes one date per frame, in frame order; `galileo`, `anysat`, `prithvi`, `olmoearth` and `clay` encode those dates instead of dates inferred from the window. Provider fetches (`get_embedding`, `get_embeddings_batch`, `export_batch`) take it too: each date is fetched as its own UTC day without the scene-level `cloudy_pct` filter, a date without imagery raises instead of being back-filled, a single-image model takes one date, and precomputed models refuse it. Window sampling options (`temporal_mode`, `n_frames`, `max_frames`) do not apply to declared dates.
- **`providers.fetch.sensor_fetch_kwargs(sensor)`** turns a resolved `SensorSpec` into fetch keyword arguments, and **`EmbedderBase.resolve_input_sensor(sensor, *, check_bands=True)`** returns the sensor every fetch path of an embedder uses (the given one, else the model default); an override validates the sensor and passes `check_bands` on to `super()`. Custom `fetch_input` overrides should use both instead of collection literals.
- **Product matching for user data and fetches.** A model may accept products besides its own (`ModelInputSpec.accepts`); user data of an accepted product runs with a `ProductShiftWarning`, any other product is refused naming both. `list_models_for_data` entries gain `match` (how the product matches: `exact` / `accepted` / `incompatible`), `warning` and `modality` (every modality is checked, so S1 data and satmaepp's `s2_10b` show up), and an undeclared band order is now reported per model instead of aborting the report. `FetchSpec(product=...)` and `export-npz --product` fetch another product of the same sensor family with the model's bands, warning when it is not the model's own and refusing bands the product lacks. Embedding meta records `product`; for user data, `source` and `product` describe the declared data and `meta["user_input"]` adds `product`, `model_product` and `product_match`.
- **Imagery products.** `rs_embed.core.products` maps product names (`s2_l1c`, `s2_l2a`, `s1_grd`, `s1_grd_float`) and their aliases to collection ids. `ModelInputSpec.from_product(...)` declares a model's input by product, `ModelInputSpec.product` reads it back, and on-the-fly models' `describe()` inputs report it. `UserData` recognizes S2 L1C names (`s2_l1c`, `s2_toa`) and defaults a 13-channel L1C array to the canonical order with `B10`.
- **Multi-frame fetches take explicit frame bins.** `fetch_multiframe_patch_raw_tchw(bins=...)` and `ProviderBase.fetch_multiframe_collection_raw_tchw(bins=..., backfill=...)` fetch one frame per `[start, end)` bin; `backfill=False` raises on a bin without imagery instead of filling it from the whole window. A provider receives `bins` only when they differ from an equal split of the window and `backfill` only for declared dates, so custom providers without them keep serving windows.
- **`EmbedderBase.sample_frames(temporal, model_config)`** declares how a model splits a window into frames; `EmbedderBase.plan_frames` returns that `FramePlan` (one bin per frame), and every fetch path and the frame dates read it.
- **`EmbedderBase._fixed_input_bands` and `input_bands_for(sensor)`** let an embedder whose encoder takes a fixed band list refuse a sensor with other bands; `providers.fetch.s1_collection_id(use_float_linear)` names the S1 collection a provider fetches.

### Changed

- **Time-encoding models take every frame date from one shared timeline and record it.** Embedding meta gains `frame_dates` and `frame_dates_source` (`"acquisition"` or `"window"`); dates derived from a window are unchanged. For user data: a multi-frame array without declared dates warns that its dates are inferred; `olmoearth` no longer requires one frame per 30-day bin (other frame counts are dated by splitting the window) and sets `date_str` only for single-frame inputs; With declared dates, meta reports `temporal_sampling="acquisition"` instead of the window's sampling plan, and frames a model leaves out (`prithvi`: identical to an earlier frame, `olmoearth`: no valid pixels) are listed in `dropped_frame_dates` with a warning. `clay` renames `metadata_conditioning.time_midpoint` to `date`.
- **`fetch_input` receives the request's `model_config`.** `EmbedderBase.fetch_input(..., model_config=None)` and every override that accepts `model_config=` get the whole config, so the API and export prefetch fetch the frames the direct path plans; overrides without it get nothing. `EmbedderCapabilities.fetch_temporal_mode` and the `temporal_mode=` argument are removed.
- **`anysat` and `agrifm` take one real scene per frame.** A window was split into 8 sub-windows (`RS_EMBED_*_FRAMES`), each a median composite of its scenes under `cloudy_pct`, back-filled from the whole window when empty and dated at its midpoint; both models were pretrained on series of single scenes, cloudy ones included. The window is now split into one bin per 5 days, at most `max_frames` (default 16, set with `max_frames=` or `RS_EMBED_ANYSAT_MAX_FRAMES` / `RS_EMBED_AGRIFM_MAX_FRAMES`), and each bin takes the least cloudy (by scene-wide cloud cover, with no threshold) of its days that cover the whole ROI. A bin without a scene gives no frame and a bin with only partial days takes the most covered one, each with a `UserWarning`; an explicit `cloudy_pct` warns that it is not applied. Frames are dated by their scene's acquisition day (`frame_dates_source="selected"`, which `anysat` encodes as day of year) and meta records `cloudy_pct=None`. The old `RS_EMBED_*_FRAMES` variables are read as the cap with a `FutureWarning`, and `agrifm` now takes `model_config`. `anysat` and `agrifm` embeddings of fetched imagery change; `resume=True` re-runs their earlier exports.
- **`galileo`, `anysat` and `agrifm` embed a single image as one frame.** A `[C,H,W]` image (user data or `input_chw`) was repeated into a series of identical frames (`galileo`: the window's frame count; `anysat`, `agrifm`: `RS_EMBED_*_FRAMES`, default 8). The upstream models take a single image as `T=1`, and so does rs-embed now. Embeddings of single-image input change; series input and provider fetches are unchanged. `agrifm` meta reports `input_mode="chw_single_frame"` and no longer has `input_repeated_to_t`.
- **`galileo` meta describes the frames it fetches.** Galileo takes one frame per ~30-day bin of the window but fetches them as equal sub-windows; `meta["temporal_sampling"]` said `fixed_stride` and now says `equal_divided`, with the actual spacing in `effective_stride_days`. Embeddings are unchanged.
- **`wildsat` fetches S2 L1C and renders it as the true-colour image it was trained on.** WildSAT was trained on SatlasPretrain's 8-bit Sentinel-2 TCI PNGs (ESA's L1C true-colour image, 255 at DN 3558). rs-embed fed it L2A stretched per tile between the tile's own darkest and brightest value. It now fetches `COPERNICUS/S2_HARMONIZED`, accepts L2A with a `ProductShiftWarning`, and `RS_EMBED_WILDSAT_NORM` defaults to `tci`: `DN × 255 / 3558` as 8-bit, minus the image minimum, as WildSAT's own loaders do. `minmax` keeps the previous rendering, a full per-tile stretch that WildSAT does not use; the previous embeddings need both `RS_EMBED_WILDSAT_NORM=minmax` and `fetch=FetchSpec(product="s2_l2a")`. `wildsat` embeddings change: `resume=True` re-runs earlier `wildsat` exports.
- **`dofa` fetches S2 L1C and scales it the way DOFA was pretrained.** DOFA's Sentinel-2 pretraining data is SatlasPretrain: S2 L1C stored as 8-bit PNGs, with B4/B3/B2 from ESA's true-colour image (255 at DN 3558) and the other bands as `clip(DN / 32, 0, 255)`. rs-embed fed it S2 L2A scaled by `DN / 10000 × 255`, which put the visible bands far below DOFA's statistics. It now fetches `COPERNICUS/S2_HARMONIZED`, applies the SatlasPretrain scaling, and accepts L2A with a `ProductShiftWarning`. `dofa` embeddings change, for L2A input too. `resume=True` re-runs earlier `dofa` exports, L2A ones included. `FetchSpec(product="s2_l2a")` keeps L2A input, with the new scaling.
- **`galileo` and `satmaepp` (`modality="s2_10b"`) fetch S2 L1C, the product they were pretrained on.** Both used S2 L2A (`COPERNICUS/S2_SR_HARMONIZED`); they now fetch `COPERNICUS/S2_HARMONIZED` and accept L2A with a `ProductShiftWarning`. Their embeddings change: `resume=True` re-runs exports that include them, since the export fingerprint records the collection. To keep L2A input, pass `fetch=FetchSpec(product="s2_l2a")` (or `export-npz --product s2_l2a`). L1C user data now matches them exactly, and L2A user data is accepted with the same warning.
- **`terrafm` uses TerraFM's published input preprocessing.** S2 surface reflectance is scaled with TerraFM's `s2_l2a` pretraining statistics instead of `/10000` and goes through the L2A patch-embedding stem (`is_l2a=True`) instead of the L1C stem; S1 is converted to dB and scaled with TerraFM's `s1` statistics instead of `log1p` + per-image percentile scaling. The vendored `terrafm.py` is updated from upstream. `terrafm` embeddings change: `resume=True` re-runs earlier `terrafm` exports.
- **`thor` normalizes S1 the way THOR was pretrained.** `thor_stats` on `modality="s1"` used the shared `log1p` + per-image percentile scaling, which squeezed VV/VH into `[0, 1]` and changed with each scene. It now converts backscatter to dB and standardizes it with THOR's IW 10 m statistics, filling nodata with the band's image mean as THOR's loader does; `use_float_linear=False` (dB) input is accepted. S1 and S2 inputs are clipped to ±5σ, as in pretraining. `RS_EMBED_THOR_NORMALIZE=s1_log_normalize` keeps the previous S1 scaling. `thor` S1 embeddings change: `resume=True` re-runs earlier `thor` exports.
- **`galileo` normalizes S2 the way Galileo was pretrained, by default.** `RS_EMBED_GALILEO_NORM` now defaults to `official_stats` instead of `none`, which passed raw SR (`0..10000`) to the encoder. `official_stats` also had the wrong formula: it now computes `(x - (mean - 2·std)) / (4·std)` per S2 band, as upstream `train.py` does, instead of `(x - mean) / std`. `galileo` embeddings change: `resume=True` re-runs earlier `galileo` exports.
- **`prithvi` standardizes S2 the way Prithvi-EO-2.0 was pretrained.** Each band is now standardized with the pretraining mean/std from the model's `config.json` (`(DN - mean) / std`, no clipping) instead of `/10000` clipped to `[0, 1]`, and nodata pixels and padding are set to `0.0001` as upstream `inference.py` does. `prithvi` embeddings change: `resume=True` re-runs earlier `prithvi` exports.
- **`agrifm` feeds bands in AgriFM's own order.** AgriFM takes the 10 m bands first (`B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12`), and its normalization statistics follow that order; rs-embed fed `B2..B12` in wavelength order, so channels 3–6 got the wrong bands and the wrong mean/std. `UserData` declarations are reordered automatically; raw `input_chw` arrays must now use the new order. `agrifm` embeddings change: `resume=True` re-runs earlier `agrifm` exports.
- **Models with a fixed band list refuse a sensor with other bands.** `agrifm`, `anysat`, `fomo`, `galileo`, `olmoearth`, `prithvi`, `terrafm`, `terramind` and `thor` raise a `ModelError` naming their bands when a `SensorSpec` lists other bands or another order (aliases such as `BLUE` = `B2` match), before anything is fetched; before, depending on the path, they ignored the sensor's bands or fed them to the encoder. `satmaepp` (`s2_10b`) already refused them and now accepts aliases. To change only how bands are fetched, pass `fetch=FetchSpec(...)`.
- **`anysat` standardizes S2 with fixed statistics by default.** AnySat standardizes each dataset with fixed per-band statistics, but rs-embed z-scored every tile against its own mean/std, which erased brightness and spectral differences between tiles. `RS_EMBED_ANYSAT_NORM` now defaults to `global_l2a_stats` (Clay v1.5's published global S2 L2A statistics); `treesatai_stats` uses the TreeSatAI-TS statistics upstream publishes, and `per_tile_zscore` gives the previous behavior. `anysat` embeddings change: `resume=True` re-runs earlier `anysat` exports.
- **`clay` encodes the image's date at noon.** The hour term of Clay's time encoding was midnight (`hour = 0`), since frame dates carry no time of day; it is now noon (`hour = 12`), a daylight hour like that of any optical scene. `clay` embeddings change: `resume=True` re-runs earlier `clay` exports.

### Removed

- **`remoteclip` no longer reads a checkpoint from `sensor.collection="hf:<id>"`.** The collection reached the provider as an imagery collection on the default tiled path, so the request failed there. Pass `model_config={"model_id": "<id>"}` or set `RS_EMBED_REMOTECLIP_ID`; an `hf:` collection now raises a `ModelError` naming the replacement.
- **`providers.fetch.fetch_s2_rgb_chw`** is removed: it always fetched `COPERNICUS/S2_SR_HARMONIZED` B4/B3/B2 whatever the sensor said. Use `fetch_collection_patch_chw(..., **sensor_fetch_kwargs(sensor))`.

### Fixed

- **Tiles of a prefetched input keep its fetch metadata.** When the API or an export tiles a prefetched input, each tile now receives the input's fetch meta (all but the ROI window, which is cropped on the stitched grid); the API passed none to tiles.
- **The API and export prefetch fetch the frames `get_embedding` fetches.** The prefetch saw only `temporal_mode` from the model config: `galileo` ignored `n_frames`, `prithvi` ignored `max_frames` (`max_frames=1` over a window of 56 days or more failed with "input_chw must be CHW"), and `anysat` and `agrifm` fetched 8 frames whatever `RS_EMBED_*_FRAMES` said. Exporting `anysat` and `agrifm` together also shared one fetch. Each now fetches its own planned frames.
- **`resume=True` works for exports with a `TemporalSpec.range(...)`.** A range spec carried the `TemporalSpec.year` constructor as its `year` value, whose repr (a memory address) entered the export fingerprint, so every new process saw a different request and re-ran all range-mode outputs. Range specs now have `year=None`; their fingerprints change once, year-mode fingerprints are unchanged.
- **On-the-fly models fetch the collection and bands of the resolved sensor on every path.** The direct and batch paths of `agrifm`, `anysat`, `fomo`, `galileo`, `prithvi`, `remoteclip`, `satmae`, `satmaepp`, `scalemae`, `terrafm`, `terramind`, `thor` and `wildsat` fetched `COPERNICUS/S2_SR_HARMONIZED` regardless of a passed `SensorSpec`, while the tiled and export paths honored it, and several recorded that collection in their meta even for other inputs. `clay` and `dofa` now honor `sensor.fill_value` on the direct path too and record the resolved sensor's collection as `source` on their batch paths, and `olmoearth` and `thor` record the S1 collection actually fetched. Default calls fetch the same pixels as before.
- **`clay` and `dofa` embed an all-zero input** (an empty tile, or a window without imagery filled with 0) instead of refusing it as "already normalized".
- **`terrafm` batches fetch raw S2 values like its other paths.** `get_embeddings_batch` clipped S2 at 10000 and round-tripped it through `/10000` in float32, so it could differ from `get_embedding` and exports; it also failed for a `SensorSpec` without `modality`.

## [0.4.0] — 2026-11-01

Google Earth Engine fetches are about 3–10× faster with the same pixels, and a round of fixes makes ROI cropping and pooling consistent across models. Several of those fixes change embeddings, so read the upgrade notes before comparing with results from 0.3.x.

### Upgrade notes

Several fixes below change embeddings that earlier versions returned. Re-export results that fall in these cases:

- `thor`: ROIs smaller than 288 px under the default input prep, inputs that `native_snap` padded or cropped, pooled output of rectangular ROIs, and some non-default `RS_EMBED_THOR_*` settings.
- On-the-fly models: ROIs no larger than one tile in batched or combined exports, and ROIs up to 10% larger than one tile on every path.
- Square-input models (`agrifm`, `anysat`, `clay`, `dofa`, `fomo`, `galileo`, `prithvi`, `remoteclip`, `olmoearth`): grid and ROI-pooled output when the array fed to the model was not square, such as rectangular `get_embedding_from_data` inputs.
- ROI-pooled vectors of a rectangular `BBox` for `dofa`, `remoteclip`, `wildsat`, `terrafm`, `fomo`, `scalemae`, `satmaepp_s2`, `satvision_toa`, and `anysat` with `pooled_source="tile"`, and tiled pooled output with `pooling="max"` of models whose pooled vector is a CLS token or a fixed mean.
- `anysat` with `scale_m` other than 10: pass `patch_size=scale_m // 10` to reproduce the earlier output.

`INPUT_PREP_VERSION` is now `4`, so `resume=True` re-runs on-the-fly outputs written by earlier versions. The `anysat` `scale_m` change is not covered by it: re-run those exports without `resume`.

### Added

- **`anysat` takes a `patch_size`**, in pixels per patch side: `model_config={"patch_size": n}` or `RS_EMBED_ANYSAT_PATCH_SIZE=n`. The default, `1`, matches the previous behavior at `scale_m=10`. ([#142](https://github.com/cybergis/rs-embed/pull/142))

### Changed

- **GEE fetches are about 3–10× faster, with the same pixels.** Pixels download as binary arrays (`computePixels`) instead of JSON, the time bins of multi-frame inputs download concurrently, and Earth Engine is initialized once per process instead of on every request. A 4 km `gse` patch now takes about 2 s instead of 14 s, and `olmoearth`'s input about 3 s instead of 27 s. Large `BBox` requests split into fewer pieces, and a `PointBuffer` now works up to a `buffer_m` of about 15.8 km at 10 m (2,560 m before). ([#144](https://github.com/cybergis/rs-embed/pull/144), [#145](https://github.com/cybergis/rs-embed/pull/145))
  - Custom providers: `ProviderBase.fetch_array_chw` takes `spatial=` instead of `region=`.
  - A failed image-count query for a time series now raises instead of being ignored.
- **`anysat` no longer derives its patch size from `sensor.scale_m`**, and `scale_m` no longer has to be a multiple of 10 (see Upgrade notes). ([#142](https://github.com/cybergis/rs-embed/pull/142))
- **`olmoearth` `patch_size` / `image_size` and `anysat` `patch_size` reject non-integers** instead of truncating them; whole-number floats such as `4.0` still work. ([#142](https://github.com/cybergis/rs-embed/pull/142))

### Fixed

- **Inputs that fit in one tile reach the model whole.** The tiler padded them in batched and combined exports and shrank inputs up to 10% larger than a tile, so exports and `get_embedding` could disagree. `olmoearth` now runs such ROIs at their native size. ([#136](https://github.com/cybergis/rs-embed/pull/136))
- **`thor` runs at the correct pixel spacing.** Its fixed resize told the model the wrong ground size for inputs other than 288 px (about 11% off at 256 px). Sub-tile ROIs now go through `native_snap`, and any remaining resize warns and records `effective_gsd_m`. ([#136](https://github.com/cybergis/rs-embed/pull/136))
- **`thor` `native_snap` pads with edge pixels instead of zeros, crops the ROI in the right frame, and pools rectangular ROIs like square ones.** ([#137](https://github.com/cybergis/rs-embed/issues/137), [#138](https://github.com/cybergis/rs-embed/pull/138))
- **Square-input models crop the ROI in their own input frame.** For non-square inputs the grid could be one token off and keep padding cells. ([#139](https://github.com/cybergis/rs-embed/issues/139), [#141](https://github.com/cybergis/rs-embed/pull/141))
- **ROI-pooled vectors are comparable with the model's own pooled vector.** Several models ignored the ROI, pooled it in another feature space, or used another reduction; every on-the-fly model now pools an ROI the way it pools a whole input. ([#140](https://github.com/cybergis/rs-embed/issues/140), [#143](https://github.com/cybergis/rs-embed/pull/143))
- **A resumed combined export keeps each input's ROI window and fetch flags**, and `clay` / `dofa` crop the ROI on the tensor-backend batch path. ([#141](https://github.com/cybergis/rs-embed/pull/141))
- **GEE fetches no longer add a row south of an ROI whose south edge lies exactly on a pixel line**, such as a `PointBuffer` on the equator with `buffer_m` a multiple of `scale_m`. ([#145](https://github.com/cybergis/rs-embed/pull/145))

## [0.3.1] — 2026-10-14

Bug-fix release for large Google Earth Engine requests ([#134](https://github.com/cybergis/rs-embed/issues/134)). `gse` could return duplicated mosaics for ROIs above about 262,144 pixels, and every GEE-backed model could gain a fill-value row or column, or lose a real one, where an oversized request was split. If you exported `gse` embeddings, or grid outputs from on-the-fly models, for `BBox` ROIs above that size, re-export them.

### Fixed

- **`gse` no longer returns duplicated mosaics for large ROIs.** `gse` used to tile oversized requests itself: it sized them with an estimate that undercounts EPSG:3857 pixels by about 1/cos(lat), cut overlapping tiles, and joined them with a plain concatenation. Results came back duplicated at any latitude: a near-complete copy of the ROI in each quadrant at high latitude, about 2.2× at 35–38°N and 500 m. Pooled vectors were biased the same way, and some requests raised a `ValueError`. `gse` now makes a single provider request and leaves the splitting to the provider.
- **GEE requests above the `sampleRectangle` pixel limit now stitch exactly.** The provider's pixel-limit fallback cut requests at the Mercator midpoint and then trimmed or padded each seam toward an estimated length, which could insert a fill-value row/column or drop a real one. Cuts now fall on pixel edges of the common EPSG:3857 grid, so a split request reproduces the single-request grid exactly. Oversized `BBox` requests are also split up front instead of after a failed request.
  - **Who was affected:** `gse` and all on-the-fly models (single-image, Sentinel-1 and multi-frame fetches share this path), for a `BBox` ROI above 262,144 pixels at `scale_m`, roughly 5 km × 5 km at 10 m. Not every such request was hit; it depended on where the cut landed. For on-the-fly models a seam showed up as a black line in the model input, with the image beyond it shifted by one pixel. That perturbed grid embeddings near the seam and slightly biased pooled vectors.
  - **Not affected:** `PointBuffer` ROIs (an oversized one raises an error instead), `BBox` ROIs under the limit, `tessera`, `copernicus_embed`, user-provided data (`get_embedding_from_data`), and model-side `input_prep="tile"` tiling.

### Deprecated

- **`RS_EMBED_GSE_MAX_PIXELS`** no longer has any effect and emits a `FutureWarning` when set; it will be removed in a future release. It only served as a workaround for the `gse` duplication above.

## [0.3.0] — 2026-09-27

Bring-your-own-data: embed imagery you already have (arrays or GeoTIFFs) without any provider fetch, plus cache-first Hugging Face loading and restored `tessera` downloads. `tessera` grid outputs now come back on the common EPSG:3857 grid instead of native UTM, so their shape, transform and `meta` keys differ from 0.2.x; re-export tessera grids you want to compare against provider-backed models.

### Fixed

- **`tessera` downloads work again.** `pyproject.toml` now requires `geotessera>=0.10`; the old tile host (`dl2.geotessera.org`) was retired upstream and the data moved to Source Cooperative in that release.
- **Tessera embeddings now land on the common EPSG:3857 grid.** Previously tessera returned native UTM tiles, making pixel-for-pixel comparison with provider-fetched patches impossible and cross-UTM-zone ROIs an error. Tiles are now resampled (nearest-neighbour) onto the shared 10 m Web Mercator lattice; cross-zone ROIs produce a `UserWarning` instead of crashing. Grid/projection logic consolidated in the new `tools/projection.py`.
- **Warm-cache model loading no longer contacts the Hugging Face Hub.** All `hf_hub_download` / `snapshot_download` calls (plus the `rshf` loaders for satmae/scalemae/satmaepp) now resolve from the local HF cache first; a network request only fires on a cache miss. Shared helpers live in `embedders/shared.py`.
- **`resolve_pretrained_source_cache_first` no longer crashes on bin-only repos.** The local-dir shortcut now requires `model.safetensors`; repos that publish only `pytorch_model.bin` (e.g. MVRL/satmaepp) fall back to the repo-id path whose cached-bin fallback still works.
- **Clay batch path no longer forces Earth Engine auth on machines without GEE.** `ClayEmbedder.get_embeddings_batch_from_inputs` no longer initializes a provider when running from prefetched inputs, matching the lazy-provider convention already followed by the single-embedding path.

### Added

- **`UserData(crs=..., transform=...)` and `UserData.from_raster(path, ...)`** — a declaration can now carry a CRS and pixel-to-CRS affine; the footprint is derived from them (so `spatial` may be omitted), and the array is resampled to the common EPSG:3857 grid at the model's `scale_m` before embedding. `from_raster` reads pixels, CRS, and transform directly from a GeoTIFF via `rasterio`. Geo-conditioned models (clay, prithvi) accept georeferenced declarations without manual `spatial=` input. `crs` and `transform` must be supplied together.
- **Bring-your-own-data API** — `get_embedding_from_data` / `get_embeddings_batch_from_data` embed imagery you provide directly, with no provider fetch or auth required. Band matching, tiling/stitching, and temporal grouping follow the same `input_prep` policy as the fetch path. Flexible-size models (`olmoearth`) adapt to the input's native size automatically. `list_models_for_data` reports which catalog models a given declaration can serve without loading weights. See [docs/user_data.md](docs/user_data.md).
- **[docs/benchmarks.md](docs/benchmarks.md)** — end-to-end latency and throughput for every registered backend (H100 + GEE, 20-point Midwest workload), with per-request fetch-vs-compute decomposition.

## [0.2.1] — 2026-07-27

An export-correctness fix for time-series models plus a new input-inspection API. Multi-model exports that combined a temporal model (olmoearth/agrifm/anysat/galileo/prithvi) with other models on a shared collection should be re-exported (see Fixed).

### Fixed

- **Export prefetch no longer collapses temporal-model inputs to a single composite.** Multi-model exports could silently degrade time-series models: a band-union merged fetch group (e.g. olmoearth exported alongside terrafm) dropped the model's own `fetch_input`, and same-sensor models with different temporal semantics (e.g. clay vs. agrifm/anysat/galileo, which resolve to an identical SensorSpec) shared one cached single-frame input. Both the saved `input_chw__*` arrays and the computed embeddings were affected (`temporal_mode: single`, duplicated frames). Prefetch cache and plan keys now include each model's temporal fetch fingerprint (`custom:*` / `multi:n` / `single`): models share a fetch only when sensor identity **and** temporal semantics match, custom-`fetch_input` models always fetch through their own path, and spec-driven equal-division models still band-union merge among themselves. Temporal-model inputs cached by resumed exports under the old keys are refetched (their cached values were wrong). Re-export any multi-model runs that included olmoearth/agrifm/anysat/galileo/prithvi alongside other models sharing a collection.

### Added

- **`inspect_model_input`** — fetch and inspect the raw provider input a model would actually receive, without loading weights or running inference. Goes through the embedder's own `fetch_input` path (same bands, temporal binning, fetch-square geometry, and empty-bin handling as embed time); multi-frame models return one report entry per temporal bin, flagging empty bins the model would drop. `examples/playground.ipynb` §3.3 now uses it instead of hand-reconstructing the olmoearth bin loop.
- **`examples/play_with_embedding.ipynb`** — a self-contained downstream-task walkthrough over exported embeddings (PCA, clustering, and a small torch prediction head); depends only on public libraries.

## [0.2.0] — 2026-06-30

Two new models (Clay v1.5, OlmoEarth), window-adaptive temporal sampling, a new package-wide `input_prep="tile"` default, and a large batch of correctness fixes that make `get_embedding`, the batch APIs, and `export_batch` return identical embeddings for the same point. **Default embeddings differ from 0.1.x** (see Changed); pin `input_prep`/`temporal_mode` explicitly where strict reproducibility is required.

### Added

- **New model `clay`** — Clay v1.5 foundation model (ViT-L MAE, 1024-d, patch 8): 10-band Sentinel-2 L2A input with the official normalization and lat/lon + time + GSD + wavelength conditioning; `pooled` is the encoder CLS token. Configure with `model_config={"model_size": ...}`; see [docs/models/clay.md](docs/models/clay.md).
- **New model `olmoearth`** — OlmoEarth v1/v1.1/v1.2 family (Allen AI, 12-band S2 L2A, FlexiViT), variants nano→large, default `base_v1_2` (1024-d); included in the base install. See [docs/models/olmoearth.md](docs/models/olmoearth.md).
- **Prithvi multi-frame input** — `temporal_mode="auto"/"multi"` feeds a real HLS time series instead of one median composite; frame count follows the window length (≤4).
- **Fetch-square for rectangular ROIs, on every path** — rectangles are fetched as enlarged squares of real imagery and the output is cropped back to the ROI, so nothing is stretched and the same BBox yields the same geometry via any API. See `docs/spatial_roi.md`.
- **`model_config` for more models** — `terramind` (`model_key`, `modality`), `remoteclip` (`model_id`), `terrafm` (`cache_dir`), `tessera` (`cache_dir`), `copernicus` (`data_dir`). Legacy env vars / `sensor.collection` prefixes still work as fallbacks.
- **Quality of life** — `gse` auto-tiles requests larger than the GEE sample limit; `export_batch(show_progress=True)` prints per-chunk GEE fetch statistics.

### Changed

- **Default `input_prep` is now `"tile"` (was `"resize"`) for all models** — inputs keep native resolution instead of being downsampled. This changes default embeddings vs 0.1.x; pass `input_prep="resize"` to reproduce the old output.
- **`olmoearth` and `galileo` default to `temporal_mode="auto"`** — windows over ~1 month now sample multiple frames (up to 12 composites, so up to ~12× the fetch cost). Pass `temporal_mode="single"` (olmoearth) or a fixed `n_frames` (galileo) for the cheaper path.
- **`satmaepp` 10-band path is now `modality="s2_10b"`** — the standalone `satmaepp_s2*` model ids are removed (embeddings unchanged).
- **`export_batch` per-model settings go through `ExportModelRequest`** — the `per_model_sensors`/`per_model_fetches`/`per_model_modalities` dict parameters are removed; a top-level `input_prep` parameter is added.
- **Typed errors and louder failures** — export pipelines raise `ProviderError`/`ModelError` instead of bare `RuntimeError`; failed `model.to(device)` moves, CUDA fallbacks to CPU, and provider import failures now warn instead of passing silently.
- **`temporal=None` now warns** that the package default window (2022-06-01..2022-09-01) is used, and embedding meta always records the actually-resolved window.
- **Internal restructuring** (no behavior change) — normalization lives entirely in embedders (fetch returns raw values), provider/embedder layers were separated, and pipeline routing is driven by explicit `EmbedderCapabilities` declarations.

### Fixed

- **Cross-path consistency:** the same point now yields identical embeddings via `get_embedding`, the batch APIs, and `export_batch` — per-model `input_prep` resolution, ROI crop-back on tiled/batch paths, per-point metadata alignment, and `remoteclip`/`satvision` normalization mismatches that produced garbage or inconsistent export embeddings.
- **Tiling/stitching:** eliminated the flat "dead band" along short ROI edges, duplicated seam rows/columns, and double-counted tile overlaps in pooled merges; edge tiles are edge-replicate padded, never stretched.
- **Temporal models:** `prithvi` no longer degrades to a single composite on tiled/export paths; `olmoearth` multi mode covers windows beyond 12 months instead of dropping them; all five temporal adapters record frame-diversity metadata and warn when real frames are sparser than requested.
- **Provider fetch:** S1 `orbit` requests are honored; non-S2 collections are no longer clipped to the S2 value range; cloud filtering uses each collection's own property instead of emptying Landsat/S1/DEM collections.
- **Export robustness:** all writers are atomic and `resume=True` verifies a request fingerprint before reusing outputs (a changed request re-exports instead of returning stale results); combined manifests keep all models; duplicate model names raise; `load_export` aligns rows by `point_index` so failed points leave NaN rows instead of shifting survivors.
- **Misc:** precomputed models (`gse`, `copernicus`) accept `TemporalSpec.range` (warn + use the start year); `tessera` no longer downloads every tile twice; weight caches are device-keyed (no more cpu/cuda races); CLI import error fixed.

## [0.1.3] — 2026-04-12

### Added

- `wildsat` now supports `variant` selection via `model_config={"variant": "..."}` (or the `variant=` keyword). Available variants are `vitb16` (default), `resnet50`, and `swint`, each backed by its own ImageNet-pretrained checkpoint that auto-downloads from Google Drive. The previous `vitl16` arch has been removed as no upstream checkpoint exists. Users who need other pre-training initializations (CLIP, Prithvi, SatCLIP, etc.) can still point `RS_EMBED_WILDSAT_CKPT` at a local checkpoint. The `RS_EMBED_WILDSAT_ARCH` environment variable is still respected as a fallback but is now overridden by `variant` when both are set.

### Changed

- `GEEProvider` initialization now prefers an explicit Google Cloud project when one is provided via `project=...`, `EE_PROJECT`, or `GOOGLE_CLOUD_PROJECT`, but no longer hard-requires rs-embed callers to pass one explicitly. When no project is supplied, rs-embed now lets `ee.Initialize()` and `geemap.ee_initialize()` resolve Earth Engine's configured default project first, while still surfacing a clear error message when authentication is missing or no usable Cloud/quota project is configured.
- `thor` now defaults `RS_EMBED_THOR_PATCH_SIZE` to `8` instead of `16`, increasing the default token-grid density while keeping `RS_EMBED_THOR_IMG=288`. THOR also now defaults to a bounded `native_snap` preprocessing policy for ordinary resize-mode inputs: near-square inputs can keep a snapped native side when they stay within configured side/token limits, while tiled inputs still force fixed per-tile resize so stitched grids remain geometrically stable. The THOR model page now documents the patch-size/image-size coupling, native-snap limits, and concrete environment-variable examples for common tuning patterns.

### Fixed

- `anysat` and `satmaepp_s2_10b` now validate the `variant` keyword in a single place instead of accepting a wider alias set in `_normalize_*_variant` and then raising a second `ModelError` deeper in the runtime resolver. Previously, passing `variant="tiny"` / `"small"` to `anysat` or `variant="base"` to `satmaepp_s2_10b` would first be silently normalized and then rejected with a confusingly-located "currently exposes only variant=..." error. The normalize helpers now only accept the variants that actually map to a wired checkpoint (`anysat` → `base`, `satmaepp_s2_10b` → `large`), raise an immediate and descriptive `ModelError` for anything else, and the duplicate runtime guards have been removed. The `satmaepp_s2_10b` env-var path (`RS_EMBED_SATMAEPP_S2_MODEL_FN`) now also raises a clear error for unknown `model_fn` values instead of silently producing a `variant=None` runtime config. The `describe()` output for both adapters already advertises `choices: ["base"]` / `choices: ["large"]`, so the schema side was already correct; this fix just makes the validation code match it.
- `BBox.validate()` now enforces geographic bounds: longitudes must be in `[-180, 180]` and latitudes in `[-90, 90]`. Out-of-range coordinates previously passed validation and caused confusing downstream errors from the GEE provider.
- `describe_model()` now returns a cached copy of the embedder's `describe()` output instead of instantiating a new embedder class on every call. The cache is keyed by canonical model name and is cleared by `reset_runtime()`. The returned dict is always a shallow copy so callers cannot mutate the cached entry.
- `fetch_api_side_inputs()` now wraps per-spatial fetch errors in a `ModelError` that includes the spatial index and the original exception, making it easier to pinpoint which location caused a failure when running `get_embeddings_batch()` with `input_prep="tile"` or `"auto"`.
- `run_embedding_request()` now uses `strict=True` in the `zip` of spatials and prefetched inputs. A length mismatch between the two lists now raises immediately instead of silently truncating the result.
- Loading checkpoint arrays during combined-export resume now emits a `warnings.warn` instead of silently swallowing the exception. Users will see a clear message indicating that array loading failed and that all inputs will be re-fetched.
- `_write_per_item_chunk` no longer accesses the private `_shutdown` attribute of `ThreadPoolExecutor` to guard against double-shutdown. The outer `finally` block now relies on the documented idempotency of `ThreadPoolExecutor.shutdown()` instead, removing a fragile dependency on CPython internals that could break on future Python versions.
- `sensor_key()` no longer applies `int()` truncation to `scale_m` and `cloudy_pct` when building the embedder instance cache key. Previously, float values such as `10.1` and `10.9` were both mapped to `10`, allowing two sensors with different resolutions to share a cached embedder instance incorrectly. The raw field values are now used directly.
- `_run_per_item` now closes all progress bars (main and per-model) inside the `finally` block of the chunk-pipeline loop. Previously the cleanup ran after the `try/finally`, so an unhandled exception (e.g. `continue_on_error=False`) would leave progress bars open and leak display resources in notebook environments.

## [0.1.2] - 2026-04-03

This release rolls up upstream-alignment work and correctness fixes that may change default embedding behavior for some model adapters compared with `0.1.1`. Users who need strict reproducibility across versions should review the model-specific changes below and pin explicit options where needed.

### Changed

- Standardised NumPy docstrings across all public functions and classes in `export.py`, `inspect.py`, `writers.py`, and the `tools/` and `providers/` layers. No behaviour changes.

### Added

- Versioned documentation with a version selector powered by `mike` and MkDocs Material. Each release tag deploys a pinned version; pushes to `main` update a `dev` alias. The `mike`, `mkdocs-material`, and `pymdown-extensions` packages are now included in the `[dev]` optional group.

- `load_export(path)` reader API that loads any export produced by `export_batch(...)` — both combined (single file) and per-item (directory) layouts — and returns a structured `ExportResult`. Failed points are NaN-filled rather than dropped, partial model runs are surfaced via `status="partial"`, and `ExportResult.embedding(model)` provides a typed shortcut to the embedding array.

### Changed

- `anysat` now defaults `grid` output to native `dense` features while keeping pooled output on patch-grid pooling by default, with new AnySat-specific switches for `grid_feature_mode` (`dense`/`patch`) and `pooled_source` (`patch`/`tile`).
- `galileo` now aligns more closely with the upstream NASA Harvest runtime: `grid` output prefers Galileo's own patch-level token averaging path, automatic NDVI derivation has been removed, and the default normalization mode is now `none` with an `official_stats` option for upstream pretraining statistics.
- `satvision_toa` now uses the vendored official SatVision runtime as its only model path and narrows provider-side preprocessing to the default MODIS proxy route (`MOD09GA` reflectance + `MOD21A1D` thermal proxy). Custom collections are no longer treated as implicit GEE fallbacks; callers should pass calibrated `input_chw` directly for non-default inputs.

### Fixed

- `device="auto"` now correctly selects MPS on Apple Silicon instead of silently falling back to CPU. Follows the PyTorch-recommended priority (`cuda > mps > cpu`), giving an approximately 4x speedup on Apple M-series hardware for all API calls that use the default device.
- `galileo` month overrides now use the official zero-based month indexing expected by Galileo embeddings, fixing the previous one-month offset in `RS_EMBED_GALILEO_MONTH`.
- `satvision_toa` `grid` output now consistently extracts spatial features from the official-style SwinV2 path instead of misinterpreting pooled vectors as token grids, and the tightened fetch path records explicit proxy provenance in metadata.
- `scalemae` now follows the official feature-extraction path more closely: the adapter unwraps common `rshf` wrappers to call the nested ScaleMAE backbone's `forward_features(...)` instead of falling back to wrapper `forward()`, uses ImageNet eval preprocessing (`Resize(short side) + CenterCrop + Normalize`) with effective post-preprocess `input_res_m`, and fixes the declarative input metadata to reflect raw Sentinel-2 SR inputs plus adapter-managed preprocessing.
- `satmaepp` and `satmaepp_s2_10b` now align more closely with the official SatMAE++ preprocessing paths. The RGB adapter now defaults to `rgb` channel order for the published fMoW-RGB checkpoint and no longer pre-resizes provider/input overrides before the official eval transform, while the Sentinel-2 10-band adapter no longer sanitizes inputs with adapter-side `clip` / `nan_to_num` before the source-style `SentinelNormalize -> ToTensor -> Resize(short side) -> CenterCrop` pipeline.

## [0.1.1] - 2026-04-01

### Added

- Automated pull request changelog enforcement with a `skip-changelog` escape hatch for docs, tests, CI, and other internal-only changes.
- Tag-driven GitHub Release publishing that uses the matching `CHANGELOG.md` section as the release notes.
- Trusted Publishing release automation for PyPI and TestPyPI, including a manual TestPyPI dry run and install smoke test.

### Changed

- The contribution and release workflow now treats `CHANGELOG.md` as the canonical source for user-visible release notes.
- The tag-triggered release flow now validates `src/rs_embed/_version.py`, publishes to PyPI, and only then creates the GitHub Release.
- The tag-triggered release flow now validates the matching `CHANGELOG.md` entry before publishing to PyPI, so a missing release-notes section fails early instead of after package upload.
- The base package installation now includes the Copernicus GeoTIFF runtime (`tifffile` and `imagecodecs`) instead of requiring a separate extra.
- The public docs now default to `pip install rs-embed` for published releases while keeping editable installs documented for repository development.

### Deprecated

### Removed

### Fixed

- The TestPyPI smoke test now verifies package importability and the `rs-embed` CLI entry point, not just installability and version metadata.

## [0.1.0] - 2026-03-31

### Added

- Initial public alpha release of `rs-embed`.
- Unified ROI to embedding API centered on `get_embedding(...)`, `get_embeddings_batch(...)`, `export_batch(...)`, and `inspect_provider_patch(...)`.
- Support for precomputed embedding products including `tessera`, `gse`, and `copernicus`.
- Support for on-the-fly model adapters including `satmae`, `satmaepp`, `satmaepp_s2_10b`, `prithvi`, `scalemae`, `remoteclip`, `dofa`, `satvision`, `anysat`, `galileo`, `wildsat`, `fomo`, `terramind`, `terrafm`, `thor`, and `agrifm`.
- Documentation site covering quickstart, model behavior, API contracts, and extension guidance.

[Unreleased]: https://github.com/cybergis/rs-embed/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/cybergis/rs-embed/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/cybergis/rs-embed/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/cybergis/rs-embed/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/cybergis/rs-embed/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cybergis/rs-embed/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/cybergis/rs-embed/releases/tag/v0.1.3
[0.1.2]: https://github.com/cybergis/rs-embed/releases/tag/v0.1.2
[0.1.1]: https://github.com/cybergis/rs-embed/releases/tag/v0.1.1
[0.1.0]: https://github.com/cybergis/rs-embed/releases/tag/v0.1.0
