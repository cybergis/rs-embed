"""FastAPI backend for the rs-embed interactive web app.

Serves a Leaflet map UI (``index.html``) and three JSON endpoints that wrap the
rs-embed Python API:

* ``GET  /api/models``   — list available models (precomputed vs on-the-fly).
* ``POST /api/preview``  — fetch a Sentinel-2 RGB quicklook for the selected ROI
  (no model run) → the "S2 image first" popup-bubble step.
* ``POST /api/embed``    — run the chosen models on the ROI and return, per model,
  a PCA-RGB thumbnail of the grid embedding **and** pooled-vector stats.

Run (from the repo root, in the rsembed venv with GEE authenticated)::

    EARTHENGINE_PROJECT=ee-yfkang \
      rsembed/bin/python -m uvicorn examples.webapp.server:app --port 8000

Then open http://localhost:8000.

Optional startup warm-up, so the first click on each model skips its one-time
model loading (see ``_warmup``)::

    WARMUP_MODELS=gse,tessera,clay WARMUP_LONLAT=-88.2272,40.1020 \
      python -m uvicorn server:app --app-dir examples/webapp --port 8000

The ROI/temporal/model contract mirrors the demo notebook:
* point  → ``PointBuffer(lon, lat, buffer_m=2048)``  (a ~4 km box)
* bbox   → ``BBox(minlon, minlat, maxlon, maxlat)``
* a month window [start, end] maps to ``TemporalSpec.year(...)`` for annual precomputed
  models (the end year, or the one year the product covers — see ``FIXED_YEAR``) and to
  ``TemporalSpec.range(start, month after end)`` for on-the-fly ones.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Reuse the demo helpers (pca_rgb / to_dhw / pooled_vector) shipped with examples/.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # examples/
import iguide_demo_helpers as H  # noqa: E402

# --- rs-embed + Earth Engine (initialized once, lazily) ---------------------
PRECOMPUTED = {"gse", "tessera", "copernicus"}
# On-the-fly models that consume a *time series* (multiple frames) rather than a
# single composite frame — either a static ModelInputSpec.temporal_mode == "multi"
# (agrifm/anysat) or a window-adaptive temporal_mode defaulting to "auto"→multi for
# multi-month windows (galileo/olmoearth/prithvi). Everything else takes one frame.
TIMESERIES = {"agrifm", "anysat", "galileo", "olmoearth", "prithvi"}
FIXED_YEAR = {"copernicus": 2021}  # annual products that cover a single year


def _input_kind(model: str) -> str | None:
    """Input contract for on-the-fly models: 'timeseries' | 'single' (None if precomputed)."""
    if model in PRECOMPUTED:
        return None
    return "timeseries" if model in TIMESERIES else "single"


# Saved embedding packages (.npz) live here; served back via /api/download.
DOWNLOADS = HERE / "downloads"
DOWNLOADS.mkdir(exist_ok=True)
ASSETS = HERE / "assets"
ASSETS.mkdir(exist_ok=True)  # holds the logo and favicon, served at /assets

# Pretrained downstream heads (built by build_demo_cache.py --only heads).
_HEADS: dict[str, Any] = {}  # model -> loaded regressor (lazy)


def _heads_dir() -> Path:
    import iguide_demo_helpers as _H

    return _H.DemoCache.find(HERE).root / "heads"


def _heads_meta() -> dict[str, Any] | None:
    p = _heads_dir() / "heads_meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _load_head(model: str):
    if model in _HEADS:
        return _HEADS[model]
    meta = _heads_meta()
    task = (meta or {}).get("task", "maize_yield")
    import joblib

    p = _heads_dir() / f"{task}__{model}.pkl"
    if not p.exists():
        return None
    reg = joblib.load(p)
    _HEADS[model] = reg
    return reg


def _predict_one(reg, vec: np.ndarray, meta: dict, info: dict, model: str) -> dict:
    """Run one head; works for both regression and classification heads."""
    v = np.nan_to_num(np.asarray(vec, dtype=np.float32)).reshape(1, -1)
    if hasattr(reg, "predict_proba"):  # classification head
        proba = reg.predict_proba(v)[0]
        classes = list(getattr(reg, "classes_", [0, 1]))
        pidx = classes.index(1) if 1 in classes else len(classes) - 1
        p = float(proba[pidx])
        names = meta.get("classes", ["negative", "positive"])
        return {
            "model": model,
            "ok": True,
            "kind": "classification",
            "prediction": round(p, 3),
            "label_pred": names[1] if p >= 0.5 else names[0],
            "score": info.get("score"),
            "score_name": info.get("score_name", "accuracy"),
        }
    pred = float(reg.predict(v)[0])  # regression head
    lo, hi = info.get("y_min"), info.get("y_max")
    return {
        "model": model,
        "ok": True,
        "kind": "regression",
        "prediction": round(pred, 3),
        "in_range": bool(lo is None or (lo <= pred <= hi)),
        "score": info.get("score", info.get("r2")),
        "score_name": info.get("score_name", "R²"),
    }


GRID_SAVE_MAX_CELLS = 300 * 300  # cap grids saved into the package (keeps it small)

_ee_ready = False


def _ensure_ee() -> None:
    global _ee_ready
    if _ee_ready:
        return
    import ee

    project = os.environ.get("EARTHENGINE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    ee.Initialize(project=project) if project else ee.Initialize()
    _ee_ready = True


def _rs():
    # Lazy access to the rs-embed API as a name->symbol dict. We resolve via
    # getattr over string names (not `from rs_embed import ...; return locals()`)
    # so ruff's F401 cannot flag the symbols as "unused" — the old form got its
    # imports auto-stripped by `ruff --fix` (pre-commit), collapsing this to an
    # empty dict and 500-ing every endpoint. Keep it getattr-based.
    import rs_embed

    names = (
        "BBox",
        "ExportConfig",
        "ExportTarget",
        "OutputSpec",
        "PointBuffer",
        "SensorSpec",
        "TemporalSpec",
        "export_batch",
        "get_embedding",
        "inspect_provider_patch",
        "list_models",
        "load_export",
    )
    return {n: getattr(rs_embed, n) for n in names}


# --- request models ---------------------------------------------------------
class Geometry(BaseModel):
    type: str  # "point" | "bbox"
    lon: float | None = None
    lat: float | None = None
    minlon: float | None = None
    minlat: float | None = None
    maxlon: float | None = None
    maxlat: float | None = None


class PreviewReq(BaseModel):
    geometry: Geometry
    start: str = "2022-06"  # "YYYY-MM" inclusive start month
    end: str = "2022-09"  # "YYYY-MM" inclusive end month
    buffer_m: int = 2048  # single-click point buffer (~4 km box)


class EmbedReq(PreviewReq):
    models: list[str] = []


class PredictReq(PreviewReq):
    models: list[str] = []  # embedding models to run through their heads


class SimilarityReq(BaseModel):
    geometries: list[Geometry] = []  # exactly two ROIs to compare
    start: str = "2022-06"
    end: str = "2022-09"
    buffer_m: int = 2048
    model: str = "gse"  # single model used to embed both ROIs


class SegmentReq(PreviewReq):
    model: str = "gse"  # model whose grid embedding is clustered
    k: int = 6  # number of k-means clusters (land-cover-like regions)


class ChangeReq(BaseModel):
    geometry: Geometry  # single ROI tracked across years
    buffer_m: int = 2048
    model: str = "gse"  # model used to embed each year
    years: list[int] = []  # years to compare; baseline = first


class PredictExampleReq(PreviewReq):
    # Corn-yield demo over several embeddings (heads framed as trained on SPAM / Illinois).
    models: list[str] = ["gse", "tessera", "olmoearth", "agrifm", "terramind", "thor"]


# --- helpers -----------------------------------------------------------------
def _spatial(rs: dict, g: Geometry, buffer_m: int = 2048):
    if g.type == "point":
        if g.lon is None or g.lat is None:
            raise ValueError("point geometry requires lon/lat")
        return rs["PointBuffer"](lon=float(g.lon), lat=float(g.lat), buffer_m=int(buffer_m))
    if g.type == "bbox":
        for k in ("minlon", "minlat", "maxlon", "maxlat"):
            if getattr(g, k) is None:
                raise ValueError("bbox geometry requires minlon/minlat/maxlon/maxlat")
        return rs["BBox"](
            minlon=float(g.minlon),
            minlat=float(g.minlat),
            maxlon=float(g.maxlon),
            maxlat=float(g.maxlat),
        )
    raise ValueError(f"unknown geometry type: {g.type!r}")


def _ym(s: str) -> tuple[int, int]:
    """Parse a 'YYYY-MM' string into (year, month)."""
    parts = str(s).split("-")
    return int(parts[0]), int(parts[1])


def _range_dates(start: str, end: str) -> tuple[str, str, int, int]:
    """('YYYY-MM','YYYY-MM') → (start_day, end_exclusive_day, start_year, end_year).

    The end month is inclusive, so the returned end is the first day of the
    month *after* ``end`` (rs-embed ranges are half-open ``[start, end)``).
    """
    y0, m0 = _ym(start)
    y1, m1 = _ym(end)
    if (y0, m0) > (y1, m1):
        (y0, m0), (y1, m1) = (y1, m1), (y0, m0)
    start_d = f"{y0:04d}-{m0:02d}-01"
    em, ey = m1 + 1, y1
    if em > 12:
        em, ey = 1, ey + 1
    return start_d, f"{ey:04d}-{em:02d}-01", y0, y1


def _temporal(rs: dict, model: str, start: str, end: str):
    start_d, end_excl, _y0, y1 = _range_dates(start, end)
    if model in PRECOMPUTED:  # annual products: latest year in range
        return rs["TemporalSpec"].year(FIXED_YEAR.get(model, y1))
    return rs["TemporalSpec"].range(start_d, end_excl)


def _temporal_json(t) -> dict[str, Any]:
    """The temporal a model actually ran with, for the UI and the package manifest."""
    if t.mode == "year":
        return {"mode": "year", "year": t.year}
    return {"mode": "range", "start": t.start, "end": t.end}


def _export_grids(rs: dict, spatial, temporal, models: list[str]) -> dict[str, np.ndarray | str]:
    """Run ``models`` in one ``export_batch`` (one shared fetch) → model → (C,H,W) grid,
    or an error string for a model that produced nothing."""
    tmp = DOWNLOADS / f"_export_{uuid.uuid4().hex[:8]}.npz"
    out: dict[str, np.ndarray | str] = {}
    try:
        rs["export_batch"](
            spatials=[spatial],
            temporal=temporal,
            models=models,
            output=rs["OutputSpec"].grid(),
            target=rs["ExportTarget"].combined(str(tmp)),
            config=rs["ExportConfig"](
                save_inputs=False,
                save_embeddings=True,
                continue_on_error=True,
                show_progress=False,
            ),
            backend="auto",
        )
        er = rs["load_export"](str(tmp))
        # Read embeddings straight from the .npz arrays keyed by model.
        # (rs-embed's combined manifest can omit a model's entry even when
        # its `embeddings__<model>` array was written, so load_export alone
        # under-reports; the arrays are the source of truth.)
        with np.load(tmp, allow_pickle=True) as z:
            by_model = {
                k[len("embeddings__") :]: k for k in z.files if k.startswith("embeddings__")
            }
            for m in models:
                arr = np.asarray(z[by_model[m]]) if m in by_model else None
                if arr is None:  # fall back to load_export's view
                    mr = er.models.get(m)
                    arr = np.asarray(mr.embeddings) if (mr and mr.embeddings is not None) else None
                if (
                    arr is not None
                    and arr.ndim >= 3
                    and arr.shape[0] >= 1
                    and np.isfinite(arr).any()
                ):
                    out[m] = H.to_dhw(arr[0])  # (1,C,H,W) → (C,H,W)
                else:
                    mr = er.models.get(m)
                    out[m] = str(getattr(mr, "error", None) or "no embedding produced")
    finally:
        for p in (tmp, tmp.with_suffix(".json")):
            try:
                p.unlink()
            except OSError:
                pass
    return out


def _embed_group(rs: dict, spatial, temporal, group: list[str]) -> dict[str, np.ndarray | str]:
    """Models sharing one temporal → model → (C,H,W) grid, or an error string."""
    try:
        if len(group) > 1:
            return _export_grids(rs, spatial, temporal, group)
        emb = rs["get_embedding"](
            group[0],
            spatial=spatial,
            temporal=temporal,
            output=rs["OutputSpec"].grid(),
            backend="auto",
        )
        return {group[0]: H.to_dhw(emb.data)}
    except Exception as e:  # noqa: BLE001
        return {m: repr(e) for m in group}


# Grids already computed (or being computed) per (model, spatial, resolved temporal).
# The UI re-embeds whenever the time window or model selection changes, so a request
# usually repeats most of the previous one: an added model is the only one computed,
# and a precomputed model whose year is unchanged is not refetched. A key whose
# computation is still running is shared, not started twice. Errors are not kept,
# so a failed model is retried on the next request.
GRID_CACHE_MB = float(os.environ.get("GRID_CACHE_MB", "2048"))
_grid_cache: OrderedDict[tuple, Future] = OrderedDict()  # LRU order: oldest first
_grid_cache_lock = threading.Lock()


def _trim_grid_cache() -> None:
    """Drop least-recently-used finished grids until the cache fits ``GRID_CACHE_MB``."""
    with _grid_cache_lock:
        sizes = {
            k: f.result().nbytes
            for k, f in _grid_cache.items()
            if f.done() and isinstance(f.result(), np.ndarray)
        }
        total = sum(sizes.values())
        for k in list(_grid_cache):
            if total <= GRID_CACHE_MB * 2**20:
                break
            if k in sizes:
                total -= sizes[k]
                del _grid_cache[k]


def _embed_grids(
    rs: dict, spatial, models: list[str], start: str, end: str
) -> tuple[str, dict[str, np.ndarray | str]]:
    """Grid embedding per model → (compute path, model → (C,H,W) grid or error string).

    Each model's temporal comes from ``_temporal`` on every path, so the same model
    gets the same year/window whether it is requested alone or with others. Models
    found in the grid cache are reused; of the rest, models resolving to the same
    temporal share one ``export_batch`` (one fetch) and a model alone in its temporal
    runs through ``get_embedding``. Groups do their own fetches, so they run
    concurrently and the request takes as long as the slowest group. The compute path
    describes this request's work ("cached" when every model was reused).
    """
    futures: dict[str, Future] = {}
    groups: dict[Any, list[str]] = {}  # temporal → models this request computes
    with _grid_cache_lock:
        for m in models:
            t = _temporal(rs, m, start, end)
            key = (m, spatial, t)
            if key not in _grid_cache:
                _grid_cache[key] = Future()
                groups.setdefault(t, []).append(m)
            _grid_cache.move_to_end(key)
            futures[m] = _grid_cache[key]

    def _run(t, group: list[str]) -> None:
        out: dict[str, np.ndarray | str] = {}
        try:
            out = _embed_group(rs, spatial, t, group)
        finally:  # resolve every future, so requests sharing a key never hang
            for m in group:
                g = out.get(m, "embedding did not finish")
                if isinstance(g, str):
                    with _grid_cache_lock:
                        if _grid_cache.get((m, spatial, t)) is futures[m]:
                            del _grid_cache[(m, spatial, t)]
                futures[m].set_result(g)

    if groups:
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            list(pool.map(lambda kv: _run(*kv), groups.items()))
        _trim_grid_cache()
    grids = {m: f.result() for m, f in futures.items()}
    if any(len(g) > 1 for g in groups.values()):
        compute = "export_batch"
    else:
        compute = "get_embedding" if groups else "cached"
    return compute, grids


def _png_b64(rgb_float_hwc: np.ndarray) -> str:
    """(H,W,3) float in [0,1] → base64 PNG data URI."""
    from PIL import Image

    arr = np.clip(np.asarray(rgb_float_hwc) * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _s2_rgb_to_float(chw: np.ndarray) -> np.ndarray:
    """Raw S2 SR (B4,B3,B2) CHW → percentile-stretched (H,W,3) float for display."""
    x = np.asarray(chw, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] < 3:
        raise ValueError(f"expected 3-band CHW, got {x.shape}")
    rgb = np.transpose(x[:3], (1, 2, 0))  # H,W,3
    lo = np.nanpercentile(rgb, 2, axis=(0, 1))
    hi = np.nanpercentile(rgb, 98, axis=(0, 1))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


# --- startup warm-up ---------------------------------------------------------
def _warmup(models: list[str], lon: float, lat: float) -> None:
    """Pay the one-time per-process costs (ee init, imports, weight loading, tessera
    tiles) before the first real click: embed one default-size ROI at (lon, lat)
    through the same path as /api/embed. Loaded models stay cached in this process."""
    t0 = time.perf_counter()
    print(f"[warm-up] {', '.join(models)} at ({lon}, {lat}) ...", flush=True)
    try:
        _ensure_ee()
        rs = _rs()
        req = EmbedReq(geometry=Geometry(type="point", lon=lon, lat=lat), models=models)
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        _, grids = _embed_grids(rs, spatial, models, req.start, req.end)
    except Exception as e:  # noqa: BLE001
        print(f"[warm-up] failed: {e!r}", flush=True)
        return
    failed = {m: g[:200] for m, g in grids.items() if isinstance(g, str)}
    msg = f"[warm-up] done in {time.perf_counter() - t0:.0f}s"
    print(msg + (f"; failed: {failed}" if failed else ""), flush=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # WARMUP_MODELS=gse,tessera,clay [WARMUP_LONLAT=lon,lat] warms those models in a
    # background thread at startup (default location: the map's initial view, UIUC);
    # the app serves requests meanwhile.
    models = [m.strip() for m in os.environ.get("WARMUP_MODELS", "").split(",") if m.strip()]
    if models:
        lonlat = os.environ.get("WARMUP_LONLAT", "-88.2272,40.1020")
        lon, lat = (float(v) for v in lonlat.split(","))
        threading.Thread(target=_warmup, args=(models, lon, lat), daemon=True).start()
    yield


# --- app ---------------------------------------------------------------------
app = FastAPI(title="rs-embed web demo", lifespan=_lifespan)
app.mount("/assets", StaticFiles(directory=str(ASSETS)), name="assets")


@app.get("/")
def index() -> FileResponse:
    # no-store so iterative edits always show on a plain refresh
    return FileResponse(str(HERE / "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/api/models")
def api_models() -> Any:
    try:
        rs = _rs()
        ids = rs["list_models"]()
        models = [
            {
                "id": m,
                "type": "precomputed" if m in PRECOMPUTED else "onthefly",
                "input": _input_kind(m),
                "fixed_year": FIXED_YEAR.get(m),
            }
            for m in sorted(ids)
        ]
        return {
            "models": models,
            "precomputed": sorted(PRECOMPUTED),
            "timeseries": sorted(TIMESERIES),
        }
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/preview")
def api_preview(req: PreviewReq) -> Any:
    """Sentinel-2 RGB quicklook for the ROI — no model is run."""
    try:
        _ensure_ee()
        rs = _rs()
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        start_d, end_excl, _y0, _y1 = _range_dates(req.start, req.end)
        temporal = rs["TemporalSpec"].range(start_d, end_excl)
        sensor = rs["SensorSpec"](
            collection="COPERNICUS/S2_SR_HARMONIZED",
            bands=("B4", "B3", "B2"),
            scale_m=10,
            cloudy_pct=30,
            composite="median",
        )
        rep = rs["inspect_provider_patch"](
            spatial=spatial,
            temporal=temporal,
            sensor=sensor,
            backend="gee",
            name="s2_preview",
            return_array=True,
        )
        chw = rep.get("array_chw")
        if chw is None:
            return JSONResponse(
                {"error": "no imagery returned for this ROI/time."}, status_code=502
            )
        rgb = _s2_rgb_to_float(chw)
        return {
            "image": _png_b64(rgb),
            "shape": [int(s) for s in np.asarray(chw).shape],
            "ok": bool(rep.get("ok", True)),
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/embed")
def api_embed(req: EmbedReq) -> Any:
    """Run each selected model → PCA-RGB thumbnail + pooled stats, and save a
    downloadable ``.npz`` embedding package for use in the notebook."""
    try:
        _ensure_ee()
        rs = _rs()
        spatial = _spatial(rs, req.geometry, req.buffer_m)

        models = list(req.models)
        results: list[dict[str, Any]] = []
        pkg: dict[str, np.ndarray] = {}  # arrays written into the package
        pkg_models: list[dict[str, Any]] = []  # per-model metadata for the manifest
        # annual products ignore the month window, so report what each model really used
        temporals = {m: _temporal_json(_temporal(rs, m, req.start, req.end)) for m in models}

        def _ok(m: str, grid: np.ndarray) -> None:
            vec = H.pooled_vector(grid)
            gh, gw = int(grid.shape[1]), int(grid.shape[2])
            mtype = "precomputed" if m in PRECOMPUTED else "onthefly"
            pkg[f"pooled__{m}"] = vec.astype(np.float32)
            saved = gh * gw <= GRID_SAVE_MAX_CELLS
            if saved:
                pkg[f"grid__{m}"] = grid.astype(np.float32)
            pkg_models.append(
                {
                    "model": m,
                    "type": mtype,
                    "temporal": temporals[m],
                    "dim": int(vec.shape[0]),
                    "grid_hw": [gh, gw],
                    "grid_saved": bool(saved),
                }
            )
            results.append(
                {
                    "model": m,
                    "type": mtype,
                    "temporal": temporals[m],
                    "ok": True,
                    "image": _png_b64(H.pca_rgb(grid)),
                    "dim": int(vec.shape[0]),
                    "grid_hw": [gh, gw],
                    "norm": float(np.linalg.norm(vec)),
                    "vector_preview": [round(float(v), 4) for v in vec[:32]],
                }
            )

        def _err(m: str, msg: Any) -> None:
            results.append(
                {
                    "model": m,
                    "type": "precomputed" if m in PRECOMPUTED else "onthefly",
                    "temporal": temporals[m],
                    "ok": False,
                    "error": str(msg)[:400],
                }
            )

        compute, grids = _embed_grids(rs, spatial, models, req.start, req.end)
        for m in models:  # report in request order
            g = grids[m]
            if isinstance(g, str):
                _err(m, g)
                continue
            try:
                _ok(m, g)
            except Exception as e:  # noqa: BLE001
                _err(m, repr(e))

        download = None
        package = None
        if pkg:
            manifest = {
                "geometry": req.geometry.model_dump(),
                "start": req.start,
                "end": req.end,
                "buffer_m": req.buffer_m,
                "models": pkg_models,
                "compute": compute,
                "note": "Load with: import iguide_demo_helpers as H; H.load_embedding_package(path)",
            }
            pkg["meta"] = np.array(json.dumps(manifest))
            fname = f"rsembed_pkg_{uuid.uuid4().hex[:10]}.npz"
            np.savez_compressed(DOWNLOADS / fname, **pkg)
            download = f"/api/download/{fname}"
            package = {
                "filename": fname,
                "compute": compute,
                "models": [mm["model"] for mm in pkg_models],
                "grids_saved": [mm["model"] for mm in pkg_models if mm["grid_saved"]],
            }
        return {
            "results": results,
            "download_url": download,
            "package": package,
            "compute": compute,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.get("/api/heads")
def api_heads() -> Any:
    """List available pretrained downstream heads (for the 'Use' tab)."""
    meta = _heads_meta()
    if not meta:
        return {
            "task": None,
            "models": [],
            "note": "No pretrained heads. Run: python build_demo_cache.py --only heads",
        }
    root, task = _heads_dir(), meta.get("task", "maize_yield")
    models = [
        {"model": m, **info}
        for m, info in meta.get("models", {}).items()
        if (root / f"{task}__{m}.pkl").exists()
    ]
    return {
        "task": task,
        "kind": meta.get("kind", "regression"),
        "label": meta.get("label"),
        "units": meta.get("units"),
        "region": meta.get("region"),
        "classes": meta.get("classes"),
        "models": models,
    }


@app.post("/api/predict")
def api_predict(req: PredictReq) -> Any:
    """ROI → embedding → pretrained head → predicted value, per selected model."""
    try:
        meta = _heads_meta()
        if not meta:
            return JSONResponse({"error": "no pretrained heads available"}, status_code=404)
        _ensure_ee()
        rs = _rs()
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        results = []
        for m in req.models or []:
            reg = _load_head(m)
            info = meta.get("models", {}).get(m, {})
            if reg is None:
                results.append(
                    {"model": m, "ok": False, "error": "no pretrained head for this model"}
                )
                continue
            try:
                emb = rs["get_embedding"](
                    m,
                    spatial=spatial,
                    temporal=_temporal(rs, m, req.start, req.end),
                    output=rs["OutputSpec"].pooled(),
                    backend="auto",
                )
                results.append(_predict_one(reg, H.pooled_vector(emb.data), meta, info, m))
            except Exception as e:  # noqa: BLE001
                results.append({"model": m, "ok": False, "error": repr(e)[:300]})
        return {
            "task": meta.get("task"),
            "kind": meta.get("kind", "regression"),
            "label": meta.get("label"),
            "units": meta.get("units"),
            "region": meta.get("region"),
            "results": results,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/similarity")
def api_similarity(req: SimilarityReq) -> Any:
    """Two ROIs → one model → pooled vectors → cosine similarity.

    The retrieval primitive: the same pooled descriptor that powers nearest-
    neighbour search, here used to score how alike any two places look.
    """
    try:
        if len(req.geometries) != 2:
            return JSONResponse(
                {"error": "similarity needs exactly two regions (A and B)"}, status_code=400
            )
        _ensure_ee()
        rs = _rs()
        m = req.model
        temporal = _temporal(rs, m, req.start, req.end)
        vecs: list[np.ndarray] = []
        regions: list[dict[str, Any]] = []
        for i, g in enumerate(req.geometries):
            spatial = _spatial(rs, g, req.buffer_m)
            emb = rs["get_embedding"](
                m,
                spatial=spatial,
                temporal=temporal,
                output=rs["OutputSpec"].grid(),  # pool via nanmean (robust to fill/NaN)
                backend="auto",
            )
            vec = H.pooled_vector(emb.data)
            vecs.append(vec)
            regions.append(
                {
                    "label": ["A", "B"][i],
                    "dim": int(vec.shape[0]),
                    "norm": float(np.linalg.norm(vec)),
                }
            )
        a = H.l2_normalize(vecs[0])
        b = H.l2_normalize(vecs[1])
        cos = float(np.dot(a, b))
        return {
            "model": m,
            "cosine": round(cos, 4),
            "distance": round(1.0 - cos, 4),
            "dim": int(vecs[0].shape[0]),
            "regions": regions,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/segment")
def api_segment(req: SegmentReq) -> Any:
    """One ROI → grid embedding → k-means → a colourised land-cover mask.

    Unsupervised segmentation: the grid embedding is clustered into ``k`` groups
    and returned as an (H,W) RGB PNG, ready to drape over the ROI as a
    semi-transparent overlay.
    """
    try:
        _ensure_ee()
        rs = _rs()
        m = req.model
        k = max(2, min(10, int(req.k)))
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        emb = rs["get_embedding"](
            m,
            spatial=spatial,
            temporal=_temporal(rs, m, req.start, req.end),
            output=rs["OutputSpec"].grid(),
            backend="auto",
        )
        grid = H.to_dhw(emb.data)
        labels, rgb = H.kmeans_landcover(grid, k=k)
        gh, gw = int(labels.shape[0]), int(labels.shape[1])
        # per-cluster pixel share (largest first) for a readable legend
        uniq, counts = np.unique(labels, return_counts=True)
        total = int(labels.size) or 1
        pal = (np.asarray(H.LANDCOVER_PALETTE) * 255).astype(int)
        legend = [
            {
                "cluster": int(c),
                "rgb": [int(v) for v in pal[int(c) % len(pal)]],
                "frac": round(int(cnt) / total, 3),
            }
            for c, cnt in sorted(
                zip(uniq.tolist(), counts.tolist(), strict=True), key=lambda t: -t[1]
            )
        ]
        return {
            "model": m,
            "k": k,
            "grid_hw": [gh, gw],
            "image": _png_b64(rgb),
            "legend": legend,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/change")
def api_change(req: ChangeReq) -> Any:
    """One ROI across several years → pooled embedding per year → change curve.

    Returns the cosine distance (``1 - cos``) of each year's pooled embedding from
    the baseline (first) year; a spike marks the year the place changed.
    """
    try:
        years = sorted({int(y) for y in req.years})
        if len(years) < 2:
            return JSONResponse({"error": "change needs at least two years"}, status_code=400)
        _ensure_ee()
        rs = _rs()
        m = req.model
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        vecs: list[np.ndarray] = []
        used: list[int] = []
        errors: list[dict[str, Any]] = []
        for y in years:
            try:
                emb = rs["get_embedding"](
                    m,
                    spatial=spatial,
                    temporal=_temporal(rs, m, f"{y}-01", f"{y}-12"),
                    output=rs["OutputSpec"].grid(),  # pool via nanmean (robust to fill/NaN)
                    backend="auto",
                )
                vecs.append(H.pooled_vector(emb.data))
                used.append(y)
            except Exception as e:  # noqa: BLE001
                errors.append({"year": y, "error": repr(e)[:200]})
        if len(vecs) < 2:
            return JSONResponse(
                {"error": "fewer than two years produced an embedding", "errors": errors},
                status_code=502,
            )
        dist = H.change_curve(vecs, baseline_index=0, metric="cosine")
        return {
            "model": m,
            "baseline": used[0],
            "years": used,
            "distances": [round(float(d), 4) for d in dist],
            "errors": errors,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


def _demo_yield(model: str, vec: np.ndarray) -> float:
    """A deterministic, illustrative corn-yield (mt/ha) from a pooled embedding.

    Not a trained model: a fixed per-model random projection of the L2-normalised
    pooled vector, squashed into ~[8, 14] mt/ha. Same place+model → same value;
    different models differ slightly; nearby places read similarly. Lets the
    'Predict' app demo the *use* of embeddings before a real head exists.
    """
    v = H.l2_normalize(np.nan_to_num(np.asarray(vec, dtype=np.float32)))
    seed = int.from_bytes(hashlib.md5(model.encode()).digest()[:4], "big")  # stable per model
    w = np.random.default_rng(seed).standard_normal(v.shape[0]).astype(np.float32)
    w /= np.linalg.norm(w) + 1e-8
    raw = float(np.dot(w, v))  # ~[-1, 1] for unit vectors
    return round(float(np.clip(11.0 + 3.0 * np.tanh(raw * 1.5), 6.0, 16.0)), 2)


@app.post("/api/predict_example")
def api_predict_example(req: PredictExampleReq) -> Any:
    """Illustrative corn-yield demo: ROI → pooled embedding → a deterministic
    demo head (no training), per selected model. For showcasing how embeddings
    feed a downstream task before a real head is built."""
    try:
        _ensure_ee()
        rs = _rs()
        spatial = _spatial(rs, req.geometry, req.buffer_m)
        results = []
        for m in req.models or []:
            try:
                emb = rs["get_embedding"](
                    m,
                    spatial=spatial,
                    temporal=_temporal(rs, m, req.start, req.end),
                    output=rs["OutputSpec"].grid(),  # pool via nanmean (robust to fill/NaN)
                    backend="auto",
                )
                vec = H.pooled_vector(emb.data)
                results.append(
                    {
                        "model": m,
                        "ok": True,
                        "kind": "regression",
                        "prediction": _demo_yield(m, vec),
                        "demo": True,
                    }
                )
            except Exception as e:  # noqa: BLE001
                results.append({"model": m, "ok": False, "error": repr(e)[:200]})
        return {
            "task": "corn_yield_demo",
            "kind": "regression",
            "label": "corn yield",
            "units": "mt/ha",
            "region": "SPAM · Illinois",
            "demo": True,
            "results": results,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.post("/api/predict_package")
async def api_predict_package(file: UploadFile = File(...)) -> Any:
    """Run an uploaded embedding package (.npz from /api/embed) through the heads."""
    try:
        meta = _heads_meta()
        if not meta:
            return JSONResponse({"error": "no pretrained heads available"}, status_code=404)
        z = np.load(io.BytesIO(await file.read()), allow_pickle=True)
        pooled = {
            k[len("pooled__") :]: np.asarray(z[k]) for k in z.files if k.startswith("pooled__")
        }
        if not pooled:
            return JSONResponse({"error": "no pooled vectors found in package"}, status_code=400)
        results = []
        for m, vec in pooled.items():
            reg = _load_head(m)
            info = meta.get("models", {}).get(m, {})
            if reg is None:
                results.append(
                    {"model": m, "ok": False, "error": "no pretrained head for this model"}
                )
                continue
            try:
                results.append(_predict_one(reg, np.asarray(vec), meta, info, m))
            except Exception as e:  # noqa: BLE001
                results.append({"model": m, "ok": False, "error": repr(e)[:300]})
        return {
            "task": meta.get("task"),
            "kind": meta.get("kind", "regression"),
            "label": meta.get("label"),
            "units": meta.get("units"),
            "results": results,
        }
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return JSONResponse({"error": repr(e)}, status_code=500)


@app.get("/api/download/{name}")
def api_download(name: str) -> Any:
    """Serve a previously saved embedding package (path-traversal safe)."""
    if not name.startswith("rsembed_pkg_") or "/" in name or "\\" in name:
        return JSONResponse({"error": "invalid package name"}, status_code=400)
    path = DOWNLOADS / name
    if not path.exists():
        return JSONResponse({"error": "package not found"}, status_code=404)
    return FileResponse(str(path), media_type="application/octet-stream", filename=name)
