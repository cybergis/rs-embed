"""Convention contract tests — the repo's hard rules, enforced by CI.

Each test here encodes a maintainability convention (see
``MAINTAINABILITY_REVIEW.md`` and the add-model skill) so a violation fails
loudly during development instead of accruing silently:

1. generic layers must not hardcode model names (policy lives on the
   embedder class — flags, hooks, capabilities);
2. on-the-fly embedders resolve temporal through the shared
   ``temporal_to_range`` entry point;
3. ``describe()`` keeps its minimal schema promise (``type`` + ``output``);
4. "must match / keep in sync" comments are a ratchet: the count may only
   go down — extracting the shared function is the fix, not documenting
   the duplication;
5. on-the-fly embedders pool an ROI through ``shape.pool_for_output`` and
   crop grids through ``shape.crop_grid_for_output``, never by hand;
6. collection ids live in the product registry (``core/products.py``) and
   the providers; embedders declare a product and read the collection from
   the sensor or the spec.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

from rs_embed.core.registry import get_embedder_cls
from rs_embed.embedders.catalog import MODEL_SPECS

SRC = Path(__file__).resolve().parents[1] / "src" / "rs_embed"

# Layers that must stay model-agnostic. embedders/ is exempt (models live
# there); core/registry + embedders/catalog hold the id->class mapping itself.
_GENERIC_LAYER_FILES = sorted(
    p
    for d in ("tools", "pipelines", "providers", "core")
    for p in (SRC / d).rglob("*.py")
    if "_vendor" not in p.parts and p.name != "registry.py"
) + [SRC / "api.py", SRC / "model.py", SRC / "load.py"]


def _code_string_nodes(tree: ast.AST) -> list[ast.Constant]:
    """All string constants in *tree*, excluding docstrings."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                docstrings.add(id(body[0].value))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def _code_string_literals(path: Path) -> list[tuple[int, str]]:
    """All string constants in *path*, excluding docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [(node.lineno, node.value) for node in _code_string_nodes(tree)]


def test_generic_layers_contain_no_model_name_literals():
    """Model-specific behavior belongs on the embedder class (flag / hook /
    capability), never as a name check inside tools/pipelines/providers/core.
    """
    model_ids = sorted(MODEL_SPECS, key=len, reverse=True)
    patterns = {mid: re.compile(rf"\b{re.escape(mid)}\b") for mid in model_ids}
    violations: list[str] = []
    for path in _GENERIC_LAYER_FILES:
        for lineno, text in _code_string_literals(path):
            for mid, pat in patterns.items():
                if pat.search(text):
                    violations.append(
                        f"{path.relative_to(SRC.parent.parent)}:{lineno}: "
                        f"string literal mentions model id {mid!r}: {text[:80]!r}"
                    )
    assert not violations, (
        "Generic layers must not branch on model names — move the policy to a "
        "class flag/hook on the embedder (see EmbedderBase). Violations:\n  "
        + "\n  ".join(violations)
    )


def test_onthefly_embedders_resolve_temporal_via_shared_helper():
    """Every on-the-fly embedder funnels temporal through temporal_to_range
    (None -> package default window). Raising a bespoke 'temporal required'
    error or hand-rolling the range is a convention violation. Precomputed
    embedders are exempt (year semantics).
    """
    missing = []
    for path in sorted((SRC / "embedders").glob("onthefly_*.py")):
        if "temporal_to_range" not in path.read_text(encoding="utf-8"):
            missing.append(path.name)
    assert not missing, f"on-the-fly embedders not using temporal_to_range: {missing}"


@pytest.mark.parametrize("model_id", sorted(MODEL_SPECS))
def test_describe_minimal_schema(model_id):
    """describe() always includes 'type' and 'output', and declared outputs
    are drawn from the supported set (documented in api.describe_model)."""
    desc = get_embedder_cls(model_id)().describe()
    assert isinstance(desc, dict)
    assert "type" in desc, f"{model_id}: describe() missing 'type'"
    assert "output" in desc, f"{model_id}: describe() missing 'output'"
    outputs = desc["output"]
    assert isinstance(outputs, list) and outputs, f"{model_id}: 'output' must be a non-empty list"
    assert set(outputs) <= {"pooled", "grid"}, f"{model_id}: unknown outputs {outputs}"


# Derive a date from the temporal window directly, bypassing the frame timeline.
_WINDOW_DATE_HELPERS = re.compile(
    r"\b(temporal_frame_midpoints|temporal_midpoint_str|midpoint_date|split_temporal_range)\b"
)


def test_time_encoding_embedders_take_frame_dates_from_the_shared_timeline():
    """A model that encodes acquisition time takes every frame date from
    ``tools.temporal.resolve_frame_timeline``.

    Each model used to derive dates from (window, T) on its own, so frames of
    user data with known acquisition dates were stamped with evenly spaced
    window dates instead. Models keep only the date -> encoding conversion.
    """
    offenders, missing = [], []
    for model_id in sorted(MODEL_SPECS):
        cls = get_embedder_cls(model_id)
        if getattr(cls, "_temporal_regime", None) is None:
            continue
        path = Path(inspect.getsourcefile(cls))
        text = path.read_text(encoding="utf-8")
        if found := _WINDOW_DATE_HELPERS.search(text):
            offenders.append(f"{path.name}: {found.group(1)}")
        if "resolve_frame_timeline" not in text:
            missing.append(path.name)
    assert not offenders, f"time-encoding embedders deriving dates themselves: {offenders}"
    assert not missing, f"time-encoding embedders not using resolve_frame_timeline: {missing}"


# Pool their own (masked or grouped) tokens over the ROI window: olmoearth
# (``_pool_tokens``) and THOR (``_pool_thor_tokens``).
_OWN_ROI_TOKEN_POOLING = {"onthefly_olmoearth.py", "onthefly_thor.py"}


def test_onthefly_embedders_pool_the_roi_via_the_shared_helper():
    """ROI pooled output goes through ``shape.pool_for_output`` (and grid crops
    through ``shape.crop_grid_for_output``), which pools by the model's own rule
    and checks the ROI vector has its pooled vector's shape (issue #140).
    Hand-cropping a grid with ``crop_grid_to_roi`` is how per-model ROI pools
    drifted into other spaces and reductions. This checks the two low-level
    ROI crops (``crop_grid_to_roi``, ``roi_token_box``); a pooled path that
    reduced ``crop_grid_for_output``'s grid by hand would pass it.
    """
    offenders = [
        path.name
        for path in sorted((SRC / "embedders").glob("onthefly_*.py"))
        if path.name not in _OWN_ROI_TOKEN_POOLING
        and re.search(r"\b(crop_grid_to_roi|roi_token_box)\b", path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "Pool an ROI with shape.pool_for_output and crop grids with "
        f"shape.crop_grid_for_output instead of crop_grid_to_roi / roi_token_box: {offenders}"
    )


# ── collection ids live in the product registry ───────────────────

_COLLECTION_ID = re.compile(r"^(COPERNICUS|LANDSAT|MODIS|NASA|USGS|GOOGLE)/")
# satvision_toa picks among several MODIS products with fallbacks of its own;
# those collection constants are its product list, not a fetch shortcut.
_OWN_COLLECTION_ROUTING = {"onthefly_satvision_toa.py"}
# The registry maps products to collections; providers speak collection ids.
_COLLECTION_HOMES = {SRC / "core" / "products.py"}


def _collection_literals(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        f"{path.relative_to(SRC)}:{node.lineno}: {node.value!r}"
        for node in _code_string_nodes(tree)
        if _COLLECTION_ID.match(node.value)
    ]


def test_onthefly_embedders_name_no_collections():
    """A collection id written into a fetch call, a meta dict or ``describe()``
    drifts from the one the sensor carries: the direct path then fetches other
    data than the prefetch/export path, and meta and cache keys record the
    wrong collection. ``input_spec`` names a product
    (``ModelInputSpec.from_product``); fetches take
    ``**sensor_fetch_kwargs(sensor)``; meta and ``describe()`` read the
    resolved sensor or ``input_spec``.
    """
    offenders = [
        hit
        for path in sorted((SRC / "embedders").glob("onthefly_*.py"))
        if path.name not in _OWN_COLLECTION_ROUTING
        for hit in _collection_literals(path)
    ]
    assert not offenders, (
        "Declare the input with ModelInputSpec.from_product(...) and take the collection "
        f"from the resolved sensor or input_spec: {offenders}"
    )


def test_generic_layers_name_collections_only_in_the_product_registry():
    """Collection ids outside ``core/products.py`` and ``providers/`` go stale
    when a product's collection changes; look them up with
    ``core.products.collection_for_product`` instead.
    """
    offenders = [
        hit
        for path in _GENERIC_LAYER_FILES
        if path not in _COLLECTION_HOMES and "providers" not in path.relative_to(SRC).parts
        for hit in _collection_literals(path)
    ]
    assert not offenders, f"Look collection ids up in core.products: {offenders}"


# ── sync-comment ratchet ────────────────────────────────────────────

# Phrases that admit "this code must be kept equivalent to code elsewhere by
# hand". Each one is duplication debt: the fix is extracting one shared
# function, not writing the comment.
_SYNC_DEBT_PATTERNS = [
    r"must match",
    r"keep in sync",
    r"kept in sync",
    r"must stay identical",
    r"mirror(?:s)? get_embedding",
    r"mirroring the single-point",
]

# Current debt level. This number may only DECREASE: when you remove one of
# these comments by extracting shared code, lower the baseline in the same
# commit. Raising it requires deliberately accepting new hand-maintained
# duplication — don't.
_SYNC_DEBT_BASELINE = 6


def test_sync_comment_ratchet():
    pat = re.compile("|".join(_SYNC_DEBT_PATTERNS), re.IGNORECASE)
    hits: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if "_vendor" in path.parts:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pat.search(line):
                hits.append(f"{path.relative_to(SRC.parent.parent)}:{lineno}: {line.strip()[:90]}")
    count = len(hits)
    assert count <= _SYNC_DEBT_BASELINE, (
        f"Hand-maintained-equivalence comments went UP ({count} > baseline "
        f"{_SYNC_DEBT_BASELINE}). Extract the shared function instead of "
        "documenting the duplication:\n  " + "\n  ".join(hits)
    )
    assert count == _SYNC_DEBT_BASELINE, (
        f"Debt went down ({count} < {_SYNC_DEBT_BASELINE}) — nice. Lower "
        "_SYNC_DEBT_BASELINE to match so the improvement is locked in."
    )
