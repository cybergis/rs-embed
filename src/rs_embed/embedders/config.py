from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

from ..core.errors import ModelError
from ..core.specs import TemporalSpec
from ..tools.temporal import FramePlan, scene_frame_plan


def model_config_value(
    model_config: dict[str, Any] | None,
    key: str,
) -> Any | None:
    if model_config is None:
        return None
    if isinstance(model_config, dict):
        return model_config.get(key)
    return getattr(model_config, key, None)


def coerce_config_bool(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return bool(value)
    if isinstance(value, str):
        raw = value.strip().lower()
        if raw in {"1", "true", "yes", "y", "on"}:
            return True
        if raw in {"0", "false", "no", "n", "off"}:
            return False
    raise ModelError(f"model_config['{key}'] must be a boolean-like value, got {value!r}.")


def _exact_int(value: Any) -> int | None:
    """*value* as an int, or ``None`` for a bool, a fractional number or a non-number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return int(value) if float(value).is_integer() else None
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def resolve_config_positive_int(
    model_config: dict[str, Any] | None,
    key: str,
    *,
    env_var: str,
    default: int,
    model_name: str,
    max_value: int | None = None,
    renamed_from: str | None = None,
) -> int:
    """``model_config[key]``, else ``$env_var``, else *default*, as a positive int.

    A bool or a fractional number raises instead of being truncated.
    *renamed_from* is the environment variable's old name: still read when
    *env_var* is unset, with a ``FutureWarning``.
    """
    value = model_config_value(model_config, key)
    source = "model_config"
    if value is None:
        value = os.environ.get(env_var, "").strip() or None
        source = env_var
    if value is None and renamed_from:
        value = os.environ.get(renamed_from, "").strip() or None
        source = renamed_from
        if value is not None:
            warnings.warn(
                f"{renamed_from} is renamed {env_var}; set that instead.",
                FutureWarning,
                stacklevel=2,
            )
    if value is None:
        return int(default)
    n = _exact_int(value)
    if n is None:
        raise ModelError(f"{model_name} {key} from {source} must be an integer, got {value!r}.")
    if n < 1 or (max_value is not None and n > max_value):
        bound = "positive" if max_value is None else f"1–{max_value}"
        raise ModelError(f"{model_name} {key} must be {bound}, got {n}.")
    return n


@dataclass(frozen=True)
class SceneFramePolicy:
    """Frames that are real scenes: one picked per ``cadence_days`` of a window.

    For models pretrained on series of single scenes, cloudy ones included.
    The window is split into ``days // cadence_days`` bins, at most
    ``max_frames``: ``model_config["max_frames"]``, else ``$env_var`` (else
    its old name ``renamed_from``, with a ``FutureWarning``), else
    ``default_max_frames``. Each bin gives its least cloudy scene.
    """

    model_label: str
    env_var: str
    renamed_from: str | None = None
    default_max_frames: int = 16
    cadence_days: int = 5

    def plan(self, temporal: TemporalSpec, model_config: dict[str, Any] | None) -> FramePlan:
        max_frames = resolve_config_positive_int(
            model_config,
            "max_frames",
            env_var=self.env_var,
            renamed_from=self.renamed_from,
            default=self.default_max_frames,
            model_name=self.model_label,
        )
        return scene_frame_plan(temporal, max_frames=max_frames, cadence_days=self.cadence_days)

    def describe(self) -> dict[str, Any]:
        """``describe()`` parts: ``defaults``, the ``model_config`` key and a ``note``."""
        return {
            "defaults": {
                "max_frames": self.default_max_frames,
                "frame_cadence_days": self.cadence_days,
            },
            "model_config": {
                "max_frames": {
                    "type": "int",
                    "default": self.default_max_frames,
                    "description": (
                        f"Most frames taken from a window: one scene per {self.cadence_days} "
                        "days of the window, up to this many."
                    ),
                },
            },
            "note": (
                f"Each frame is one scene: the window is split into one bin per "
                f"{self.cadence_days} days (at most max_frames) and each bin's least cloudy "
                "scene is taken, cloudy or not; a bin without a scene gives no frame."
            ),
        }
