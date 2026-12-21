"""Embedding backends. All return l2-normalized list[list[float]] (=> dot == cosine)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        ...


def _norm(s: str | None) -> str | None:
    s = (s or "").strip()
    return s or None


def list_models() -> list[str]:
    """Ask fastembed which model ids it actually knows."""
    try:
        from fastembed import TextEmbedding

        listed = TextEmbedding.list_supported_models()
    except Exception:
        return []

    out: list[str] = []
    for spec in listed:
        if isinstance(spec, dict):
            mid = spec.get("model") or spec.get("model_name")
        else:
            mid = getattr(spec, "model", None) or getattr(spec, "model_name", None)
        if mid:
            out.append(str(mid))
    return sorted(out)


def _resolve_model(name: str | None) -> str:
    """Explicit arg > env > module default. Never returns None."""
    return _norm(name) or _norm(os.environ.get("EMBX_MODEL")) or _DEFAULT_MODEL


@dataclass
class FastEmbedBackend:
    """fastembed (ONNX / CPU), works on macOS."""

    model_name: str | None = None
    cache_dir: str | None = None
    batch_size: int = 32
    _model: object | None = None
    _dim: int | None = None

    def __post_init__(self) -> None:
        # .get() style defaults don't catch an explicit None, so normalize here
        object.__setattr__(self, "model_name", _resolve_model(self.model_name))

    @property
    def name(self) -> str:
        return self.model_name  # type: ignore[return-value]

    def _init(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding  # lazy
            except ImportError as e:
                raise RuntimeError(
                    "fastembed is not installed. Run: uv add fastembed"
                ) from e

            try:
                self._model = TextEmbedding(
                    model_name=self.model_name, cache_dir=self.cache_dir
                )
            except Exception as e:
                known = list_models()
                hint = f"\n  supported: {', '.join(known[:12])}..." if known else ""
                raise RuntimeError(
                    f"fastembed could not load {self.model_name!r}.{hint}"
                ) from e

            probe = list(self._model.embed(["probe"], batch_size=1))
            self._dim = int(len(probe[0]))

        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._init()
        return int(self._dim or 0)

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        model = self._init()
        vals = (e for e in model.embed(list(texts), batch_size=batch_size))
        out = [list(map(float, v)) for v in vals]
        return _normalize_out(out)


def _normalize_out(v: list[list[float]]) -> list[list[float]]:
    import numpy as np

    a = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (a / n).astype(np.float32).tolist()


_BACKENDS: dict[str, Embedder] = {}


def get_backend(name: str | None = None, **cfg) -> Embedder:
    """Get an embedding backend. `name` is a BACKEND name, not a model name.

    Pass a model via cfg:  get_backend("fastembed", model_name="BAAI/bge-small-en-v1.5")
    """
    model = _resolve_model(cfg.get("model_name"))
    cache_key = f"{name or 'default'}::{model}"

    be = _BACKENDS.get(cache_key)
    if be is None:
        be = FastEmbedBackend(
            model_name=model,
            cache_dir=cfg.get("cache_dir"),
            batch_size=int(cfg.get("batch_size", 32)),
        )
        _BACKENDS[cache_key] = be
    return be


