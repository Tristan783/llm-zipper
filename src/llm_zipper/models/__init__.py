"""Backends de modèles de langage pour llm-zipper."""

from __future__ import annotations

from llm_zipper.models.base import LanguageModelBackend
from llm_zipper.models.mock import MockLanguageModel


def load_backend(
    model_id: str,
    *,
    local_files_only: bool = False,
) -> LanguageModelBackend:
    """Instancie le backend correspondant à `model_id` (import paresseux de PyTorch)."""
    if model_id == "mock":
        return MockLanguageModel()
    from llm_zipper.models.transformers_backend import TransformersBackend

    return TransformersBackend(model_id=model_id, local_files_only=local_files_only)


__all__ = [
    "LanguageModelBackend",
    "MockLanguageModel",
    "load_backend",
]
