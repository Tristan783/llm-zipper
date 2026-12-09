"""Backend factice déterministe sur octets UTF-8 pour les tests hors-ligne."""

from __future__ import annotations

from typing import Sequence

from llm_zipper.models.base import LanguageModelBackend

_COMMON_FRENCH_BYTES = frozenset(
    " easintrluodcpvméàfghbqjxyzèêç,'!.-LMP\n".encode("utf-8")
)


class MockLanguageModel(LanguageModelBackend):
    """Modèle statistique déterministe sans téléchargement ni dépendance lourde."""

    def __init__(self, max_context_length: int = 32) -> None:
        if max_context_length < 2:
            raise ValueError("max_context_length doit être >= 2.")
        self._max_context_length = max_context_length
        self._base_weights = [
            8.0 if b in _COMMON_FRENCH_BYTES else 0.5 for b in range(256)
        ]

    @property
    def model_id(self) -> str:
        return "mock"

    @property
    def vocab_size(self) -> int:
        return 256

    @property
    def max_context_length(self) -> int:
        return self._max_context_length

    @property
    def bos_token_id(self) -> int:
        return 0

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Sequence[int]) -> str:
        return bytes(token_ids).decode("utf-8")

    def _predict_from_state(self, state: tuple[int, ...]) -> list[float]:
        last = state[-1]
        prev = state[-2] if len(state) >= 2 else 0
        ctx_len = len(state)
        weights = list(self._base_weights)
        # Biais déterministe dépendant du contexte pour tester la cohérence de fenêtre glissante
        favored_a = (last * 17 + prev * 7 + ctx_len * 3) & 0xFF
        favored_b = (last + 32) & 0xFF
        weights[favored_a] += 12.0
        weights[favored_b] += 6.0
        total = sum(weights)
        return [w / total for w in weights]

    def prefill(self, token_ids: Sequence[int]) -> tuple[list[float], tuple[int, ...]]:
        if not (1 <= len(token_ids) <= self._max_context_length):
            raise ValueError(
                f"Taille de prefill invalide ({len(token_ids)}) pour max_context={self._max_context_length}."
            )
        state = tuple(int(t) for t in token_ids)
        return self._predict_from_state(state), state

    def step(
        self, token_id: int, cache_state: tuple[int, ...]
    ) -> tuple[list[float], tuple[int, ...]]:
        if len(cache_state) >= self._max_context_length:
            raise RuntimeError(
                f"Dépassement de la fenêtre de contexte ({self._max_context_length})."
            )
        new_state = cache_state + (int(token_id),)
        return self._predict_from_state(new_state), new_state
