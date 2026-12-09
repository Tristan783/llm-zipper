"""Interface abstraite pour les backends de modèles de langage."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence


class LanguageModelBackend(ABC):
    """Contrat commun pour tous les modèles utilisés par llm-zipper."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifiant unique du modèle (stocké dans l'en-tête .lzip)."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Taille du vocabulaire prédit par le modèle."""

    @property
    @abstractmethod
    def max_context_length(self) -> int:
        """Nombre maximal de tokens acceptés dans le contexte du modèle."""

    @property
    @abstractmethod
    def bos_token_id(self) -> int:
        """Token d'amorçage déterministe utilisé en début de flux."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convertit un texte UTF-8 en liste d'identifiants de tokens."""

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        """Reconstruit le texte UTF-8 depuis une liste d'identifiants de tokens."""

    @abstractmethod
    def prefill(self, token_ids: Sequence[int]) -> tuple[Any, Any]:
        """Initialise le contexte avec `token_ids` et renvoie (probs_next, cache)."""

    @abstractmethod
    def step(self, token_id: int, cache_state: Any) -> tuple[Any, Any]:
        """Avance d'un token en réutilisant `cache_state` et renvoie (probs_next, cache)."""
