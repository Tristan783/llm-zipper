"""Backend Hugging Face Transformers sur CPU avec KV-cache optimisé."""

from __future__ import annotations

import inspect
from typing import Any, Sequence

from llm_zipper.models.base import LanguageModelBackend


class TransformersBackend(LanguageModelBackend):
    """Charge un modèle causal Hugging Face sur CPU en float32 avec softmax float64."""

    def __init__(
        self,
        model_id: str = "asi/gpt-fr-cased-small",
        *,
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        self.model.to(device="cpu", dtype=torch.float32)
        self.model.eval()

        forward_params = inspect.signature(self.model.forward).parameters
        self._cache_arg = (
            "cache" if "cache" in forward_params else "past_key_values"
        )
        self._supports_logits_to_keep = "logits_to_keep" in forward_params

        self._max_context_length = int(
            getattr(self.model.config, "n_positions", None)
            or getattr(self.model.config, "max_position_embeddings", None)
            or 1024
        )
        self._vocab_size = int(self.model.config.vocab_size)

        bos = self.tokenizer.bos_token_id
        if bos is None:
            bos = self.tokenizer.eos_token_id
        self._bos_token_id = int(bos) if bos is not None else 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def max_context_length(self) -> int:
        return self._max_context_length

    @property
    def bos_token_id(self) -> int:
        return self._bos_token_id

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self.tokenizer.decode(list(token_ids), skip_special_tokens=False))

    def _extract_probs_and_cache(self, outputs: Any) -> tuple[Any, Any]:
        torch = self._torch
        logits = outputs.logits[0, -1, :]
        probs = torch.softmax(logits.to(torch.float64), dim=-1).cpu().numpy()
        cache = getattr(outputs, "cache", None)
        if cache is None:
            cache = getattr(outputs, "past_key_values", None)
        return probs, cache

    def prefill(self, token_ids: Sequence[int]) -> tuple[Any, Any]:
        if not token_ids:
            raise ValueError("prefill nécessite au moins un token.")
        torch = self._torch
        input_ids = torch.tensor([list(token_ids)], dtype=torch.long)
        kwargs: dict[str, Any] = {"use_cache": True}
        if self._supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, **kwargs)
        return self._extract_probs_and_cache(outputs)

    def step(self, token_id: int, cache_state: Any) -> tuple[Any, Any]:
        torch = self._torch
        input_ids = torch.tensor([[int(token_id)]], dtype=torch.long)
        kwargs: dict[str, Any] = {
            self._cache_arg: cache_state,
            "use_cache": True,
        }
        if self._supports_logits_to_keep:
            kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            outputs = self.model(input_ids=input_ids, **kwargs)
        return self._extract_probs_and_cache(outputs)
