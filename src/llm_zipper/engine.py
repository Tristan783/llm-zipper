"""Moteur de compression/décompression à fenêtre glissante pour textes et livres entiers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Callable
import zlib

from llm_zipper.archive.format import LzipHeader, pack_lzip, unpack_lzip
from llm_zipper.coder.arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    decode_symbol_from_probs,
    encode_symbol_from_probs,
)
from llm_zipper.models import LanguageModelBackend, load_backend

ProgressCallback = Callable[[int, int], None]


def resolve_window_config(
    backend: LanguageModelBackend,
    window_size: int | None,
    overlap: int | None,
) -> tuple[int, int, bool]:
    """Résout (window_size, overlap, is_custom) selon les limites du modèle."""
    default_w = backend.max_context_length
    default_ov = default_w // 2
    w = default_w if window_size is None else int(window_size)
    ov = default_ov if overlap is None else int(overlap)

    if w < 2 or w > backend.max_context_length:
        raise ValueError(
            f"window_size ({w}) doit être compris entre 2 et {backend.max_context_length}."
        )
    if ov < 0 or ov >= w:
        raise ValueError(f"overlap ({ov}) doit être compris entre 0 et {w - 1}.")

    is_custom = (w != default_w) or (ov != default_ov)
    return w, ov, is_custom


class _SlidingContext:
    """Gère le KV-cache avec glissement déterministe pour compression et décompression."""

    def __init__(
        self,
        backend: LanguageModelBackend,
        window_size: int,
        overlap: int,
    ) -> None:
        self._backend = backend
        self._window = window_size
        self._overlap = overlap
        self._recent: deque[int] | None = (
            deque(maxlen=overlap) if overlap > 0 else None
        )
        self._cache: Any = None
        self._ctx_len = 0
        self._prev_token: int | None = None

    def next_probs(self) -> Any:
        if self._prev_token is None:
            probs, self._cache = self._backend.prefill([self._backend.bos_token_id])
            self._ctx_len = 1
            return probs
        if self._ctx_len < self._window:
            probs, self._cache = self._backend.step(self._prev_token, self._cache)
            self._ctx_len += 1
            return probs

        # Libère l'ancien KV-cache avant de réamorcer sur le recouvrement
        self._cache = None
        if self._recent is not None:
            probs, self._cache = self._backend.prefill(list(self._recent))
            self._ctx_len = len(self._recent)
        else:
            probs, self._cache = self._backend.prefill([self._backend.bos_token_id])
            self._ctx_len = 1
        return probs

    def advance(self, token_id: int) -> None:
        self._prev_token = token_id
        if self._recent is not None:
            self._recent.append(token_id)


def _first_diff_detail(expected: str, actual: str) -> str:
    limit = min(len(expected), len(actual))
    diff_idx = next((i for i in range(limit) if expected[i] != actual[i]), limit)
    lo = max(0, diff_idx - 12)
    hi = diff_idx + 16
    return (
        f"position {diff_idx} : attendu {expected[lo:hi]!r}, "
        f"obtenu {actual[lo:hi]!r}"
    )


def _encode_lossless(
    text: str, backend: LanguageModelBackend
) -> tuple[list[int], bool]:
    tokens = backend.encode(text)
    decoded = backend.decode(tokens)
    if decoded == text:
        return tokens, False

    if "\r\n" in text:
        text_lf = text.replace("\r\n", "\n")
        if "\r" not in text_lf:
            tokens_lf = backend.encode(text_lf)
            decoded_lf = backend.decode(tokens_lf)
            if decoded_lf == text_lf:
                return tokens_lf, True
            detail = _first_diff_detail(text_lf, decoded_lf)
            raise ValueError(
                f"Le tokenizer de '{backend.model_id}' ne préserve pas "
                f"exactement le texte brut après normalisation CRLF ({detail})."
            )

    detail = _first_diff_detail(text, decoded)
    raise ValueError(
        f"Le tokenizer de '{backend.model_id}' ne préserve pas "
        f"exactement le texte brut ({detail})."
    )


def compress_text(
    text: str,
    backend: LanguageModelBackend,
    *,
    window_size: int | None = None,
    overlap: int | None = None,
    include_checksum: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> tuple[bytes, LzipHeader]:
    """Compresse un texte UTF-8 au format binaire .lzip sans perte."""
    w, ov, is_custom = resolve_window_config(backend, window_size, overlap)
    crc32 = (zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF) if include_checksum else None
    tokens, crlf = _encode_lossless(text, backend)
    num_tokens = len(tokens)

    if num_tokens == 0:
        archive = pack_lzip(
            backend.model_id,
            0,
            b"",
            window_size=w if is_custom else None,
            overlap=ov if is_custom else None,
            crc32=crc32,
            crlf=crlf,
        )
        header, _ = unpack_lzip(archive)
        return archive, header

    encoder = ArithmeticEncoder()
    ctx = _SlidingContext(backend, w, ov)

    for idx, token_id in enumerate(tokens):
        probs = ctx.next_probs()
        encode_symbol_from_probs(encoder, probs, token_id)
        ctx.advance(token_id)
        if progress_callback is not None:
            progress_callback(idx + 1, num_tokens)

    payload = encoder.finish()
    archive = pack_lzip(
        backend.model_id,
        num_tokens,
        payload,
        window_size=w if is_custom else None,
        overlap=ov if is_custom else None,
        crc32=crc32,
        crlf=crlf,
    )
    header, _ = unpack_lzip(archive)
    return archive, header


def decompress_bytes(
    data: bytes,
    backend: LanguageModelBackend | None = None,
    *,
    local_files_only: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> tuple[str, LzipHeader]:
    """Décompresse une archive .lzip vers son texte UTF-8 exact."""
    header, payload = unpack_lzip(data)

    if backend is None:
        backend = load_backend(header.model_id, local_files_only=local_files_only)
    elif backend.model_id != header.model_id:
        raise ValueError(
            f"Modèle incompatible : archive='{header.model_id}', backend='{backend.model_id}'."
        )

    w, ov, _ = resolve_window_config(backend, header.window_size, header.overlap)

    if header.num_tokens == 0:
        text = ""
        if header.crc32 is not None and (zlib.crc32(b"") & 0xFFFFFFFF) != header.crc32:
            raise ValueError("Échec de vérification CRC32 sur archive vide.")
        return text, header

    decoder = ArithmeticDecoder(payload)
    ctx = _SlidingContext(backend, w, ov)
    decoded_tokens: list[int] = []

    for idx in range(header.num_tokens):
        probs = ctx.next_probs()
        token_id = decode_symbol_from_probs(decoder, probs)
        decoded_tokens.append(token_id)
        ctx.advance(token_id)
        if progress_callback is not None:
            progress_callback(idx + 1, header.num_tokens)

    text = backend.decode(decoded_tokens)
    if header.crlf:
        text = text.replace("\n", "\r\n")
    if header.crc32 is not None:
        actual_crc = zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF
        if actual_crc != header.crc32:
            raise ValueError(
                f"Échec CRC32 après décompression (attendu {header.crc32:#010x}, obtenu {actual_crc:#010x})."
            )
    return text, header


def compress_file(
    input_path: str | Path,
    output_path: str | Path,
    backend: LanguageModelBackend,
    *,
    window_size: int | None = None,
    overlap: int | None = None,
    include_checksum: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> LzipHeader:
    """Lit un fichier UTF-8 et écrit son archive compressée .lzip."""
    text = Path(input_path).read_bytes().decode("utf-8")
    archive, header = compress_text(
        text,
        backend,
        window_size=window_size,
        overlap=overlap,
        include_checksum=include_checksum,
        progress_callback=progress_callback,
    )
    Path(output_path).write_bytes(archive)
    return header


def decompress_file(
    input_path: str | Path,
    output_path: str | Path,
    backend: LanguageModelBackend | None = None,
    *,
    local_files_only: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> LzipHeader:
    """Lit une archive .lzip et restaure le fichier texte UTF-8 original."""
    data = Path(input_path).read_bytes()
    text, header = decompress_bytes(
        data,
        backend=backend,
        local_files_only=local_files_only,
        progress_callback=progress_callback,
    )
    Path(output_path).write_bytes(text.encode("utf-8"))
    return header


@dataclass(frozen=True)
class VerifyResult:
    """Résultat de la vérification sans perte entre une archive .lzip et l'original."""

    ok: bool
    original_size: int
    compressed_size: int
    sha256_original: str
    sha256_restored: str
    first_diff_byte: int | None
    header: LzipHeader


def verify_file(
    compressed_path: str | Path,
    original_path: str | Path,
    backend: LanguageModelBackend | None = None,
    *,
    local_files_only: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> VerifyResult:
    """Vérifie qu'une archive .lzip se décompresse exactement vers `original_path`."""
    comp_bytes = Path(compressed_path).read_bytes()
    orig_bytes = Path(original_path).read_bytes()

    restored_text, header = decompress_bytes(
        comp_bytes,
        backend=backend,
        local_files_only=local_files_only,
        progress_callback=progress_callback,
    )
    restored_bytes = restored_text.encode("utf-8")

    ok = restored_bytes == orig_bytes
    first_diff: int | None = None
    if not ok:
        limit = min(len(orig_bytes), len(restored_bytes))
        first_diff = next(
            (i for i in range(limit) if orig_bytes[i] != restored_bytes[i]),
            limit,
        )

    return VerifyResult(
        ok=ok,
        original_size=len(orig_bytes),
        compressed_size=len(comp_bytes),
        sha256_original=hashlib.sha256(orig_bytes).hexdigest(),
        sha256_restored=hashlib.sha256(restored_bytes).hexdigest(),
        first_diff_byte=first_diff,
        header=header,
    )
