"""Codage arithmétique entier 32 bits en streaming (Python pur, NumPy optionnel)."""

from __future__ import annotations

from bisect import bisect_right
from typing import Any, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover - dépendance optionnelle
    np = None  # type: ignore[assignment]

STATE_BITS = 32
FULL_RANGE = 1 << STATE_BITS
HALF_RANGE = 1 << (STATE_BITS - 1)
QUARTER_RANGE = 1 << (STATE_BITS - 2)
STATE_MASK = FULL_RANGE - 1
DEFAULT_SCALE = 1 << 24


class _BitWriter:
    """Écrit un flux de bits MSB-first directement dans un bytearray."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._byte = 0
        self._nbits = 0
        self.bit_count = 0

    def write_bit(self, bit: int) -> None:
        self._byte = (self._byte << 1) | (bit & 1)
        self._nbits += 1
        self.bit_count += 1
        if self._nbits == 8:
            self._buf.append(self._byte)
            self._byte = 0
            self._nbits = 0

    def finish(self) -> bytes:
        if self._nbits > 0:
            self._buf.append(self._byte << (8 - self._nbits))
            self._byte = 0
            self._nbits = 0
        return bytes(self._buf)


class _BitReader:
    """Lit un flux de bits MSB-first depuis un buffer d'octets (complète avec 0)."""

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self._data = memoryview(data)
        self._byte_idx = 0
        self._bit_pos = 7

    def read_bit(self) -> int:
        if self._byte_idx >= len(self._data):
            return 0
        bit = (self._data[self._byte_idx] >> self._bit_pos) & 1
        if self._bit_pos == 0:
            self._bit_pos = 7
            self._byte_idx += 1
        else:
            self._bit_pos -= 1
        return bit


def bits_to_bytes(bits: Sequence[int]) -> bytes:
    """Empaquette une séquence de bits en octets (padding de zéros en fin)."""
    writer = _BitWriter()
    for bit in bits:
        writer.write_bit(bit)
    return writer.finish()


def bytes_to_bits(data: bytes) -> list[int]:
    """Extrait tous les bits d'un buffer d'octets (MSB-first)."""
    bits: list[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def probs_to_freqs(probs: Any, scale: int = DEFAULT_SCALE) -> Any:
    """Convertit un vecteur de probabilités en fréquences entières (>= 1)."""
    if np is not None and not isinstance(probs, (list, tuple)):
        arr = np.asarray(probs, dtype=np.float64)
        return np.maximum(1, (arr * scale).astype(np.int64))
    return [max(1, int(float(p) * scale)) for p in probs]


def probs_to_cumfreqs(probs: Any, scale: int = DEFAULT_SCALE) -> tuple[Any, int]:
    """Convertit un vecteur de probabilités en fréquences cumulées (freq >= 1)."""
    freqs = probs_to_freqs(probs, scale=scale)
    if np is not None and not isinstance(freqs, list):
        cumfreqs = np.empty(freqs.shape[0] + 1, dtype=np.int64)
        cumfreqs[0] = 0
        np.cumsum(freqs, out=cumfreqs[1:])
        total = int(cumfreqs[-1])
        if total >= QUARTER_RANGE:
            raise ValueError(
                f"Somme des fréquences ({total}) >= QUARTER_RANGE ({QUARTER_RANGE})."
            )
        return cumfreqs, total

    cumfreqs_list = [0]
    running = 0
    for freq in freqs:
        running += freq
        cumfreqs_list.append(running)
    if running >= QUARTER_RANGE:
        raise ValueError(
            f"Somme des fréquences ({running}) >= QUARTER_RANGE ({QUARTER_RANGE})."
        )
    return cumfreqs_list, running


class ArithmeticEncoder:
    """Codeur arithmétique entier 32 bits en streaming sur octets."""

    def __init__(self) -> None:
        self.low = 0
        self.high = STATE_MASK
        self.num_underflow = 0
        self._writer = _BitWriter()
        self._finished = False

    @property
    def bits_written(self) -> int:
        return self._writer.bit_count

    def write(self, cum_low: int, cum_high: int, total: int) -> None:
        if self._finished:
            raise RuntimeError("Impossible d'écrire après finish().")
        if not (0 <= cum_low < cum_high <= total < QUARTER_RANGE):
            raise ValueError(f"Bornes invalides : [{cum_low}, {cum_high}) / {total}")

        range_ = self.high - self.low + 1
        self.high = self.low + (cum_high * range_) // total - 1
        self.low = self.low + (cum_low * range_) // total

        while ((self.low ^ self.high) & HALF_RANGE) == 0:
            bit = self.low >> (STATE_BITS - 1)
            self._writer.write_bit(bit)
            while self.num_underflow > 0:
                self._writer.write_bit(bit ^ 1)
                self.num_underflow -= 1
            self.low = (self.low << 1) & STATE_MASK
            self.high = ((self.high << 1) & STATE_MASK) | 1

        while (self.low & ~self.high & QUARTER_RANGE) != 0:
            self.num_underflow += 1
            self.low = (self.low << 1) ^ HALF_RANGE
            self.high = ((self.high << 1) & STATE_MASK) | HALF_RANGE | 1

    def finish(self) -> bytes:
        if not self._finished:
            self._writer.write_bit(1)
            self._finished = True
        return self._writer.finish()


class ArithmeticDecoder:
    """Décodeur arithmétique entier 32 bits en streaming depuis un buffer d'octets."""

    def __init__(self, data: bytes | bytearray | memoryview) -> None:
        self._reader = _BitReader(data)
        self.low = 0
        self.high = STATE_MASK
        self.code = 0
        for _ in range(STATE_BITS):
            self.code = (self.code << 1) | self._reader.read_bit()

    def read(self, cumfreqs: Any, total: int) -> int:
        if not (0 < total < QUARTER_RANGE):
            raise ValueError(f"Total invalide : {total}")

        range_ = self.high - self.low + 1
        offset = self.code - self.low
        value = ((offset + 1) * total - 1) // range_

        if isinstance(cumfreqs, (list, tuple)):
            symbol = bisect_right(cumfreqs, value) - 1
        else:
            symbol = int(np.searchsorted(cumfreqs, value, side="right")) - 1

        cum_low = int(cumfreqs[symbol])
        cum_high = int(cumfreqs[symbol + 1])

        self.high = self.low + (cum_high * range_) // total - 1
        self.low = self.low + (cum_low * range_) // total

        while ((self.low ^ self.high) & HALF_RANGE) == 0:
            self.low = (self.low << 1) & STATE_MASK
            self.high = ((self.high << 1) & STATE_MASK) | 1
            self.code = ((self.code << 1) & STATE_MASK) | self._reader.read_bit()

        while (self.low & ~self.high & QUARTER_RANGE) != 0:
            self.low = (self.low << 1) ^ HALF_RANGE
            self.high = ((self.high << 1) & STATE_MASK) | HALF_RANGE | 1
            self.code = (
                (self.code & HALF_RANGE)
                | ((self.code << 1) & (STATE_MASK >> 1))
                | self._reader.read_bit()
            )

        return symbol


def encode_symbol_from_probs(
    encoder: ArithmeticEncoder,
    probs: Any,
    symbol: int,
    scale: int = DEFAULT_SCALE,
) -> None:
    """Encode un symbole depuis un vecteur de probabilités sans allouer cumfreqs."""
    freqs = probs_to_freqs(probs, scale=scale)
    if isinstance(freqs, list):
        if not (0 <= symbol < len(freqs)):
            raise IndexError(f"Symbole hors bornes : {symbol}")
        cum_low = sum(freqs[:symbol])
        freq_sym = freqs[symbol]
        total = cum_low + freq_sym + sum(freqs[symbol + 1 :])
    else:
        if not (0 <= symbol < freqs.shape[0]):
            raise IndexError(f"Symbole hors bornes : {symbol}")
        cum_low = int(freqs[:symbol].sum())
        freq_sym = int(freqs[symbol])
        total = cum_low + freq_sym + int(freqs[symbol + 1 :].sum())

    if total >= QUARTER_RANGE:
        raise ValueError(
            f"Somme des fréquences ({total}) >= QUARTER_RANGE ({QUARTER_RANGE})."
        )
    encoder.write(cum_low, cum_low + freq_sym, total)


def decode_symbol_from_probs(
    decoder: ArithmeticDecoder,
    probs: Any,
    scale: int = DEFAULT_SCALE,
) -> int:
    """Décode un symbole depuis un vecteur de probabilités."""
    cumfreqs, total = probs_to_cumfreqs(probs, scale=scale)
    return decoder.read(cumfreqs, total)
