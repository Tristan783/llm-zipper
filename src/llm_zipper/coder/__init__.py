"""Modules de codage entropique (codage arithmétique 32-bit et Huffman français)."""

from llm_zipper.coder.arithmetic import (
    DEFAULT_SCALE,
    QUARTER_RANGE,
    ArithmeticDecoder,
    ArithmeticEncoder,
    bits_to_bytes,
    bytes_to_bits,
    decode_symbol_from_probs,
    encode_symbol_from_probs,
    probs_to_cumfreqs,
    probs_to_freqs,
)

__all__ = [
    "DEFAULT_SCALE",
    "QUARTER_RANGE",
    "ArithmeticDecoder",
    "ArithmeticEncoder",
    "bits_to_bytes",
    "bytes_to_bits",
    "decode_symbol_from_probs",
    "encode_symbol_from_probs",
    "probs_to_cumfreqs",
    "probs_to_freqs",
]
