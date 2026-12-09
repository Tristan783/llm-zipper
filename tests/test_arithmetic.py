"""Tests unitaires pour le codage arithmétique 32-bit en streaming."""

from __future__ import annotations

import random
import unittest

from llm_zipper.coder.arithmetic import (
    ArithmeticDecoder,
    ArithmeticEncoder,
    bits_to_bytes,
    bytes_to_bits,
    decode_symbol_from_probs,
    encode_symbol_from_probs,
    probs_to_cumfreqs,
)


class TestArithmeticCoder(unittest.TestCase):
    """Teste l'encodeur/décodeur arithmétique en Python pur et NumPy."""

    def test_bits_bytes_roundtrip(self) -> None:
        bits = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
        packed = bits_to_bytes(bits)
        self.assertEqual(len(packed), 2)
        unpacked = bytes_to_bits(packed)
        self.assertEqual(unpacked[: len(bits)], bits)
        self.assertEqual(unpacked[len(bits) :], [0] * 6)

    def test_single_symbol_and_extreme_probs(self) -> None:
        probs = [1e-9, 0.5, 0.5 - 1e-9]
        seq = [0, 2, 1, 0, 0, 2, 1]
        enc = ArithmeticEncoder()
        for sym in seq:
            encode_symbol_from_probs(enc, probs, sym)
        data = enc.finish()

        dec = ArithmeticDecoder(data)
        restored = [decode_symbol_from_probs(dec, probs) for _ in seq]
        self.assertEqual(restored, seq)

    def test_forced_underflow_sequence(self) -> None:
        cumfreqs = [0, 1, 3, 4]
        seq = [1] * 16 + [0, 2, 1, 1, 2, 0]
        enc = ArithmeticEncoder()
        for sym in seq:
            enc.write(cumfreqs[sym], cumfreqs[sym + 1], 4)
        data = enc.finish()

        dec = ArithmeticDecoder(data)
        self.assertEqual([dec.read(cumfreqs, 4) for _ in seq], seq)

    def test_random_sequence_large_vocab_python_and_numpy(self) -> None:
        rng = random.Random(1234)
        weights = [rng.random() ** 3 for _ in range(2000)]
        total_w = sum(weights)
        probs_list = [w / total_w for w in weights]
        seq = rng.choices(range(2000), weights=weights, k=300)

        cf_list, tot_list = probs_to_cumfreqs(probs_list)
        enc = ArithmeticEncoder()
        for sym in seq:
            enc.write(cf_list[sym], cf_list[sym + 1], tot_list)
        data = enc.finish()

        dec = ArithmeticDecoder(data)
        self.assertEqual([dec.read(cf_list, tot_list) for _ in seq], seq)

        try:
            import numpy as np
        except ImportError:
            return
        probs_np = np.asarray(probs_list, dtype=np.float64)
        enc_np = ArithmeticEncoder()
        for sym in seq:
            encode_symbol_from_probs(enc_np, probs_np, sym)
        data_np = enc_np.finish()
        self.assertEqual(data_np, data)

        dec_np = ArithmeticDecoder(data_np)
        self.assertEqual(
            [decode_symbol_from_probs(dec_np, probs_np) for _ in seq],
            seq,
        )


if __name__ == "__main__":
    unittest.main()
