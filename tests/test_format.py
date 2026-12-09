"""Tests unitaires pour le format binaire ultra-compact .lzip."""

from __future__ import annotations

import unittest

from llm_zipper.archive.format import (
    decode_varint,
    encode_varint,
    pack_lzip,
    unpack_lzip,
)


class TestLzipFormat(unittest.TestCase):
    """Vérifie la compacité, la sérialisation et la validation de .lzip v1."""

    def test_varint_roundtrip(self) -> None:
        for val in (0, 1, 127, 128, 328, 16384, 200_000, 10_000_000):
            encoded = encode_varint(val)
            decoded, offset = decode_varint(encoded, 0)
            self.assertEqual(decoded, val)
            self.assertEqual(offset, len(encoded))

    def test_compact_header_known_model(self) -> None:
        archive = pack_lzip("asi/gpt-fr-cased-small", 328, b"\xaa\xbb")
        header, payload = unpack_lzip(archive)
        self.assertEqual(header.header_size, 6)
        self.assertEqual(header.model_id, "asi/gpt-fr-cased-small")
        self.assertEqual(header.num_tokens, 328)
        self.assertIsNone(header.window_size)
        self.assertIsNone(header.overlap)
        self.assertIsNone(header.crc32)
        self.assertEqual(payload, b"\xaa\xbb")

    def test_custom_model_window_and_checksum(self) -> None:
        archive = pack_lzip(
            "org/custom-french-llm",
            250_000,
            b"\x01\x02\x03",
            window_size=512,
            overlap=128,
            crc32=0x1234ABCD,
        )
        header, payload = unpack_lzip(archive)
        self.assertEqual(header.model_id, "org/custom-french-llm")
        self.assertEqual(header.num_tokens, 250_000)
        self.assertEqual(header.window_size, 512)
        self.assertEqual(header.overlap, 128)
        self.assertEqual(header.crc32, 0x1234ABCD)
        self.assertEqual(payload, b"\x01\x02\x03")

    def test_crlf_flag_zero_overhead(self) -> None:
        archive = pack_lzip("asi/gpt-fr-cased-small", 328, b"\xaa", crlf=True)
        header, payload = unpack_lzip(archive)
        self.assertTrue(header.crlf)
        self.assertEqual(header.header_size, 6)
        self.assertEqual(payload, b"\xaa")

    def test_invalid_magic_raises(self) -> None:
        with self.assertRaises(ValueError):
            unpack_lzip(b"NOPE\x00\x00")


if __name__ == "__main__":
    unittest.main()
