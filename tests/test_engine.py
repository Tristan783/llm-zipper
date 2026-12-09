"""Tests du moteur à fenêtre glissante sur MockLanguageModel."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from llm_zipper.engine import compress_file, compress_text, decompress_bytes, verify_file
from llm_zipper.models.mock import MockLanguageModel

SAMPLE_FILE = Path(__file__).resolve().parents[1] / "data" / "samples" / "exemple_fr.txt"


class _DropCrMockModel(MockLanguageModel):
    """Simule un tokenizer (comme gpt-fr) qui ignore les caractères '\\r'."""

    def encode(self, text: str) -> list[int]:
        return super().encode(text.replace("\r", ""))


class TestSlidingWindowEngine(unittest.TestCase):
    """Vérifie le fonctionnement exact avec glissement répété de fenêtre."""

    def test_empty_text(self) -> None:
        backend = MockLanguageModel(max_context_length=16)
        archive, header = compress_text("", backend, include_checksum=True)
        self.assertEqual(header.num_tokens, 0)
        restored, _ = decompress_bytes(archive, backend=backend)
        self.assertEqual(restored, "")

    def test_exact_window_boundaries(self) -> None:
        backend = MockLanguageModel(max_context_length=8)
        for length in (7, 8, 9, 15, 16, 17, 25):
            text = "abécédaire" * 3
            text = text[:length]
            archive, _ = compress_text(text, backend, window_size=8, overlap=4, include_checksum=True)
            restored, _ = decompress_bytes(archive, backend=backend)
            self.assertEqual(restored, text, f"Échec pour length={length}")

    def test_zero_overlap_sliding_window(self) -> None:
        backend = MockLanguageModel(max_context_length=16)
        text = SAMPLE_FILE.read_text(encoding="utf-8")
        archive, header = compress_text(
            text,
            backend,
            window_size=12,
            overlap=0,
            include_checksum=True,
        )
        self.assertGreater(header.num_tokens, 100)
        restored, _ = decompress_bytes(archive, backend=backend)
        self.assertEqual(restored, text)

    def test_full_french_sample_many_slides(self) -> None:
        backend = MockLanguageModel(max_context_length=16)
        text = SAMPLE_FILE.read_text(encoding="utf-8")
        archive, header = compress_text(text, backend, window_size=16, overlap=8)
        self.assertEqual(header.model_id, "mock")
        self.assertEqual(header.header_size, 6)
        restored, _ = decompress_bytes(archive, backend=backend)
        self.assertEqual(restored, text)

        # Vérifie aussi le rechargement automatique du backend par défaut via load_backend
        default_backend = MockLanguageModel()
        archive_default, _ = compress_text(text, default_backend)
        restored_default, _ = decompress_bytes(archive_default)
        self.assertEqual(restored_default, text)

    def test_corrupted_crc32_detected(self) -> None:
        backend = MockLanguageModel(max_context_length=16)
        archive, header = compress_text("Bonjour la France !", backend, include_checksum=True)
        self.assertIsNotNone(header.crc32)
        # Corrompt le dernier octet de payload
        corrupted = archive[:-1] + bytes([archive[-1] ^ 0xFF])
        with self.assertRaises(ValueError):
            decompress_bytes(corrupted, backend=backend)

    def test_crlf_preserved_when_tokenizer_drops_cr(self) -> None:
        backend = _DropCrMockModel(max_context_length=32)
        crlf_text = "Chapitre 1\r\nIl faisait beau.\r\nFin.\r\n"

        for include_checksum in (False, True):
            archive, header = compress_text(
                crlf_text,
                backend,
                include_checksum=include_checksum,
            )
            self.assertTrue(header.crlf)
            expected_hdr = 9 if include_checksum else 5
            self.assertEqual(header.header_size, expected_hdr)
            restored, _ = decompress_bytes(archive, backend=backend)
            self.assertEqual(restored, crlf_text)

    def test_non_reversible_char_raises_detailed_error(self) -> None:
        class _DropAtMockModel(MockLanguageModel):
            def encode(self, text: str) -> list[int]:
                return super().encode(text.replace("@", ""))

        backend = _DropAtMockModel(max_context_length=32)
        with self.assertRaises(ValueError) as ctx:
            compress_text("Bonjour @ monde", backend)
        self.assertIn("position 8", str(ctx.exception))

    def test_verify_file_match_and_mismatch(self) -> None:
        backend = MockLanguageModel(max_context_length=32)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            orig = tmp_dir / "orig.txt"
            other = tmp_dir / "other.txt"
            comp = tmp_dir / "orig.lzip"
            orig.write_bytes("Bonjour à tous !".encode("utf-8"))
            other.write_bytes("Bonjour a tous !".encode("utf-8"))

            compress_file(orig, comp, backend)

            ok_res = verify_file(comp, orig, backend=backend)
            self.assertTrue(ok_res.ok)
            self.assertIsNone(ok_res.first_diff_byte)
            self.assertEqual(ok_res.sha256_original, ok_res.sha256_restored)

            bad_res = verify_file(comp, other, backend=backend)
            self.assertFalse(bad_res.ok)
            self.assertEqual(bad_res.first_diff_byte, 8)
            self.assertNotEqual(bad_res.sha256_original, bad_res.sha256_restored)


if __name__ == "__main__":
    unittest.main()
