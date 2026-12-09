"""Tests unitaires pour le compresseur parallèle Huffman français."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from llm_zipper.coder.huffman import (
    compress_huffman,
    compress_huffman_file,
    decompress_huffman,
    get_french_code_table,
    inspect_huffman,
    verify_huffman_file,
)

SAMPLE_FILE = Path(__file__).resolve().parents[1] / "data" / "samples" / "exemple_fr.txt"


class TestHuffmanFrench(unittest.TestCase):
    """Vérifie les modes 'french' et 'dynamic' ainsi que la table préfixe-libre."""

    def test_french_table_prefix_free_and_sorted(self) -> None:
        rows = get_french_code_table()
        self.assertGreater(len(rows), 80)
        freqs = [r[1] for r in rows]
        self.assertEqual(freqs, sorted(freqs, reverse=True))
        codes = [r[2] for r in rows]
        for i, c1 in enumerate(codes):
            for j, c2 in enumerate(codes):
                if i != j:
                    self.assertFalse(c2.startswith(c1), f"Code non préfixe-libre: {c1} vs {c2}")

    def test_roundtrip_french_and_unicode_escape(self) -> None:
        sample = SAMPLE_FILE.read_text(encoding="utf-8")
        tricky = (
            sample
            + "\nCaractères rares : € ‰ § ~ @ # $ % ^ & * _ + = [ ] { } | \\ < > 🚀 🧠 日本語"
        )
        for mode in ("french", "dynamic"):
            for txt in ("", "aaaaaa", "Bonjour à tous !", tricky):
                packed = compress_huffman(txt, mode=mode, include_checksum=True)
                meta = inspect_huffman(packed)
                self.assertEqual(meta["mode"], mode)
                self.assertEqual(decompress_huffman(packed), txt)

    def test_french_mode_shrinks_french_sample(self) -> None:
        sample = SAMPLE_FILE.read_text(encoding="utf-8")
        packed = compress_huffman(sample, mode="french")
        meta = inspect_huffman(packed)
        self.assertEqual(meta["header_size"], 5)
        self.assertLess(len(packed), len(sample.encode("utf-8")))
        self.assertEqual(decompress_huffman(packed), sample)

    def test_verify_huffman_file_match_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            orig = tmp_dir / "texte.txt"
            altered = tmp_dir / "altered.txt"
            orig.write_bytes("Le petit chat dort.\r\n".encode("utf-8"))
            altered.write_bytes("Le petit chien dort.\r\n".encode("utf-8"))

            for mode in ("french", "dynamic"):
                huff_path = tmp_dir / f"texte_{mode}.huff"
                compress_huffman_file(orig, huff_path, mode=mode)
                ok_res = verify_huffman_file(huff_path, orig)
                self.assertTrue(ok_res["ok"])
                self.assertEqual(ok_res["mode"], mode)
                self.assertIsNone(ok_res["first_diff_byte"])
                self.assertEqual(ok_res["sha256_original"], ok_res["sha256_restored"])

                bad_res = verify_huffman_file(huff_path, altered)
                self.assertFalse(bad_res["ok"])
                self.assertEqual(bad_res["first_diff_byte"], 11)


if __name__ == "__main__":
    unittest.main()
