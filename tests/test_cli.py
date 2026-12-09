"""Tests bout en bout des deux CLI hors-ligne (llm-zipper avec mock et huffman-zipper)."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from llm_zipper import cli, huffman_cli

SAMPLE_FILE = Path(__file__).resolve().parents[1] / "data" / "samples" / "exemple_fr.txt"


class TestCliEndToEnd(unittest.TestCase):
    """Exécute les sous-commandes CLI dans un dossier temporaire sans téléchargement."""

    def test_llm_zipper_cli_mock_roundtrip_and_benchmark(self) -> None:
        original_bytes = SAMPLE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            archive_path = tmp_dir / "sample.lzip"
            restored_path = tmp_dir / "restored.txt"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(
                    [
                        "compress",
                        str(SAMPLE_FILE),
                        "-o",
                        str(archive_path),
                        "--model",
                        "mock",
                        "--window",
                        "24",
                        "--overlap",
                        "12",
                        "--checksum",
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertTrue(archive_path.exists())

            buf_ins = io.StringIO()
            with contextlib.redirect_stdout(buf_ins):
                self.assertEqual(cli.main(["inspect", str(archive_path)]), 0)
            self.assertIn("Modèle     : mock", buf_ins.getvalue())
            self.assertIn("Fenêtre    : 24/12", buf_ins.getvalue())

            buf_dec = io.StringIO()
            with contextlib.redirect_stdout(buf_dec):
                code = cli.main(
                    [
                        "decompress",
                        str(archive_path),
                        "-o",
                        str(restored_path),
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(restored_path.read_bytes(), original_bytes)

            buf_bench = io.StringIO()
            with contextlib.redirect_stdout(buf_bench):
                code = cli.main(
                    [
                        "benchmark",
                        str(SAMPLE_FILE),
                        "--model",
                        "mock",
                        "--quiet",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("Huffman (français)", buf_bench.getvalue())
            self.assertIn("LLM-Zipper (mock)", buf_bench.getvalue())

            buf_ver_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ver_ok):
                code_ok = cli.main(["verify", str(archive_path), str(SAMPLE_FILE), "--quiet"])
            self.assertEqual(code_ok, 0)
            self.assertIn("OK", buf_ver_ok.getvalue())

            wrong_path = tmp_dir / "wrong.txt"
            wrong_path.write_bytes(b"Autre contenu")
            buf_ver_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_ver_bad):
                code_bad = cli.main(["verify", str(archive_path), str(wrong_path), "--quiet"])
            self.assertEqual(code_bad, 1)
            self.assertIn("ERREUR", buf_ver_bad.getvalue())

    def test_huffman_cli_roundtrip_and_table(self) -> None:
        original_bytes = SAMPLE_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            huff_path = tmp_dir / "sample.huff"
            restored_path = tmp_dir / "restored.txt"

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    huffman_cli.main(
                        ["compress", str(SAMPLE_FILE), "-o", str(huff_path), "--checksum"]
                    ),
                    0,
                )
                self.assertEqual(
                    huffman_cli.main(["inspect", str(huff_path)]),
                    0,
                )
                self.assertEqual(
                    huffman_cli.main(
                        ["decompress", str(huff_path), "-o", str(restored_path)]
                    ),
                    0,
                )
            self.assertEqual(restored_path.read_bytes(), original_bytes)

            buf_tbl = io.StringIO()
            with contextlib.redirect_stdout(buf_tbl):
                self.assertEqual(huffman_cli.main(["table", "--top", "10"]), 0)
            self.assertIn("' ' (espace)", buf_tbl.getvalue())

            buf_ver_ok = io.StringIO()
            with contextlib.redirect_stdout(buf_ver_ok):
                self.assertEqual(
                    huffman_cli.main(["verify", str(huff_path), str(SAMPLE_FILE)]),
                    0,
                )
            self.assertIn("OK", buf_ver_ok.getvalue())

            wrong_path = tmp_dir / "wrong.txt"
            wrong_path.write_bytes(b"Different")
            buf_ver_bad = io.StringIO()
            with contextlib.redirect_stdout(buf_ver_bad):
                self.assertEqual(
                    huffman_cli.main(["verify", str(huff_path), str(wrong_path)]),
                    1,
                )
            self.assertIn("ERREUR", buf_ver_bad.getvalue())

    def test_progress_bar_formatting(self) -> None:
        self.assertEqual(cli._format_duration(12), "12s")
        self.assertEqual(cli._format_duration(195), "3m15s")
        self.assertEqual(cli._format_duration(6120), "1h42m")

        err_buf = io.StringIO()
        cb = cli._make_progress_printer("Compression", quiet=False)
        self.assertIsNotNone(cb)
        with contextlib.redirect_stderr(err_buf):
            cb(1, 10)
            cb(10, 10)
        output = err_buf.getvalue()
        self.assertIn("[Compression]", output)
        self.assertIn("100.0%", output)
        self.assertIn("tok/s", output)
        self.assertIn("ETA", output)


if __name__ == "__main__":
    unittest.main()
