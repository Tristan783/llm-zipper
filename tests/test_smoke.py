"""Tests de fumée vérifiant la structure du package et l'aide CLI."""

from __future__ import annotations

import contextlib
import io
import unittest

import llm_zipper
from llm_zipper import cli, huffman_cli


class TestSmoke(unittest.TestCase):
    """Vérifie l'importation du package et les points d'entrée CLI."""

    def test_version_present(self) -> None:
        self.assertEqual(llm_zipper.__version__, "0.1.0")

    def test_cli_help_exits_zero(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("compress", buffer.getvalue())

    def test_huffman_cli_help_exits_zero(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as ctx:
                huffman_cli.main(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("table", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
