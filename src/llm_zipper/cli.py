"""Point d'entrée en ligne de commande pour llm-zipper."""

from __future__ import annotations

import argparse
import gzip
import lzma
from pathlib import Path
import sys
import time

from llm_zipper import __version__
from llm_zipper.archive.format import unpack_lzip
from llm_zipper.coder.huffman import compress_huffman, decompress_huffman
from llm_zipper.engine import (
    ProgressCallback,
    compress_file,
    compress_text,
    decompress_bytes,
    decompress_file,
    verify_file,
)
from llm_zipper.models import load_backend


def _format_duration(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _make_progress_printer(label: str, quiet: bool) -> ProgressCallback | None:
    if quiet:
        return None
    start = time.perf_counter()
    last_print = start
    bar_width = 24

    def _callback(done: int, total: int) -> None:
        nonlocal last_print
        now = time.perf_counter()
        if done > 1 and done < total and (done % 10 != 0) and (now - last_print < 0.5):
            return
        last_print = now
        elapsed = max(now - start, 1e-6)
        speed = done / elapsed
        pct = (done / total * 100.0) if total > 0 else 100.0
        eta = ((total - done) / speed) if speed > 0 and done < total else 0.0
        filled = int(bar_width * done / total) if total > 0 else bar_width
        bar = "#" * filled + "-" * (bar_width - filled)
        end_char = "\n" if done >= total else "\r"
        print(
            f"[{label}] [{bar}] {pct:5.1f}% | {done}/{total} tok | "
            f"{speed:5.1f} tok/s | {_format_duration(elapsed)} | "
            f"ETA {_format_duration(eta)}   ",
            file=sys.stderr,
            end=end_char,
            flush=True,
        )

    return _callback


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-zipper",
        description="Compression de texte sans perte par LLM et codage arithmétique.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"llm-zipper {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Compresse un fichier texte en .lzip")
    p_comp.add_argument("input", type=Path, help="Fichier texte UTF-8 d'entrée")
    p_comp.add_argument("-o", "--output", type=Path, help="Archive de sortie (.lzip)")
    p_comp.add_argument(
        "--model",
        default="asi/gpt-fr-cased-small",
        help="Identifiant Hugging Face du modèle (ou 'mock')",
    )
    p_comp.add_argument(
        "--window",
        type=int,
        default=None,
        help="Taille de la fenêtre glissante en tokens (défaut : max du modèle)",
    )
    p_comp.add_argument(
        "--overlap",
        type=int,
        default=None,
        help="Recouvrement lors du glissement de fenêtre (défaut : window // 2)",
    )
    p_comp.add_argument(
        "--checksum",
        action="store_true",
        help="Ajoute un CRC32 (4 octets) dans l'en-tête .lzip",
    )
    p_comp.add_argument(
        "--local-only",
        action="store_true",
        help="Charge uniquement depuis le cache local Hugging Face (hors-ligne)",
    )
    p_comp.add_argument("-q", "--quiet", action="store_true", help="Masque la progression")

    p_dec = sub.add_parser("decompress", help="Décompresse une archive .lzip en texte")
    p_dec.add_argument("input", type=Path, help="Archive .lzip d'entrée")
    p_dec.add_argument("-o", "--output", type=Path, help="Fichier texte restauré")
    p_dec.add_argument(
        "--local-only",
        action="store_true",
        help="Charge uniquement depuis le cache local Hugging Face (hors-ligne)",
    )
    p_dec.add_argument("-q", "--quiet", action="store_true", help="Masque la progression")

    p_ins = sub.add_parser("inspect", help="Affiche l'en-tête d'une archive .lzip")
    p_ins.add_argument("input", type=Path, help="Archive .lzip à inspecter")

    p_ver = sub.add_parser(
        "verify",
        help="Vérifie qu'une archive .lzip se décompresse exactement vers l'original",
    )
    p_ver.add_argument("compressed", type=Path, help="Archive .lzip compressée")
    p_ver.add_argument("original", type=Path, help="Fichier texte original de référence")
    p_ver.add_argument(
        "--local-only",
        action="store_true",
        help="Charge uniquement depuis le cache local Hugging Face (hors-ligne)",
    )
    p_ver.add_argument("-q", "--quiet", action="store_true", help="Masque la progression")

    p_bench = sub.add_parser(
        "benchmark",
        help="Compare UTF-8, Huffman, gzip, lzma et LLM-Zipper sur un texte",
    )
    p_bench.add_argument("input", type=Path, help="Fichier texte UTF-8 à évaluer")
    p_bench.add_argument(
        "--model",
        default="asi/gpt-fr-cased-small",
        help="Identifiant Hugging Face du modèle (ou 'mock')",
    )
    p_bench.add_argument("--window", type=int, default=None, help="Taille de fenêtre")
    p_bench.add_argument("--overlap", type=int, default=None, help="Recouvrement")
    p_bench.add_argument(
        "--local-only",
        action="store_true",
        help="Charge uniquement depuis le cache local Hugging Face (hors-ligne)",
    )
    p_bench.add_argument("-q", "--quiet", action="store_true", help="Masque la progression")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        data = args.input.read_bytes()
        header, payload = unpack_lzip(data)
        win_txt = (
            f"{header.window_size}/{header.overlap}"
            if header.window_size is not None
            else "défaut modèle"
        )
        crc_txt = f"{header.crc32:#010x}" if header.crc32 is not None else "aucun"
        eol_txt = "CRLF (Windows)" if header.crlf else "LF / brut"
        print(
            f"Archive .lzip v{header.version}\n"
            f"  Modèle     : {header.model_id}\n"
            f"  Tokens     : {header.num_tokens}\n"
            f"  Fenêtre    : {win_txt}\n"
            f"  Fins ligne : {eol_txt}\n"
            f"  CRC32      : {crc_txt}\n"
            f"  En-tête    : {header.header_size} octets\n"
            f"  Payload    : {len(payload)} octets\n"
            f"  Total      : {len(data)} octets"
        )
        return 0

    if args.command == "compress":
        out_path = args.output or args.input.with_suffix(args.input.suffix + ".lzip")
        raw_size = args.input.stat().st_size
        backend = load_backend(args.model, local_files_only=args.local_only)
        t0 = time.perf_counter()
        header = compress_file(
            args.input,
            out_path,
            backend,
            window_size=args.window,
            overlap=args.overlap,
            include_checksum=args.checksum,
            progress_callback=_make_progress_printer("Compression", args.quiet),
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        comp_size = out_path.stat().st_size
        ratio = (comp_size / raw_size) if raw_size > 0 else 1.0
        gain = (1.0 - ratio) * 100.0
        print(
            f"Compressé : {args.input} -> {out_path} | "
            f"{raw_size} -> {comp_size} octets (en-tête {header.header_size} o, "
            f"{header.num_tokens} tokens, ratio {ratio:.3f}x, gain {gain:.1f}%) "
            f"en {dt:.2f} s"
        )
        return 0

    if args.command == "decompress":
        if args.output is not None:
            out_path = args.output
        elif args.input.suffix == ".lzip":
            out_path = args.input.with_suffix("")
        else:
            out_path = args.input.with_suffix(".txt")
        t0 = time.perf_counter()
        header = decompress_file(
            args.input,
            out_path,
            local_files_only=args.local_only,
            progress_callback=_make_progress_printer("Décompression", args.quiet),
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        print(
            f"Décompressé ({header.model_id}) : {args.input} -> {out_path} | "
            f"{out_path.stat().st_size} octets ({header.num_tokens} tokens) en {dt:.2f} s"
        )
        return 0

    if args.command == "verify":
        t0 = time.perf_counter()
        res = verify_file(
            args.compressed,
            args.original,
            local_files_only=args.local_only,
            progress_callback=_make_progress_printer("Vérification", args.quiet),
        )
        dt = max(time.perf_counter() - t0, 1e-6)
        ratio = (res.compressed_size / res.original_size) if res.original_size > 0 else 1.0
        gain = (1.0 - ratio) * 100.0
        if res.ok:
            print(
                f"OK — Décompression identique octet pour octet ({res.header.model_id})\n"
                f"  Taille  : {res.original_size} -> {res.compressed_size} octets "
                f"(ratio {ratio:.3f}x, gain {gain:.1f}%)\n"
                f"  SHA-256 : {res.sha256_original}\n"
                f"  Durée   : {dt:.2f} s"
            )
            return 0
        print(
            f"ERREUR — Le fichier décompressé diffère de l'original "
            f"(1er écart octet {res.first_diff_byte})\n"
            f"  SHA-256 original : {res.sha256_original}\n"
            f"  SHA-256 restauré : {res.sha256_restored}"
        )
        return 1

    if args.command == "benchmark":
        text = args.input.read_bytes().decode("utf-8")
        raw_bytes = text.encode("utf-8")
        raw_len = len(raw_bytes)

        huff_fr = compress_huffman(text, mode="french")
        assert decompress_huffman(huff_fr) == text

        huff_dyn = compress_huffman(text, mode="dynamic")
        assert decompress_huffman(huff_dyn) == text

        gz_bytes = gzip.compress(raw_bytes, compresslevel=9)
        xz_bytes = lzma.compress(raw_bytes, preset=9)

        backend = load_backend(args.model, local_files_only=args.local_only)
        t_c = time.perf_counter()
        lzip_bytes, header = compress_text(
            text,
            backend,
            window_size=args.window,
            overlap=args.overlap,
            progress_callback=_make_progress_printer("Benchmark compress", args.quiet),
        )
        dt_c = max(time.perf_counter() - t_c, 1e-6)

        t_d = time.perf_counter()
        restored, _ = decompress_bytes(
            lzip_bytes,
            backend=backend,
            progress_callback=_make_progress_printer("Benchmark decompress", args.quiet),
        )
        dt_d = max(time.perf_counter() - t_d, 1e-6)
        assert restored == text, "Erreur : la décompression LLM ne correspond pas à l'original !"

        rows = [
            ("Brut (UTF-8)", raw_len, "OK"),
            ("Huffman (français)", len(huff_fr), "OK"),
            ("Huffman (dynamique)", len(huff_dyn), "OK"),
            ("gzip (-9)", len(gz_bytes), "OK"),
            ("lzma (-9)", len(xz_bytes), "OK"),
            (f"LLM-Zipper ({args.model})", len(lzip_bytes), f"OK (hdr {header.header_size} o)"),
        ]
        print(f"\n{'Méthode':<38} | {'Octets':>8} | {'Ratio':>8} | {'Gain':>8} | Vérif.")
        print("-" * 82)
        for label, size, status in rows:
            ratio = (size / raw_len) if raw_len > 0 else 1.0
            gain = (1.0 - ratio) * 100.0
            print(f"{label:<38} | {size:>8} | {ratio:>7.3f}x | {gain:>7.1f}% | {status}")
        print(
            f"\nVitesse LLM : compression {header.num_tokens / dt_c:.1f} tok/s ({dt_c:.2f} s) | "
            f"décompression {header.num_tokens / dt_d:.1f} tok/s ({dt_d:.2f} s)"
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
