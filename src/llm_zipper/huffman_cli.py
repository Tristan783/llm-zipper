"""Programme CLI autonome pour la compression de texte français par Huffman."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from llm_zipper.coder.huffman import (
    ESCAPE_SYMBOL,
    compress_huffman_file,
    decompress_huffman_file,
    get_french_code_table,
    inspect_huffman,
    verify_huffman_file,
)


def _format_symbol(sym: str) -> str:
    if sym == ESCAPE_SYMBOL:
        return "<ESCAPE>"
    if sym == " ":
        return "' ' (espace)"
    if sym == "\n":
        return "\\n (retour)"
    if sym == "\t":
        return "\\t (tab)"
    return repr(sym)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="huffman-zipper",
        description="Compression sans perte par codage de Huffman (table française ou dynamique).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compress", help="Compresse un fichier texte UTF-8 en .huff")
    p_comp.add_argument("input", type=Path, help="Fichier texte d'entrée")
    p_comp.add_argument("-o", "--output", type=Path, help="Fichier de sortie (.huff)")
    p_comp.add_argument(
        "--mode",
        choices=("french", "dynamic"),
        default="french",
        help="french (table française statique) ou dynamic (table adaptée au fichier)",
    )
    p_comp.add_argument(
        "--checksum",
        action="store_true",
        help="Ajoute un CRC32 (4 octets) pour vérifier l'intégrité",
    )

    p_dec = sub.add_parser("decompress", help="Décompresse un fichier .huff en texte UTF-8")
    p_dec.add_argument("input", type=Path, help="Archive .huff d'entrée")
    p_dec.add_argument("-o", "--output", type=Path, help="Fichier texte restauré")

    p_ins = sub.add_parser("inspect", help="Affiche les métadonnées d'un fichier .huff")
    p_ins.add_argument("input", type=Path, help="Archive .huff à inspecter")

    p_ver = sub.add_parser(
        "verify",
        help="Vérifie qu'une archive .huff se décompresse exactement vers l'original",
    )
    p_ver.add_argument("compressed", type=Path, help="Archive .huff compressée")
    p_ver.add_argument("original", type=Path, help="Fichier texte original de référence")

    p_tbl = sub.add_parser(
        "table",
        help="Affiche les caractères français triés par fréquence et leur code binaire",
    )
    p_tbl.add_argument("--top", type=int, default=30, help="Nombre de lignes à afficher")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "compress":
        out_path = args.output or args.input.with_suffix(args.input.suffix + ".huff")
        raw_size = args.input.stat().st_size
        meta = compress_huffman_file(
            args.input,
            out_path,
            mode=args.mode,
            include_checksum=args.checksum,
        )
        comp_size = meta["total_size"]
        ratio = (comp_size / raw_size) if raw_size > 0 else 1.0
        gain = (1.0 - ratio) * 100.0
        print(
            f"Compressé ({meta['mode']}) : {args.input} -> {out_path} | "
            f"{raw_size} -> {comp_size} octets (en-tête {meta['header_size']} o, "
            f"ratio {ratio:.3f}x, gain {gain:.1f}%)"
        )
        return 0

    if args.command == "decompress":
        if args.output is not None:
            out_path = args.output
        elif args.input.suffix == ".huff":
            out_path = args.input.with_suffix("")
        else:
            out_path = args.input.with_suffix(".txt")
        meta = decompress_huffman_file(args.input, out_path)
        print(
            f"Décompressé ({meta['mode']}) : {args.input} -> {out_path} "
            f"({out_path.stat().st_size} octets)"
        )
        return 0

    if args.command == "inspect":
        meta = inspect_huffman(args.input.read_bytes())
        print(
            f"Archive .huff v{meta['version']} | mode={meta['mode']} | "
            f"symboles={meta['count']} | en-tête={meta['header_size']} o | "
            f"taille={meta['total_size']} o | crc32={meta['crc32']}"
        )
        return 0

    if args.command == "verify":
        res = verify_huffman_file(args.compressed, args.original)
        orig_sz = res["original_size"]
        comp_sz = res["compressed_size"]
        ratio = (comp_sz / orig_sz) if orig_sz > 0 else 1.0
        gain = (1.0 - ratio) * 100.0
        if res["ok"]:
            print(
                f"OK — Décompression Huffman ({res['mode']}) identique octet pour octet\n"
                f"  Taille  : {orig_sz} -> {comp_sz} octets "
                f"(ratio {ratio:.3f}x, gain {gain:.1f}%)\n"
                f"  SHA-256 : {res['sha256_original']}"
            )
            return 0
        print(
            f"ERREUR — Le fichier décompressé diffère de l'original "
            f"(1er écart octet {res['first_diff_byte']})\n"
            f"  SHA-256 original : {res['sha256_original']}\n"
            f"  SHA-256 restauré : {res['sha256_restored']}"
        )
        return 1

    if args.command == "table":
        rows = get_french_code_table()[: max(1, args.top)]
        print(f"{'Rang':>4} | {'Caractère':<16} | {'Fréq (%)':>8} | {'Long.':>5} | Code binaire")
        print("-" * 62)
        for idx, (sym, freq, bits) in enumerate(rows, start=1):
            print(f"{idx:>4} | {_format_symbol(sym):<16} | {freq:>8.3f} | {len(bits):>5} | {bits}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
