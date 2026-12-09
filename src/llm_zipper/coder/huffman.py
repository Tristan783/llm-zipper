"""Compression sans perte par codage de Huffman canonique (table française + mode dynamique)."""

from __future__ import annotations

from collections import Counter
import hashlib
import heapq
from pathlib import Path
import struct
from typing import Any
import zlib

from llm_zipper.archive.format import decode_varint, encode_varint
from llm_zipper.coder.arithmetic import _BitReader, _BitWriter

HUFF_MAGIC = b"HF"
HUFF_VERSION = 1
HUFF_FLAG_DYNAMIC = 0x10
HUFF_FLAG_CHECKSUM = 0x20
HUFF_FLAG_RESERVED = 0xC0

ESCAPE_SYMBOL = "<ESCAPE>"

# Fréquences statistiques représentatives des caractères en français (ordre décroissant)
FRENCH_CHAR_FREQUENCIES: dict[str, float] = {
    " ": 17.0,
    "e": 12.1,
    "a": 7.1,
    "s": 6.9,
    "i": 6.5,
    "n": 6.4,
    "t": 6.2,
    "r": 6.0,
    "u": 5.5,
    "l": 5.0,
    "o": 4.9,
    "d": 3.5,
    "c": 3.1,
    "p": 2.6,
    "m": 2.5,
    "é": 1.6,
    "v": 1.4,
    ",": 1.2,
    "q": 1.1,
    ".": 1.1,
    "f": 1.0,
    "b": 0.9,
    "'": 0.9,
    "g": 0.85,
    "\n": 0.8,
    "h": 0.75,
    "j": 0.55,
    "-": 0.5,
    "à": 0.48,
    "x": 0.4,
    "’": 0.4,
    "L": 0.35,
    "y": 0.3,
    "E": 0.3,
    "è": 0.28,
    "C": 0.25,
    ":": 0.25,
    "ê": 0.22,
    "P": 0.22,
    "M": 0.2,
    "S": 0.2,
    "A": 0.2,
    "D": 0.18,
    "I": 0.16,
    "z": 0.15,
    ";": 0.15,
    "(": 0.15,
    ")": 0.15,
    "N": 0.15,
    "T": 0.15,
    "U": 0.14,
    "R": 0.14,
    "!": 0.12,
    "?": 0.12,
    '"': 0.12,
    "B": 0.12,
    "J": 0.12,
    "ç": 0.1,
    "«": 0.1,
    "»": 0.1,
    "V": 0.1,
    "Q": 0.1,
    "O": 0.1,
    "F": 0.09,
    "w": 0.08,
    "/": 0.08,
    "G": 0.08,
    "0": 0.08,
    "1": 0.08,
    "H": 0.07,
    "k": 0.06,
    "É": 0.06,
    "2": 0.06,
    "ù": 0.05,
    "û": 0.05,
    "…": 0.05,
    "—": 0.05,
    "À": 0.05,
    "3": 0.05,
    "4": 0.05,
    "5": 0.05,
    ESCAPE_SYMBOL: 0.05,
    "î": 0.04,
    "ô": 0.04,
    "â": 0.04,
    "6": 0.04,
    "7": 0.04,
    "8": 0.04,
    "9": 0.04,
    "ï": 0.03,
    "œ": 0.03,
    "\t": 0.03,
    "È": 0.03,
    "ë": 0.02,
    "Ê": 0.02,
    "K": 0.02,
    "W": 0.02,
    "X": 0.02,
    "Y": 0.02,
    "Z": 0.02,
    "ü": 0.015,
    "Â": 0.015,
    "Ç": 0.015,
    "ä": 0.01,
    "Œ": 0.01,
}


def _symbol_sort_key(sym: Any) -> tuple[int, Any]:
    if sym == ESCAPE_SYMBOL:
        return (1, "")
    if isinstance(sym, int):
        return (0, sym)
    return (0, str(sym))


def _assign_canonical_codes(
    lengths: list[tuple[Any, int]],
) -> dict[Any, tuple[int, int]]:
    """Assigne des codes binaires canoniques à partir d'une liste (symbole, longueur)."""
    ordered = sorted(lengths, key=lambda item: (item[1], _symbol_sort_key(item[0])))
    codes: dict[Any, tuple[int, int]] = {}
    code = 0
    prev_len = 0
    for sym, bit_len in ordered:
        code <<= bit_len - prev_len
        codes[sym] = (code, bit_len)
        code += 1
        prev_len = bit_len
    return codes


def build_canonical_codes(weights: dict[Any, float]) -> dict[Any, tuple[int, int]]:
    """Construit une table de codes de Huffman canoniques déterministes."""
    if not weights:
        raise ValueError("La table des poids ne peut pas être vide.")
    if len(weights) == 1:
        only_sym = next(iter(weights))
        return {only_sym: (0, 1)}

    heap: list[tuple[float, int, Any]] = []
    counter = 0
    for sym in sorted(weights, key=_symbol_sort_key):
        heapq.heappush(heap, (float(weights[sym]), counter, sym))
        counter += 1

    while len(heap) > 1:
        w1, _, left = heapq.heappop(heap)
        w2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, counter, (left, right)))
        counter += 1

    root = heap[0][2]
    lengths: list[tuple[Any, int]] = []

    def _walk(node: Any, depth: int) -> None:
        if isinstance(node, tuple):
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)
        else:
            lengths.append((node, depth))

    _walk(root, 0)
    return _assign_canonical_codes(lengths)


FRENCH_CODES: dict[str, tuple[int, int]] = build_canonical_codes(FRENCH_CHAR_FREQUENCIES)


def _write_bits(writer: _BitWriter, value: int, bit_len: int) -> None:
    for shift in range(bit_len - 1, -1, -1):
        writer.write_bit((value >> shift) & 1)


def _read_bits(reader: _BitReader, bit_len: int) -> int:
    val = 0
    for _ in range(bit_len):
        val = (val << 1) | reader.read_bit()
    return val


def _build_decode_lookup(
    codes: dict[Any, tuple[int, int]],
) -> tuple[dict[tuple[int, int], Any], int]:
    lookup = {(bit_len, code): sym for sym, (code, bit_len) in codes.items()}
    max_len = max((bit_len for _, bit_len in codes.values()), default=0)
    return lookup, max_len


def _decode_one_symbol(
    reader: _BitReader,
    lookup: dict[tuple[int, int], Any],
    max_len: int,
) -> Any:
    code = 0
    for bit_len in range(1, max_len + 1):
        code = (code << 1) | reader.read_bit()
        sym = lookup.get((bit_len, code))
        if sym is not None:
            return sym
    raise ValueError("Flux Huffman corrompu : code binaire inconnu.")


def get_french_code_table() -> list[tuple[str, float, str]]:
    """Renvoie [(caractère, fréquence_%, code_binaire)] trié par fréquence décroissante."""
    rows: list[tuple[str, float, str]] = []
    for sym, freq in sorted(
        FRENCH_CHAR_FREQUENCIES.items(),
        key=lambda item: (-item[1], _symbol_sort_key(item[0])),
    ):
        code, bit_len = FRENCH_CODES[sym]
        rows.append((sym, freq, format(code, f"0{bit_len}b")))
    return rows


def compress_huffman(
    text: str,
    *,
    mode: str = "french",
    include_checksum: bool = False,
) -> bytes:
    """Compresse un texte UTF-8 en format binaire .huff (mode 'french' ou 'dynamic')."""
    if mode not in ("french", "dynamic"):
        raise ValueError(f"Mode Huffman inconnu : '{mode}' (attendu 'french' ou 'dynamic').")

    raw_utf8 = text.encode("utf-8")
    flags_ver = HUFF_VERSION
    if mode == "dynamic":
        flags_ver |= HUFF_FLAG_DYNAMIC
    if include_checksum:
        flags_ver |= HUFF_FLAG_CHECKSUM

    buf = bytearray(HUFF_MAGIC)
    buf.append(flags_ver)

    writer = _BitWriter()
    if mode == "french":
        buf.extend(encode_varint(len(text)))
        if include_checksum:
            buf.extend(struct.pack(">I", zlib.crc32(raw_utf8) & 0xFFFFFFFF))

        esc_code, esc_len = FRENCH_CODES[ESCAPE_SYMBOL]
        for ch in text:
            entry = FRENCH_CODES.get(ch)
            if entry is not None:
                _write_bits(writer, entry[0], entry[1])
            else:
                ch_bytes = ch.encode("utf-8")
                _write_bits(writer, esc_code, esc_len)
                _write_bits(writer, len(ch_bytes) - 1, 2)
                for byte_val in ch_bytes:
                    _write_bits(writer, byte_val, 8)
    else:
        buf.extend(encode_varint(len(raw_utf8)))
        if raw_utf8:
            counts = Counter(raw_utf8)
            codes = build_canonical_codes({b: float(c) for b, c in counts.items()})
            ordered = sorted(codes.items(), key=lambda item: (item[1][1], item[0]))
            buf.append(len(ordered) - 1)
            for byte_val, (_, bit_len) in ordered:
                buf.append(byte_val)
                buf.append(bit_len)
        if include_checksum:
            buf.extend(struct.pack(">I", zlib.crc32(raw_utf8) & 0xFFFFFFFF))
        if raw_utf8:
            for byte_val in raw_utf8:
                code, bit_len = codes[byte_val]
                _write_bits(writer, code, bit_len)

    buf.extend(writer.finish())
    return bytes(buf)


def _parse_huffman_header(data: bytes) -> tuple[dict[str, Any], dict[Any, tuple[int, int]] | None, int]:
    if len(data) < 4 or data[:2] != HUFF_MAGIC:
        raise ValueError("Fichier invalide : signature .huff ('HF') absente.")

    flags_ver = data[2]
    version = flags_ver & 0x0F
    if version != HUFF_VERSION:
        raise ValueError(f"Version .huff non supportée : {version}.")
    if flags_ver & HUFF_FLAG_RESERVED:
        raise ValueError("Drapeaux .huff réservés non supportés.")

    mode = "dynamic" if (flags_ver & HUFF_FLAG_DYNAMIC) else "french"
    has_checksum = bool(flags_ver & HUFF_FLAG_CHECKSUM)
    offset = 3
    count, offset = decode_varint(data, offset)

    codes: dict[Any, tuple[int, int]] | None = None
    if mode == "dynamic" and count > 0:
        if offset >= len(data):
            raise ValueError("Archive .huff tronquée (nombre de symboles manquant).")
        num_symbols = data[offset] + 1
        offset += 1
        if offset + 2 * num_symbols > len(data):
            raise ValueError("Archive .huff tronquée dans la table dynamique.")
        lengths: list[tuple[int, int]] = []
        for _ in range(num_symbols):
            sym_byte = data[offset]
            bit_len = data[offset + 1]
            if bit_len == 0:
                raise ValueError("Longueur de code nulle dans la table Huffman.")
            lengths.append((sym_byte, bit_len))
            offset += 2
        codes = _assign_canonical_codes(lengths)

    crc32: int | None = None
    if has_checksum:
        if offset + 4 > len(data):
            raise ValueError("Archive .huff tronquée dans le CRC32.")
        (crc32,) = struct.unpack(">I", data[offset : offset + 4])
        offset += 4

    meta = {
        "version": version,
        "mode": mode,
        "count": count,
        "crc32": crc32,
        "header_size": offset,
        "total_size": len(data),
    }
    return meta, codes, offset


def inspect_huffman(data: bytes) -> dict[str, Any]:
    """Lit les métadonnées d'une archive .huff sans la décompresser."""
    meta, _, _ = _parse_huffman_header(data)
    return meta


def decompress_huffman(data: bytes) -> str:
    """Décompresse une archive .huff vers son texte UTF-8 exact."""
    meta, dynamic_codes, offset = _parse_huffman_header(data)
    mode = meta["mode"]
    count = meta["count"]
    crc32 = meta["crc32"]

    if count == 0:
        text = ""
        if crc32 is not None and (zlib.crc32(b"") & 0xFFFFFFFF) != crc32:
            raise ValueError("Échec CRC32 sur archive .huff vide.")
        return text

    reader = _BitReader(memoryview(data)[offset:])
    if mode == "french":
        lookup, max_len = _build_decode_lookup(FRENCH_CODES)
        chars: list[str] = []
        for _ in range(count):
            sym = _decode_one_symbol(reader, lookup, max_len)
            if sym == ESCAPE_SYMBOL:
                utf8_len = _read_bits(reader, 2) + 1
                raw_ch = bytes(_read_bits(reader, 8) for _ in range(utf8_len))
                chars.append(raw_ch.decode("utf-8"))
            else:
                chars.append(sym)
        text = "".join(chars)
    else:
        assert dynamic_codes is not None
        lookup, max_len = _build_decode_lookup(dynamic_codes)
        raw_bytes = bytes(_decode_one_symbol(reader, lookup, max_len) for _ in range(count))
        text = raw_bytes.decode("utf-8")

    if crc32 is not None:
        actual_crc = zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF
        if actual_crc != crc32:
            raise ValueError(
                f"Échec CRC32 après décompression Huffman (attendu {crc32:#010x}, obtenu {actual_crc:#010x})."
            )
    return text


def compress_huffman_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: str = "french",
    include_checksum: bool = False,
) -> dict[str, Any]:
    """Compresse un fichier UTF-8 avec Huffman et renvoie les métadonnées."""
    text = Path(input_path).read_bytes().decode("utf-8")
    compressed = compress_huffman(text, mode=mode, include_checksum=include_checksum)
    Path(output_path).write_bytes(compressed)
    return inspect_huffman(compressed)


def decompress_huffman_file(
    input_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Décompresse un fichier .huff vers un fichier texte UTF-8."""
    data = Path(input_path).read_bytes()
    text = decompress_huffman(data)
    Path(output_path).write_bytes(text.encode("utf-8"))
    return inspect_huffman(data)


def verify_huffman_file(
    compressed_path: str | Path,
    original_path: str | Path,
) -> dict[str, Any]:
    """Vérifie qu'une archive .huff se décompresse exactement vers `original_path`."""
    comp_bytes = Path(compressed_path).read_bytes()
    orig_bytes = Path(original_path).read_bytes()

    meta = inspect_huffman(comp_bytes)
    restored_bytes = decompress_huffman(comp_bytes).encode("utf-8")

    ok = restored_bytes == orig_bytes
    first_diff: int | None = None
    if not ok:
        limit = min(len(orig_bytes), len(restored_bytes))
        first_diff = next(
            (i for i in range(limit) if orig_bytes[i] != restored_bytes[i]),
            limit,
        )

    return {
        "ok": ok,
        "mode": meta["mode"],
        "original_size": len(orig_bytes),
        "compressed_size": len(comp_bytes),
        "header_size": meta["header_size"],
        "sha256_original": hashlib.sha256(orig_bytes).hexdigest(),
        "sha256_restored": hashlib.sha256(restored_bytes).hexdigest(),
        "first_diff_byte": first_diff,
    }
