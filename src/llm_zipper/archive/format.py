"""Format binaire ultra-compact .lzip (v1) pour llm-zipper."""

from __future__ import annotations

from dataclasses import dataclass
import struct

MAGIC = b"LZ"
FORMAT_VERSION = 1

FLAG_CUSTOM_MODEL = 0x10
FLAG_CUSTOM_WINDOW = 0x20
FLAG_CHECKSUM = 0x40
FLAG_CRLF = 0x80

KNOWN_MODELS: dict[int, str] = {
    0: "mock",
    1: "asi/gpt-fr-cased-small",
    2: "Qwen/Qwen2.5-0.5B",
    3: "HuggingFaceTB/SmolLM2-135M",
    4: "Qwen/Qwen2.5-1.5B",
}
MODEL_TO_CODE: dict[str, int] = {name: code for code, name in KNOWN_MODELS.items()}


@dataclass(frozen=True)
class LzipHeader:
    """Métadonnées extraites de l'en-tête d'une archive .lzip."""

    version: int
    model_id: str
    num_tokens: int
    window_size: int | None
    overlap: int | None
    crc32: int | None
    header_size: int
    crlf: bool = False


def encode_varint(value: int) -> bytes:
    """Encode un entier positif ou nul en ULEB128."""
    if value < 0:
        raise ValueError(f"Un varint doit être >= 0 (reçu {value}).")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def decode_varint(data: bytes | bytearray | memoryview, offset: int) -> tuple[int, int]:
    """Décode un entier ULEB128 à partir de `offset` et renvoie (valeur, nouvel_offset)."""
    result = 0
    shift = 0
    length = len(data)
    while offset < length:
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if (byte & 0x80) == 0:
            return result, offset
        shift += 7
        if shift > 63:
            raise ValueError("Varint corrompu (dépassement 64 bits).")
    raise ValueError("Fin de données inattendue lors de la lecture d'un varint.")


def pack_lzip(
    model_id: str,
    num_tokens: int,
    payload: bytes,
    *,
    window_size: int | None = None,
    overlap: int | None = None,
    crc32: int | None = None,
    crlf: bool = False,
) -> bytes:
    """Construit une archive binaire .lzip v1 aussi compacte que possible."""
    if not model_id:
        raise ValueError("model_id ne peut pas être vide.")
    if num_tokens < 0:
        raise ValueError("num_tokens doit être >= 0.")

    flags_ver = FORMAT_VERSION
    if crlf:
        flags_ver |= FLAG_CRLF
    buf = bytearray(MAGIC)
    buf.append(0)  # placeholder pour flags_ver

    model_code = MODEL_TO_CODE.get(model_id)
    if model_code is not None:
        buf.append(model_code)
    else:
        flags_ver |= FLAG_CUSTOM_MODEL
        model_bytes = model_id.encode("utf-8")
        buf.extend(encode_varint(len(model_bytes)))
        buf.extend(model_bytes)

    buf.extend(encode_varint(num_tokens))

    if window_size is not None or overlap is not None:
        if window_size is None or overlap is None:
            raise ValueError("window_size et overlap doivent être fournis ensemble.")
        if window_size < 2 or not (0 <= overlap < window_size):
            raise ValueError(
                f"Paramètres de fenêtre invalides : window={window_size}, overlap={overlap}."
            )
        flags_ver |= FLAG_CUSTOM_WINDOW
        buf.extend(encode_varint(window_size))
        buf.extend(encode_varint(overlap))

    if crc32 is not None:
        flags_ver |= FLAG_CHECKSUM
        buf.extend(struct.pack(">I", crc32 & 0xFFFFFFFF))

    buf[2] = flags_ver
    buf.extend(payload)
    return bytes(buf)


def unpack_lzip(data: bytes) -> tuple[LzipHeader, bytes]:
    """Lit et valide l'en-tête d'une archive .lzip v1 et renvoie (header, payload)."""
    if len(data) < 5 or data[:2] != MAGIC:
        raise ValueError("Fichier invalide : signature .lzip ('LZ') absente.")

    flags_ver = data[2]
    version = flags_ver & 0x0F
    if version != FORMAT_VERSION:
        raise ValueError(f"Version .lzip non supportée : {version}.")
    crlf = bool(flags_ver & FLAG_CRLF)

    offset = 3
    if flags_ver & FLAG_CUSTOM_MODEL:
        model_len, offset = decode_varint(data, offset)
        if offset + model_len > len(data):
            raise ValueError("Archive .lzip tronquée dans l'identifiant du modèle.")
        model_id = data[offset : offset + model_len].decode("utf-8")
        offset += model_len
    else:
        if offset >= len(data):
            raise ValueError("Archive .lzip tronquée (code modèle manquant).")
        model_code = data[offset]
        offset += 1
        if model_code not in KNOWN_MODELS:
            raise ValueError(f"Code modèle inconnu dans .lzip : {model_code}.")
        model_id = KNOWN_MODELS[model_code]

    num_tokens, offset = decode_varint(data, offset)

    window_size: int | None = None
    overlap: int | None = None
    if flags_ver & FLAG_CUSTOM_WINDOW:
        window_size, offset = decode_varint(data, offset)
        overlap, offset = decode_varint(data, offset)
        if window_size < 2 or not (0 <= overlap < window_size):
            raise ValueError(
                f"Fenêtre invalide dans l'archive : window={window_size}, overlap={overlap}."
            )

    crc32: int | None = None
    if flags_ver & FLAG_CHECKSUM:
        if offset + 4 > len(data):
            raise ValueError("Archive .lzip tronquée dans le CRC32.")
        (crc32,) = struct.unpack(">I", data[offset : offset + 4])
        offset += 4

    header = LzipHeader(
        version=version,
        model_id=model_id,
        num_tokens=num_tokens,
        window_size=window_size,
        overlap=overlap,
        crc32=crc32,
        header_size=offset,
        crlf=crlf,
    )
    return header, data[offset:]
