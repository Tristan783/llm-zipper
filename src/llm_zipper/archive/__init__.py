"""Lecture et écriture du format d'archive binaire compact .lzip."""

from llm_zipper.archive.format import (
    FLAG_CHECKSUM,
    FLAG_CRLF,
    FLAG_CUSTOM_MODEL,
    FLAG_CUSTOM_WINDOW,
    FORMAT_VERSION,
    KNOWN_MODELS,
    MAGIC,
    MODEL_TO_CODE,
    LzipHeader,
    decode_varint,
    encode_varint,
    pack_lzip,
    unpack_lzip,
)

__all__ = [
    "FLAG_CHECKSUM",
    "FLAG_CRLF",
    "FLAG_CUSTOM_MODEL",
    "FLAG_CUSTOM_WINDOW",
    "FORMAT_VERSION",
    "KNOWN_MODELS",
    "MAGIC",
    "MODEL_TO_CODE",
    "LzipHeader",
    "decode_varint",
    "encode_varint",
    "pack_lzip",
    "unpack_lzip",
]
