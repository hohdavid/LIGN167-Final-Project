"""Checksummed text blocks pasted back by raters (format made by makeBlock in common.js).

Format::

    AMBIG-RATINGS v1
    key: value
    ...
    crc32: 1a2b3c4d      <- CRC-32 of all previous lines joined with "\\n" (UTF-8)

Chat and e-mail apps sometimes alter pasted text (Windows line endings,
trailing spaces, "smart" curly quotes in a name). :func:`parse_block` first
checks the text as pasted and then retries with those alterations undone, and
reports which variant matched.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field


def crc32hex(s: str) -> str:
    return format(zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF, "08x")


def make_block(header: str, fields: list[tuple[str, str]]) -> str:
    body = "\n".join([header] + [f"{k}: {v}" for k, v in fields])
    return f"{body}\ncrc32: {crc32hex(body)}"


@dataclass
class Block:
    header: str
    fields: dict[str, str]
    checksum_ok: bool
    checksum_note: str
    problems: list[str] = field(default_factory=list)


_SMART = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})


def _variants(lines: list[str]):
    yield "as pasted", lines
    stripped = [ln.rstrip() for ln in lines]
    yield "trailing spaces removed", stripped
    yield "smart quotes straightened", [ln.translate(_SMART) for ln in stripped]


def find_blocks(text: str, header_prefix: str) -> list[str]:
    """Split a text that may contain several blocks (and chat noise) into block texts."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    starts = [m.start() for m in re.finditer(rf"^{re.escape(header_prefix)}", text, flags=re.M)]
    out = []
    for i, s in enumerate(starts):
        chunk = text[s: starts[i + 1] if i + 1 < len(starts) else len(text)]
        m = re.search(r"^crc32:\s*[0-9a-fA-F]{8}\s*$", chunk, flags=re.M)
        out.append(chunk[: m.end()] if m else chunk)
    return out


def parse_block(text: str) -> Block:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n").split("\n")
    crc_idx = next((i for i, ln in enumerate(lines) if ln.strip().startswith("crc32:")), None)
    header = lines[0].strip()
    if crc_idx is None:
        body_lines, claimed = lines, None
    else:
        body_lines, claimed = lines[:crc_idx], lines[crc_idx].split(":", 1)[1].strip().lower()
    ok, note = False, "no crc32 line"
    if claimed is not None:
        note = "checksum mismatch"
        for name, variant in _variants(body_lines):
            if crc32hex("\n".join(variant)) == claimed:
                ok, note, body_lines = True, name, variant
                break
    fields: dict[str, str] = {}
    problems = []
    for ln in body_lines[1:]:
        if not ln.strip():
            continue
        if ":" not in ln:
            problems.append(f"unparseable line: {ln[:40]!r}")
            continue
        k, v = ln.split(":", 1)
        fields[k.strip()] = v.strip()
    return Block(header=header, fields=fields, checksum_ok=ok, checksum_note=note, problems=problems)
