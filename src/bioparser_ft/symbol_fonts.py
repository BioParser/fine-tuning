"""Repair the symbol fonts of the Advent 3B2 typesetter in a PDF, before the parse.

The Advent 3B2 typesetter (later Arbortext Advanced Print Publisher; many Elsevier journals) embeds
fonts with generated names: "Adv" and a capital letter (AdvP4C4E74, AdvPSSym, AdvPi1). In its small
symbol fonts, the glyph name and the ToUnicode map of a code agree with each other, but the drawn
glyph is a different character. For example, in AdvP4C4E74 the glyph "onequarter" draws "=",
"thorn" draws "+" and "C6" draws "±", and in AdvPS44A44B the glyph "e" draws "–". A PDF reader
(pdfium in MinerU, pdfminer, pypdf) follows the map, so the parsed text has "a ¼ 0.05" for
"a = 0.05" and "10.0e13.1" for the range "10.0–13.1".

repair_pdf gives each Advent font with a wrong glyph a new ToUnicode map, and MinerU then parses
the repaired copy (scripts/parse_pdfs.sh). The table (ADVENT_GLYPHS) and the rules (decide) are
those of the BioParser parser (pull request 399, commit fb3cf6c), so the text of the training data
agrees with the text in production. Only the accents differ (see ADVENT_GLYPHS):

1. A glyph in the table gets the character of the table. An accent gets the spacing accent that
   MinerU joins with its letter (see ADVENT_GLYPHS). The value None removes the glyph (DROP), for
   example the large brackets of a formula.
2. A glyph without a character (no map entry and no known glyph name) gets U+FFFD.
3. A known text font (TEXT_FONTS) keeps its characters. In a known symbol font (SYMBOL_FONTS), a
   glyph that is not in the table gets U+FFFD: the drawn symbol is not known, and a wrong
   character is worse than a mark.
4. The other Advent fonts keep their characters.

Only simple fonts (one byte for each code) change. pypdf comes from the "fetch" dependency group
(a default group).

    uv run bioparser-repair-fonts fine_tuning_data/pdfs /tmp/repaired --report repair.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import zlib
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

ADVENT_NAME = re.compile(r"Adv[A-Z]")
REPLACEMENT = "\ufffd"
DROP = "\x00"  # The map value of a removed glyph, as in the PR

# (font base name, glyph name) -> the drawn character; None = remove the glyph (rule 1).
# The accents differ from the PR. The typesetter draws an accent before its letter. MinerU 4.2.3
# joins a spacing accent (´ ` ¨ ^ ˜ ˇ ˙ ¸) with the letter that it overlaps (native.py,
# _merge_overlapping_spacing_diacritics), so the map gives the spacing accent, and the text is
# "Yaoundé". A combining mark (the PR: U+0301) goes on the letter before it ("Yaound" + U+0301 +
# "e"), and a removed accent changes the word ("Correa"; MinerU writes "Corrêa" without the repair).
ADVENT_GLYPHS: dict[tuple[str, str], str | None] = {
    ("AdvP7DA6", "numbersign"): "\u2264",
    ("AdvP7DA6", "comma"): "<",
    ("AdvP7DA6", "period"): ">",
    ("AdvP7DA6", "two"): "\u2212",
    ("AdvP7DA6", "question"): "\u00b7",
    ("AdvP3D3256", "six"): "\u00b1",
    ("AdvP3D3256", "hyphen"): "\u201d",
    ("AdvPi1", "six"): "\u00d7",
    ("AdvP4072C", "six"): "\u00b0",
    ("AdvP44E6F4", "u"): "\u00b0",
    ("AdvP4C9F3E", "plusminus"): "\u00b1",
    ("AdvP697C", "plus"): "+",
    ("AdvP697C", "m"): "\u00b5",
    ("AdvP697C", "b"): "\u03b2",
    ("AdvP697C", "C211"): "\u00a9",
    ("AdvP7DB7", "comma"): "\u223c",
    ("AdvP7DB7", "exclam"): "\u221a",
    ("AdvP40798", "asciitilde"): "=",
    ("AdvP40798", "braceleft"): "\u2212",
    ("AdvP40798", "z"): "+",
    ("AdvP40798", "quotedbl"): "\u00b6",
    ("AdvP40798", "bar"): "\u00d7",
    ("AdvP7CAC", "R"): "\u2192",
    ("AdvT377", "C223"): "\u00a9",
    ("AdvP3F206A", "period"): "\u2609",
    ("AdvP41461E", "currency"): "\u2297",
    ("AdvP403A40", "currency"): "\u2297",
    ("AdvP3EAA99", "a"): "\u03b1",
    ("AdvP3EAA99", "b"): "\u03b2",
    ("AdvP3EAA99", "c"): "\u03b3",
    ("AdvP3EAA99", "d"): "\u03b4",
    ("AdvP3EAA99", "m"): "\u00b5",
    ("AdvP3EAA99", "n"): "\u03bd",
    ("AdvP3EAA99", "x"): "\u03c7",
    ("AdvP43B38B", "m"): "\u00b5",
    ("AdvP43B38B", "p"): "\u03c0",
    ("AdvP43A417", "a"): "\u03b1",
    ("AdvP43A417", "b"): "\u03b2",
    ("AdvP43A417", "m"): "\u00b5",
    ("AdvP43A417", "n"): "\u03bd",
    ("AdvP4C4E74", "p"): "\u221a",
    ("AdvP4C4E74", "onequarter"): "=",
    ("AdvP4C4E74", "thorn"): "+",
    ("AdvP4C4E74", "eth"): "(",
    ("AdvP4C4E74", "Thorn"): ")",
    ("AdvP4C4E74", "zero"): "\u2032",
    ("AdvP4C4E74", "C6"): "\u00b1",
    ("AdvP4C4E74", "y"): "\u2020",
    ("AdvP4C4E74", "C0"): "\u2212",
    ("AdvP4C4E74", "C2"): "\u00d7",
    ("AdvP4C4E74", "C3"): "*",
    ("AdvP4C4E74", "C14"): "\u00b0",
    ("AdvP4C4E74", "C15"): "\u2022",
    ("AdvP4C4E74", "C24"): "\u223c",
    ("AdvP4C4E74", "j"): "|",
    ("AdvP4C4E46", "C0"): "(",
    ("AdvP4C4E46", "C1"): ")",
    ("AdvP4C4E46", "q"): "\u221a",
    ("AdvP4C4E46", "P"): "\u2211",
    ("AdvP4C4E46", "ffi"): None,
    ("AdvP4C4E46", "C18"): None,
    ("AdvP4C4E46", "C19"): None,
    ("AdvP0005", "ampersand"): "\u2022",
    ("AdvP4C4E51", "equal"): "/",
    ("AdvP4C4E51", "greater"): ">",
    ("AdvP4C4E51", "less"): "<",
    ("AdvP4C4E51", "colon"): ".",
    ("AdvP4C4E59", "percent"): "%",
    ("AdvP4C4E59", "asterisk"): "*",
    ("AdvP4C4E59", "underscore"): "\u02d9",  # The PR: U+0307 (a combining mark)
    ("AdvP4C4E59", "C19"): "\u00b4",  # "Cort´es" -> "Cortés"; the PR: U+0301
    ("AdvP4C4E59", "Euro"): "\u00a8",  # "L¨onnberg" -> "Lönnberg"; the PR: None
    ("AdvP4C4E59", "asciicircum"): "^",  # "Corr^ea" -> "Corrêa"; the PR: None
    ("AdvP4C4E59", "asciitilde"): "\u02dc",  # "Pi˜neiro" -> "Piñeiro"; the PR: None
    ("AdvP4C4E59", "C18"): "`",  # "chiropt`eres" -> "chiroptères"; the PR: None
    ("AdvP4C4E59", "C20"): "\u02c7",  # "Kryˇstufek" -> "Kryštufek"; the PR: None
    ("AdvP7CA8", "N"): "\u00b7",
    ("AdvPi3", "numbersign"): "\u00a9",
    ("AdvTT4ff65459", "asterisk"): "\u2709",
    ("AdvPS44A44B", "e"): "\u2013",
    ("AdvPSSym", "C211"): "\u00a9",
    ("AdvPSSym", "ordfeminine"): "\u00a9",
    ("AdvCORRESAST", "arrowdblup"): "*",
    ("AdvPS3FDD77", "w"): "\u223c",
    ("AdvPS3F4C13", "a"): "\u03b1",
    ("AdvPS3F4C13", "D"): "\u0394",
    ("AdvPS3F4C13", "m"): "\u03bc",
    ("AdvPS3F4C13", "s"): "\u03c3",
    ("AdvPSMPi6", "d"): "\u2022",
    ("AdvPS480274", "plus"): "\u2605",
    ("AdvPS480274", "B"): "\u25cb",
    ("AdvP80516", "V"): "\u00ae",
    ("AdvTT9f665322", "multiply"): "\u00d7",
    ("AdvPSMP13", "b"): "\u03b2",
    ("AdvPSMP13", "C"): "\u0393",
    ("AdvPSMP13", "l"): "\u03bc",
    ("AdvP7DED", "two"): "\u2212",
    ("AdvP7DED", "five"): "=",
    ("AdvOT310e2d14", "degree"): "\u00b0",
    ("AdvSPSASORT", "C223"): "\u00b8",  # "Karatas¸" -> "Karataş"; the PR: None
}

# Small Advent fonts that hold text: they keep their characters (rule 3)
TEXT_FONTS = frozenset(
    {
        "AdvP4041BD",
        "AdvP497E2",
        "AdvP497E3",
        "AdvTimes",
        "AdvPSHN-MI",
        "AdvOT45bf69de.BI",
        "AdvTT3978f921.BI",
        "AdvOTd72d62f3.BI",
        "AdvP403A40",
        "AdvP41461E",
    }
)

# Advent fonts that hold only symbols: a glyph that is not in the table gets U+FFFD (rule 3)
SYMBOL_FONTS = frozenset(
    {
        "AdvP7DA6",
        "AdvP3D3256",
        "AdvPi1",
        "AdvP4072C",
        "AdvP44E6F4",
        "AdvP4C9F3E",
        "AdvP697C",
        "AdvP7DB7",
        "AdvP40798",
        "AdvP7CAC",
        "AdvT377",
        "AdvP3F206A",
        "AdvP3EAA99",
        "AdvP43B38B",
        "AdvP43A417",
        "AdvP4C4E74",
        "AdvP4C4E46",
        "AdvP0005",
        "AdvP4C4E51",
        "AdvP4C4E59",
        "AdvP7CA8",
        "AdvPi3",
        "AdvTT4ff65459",
        "AdvPS44A44B",
        "AdvPSSym",
        "AdvCORRESAST",
        "AdvPS3FDD77",
        "AdvPS3F4C13",
        "AdvPSMPi6",
        "AdvPS480274",
        "AdvP80516",
        "AdvTT9f665322",
        "AdvPSMP13",
        "AdvP7DED",
        "AdvOT310e2d14",
        "AdvSPSASORT",
    }
)

# The glyph names of the named encodings (PDF 2.0, Annex D). "-" is a code without a glyph.
_ASCII = (  # noqa: SIM905 (compact name lists)
    "space exclam quotedbl numbersign dollar percent ampersand quotesingle parenleft parenright "
    "asterisk plus comma hyphen period slash zero one two three four five six seven eight nine colon "
    "semicolon less equal greater question at A B C D E F G H I J K L M N O P Q R S T U V W X Y Z "
    "bracketleft backslash bracketright asciicircum underscore grave a b c d e f g h i j k l m n o p q "
    "r s t u v w x y z braceleft bar braceright asciitilde"
).split()  # Codes 32 to 126
_WIN_80 = (  # noqa: SIM905
    "Euro - quotesinglbase florin quotedblbase ellipsis dagger daggerdbl circumflex perthousand Scaron "
    "guilsinglleft OE - Zcaron - - quoteleft quoteright quotedblleft quotedblright bullet endash emdash "
    "tilde trademark scaron guilsinglright oe - zcaron Ydieresis"
).split()  # Codes 128 to 159
_LATIN_A0 = (  # noqa: SIM905
    "space exclamdown cent sterling currency yen brokenbar section dieresis copyright ordfeminine "
    "guillemotleft logicalnot hyphen registered macron degree plusminus twosuperior threesuperior acute "
    "mu paragraph periodcentered cedilla onesuperior ordmasculine guillemotright onequarter onehalf "
    "threequarters questiondown Agrave Aacute Acircumflex Atilde Adieresis Aring AE Ccedilla Egrave "
    "Eacute Ecircumflex Edieresis Igrave Iacute Icircumflex Idieresis Eth Ntilde Ograve Oacute "
    "Ocircumflex Otilde Odieresis multiply Oslash Ugrave Uacute Ucircumflex Udieresis Yacute Thorn "
    "germandbls agrave aacute acircumflex atilde adieresis aring ae ccedilla egrave eacute ecircumflex "
    "edieresis igrave iacute icircumflex idieresis eth ntilde ograve oacute ocircumflex otilde "
    "odieresis divide oslash ugrave uacute ucircumflex udieresis yacute thorn ydieresis"
).split()  # Codes 160 to 255 (WinAnsiEncoding)
_STANDARD_A1 = (  # noqa: SIM905
    "exclamdown cent sterling fraction yen florin section currency quotesingle quotedblleft "
    "guillemotleft guilsinglleft guilsinglright fi fl - endash dagger daggerdbl periodcentered - "
    "paragraph bullet quotesinglbase quotedblbase quotedblright guillemotright ellipsis perthousand - "
    "questiondown - grave acute circumflex tilde macron breve dotaccent dieresis - ring cedilla - "
    "hungarumlaut ogonek caron emdash - - - - - - - - - - - - - - - - AE - ordfeminine - - - - "
    "Lslash Oslash OE ordmasculine - - - - - ae - - - dotlessi - - lslash oslash oe germandbls - - - -"
).split()  # Codes 161 to 255
_MAC_80 = (  # noqa: SIM905
    "Adieresis Aring Ccedilla Eacute Ntilde Odieresis Udieresis aacute agrave acircumflex adieresis "
    "atilde aring ccedilla eacute egrave ecircumflex edieresis iacute igrave icircumflex idieresis "
    "ntilde oacute ograve ocircumflex odieresis otilde uacute ugrave ucircumflex udieresis dagger "
    "degree cent sterling section bullet paragraph germandbls registered copyright trademark acute "
    "dieresis notequal AE Oslash infinity plusminus lessequal greaterequal yen mu partialdiff "
    "summation product pi integral ordfeminine ordmasculine Omega ae oslash questiondown exclamdown "
    "logicalnot radical florin approxequal Delta guillemotleft guillemotright ellipsis space Agrave "
    "Atilde Otilde OE oe endash emdash quotedblleft quotedblright quoteleft quoteright divide lozenge "
    "ydieresis Ydieresis fraction currency guilsinglleft guilsinglright fi fl daggerdbl "
    "periodcentered quotesinglbase quotedblbase perthousand Acircumflex Ecircumflex Aacute Edieresis "
    "Egrave Iacute Icircumflex Idieresis Igrave Oacute Ocircumflex - Ograve Uacute Ucircumflex Ugrave "
    "dotlessi circumflex tilde macron breve dotaccent ring cedilla hungarumlaut ogonek caron"
).split()  # Codes 128 to 255


def _table(start_names: Mapping[int, list[str]]) -> dict[int, str]:
    return {
        start + i: name for start, names in start_names.items() for i, name in enumerate(names) if name != "-"
    }


ENCODINGS: dict[str, dict[int, str]] = {
    "/WinAnsiEncoding": _table({32: _ASCII, 128: _WIN_80, 160: _LATIN_A0}),
    "/StandardEncoding": {
        **_table({32: _ASCII, 161: _STANDARD_A1}),
        39: "quoteright",
        96: "quoteleft",
    },
    "/MacRomanEncoding": _table({32: _ASCII, 128: _MAC_80}),
}


def decide(base: str, glyph: str, claimed: str | None) -> str | None:
    """The text of a glyph of the font `base` after the repair (rules 1 to 4 of the module).

    `claimed` is the text of the PDF (the ToUnicode map, or the character of the glyph name), or
    None if the PDF gives no text. The result is the text to write, or None to keep the claimed
    text.
    """
    if not ADVENT_NAME.match(base):
        return None
    if (base, glyph) in ADVENT_GLYPHS:
        drawn = ADVENT_GLYPHS[base, glyph]
        return DROP if drawn is None else drawn
    if claimed is None:
        return REPLACEMENT
    if base in TEXT_FONTS:
        return None
    if base in SYMBOL_FONTS:
        return REPLACEMENT
    return None


def base_name(font: Mapping[str, Any]) -> str:
    """The font name without the subset prefix ("ABCDEF+AdvP4C4E74" -> "AdvP4C4E74")."""
    return str(font.get("/BaseFont", "")).lstrip("/").split("+")[-1].strip("'")


MAX_STREAM_BYTES = 16 * 1024 * 1024
MAX_FORM_DEPTH = 8
_MAX_FILTER_CHAIN = 4
_MAX_CONTENT_ARRAY = 256


def _has_nonempty_decode_parms(parms: Any) -> bool:
    parms = _value(parms)
    if parms is None:
        return False
    if isinstance(parms, (list, tuple)):
        return any(_has_nonempty_decode_parms(p) for p in parms)
    if isinstance(parms, Mapping):
        return bool(parms)
    return True


def _flate_decompress_bounded(raw: bytes | bytearray, max_bytes: int) -> bytes | None:
    try:
        decomp = zlib.decompressobj()
        out = decomp.decompress(raw, max_bytes + 1)
        if len(out) > max_bytes or decomp.unconsumed_tail:
            return None
        tail = decomp.flush(max_bytes + 1 - len(out))
        if len(out) + len(tail) > max_bytes or decomp.unconsumed_tail:
            return None
        return out + tail
    except zlib.error:
        return None


def _safe_stream_data(stream: Any, max_bytes: int = MAX_STREAM_BYTES) -> bytes | None:
    """Safely extract PDF stream bytes with a decompression size cap (fail-closed on unsupported filters)."""
    stream = _value(stream)
    if stream is None:
        return None
    raw = getattr(stream, "_data", None)
    if not isinstance(raw, (bytes, bytearray)):
        return None
    filt = _value(stream.get("/Filter")) if hasattr(stream, "get") else None
    if filt is None:
        return bytes(raw) if len(raw) <= max_bytes else None
    filters = [_value(f) for f in filt] if isinstance(filt, (list, tuple)) else [filt]
    if not filters or len(filters) > _MAX_FILTER_CHAIN:
        return None
    parms = _value(stream.get("/DecodeParms")) if hasattr(stream, "get") else None
    if _has_nonempty_decode_parms(parms):
        return None
    buf: bytes | bytearray = raw
    for f in filters:
        if str(f) in ("/FlateDecode", "/Fl"):
            decompressed = _flate_decompress_bounded(buf, max_bytes)
            if decompressed is None:
                return None
            buf = decompressed
        else:
            return None
    return bytes(buf)


def _iter_cmap_blocks(data: bytes, start_marker: bytes, end_marker: bytes) -> Iterator[bytes]:
    """Yield slices between start_marker and end_marker in linear O(N) time."""
    pos = 0
    while True:
        start = data.find(start_marker, pos)
        if start < 0:
            return
        body_start = start + len(start_marker)
        end = data.find(end_marker, body_start)
        if end < 0:
            return
        yield data[body_start:end]
        pos = end + len(end_marker)


def _type1_encoding(font: Mapping[str, Any]) -> dict[int, str] | None:
    """The built-in encoding of an embedded Type 1 font program (FontFile), if it has one."""
    descriptor = _value(font.get("/FontDescriptor"))
    program = _value(descriptor.get("/FontFile")) if descriptor is not None else None
    if program is None:
        return None
    raw_data = _safe_stream_data(program)
    if raw_data is None:
        return None
    length1 = int(_value(program.get("/Length1", 0)))
    data = raw_data[: length1 if length1 > 0 else None]
    if b"/Encoding StandardEncoding" in data:
        return dict(ENCODINGS["/StandardEncoding"])
    names = {int(c): n.decode("latin-1") for c, n in re.findall(rb"dup\s+(\d+)\s*/(\S+)\s+put", data)}
    return names or None


def glyph_names(font: Mapping[str, Any]) -> dict[int, str]:
    """The glyph name of each code of a simple font: the /Differences of its encoding over the base
    encoding (/BaseEncoding, else the built-in encoding of a Type 1 program, else WinAnsiEncoding for
    a TrueType font and StandardEncoding for the others)."""
    from pypdf.generic import DictionaryObject, NameObject

    default = (
        _type1_encoding(font)
        or ENCODINGS["/WinAnsiEncoding" if font.get("/Subtype") == "/TrueType" else "/StandardEncoding"]
    )
    encoding = _value(font.get("/Encoding"))
    if isinstance(encoding, NameObject):
        return dict(ENCODINGS.get(str(encoding), default))
    if not isinstance(encoding, DictionaryObject):
        return dict(default)
    names = dict(ENCODINGS.get(str(_value(encoding.get("/BaseEncoding", ""))), default))
    code = 0
    for item in _value(encoding.get("/Differences", [])):
        item = _value(item)
        if isinstance(item, NameObject):
            names[code] = str(item)[1:]
            code += 1
        else:
            code = int(item)
    return names


def _value(obj: Any) -> Any:
    """The direct object of a PDF value (pypdf gives indirect references as they are)."""
    return obj.get_object() if hasattr(obj, "get_object") else obj


def _hex(token: bytes) -> bytes:
    cleaned = re.sub(rb"\s", b"", token).decode("ascii", errors="ignore")
    if not cleaned:
        return b""
    if len(cleaned) % 2:
        cleaned = "0" + cleaned
    try:
        return bytes.fromhex(cleaned)
    except ValueError:
        return b""


def _utf16(token: bytes) -> str:
    return _hex(token).decode("utf-16-be", errors="replace")


def _code(token: bytes) -> int:
    raw = _hex(token)
    return int.from_bytes(raw, "big") if raw else 0


def parse_to_unicode(data: bytes) -> dict[int, str] | None:
    """The map of a ToUnicode CMap: code -> text. None if a code has more than one byte."""
    out: dict[int, str] = {}
    hex_token = rb"<([0-9A-Fa-f\s]*)>"
    for block in _iter_cmap_blocks(data, b"beginbfchar", b"endbfchar"):
        values = re.findall(hex_token, block)
        for source, target in zip(values[::2], values[1::2], strict=False):
            out[_code(source)] = _utf16(target)
    for block in _iter_cmap_blocks(data, b"beginbfrange", b"endbfrange"):
        tokens = re.findall(rb"<[0-9A-Fa-f\s]*>|\[|\]", block)
        i = 0
        while i + 2 < len(tokens):
            low, high = _code(tokens[i][1:-1]), _code(tokens[i + 1][1:-1])
            if tokens[i + 2] == b"[":
                try:
                    end = tokens.index(b"]", i + 3)
                except ValueError:
                    break
                for k, target in enumerate(tokens[i + 3 : end]):
                    out[low + k] = _utf16(target[1:-1])
                i = end + 1
            else:
                first = _hex(tokens[i + 2][1:-1])
                if not first:
                    i += 3
                    continue
                for k in range(high - low + 1):
                    last = first[-1] + k
                    if last > 0xFF:
                        break
                    out[low + k] = (first[:-1] + bytes([last])).decode("utf-16-be", errors="replace")
                i += 3
    return None if any(code > 0xFF for code in out) else out


def glyph_text(glyph: str) -> str | None:
    """The character of a glyph name (the Adobe glyph list, "uniXXXX" and "uXXXX[XX]")."""
    from pypdf._codecs import adobe_glyphs

    if text := adobe_glyphs.get("/" + glyph):
        return str(text)
    if m := re.fullmatch(r"uni((?:[0-9A-F]{4})+)", glyph):
        return "".join(chr(int(m.group(1)[i : i + 4], 16)) for i in range(0, len(m.group(1)), 4))
    if m := re.fullmatch(r"u([0-9A-F]{4,6})", glyph):
        return chr(int(m.group(1), 16))
    return None


def cmap(mapping: Mapping[int, str]) -> bytes:
    """A ToUnicode CMap for one-byte codes."""
    entries = sorted((code, text) for code, text in mapping.items() if text)
    lines = [
        "/CIDInit /ProcSet findresource begin",
        "12 dict begin",
        "begincmap",
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
        "/CMapName /Adobe-Identity-UCS def",
        "/CMapType 2 def",
        "1 begincodespacerange",
        "<00> <FF>",
        "endcodespacerange",
    ]
    for start in range(0, len(entries), 100):
        chunk = entries[start : start + 100]
        lines.append(f"{len(chunk)} beginbfchar")
        lines += [f"<{code:02X}> <{text.encode('utf-16-be').hex().upper()}>" for code, text in chunk]
        lines.append("endbfchar")
    lines += ["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"]
    return ("\n".join(lines) + "\n").encode("ascii")


@dataclass
class FontFix:
    """The changed codes of one font: code -> (glyph name, text before, text after)."""

    base: str
    codes: dict[int, tuple[str, str | None, str]]
    mapping: dict[int, str]  # The new ToUnicode map


def font_fix(font: Mapping[str, Any]) -> FontFix | None:
    """The new ToUnicode map of an Advent font, or None if the font needs no change."""
    base = base_name(font)
    if not ADVENT_NAME.match(base) or font.get("/Subtype") not in ("/Type1", "/MMType1", "/TrueType"):
        return None
    names = glyph_names(font)
    first, last = int(_value(font.get("/FirstChar", 0))), int(_value(font.get("/LastChar", 255)))
    stream = _value(font.get("/ToUnicode"))
    old: dict[int, str] | None = {}
    if stream is not None and hasattr(stream, "get_data"):
        raw_cmap = _safe_stream_data(stream)
        if raw_cmap is None:
            return None
        old = parse_to_unicode(raw_cmap)
        if old is None:  # Codes of more than one byte: not a simple font map
            return None
    assert old is not None
    codes: dict[int, tuple[str, str | None, str]] = {}
    mapping = dict(old)
    for code, glyph in names.items():
        if not first <= code <= last:
            continue
        claimed = old.get(code) or glyph_text(glyph)
        new = decide(base, glyph, claimed)
        if claimed is not None and code not in mapping:
            mapping[code] = claimed  # A font without a map entry gets the text of its glyph name
        if new is not None and new != claimed:
            codes[code] = (glyph, claimed, new)
            mapping[code] = new
    return FontFix(base, codes, mapping) if codes else None


def _fonts(resources: Any, seen: set[int], depth: int = 0) -> Iterator[Any]:
    """The font objects of a resource dictionary and of its form XObjects."""
    resources = _value(resources)
    if resources is None or depth > MAX_FORM_DEPTH:
        return
    for ref in (_value(resources.get("/Font")) or {}).values():
        yield _value(ref)
    for ref in (_value(resources.get("/XObject")) or {}).values():
        xobject = _value(ref)
        if xobject is not None and xobject.get("/Subtype") == "/Form" and id(xobject) not in seen:
            seen.add(id(xobject))
            yield from _fonts(xobject.get("/Resources"), seen, depth + 1)


def _safe_content_bytes(content: Any, max_bytes: int = MAX_STREAM_BYTES) -> bytes | None:
    """Extract and bound one content stream or an array of content streams before ContentStream parses it."""
    content = _value(content)
    if content is None:
        return None
    if isinstance(content, (list, tuple)):
        if len(content) > _MAX_CONTENT_ARRAY:
            return None
        parts: list[bytes] = []
        total = 0
        for item in content:
            resolved = _value(item)
            if resolved is None:
                continue
            chunk = _safe_stream_data(resolved, max_bytes=max_bytes - total)
            if chunk is None:
                return None
            parts.append(chunk)
            total += len(chunk) + 1
            if total > max_bytes:
                return None
        return b"\n".join(parts)
    return _safe_stream_data(content, max_bytes=max_bytes)


def _drawn(
    pdf: Any, content: Any, resources: Any, fonts: Mapping[int, FontFix], counts: Counter[Any], depth: int = 0
) -> None:
    """Count the drawn codes of the fonts to fix in one content stream (and its form XObjects)."""
    from pypdf.generic import ContentStream, DecodedStreamObject

    resources = _value(resources)
    if (
        content is None or resources is None or depth > MAX_FORM_DEPTH
    ):  # A form that draws itself stops at depth 8
        return
    raw_content = _safe_content_bytes(content)
    if raw_content is None:
        return
    safe_stream = DecodedStreamObject()
    safe_stream.set_data(raw_content)
    font_refs = _value(resources.get("/Font")) or {}
    stack: list[int | None] = []
    current: int | None = None
    for operands, operator in ContentStream(safe_stream, pdf).operations:
        if operator == b"q":
            stack.append(current)
        elif operator == b"Q":
            current = stack.pop() if stack else current
        elif operator == b"Tf" and operands:
            ref = font_refs.get(operands[0])
            current = id(_value(ref)) if ref is not None else None
        elif operator in (b"Tj", b"'", b'"', b"TJ") and operands and current is not None and current in fonts:
            fix = fonts[current]
            for text in operands[-1] if operator == b"TJ" else [operands[-1]]:
                if isinstance(text, bytes):
                    data = bytes(text)
                elif isinstance(text, str):  # pypdf decodes some strings; original_bytes has the codes
                    data = getattr(text, "original_bytes", text.encode("latin-1", "replace"))
                else:  # A number of a TJ array (a position change)
                    continue
                for code in data:
                    if code in fix.codes:
                        counts[(fix.base, *fix.codes[code])] += 1
        elif operator == b"Do" and operands:
            ref = (_value(resources.get("/XObject")) or {}).get(operands[0])
            xobject = _value(ref)
            if xobject is not None and xobject.get("/Subtype") == "/Form":
                _drawn(pdf, xobject, xobject.get("/Resources") or resources, fonts, counts, depth + 1)


@dataclass
class Repair:
    """The result of repair_pdf for one PDF."""

    fonts: int = 0  # Advent fonts with a new ToUnicode map
    # (font, glyph, text before, text after) -> the number of drawn glyphs
    changes: Counter[tuple[str, str, str | None, str]] = field(default_factory=Counter)
    error: str = ""

    @property
    def drawn(self) -> int:
        return sum(self.changes.values())


def repair_pdf(source: Path, target: Path) -> Repair:
    """Write a copy of the PDF with new ToUnicode maps for the Advent fonts (see the module).

    If no drawn glyph changes, or if pypdf cannot read or write the PDF, the target is a byte copy
    of the source, and Repair.error gives the reason of a failure.
    """
    from pypdf import PdfWriter
    from pypdf.errors import PyPdfError
    from pypdf.generic import DecodedStreamObject, NameObject

    if target.resolve() == source.resolve():
        raise ValueError(f"{target}: the copy must not overwrite its source PDF")
    result = Repair()
    try:
        writer = PdfWriter(clone_from=str(source))
        seen: set[int] = set()
        checked_fonts: set[int] = set()
        fixes: dict[int, FontFix] = {}
        fonts: dict[int, Any] = {}
        for page in writer.pages:
            for font in _fonts(page.get("/Resources"), seen):
                fid = id(font)
                if fid in checked_fonts:
                    continue
                checked_fonts.add(fid)
                if (fix := font_fix(font)) is not None:
                    fixes[fid], fonts[fid] = fix, font
        if fixes:
            for page in writer.pages:
                _drawn(writer, page.get_contents(), page.get("/Resources"), fixes, result.changes)
        if result.drawn:
            for key, fix in fixes.items():
                stream = DecodedStreamObject()
                stream.set_data(cmap(fix.mapping))
                fonts[key][NameObject("/ToUnicode")] = writer._add_object(stream.flate_encode())
            result.fonts = len(fixes)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as fh:
                writer.write(fh)
            return result
    except (PyPdfError, OSError, ValueError, KeyError, IndexError, TypeError, zlib.error) as exc:
        # A damaged PDF: parse the original, as before the repair (never mask ImportError/AttributeError)
        log.warning("%s: no font repair (%s: %s)", source.name, type(exc).__name__, exc)
        result = Repair(error=f"{type(exc).__name__}: {exc}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Repair the Advent symbol fonts of PDFs before the parse.")
    ap.add_argument("pdf_dir", type=Path, help="the folder of the PDFs (not its subfolders)")
    ap.add_argument("out_dir", type=Path, help="the folder of the copies (repaired or not)")
    ap.add_argument("--report", type=Path, help="a JSON file with the changes of each PDF")
    args = ap.parse_args(argv)
    # The copies must not overwrite the PDFs: the source PDFs (the client files) stay as they are
    if args.out_dir.resolve() == args.pdf_dir.resolve():
        ap.error("out_dir must be another folder than pdf_dir: the PDFs must not be overwritten")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    report: dict[str, Any] = {}
    pdfs = sorted(p for p in args.pdf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    for pdf in pdfs:
        result = repair_pdf(pdf, args.out_dir / pdf.name)
        if result.drawn or result.error:
            report[pdf.name] = {
                "fonts": result.fonts,
                "drawn": result.drawn,
                "error": result.error,
                "changes": [
                    {"font": f, "glyph": g, "before": b, "after": a, "count": n}
                    for (f, g, b, a), n in result.changes.most_common()
                ],
            }
        if result.drawn:
            summary = ", ".join(f"{b!r}->{a!r} x{n}" for (_, _, b, a), n in result.changes.most_common(6))
            log.info("%s: %d glyphs repaired in %d fonts (%s)", pdf.name, result.drawn, result.fonts, summary)
    repaired = sum(1 for r in report.values() if r["drawn"])
    log.info("%d PDFs, %d repaired, %d not readable by pypdf", len(pdfs), repaired, len(report) - repaired)
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
