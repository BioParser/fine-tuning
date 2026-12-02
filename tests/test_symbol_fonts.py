"""The repair of the Advent symbol fonts before the parse (symbol_fonts.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pypdf")

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from bioparser_ft.symbol_fonts import (
    DROP,
    ENCODINGS,
    REPLACEMENT,
    cmap,
    decide,
    glyph_text,
    main,
    parse_to_unicode,
    repair_pdf,
)


def test_the_rules_of_a_glyph() -> None:
    assert decide("AdvP4C4E74", "C6", None) == "\u00b1"  # A row of the table
    assert decide("AdvP4C4E74", "onequarter", "\u00bc") == "="
    assert decide("AdvP4C4E46", "C18", None) == DROP  # A row with None: the glyph goes
    assert decide("AdvP4C4E59", "C19", None) == "\u00b4"  # An accent: the spacing accent for MinerU
    assert decide("AdvP4C4E74", "A", "A") == REPLACEMENT  # A known symbol font: an unknown glyph
    assert decide("AdvP497E2", "A", "A") is None  # A known text font keeps its text
    assert decide("AdvOTabc", "A", "A") is None  # Another Advent font keeps its text
    assert decide("AdvOTabc", "C7", None) == REPLACEMENT  # A glyph without text
    assert decide("Helvetica", "C6", None) is None  # Not an Advent font
    assert decide("Advent-Pro", "six", "6") is None  # "Adv" and a small letter: not the typesetter


def test_the_glyph_names_of_the_encodings() -> None:
    win, standard, mac = (
        ENCODINGS[n] for n in ("/WinAnsiEncoding", "/StandardEncoding", "/MacRomanEncoding")
    )
    assert (len(win), len(standard), len(mac)) == (218, 149, 222)
    assert (win[44], win[0xB1], win[0xBC], win[0xFE], win[0x80]) == (
        "comma",
        "plusminus",
        "onequarter",
        "thorn",
        "Euro",
    )
    assert (standard[39], standard[0xA8], standard[0xB1], standard[0xE3]) == (
        "quoteright",
        "currency",
        "endash",
        "ordfeminine",
    )
    assert (mac[0xA1], mac[0xB1], mac[0xDB], mac[0xFF]) == ("degree", "plusminus", "currency", "caron")
    assert 0x81 not in win and 0xB0 not in standard  # Codes without a glyph


def test_glyph_text() -> None:
    assert glyph_text("onequarter") == "\u00bc" and glyph_text("comma") == ","
    assert (
        glyph_text("uni00B1") == "\u00b1"
        and glyph_text("uni00660066") == "ff"
        and glyph_text("u1F600") == "\U0001f600"
    )
    assert glyph_text("C6") is None


def test_parse_to_unicode_and_cmap() -> None:
    data = b"""2 beginbfchar
<01> <00B1>
<02><003D>
endbfchar
2 beginbfrange
<41> <43> <0061>
<10> <11> [<2212> <0066 0069>]
endbfrange"""
    mapping = parse_to_unicode(data)
    assert mapping == {1: "\u00b1", 2: "=", 0x41: "a", 0x42: "b", 0x43: "c", 0x10: "\u2212", 0x11: "fi"}
    assert parse_to_unicode(cmap(mapping)) == mapping
    assert parse_to_unicode(b"1 beginbfchar <0102> <0041> endbfchar") is None  # Two-byte codes
    assert b"<05> <0000>" in cmap({5: DROP})


def _font(base: str, differences: list[object]) -> DictionaryObject:
    encoding = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Encoding"),
            NameObject("/Differences"): ArrayObject(
                NumberObject(d) if isinstance(d, int) else NameObject(f"/{d}") for d in differences
            ),
        }
    )
    return DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject(f"/ABCDEF+{base}"),
            NameObject("/FirstChar"): NumberObject(1),
            NameObject("/LastChar"): NumberObject(70),
            NameObject("/Encoding"): encoding,
        }
    )


def _stream(writer: PdfWriter, data: bytes, **entries: object) -> object:
    stream = DecodedStreamObject()
    stream.set_data(data)
    for key, value in entries.items():
        stream[NameObject(f"/{key}")] = value  # type: ignore[assignment, unused-ignore]
    return writer._add_object(stream)


def _pdf(path: Path, base: str, text: bytes, *, in_form: bool = False) -> Path:
    """A one-page PDF that draws "0.5" with Helvetica, then `text` with the font `base` (an Advent
    font: the codes 1, 2 and 3 are the glyphs C6, onequarter and A)."""
    writer = PdfWriter()
    page = writer.add_blank_page(200, 200)
    helvetica = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font = writer._add_object(_font(base, [1, "C6", "onequarter", "A"]))
    fonts = DictionaryObject({NameObject("/F1"): font, NameObject("/F2"): writer._add_object(helvetica)})
    draw = b"BT /F2 12 Tf 10 10 Td (0.5) Tj /F1 12 Tf (" + text + b") Tj ET"
    if in_form:  # The text is in a form XObject with its own resources
        form = _stream(
            writer,
            draw,
            Type=NameObject("/XObject"),
            Subtype=NameObject("/Form"),
            BBox=ArrayObject([NumberObject(0), NumberObject(0), NumberObject(200), NumberObject(200)]),
            Resources=DictionaryObject({NameObject("/Font"): fonts}),
        )
        resources = DictionaryObject({NameObject("/XObject"): DictionaryObject({NameObject("/Fm1"): form})})
        draw = b"q /Fm1 Do Q"
    else:
        resources = DictionaryObject({NameObject("/Font"): fonts})
    page[NameObject("/Resources")] = resources
    page[NameObject("/Contents")] = _stream(writer, draw)
    with path.open("wb") as fh:
        writer.write(fh)
    return path


@pytest.mark.parametrize("in_form", [False, True])
def test_repair_pdf_gives_the_drawn_characters(tmp_path: Path, in_form: bool) -> None:
    source = _pdf(tmp_path / "a.pdf", "AdvP4C4E74", b"\\001\\002\\003", in_form=in_form)
    result = repair_pdf(source, tmp_path / "out" / "a.pdf")
    assert result.fonts == 1 and result.drawn == 3 and not result.error
    assert result.changes == {
        ("AdvP4C4E74", "C6", None, "\u00b1"): 1,
        ("AdvP4C4E74", "onequarter", "\u00bc", "="): 1,
        ("AdvP4C4E74", "A", "A", REPLACEMENT): 1,
    }
    assert PdfReader(tmp_path / "out" / "a.pdf").pages[0].extract_text() == "0.5\u00b1=\ufffd"


def test_a_pdf_without_a_drawn_change_is_a_byte_copy(tmp_path: Path) -> None:
    for name, base, text in (("text.pdf", "AdvP497E2", b"\\003"), ("undrawn.pdf", "AdvP4C4E74", b"")):
        source = _pdf(tmp_path / name, base, text)
        result = repair_pdf(source, tmp_path / "out" / name)
        assert result.drawn == 0 and not result.error
        assert (tmp_path / "out" / name).read_bytes() == source.read_bytes()


def test_a_damaged_pdf_is_a_byte_copy_with_the_reason(tmp_path: Path) -> None:
    source = tmp_path / "bad.pdf"
    source.write_bytes(b"%PDF-1.4\nnot a PDF")
    result = repair_pdf(source, tmp_path / "out" / "bad.pdf")
    assert result.error and result.drawn == 0
    assert (tmp_path / "out" / "bad.pdf").read_bytes() == source.read_bytes()


def test_the_command_copies_all_pdfs_and_reports_the_repairs(tmp_path: Path) -> None:
    pdfs = tmp_path / "pdfs"
    pdfs.mkdir()
    _pdf(pdfs / "001.pdf", "AdvP4C4E74", b"\\001")
    _pdf(pdfs / "002.pdf", "Helvetica", b"\\001")
    report = tmp_path / "report.json"
    main([str(pdfs), str(tmp_path / "out"), "--report", str(report)])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["001.pdf", "002.pdf"]
    assert json.loads(report.read_text(encoding="utf-8")) == {
        "001.pdf": {
            "fonts": 1,
            "drawn": 1,
            "error": "",
            "changes": [{"font": "AdvP4C4E74", "glyph": "C6", "before": None, "after": "\u00b1", "count": 1}],
        }
    }


def test_the_repair_does_not_overwrite_the_pdfs(tmp_path: Path) -> None:
    from bioparser_ft.symbol_fonts import main, repair_pdf

    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 the client file")
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(tmp_path)])  # The same folder: an error before any copy
    with pytest.raises(SystemExit):
        main([str(tmp_path), str(tmp_path / ".." / tmp_path.name)])  # Also by another path
    with pytest.raises(ValueError):
        repair_pdf(pdf, pdf)
    assert pdf.read_bytes() == b"%PDF-1.4 the client file"
