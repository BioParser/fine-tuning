"""The document model (document.py): blocks, sections, back matter and table grids.

The real-data test reads the parsed client files when BIOPARSER_PARSED_DIR is set:
BIOPARSER_PARSED_DIR=fine_tuning_data/parsed uv run pytest tests/test_document.py
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft import document
from bioparser_ft.document import (
    MAX_SPAN,
    STRUCTURED_MEMBER,
    Block,
    Cell,
    Table,
    build_document,
    build_grid,
    html_rows,
    load_document,
    pipe_rows,
    read_structured,
    table_grid,
)

HEADER_TABLE = (
    '<table><tr><td rowspan="2">Species</td><td colspan="2">Forearm (mm)</td></tr>'
    "<tr><td>Male</td><td>Female</td></tr>"
    "<tr><td>Myotis ater</td><td>40.1 ± 1.2</td><td>41.3<sup>a</sup></td></tr></table>"
)


def block(kind: str, content: str = "", **extra: Any) -> dict[str, Any]:
    return {"type": kind, "bbox": [0.1, 0.2, 0.9, 0.3], "content": content, **extra}


def structured(*pages: list[dict[str, Any]], mode: str = "txt") -> dict[str, Any]:
    return {
        "pages": [{"page_idx": str(i), "blocks": blocks} for i, blocks in enumerate(pages)],
        "extensions": {"mineru": {"tier": "standard", "parse_mode": mode}},
    }


def article() -> dict[str, Any]:
    return structured(
        [
            block("header", "Journal of Mammalogy 1(1)"),
            block("doc_title", "Bats of Somewhere", level=1),
            block("paragraph_title", "2. Materials and Methods", level=2),
            block("text", "Forearm length (FA) was measured with calipers."),
            block(
                "table",
                HEADER_TABLE,
                captions=[{"bbox": [0, 0, 1, 1], "content": "Table 1. Forearm length."}],
                footnotes=[{"bbox": [0, 0, 1, 1], "content": "a One specimen."}],
                image_source="images/page_1_table_1.jpg",
            ),
            block("page_number", "1"),
        ],
        [
            block(
                "table",
                "| Species | FA |\n| --- | --- |\n| Myotis ater | 42.0 |",
                continues_prev=True,
                captions=[],
                footnotes=[],
            ),
            block("paragraph_title", "References", level=2),
            block("ref_text", "Doe, J., 2020. Bats. J. Mammal. 1, 1-2."),
            block("ref_text", "Roe, R., 2019. Mice of"),
            block("ref_text", "Elsewhere. Zootaxa 1, 3-4.", continues_prev=True),
            block("text", "Appendix 1. Specimens examined."),
            block(
                "table",
                "<table><tr><td>Specimen</td><td>FA</td></tr><tr><td>ABC 1</td><td>39.9</td></tr></table>",
                captions=[],
                footnotes=[],
            ),
        ],
    )


def test_grid_expands_merged_cells() -> None:
    grid = build_grid(html_rows(HEADER_TABLE))
    assert [[c.text for c in row] for row in grid] == [
        ["Species", "Forearm (mm)", "Forearm (mm)"],
        ["Species", "Male", "Female"],
        ["Myotis ater", "40.1 ± 1.2", "41.3^a"],
    ]
    species = grid[0][0]
    assert grid[1][0] is species and (species.row, species.col, species.rowspan) == (0, 0, 2)
    assert grid[0][2] is grid[0][1] and grid[0][1].colspan == 2


def test_cells_yields_each_merged_cell_once() -> None:
    kind, grid = table_grid(HEADER_TABLE)
    table = Table("T1", Block(0, 1, "table", (), HEADER_TABLE), "", (), grid, kind)
    texts = [c.text for c in table.cells()]
    assert texts == ["Species", "Forearm (mm)", "Male", "Female", "Myotis ater", "40.1 ± 1.2", "41.3^a"]
    assert (table.n_rows, table.n_cols) == (3, 3)


def test_html_cell_text() -> None:
    rows = html_rows("<table><tr><td>10<sub>2</sub> &amp; 3<br>mm</td><td>x<sup>-3</sup>")
    assert rows == [[("10_2 & 3 mm", 1, 1), ("x^-3", 1, 1)]]  # A cell without its end tag ends at the end


def test_rowspan_below_the_last_row_is_cut() -> None:
    grid = build_grid([[("a", 5, 1), ("b", 1, 1)], [("c", 1, 1)]])
    assert [[c.text for c in row] for row in grid] == [["a", "b"], ["a", "c"]]
    assert grid[0][0].rowspan == 2


def test_short_rows_get_empty_cells() -> None:
    grid = build_grid([[("a", 1, 1), ("b", 1, 1), ("c", 1, 1)], [("d", 1, 1)]])
    assert [[c.text for c in row] for row in grid] == [["a", "b", "c"], ["d", "", ""]]
    assert grid[1][2] == Cell("", 1, 2)


def test_pipe_rows() -> None:
    text = "|  | PC1 | PC2 |\n| --- | :---: | ---: |\n| GLS | 0.75 | a \\| b |\n"
    assert pipe_rows(text) == [
        [("", 1, 1), ("PC1", 1, 1), ("PC2", 1, 1)],
        [("GLS", 1, 1), ("0.75", 1, 1), ("a | b", 1, 1)],
    ]


def test_pipe_cells_get_the_inline_rules_of_html_cells() -> None:
    rows = pipe_rows(
        "| a | b |\n| --- | --- |\n| 1.27±0.05<sup>B</sup> | 10<sub>2</sub> &amp; x<br>y <i>z</i> |"
    )
    assert rows[1] == [("1.27±0.05^B", 1, 1), ("10_2 & x y z", 1, 1)]


def test_table_kinds() -> None:
    assert table_grid("<TABLE><tr><td>1</td></tr></TABLE>")[0] == "html"
    assert table_grid("| a |\n| --- |")[0] == "pipe"
    assert table_grid("Table rendered as text") == ("text", [])


def test_hostile_spans_are_limited() -> None:
    html = '<table><tr><td rowspan="100000000" colspan="100000000">x</td></tr><tr><td>y</td></tr></table>'
    start = time.perf_counter()
    rows = html_rows(html)
    assert rows[0][0][1:] == (MAX_SPAN, MAX_SPAN)
    grid = build_grid(rows)
    assert len(grid) == 2 and len(grid[0]) == MAX_SPAN + 1
    assert time.perf_counter() - start < 5


def test_too_large_grid_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document, "MAX_GRID_CELLS", 100)
    build_grid([[("x", 1, 10)] for _ in range(10)])  # 100 cells
    with pytest.raises(ValueError, match="larger than"):
        build_grid([[("x", 1, 10)] for _ in range(11)])
    with pytest.raises(ValueError, match="larger than"):
        build_grid([[("x", 11, 10)], *[[] for _ in range(10)]])


def test_document_blocks_sections_and_pages() -> None:
    doc = build_document(article(), "001")
    assert (doc.key, doc.title, doc.pages, doc.parse_mode) == ("001", "Bats of Somewhere", 2, "txt")
    text = next(b for b in doc.blocks if b.type == "text")
    assert (text.page, text.section, text.back_matter) == (1, "2. Materials and Methods", False)
    assert [b.index for b in doc.blocks] == list(range(len(doc.blocks)))
    assert doc.blocks[0].furniture and not text.furniture
    assert [b.type for b in doc.body()].count("ref_text") == 0


def test_document_back_matter_ends_at_an_appendix() -> None:
    doc = build_document(article(), "001")
    refs = [b for b in doc.blocks if b.type == "ref_text"]
    assert all(b.back_matter for b in refs)
    title = next(b for b in doc.blocks if b.text == "References")
    assert title.back_matter
    appendix = next(b for b in doc.blocks if b.text.startswith("Appendix"))
    assert not appendix.back_matter
    assert not doc.tables[-1].block.back_matter


def test_document_tables() -> None:
    doc = build_document(article(), "001")
    assert [t.id for t in doc.tables] == ["T1", "T2", "T3"]
    t1, t2, t3 = doc.tables
    assert (t1.kind, t1.caption, t1.footnotes, t1.image) == (
        "html",
        "Table 1. Forearm length.",
        ("a One specimen.",),
        "images/page_1_table_1.jpg",
    )
    assert t1.text_at(2, 1) == "40.1 ± 1.2" and t1.block.page == 1
    assert (t2.kind, t2.continues, t2.block.page) == ("pipe", "T1", 2)
    assert t2.text_at(1, 1) == "42.0"
    assert t3.continues is None
    assert doc.table("T3") is t3
    with pytest.raises(KeyError):
        doc.table("T9")


def test_document_references_join_continued_entries() -> None:
    doc = build_document(article(), "001")
    assert doc.references == [
        "Doe, J., 2020. Bats. J. Mammal. 1, 1-2.",
        "Roe, R., 2019. Mice of Elsewhere. Zootaxa 1, 3-4.",
    ]


def test_document_text_is_cleaned_as_the_model_input() -> None:
    doc = build_document(structured([block("text", "Mass $3 7 . 4 2 \\pm 0 . 8 3$ g​\r\n")]), "x")
    assert doc.blocks[0].text == "Mass $37.42 \\pm 0.83$ g"


def write_zip(path: Path, content: bytes | None) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("markdown.md", "# text")
        if content is not None:
            zf.writestr(STRUCTURED_MEMBER, content)
    return path


def test_load_document_from_zip(tmp_path: Path) -> None:
    path = write_zip(tmp_path / "014.zip", json.dumps(article()).encode())
    doc = load_document(path)
    assert doc.key == "014" and len(doc.tables) == 3
    assert load_document(path, key="other").key == "other"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "no readable"),
        (b"{not json", "not JSON"),
        (b'{"pages": 3}', "no page list"),
        (b"[]", "no page list"),
    ],
)
def test_bad_zip_content(tmp_path: Path, content: bytes | None, message: str) -> None:
    path = write_zip(tmp_path / "bad.zip", content)
    with pytest.raises(ValueError, match=message):
        read_structured(path)


def test_damaged_and_large_files(tmp_path: Path) -> None:
    damaged = tmp_path / "damaged.zip"
    damaged.write_bytes(b"PK\x03\x04 not a zip")
    with pytest.raises(ValueError, match="no readable"):
        read_structured(damaged)
    path = write_zip(tmp_path / "large.zip", json.dumps(article()).encode())
    with pytest.raises(ValueError, match="larger than"):
        read_structured(path, max_bytes=100)


PARSED_DIR = os.environ.get("BIOPARSER_PARSED_DIR")


@pytest.mark.skipif(not PARSED_DIR, reason="set BIOPARSER_PARSED_DIR to the folder of the parsed zip files")
def test_real_parsed_files() -> None:
    assert PARSED_DIR is not None
    paths = sorted(Path(PARSED_DIR).glob("*.zip"))
    assert paths
    tables = 0
    for path in paths:
        doc = load_document(path)
        assert doc.pages > 0 and doc.blocks, path.name
        for t in doc.tables:
            tables += 1
            assert all(len(row) == t.n_cols for row in t.grid), (path.name, t.id)
            assert t.continues is None or doc.table(t.continues).block.index < t.block.index
    assert tables > 0
