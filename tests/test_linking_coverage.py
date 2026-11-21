from __future__ import annotations

import zipfile
from pathlib import Path

from conftest import (
    paper_a_markdown,
    paper_a_mineru_markdown,
    paper_a_rows,
    paper_b_rows,
    write_ets,
)

from bioparser_ft.coverage import label_coverage, numbers_in, row_support
from bioparser_ft.linking import MarkdownSource, discover_markdown, link, paper_key
from bioparser_ft.markdown import clean_markdown
from bioparser_ft.schema import ETS_COLUMNS
from bioparser_ft.tsv import normalize_record


def test_paper_key_normalisation() -> None:
    assert paper_key("ETS_López‐Aguirre et al., 2023") == paper_key("López-Aguirre et al.,  2023")
    assert paper_key("ETS_Abi-Said, M.R. and El Haddad, E., 2023") == "abi-said, m.r. and el haddad, e., 2023"


def test_discover_markdown_layouts(parsed_dir: Path) -> None:
    extracted = parsed_dir / "Extracted, 2024"
    extracted.mkdir()
    (extracted / "markdown.md").write_text("x", encoding="utf-8")  # unzipped MinerU folder
    sources, warnings = discover_markdown(parsed_dir)
    assert {"doe and roe, 2020", "smith, 2021", "mislinked, 2022", "extracted, 2024"} <= set(sources)
    assert sources["doe and roe, 2020"].member == "markdown.md"
    assert "Cave X" in sources["doe and roe, 2020"].read_text()
    assert not warnings


def test_zip_member_size_cap(tmp_path: Path) -> None:
    z = tmp_path / "big.zip"
    with zipfile.ZipFile(z, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("markdown.md", "0" * 10_000)
    try:
        MarkdownSource(z, "markdown.md").read_text(max_bytes=1000)
    except ValueError:
        pass
    else:
        raise AssertionError("size cap not enforced")


def test_link_with_manifest(ets_dir: Path, parsed_dir: Path, manifest: Path) -> None:
    res = link(ets_dir, parsed_dir, manifest)
    pairs = {p.markdown.key: [t.name for t in p.tsv_paths] for p in res.pairs}
    assert pairs["doe and roe, 2020"] == ["ETS_Doe and Roe, 2020.tsv", "ETS_Doe and Roe, 2020 part 2.tsv"]
    assert [p.name for p in res.unmatched_tsv] == ["ETS_Nobody, 1999.tsv"]
    no_manifest = link(ets_dir, parsed_dir)
    assert "ETS_Doe and Roe, 2020 part 2.tsv" in {p.name for p in no_manifest.unmatched_tsv}
    assert no_manifest.suggestions["ETS_Doe and Roe, 2020 part 2.tsv"] == "Doe and Roe, 2020.zip"


def test_coverage_detects_wrong_pdf() -> None:
    records = [normalize_record(dict(zip(ETS_COLUMNS, r, strict=True))) for r in paper_a_rows()]
    good = label_coverage(paper_a_markdown(), records)
    assert good.value_ratio == 1.0 and good.name_ratio == 1.0
    bad = label_coverage("A paper about frogs: 12.7 and 3.3", records)
    assert bad.value_ratio == 0.0 and bad.missing_values


def test_mineru_4_2_zip(tmp_path: Path) -> None:
    """The members and the Markdown of a real MinerU 4.2.3 --format zip file give full coverage."""
    parsed = tmp_path / "parsed"
    parsed.mkdir()
    with zipfile.ZipFile(parsed / "Doe and Roe, 2020.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("images/page_0_chart_8.jpg", b"\xff\xd8")
        zf.writestr("images/page_0_table_7.jpg", b"\xff\xd8")
        zf.writestr("markdown.md", paper_a_mineru_markdown())
        zf.writestr("middle_json.json", '{"metadata": {"producer": {"name": "mineru", "version": "4.2.3"}}}')
        zf.writestr("structured_content.json", "{}")
    sources, warnings = discover_markdown(parsed)
    assert not warnings
    assert sources["doe and roe, 2020"].member == "markdown.md"
    text = clean_markdown(sources["doe and roe, 2020"].read_text())
    assert "![" not in text and "$\\mathsf{CV}" in text  # the image link goes, the LaTeX stays
    records = [normalize_record(dict(zip(ETS_COLUMNS, r, strict=True))) for r in paper_a_rows()]
    cov = label_coverage(text, records)
    assert (cov.value_ratio, cov.name_ratio) == (1.0, 1.0)


def test_numbers_in() -> None:
    assert numbers_in("n = 3, FA 37.40 mm, 1,5 g, 1,234 kg") >= {"37.4", "1.5", "1234"}
    assert "3" not in numbers_in("n = 3")  # small integers carry no signal


def test_numbers_in_ignores_long_digit_runs() -> None:
    assert numbers_in("ID " + "1" * 5000 + ", FA 37.40 mm") == {"37.4"}


def test_suggestions_need_the_same_author_and_year(tmp_path: Path) -> None:
    tsv, parsed = tmp_path / "ets_tsv", tmp_path / "parsed"
    tsv.mkdir()
    parsed.mkdir()
    for name in ("Chen et al., 2023", "Doe et al., 2021"):
        write_ets(tsv / f"ETS_{name}.tsv", paper_b_rows())
    for name in ("Benda et al., 2023", "Doe et al., 2022"):
        (parsed / f"{name}.md").write_text("x", encoding="utf-8")
    assert link(tsv, parsed).suggestions == {}  # Not "Chen" -> "Benda", not 2021 -> 2022


def test_row_support() -> None:
    text = numbers_in("FA 37.42 ± 0.83 mm (36.5–39.1), n = 12")
    assert row_support({"verbatimTraitValue": "37.42", "dispersion": "0.83"}, text) == "all"
    assert row_support({"verbatimTraitValue": "37.42", "dispersion": "0.91"}, text) == "some"
    assert row_support({"measurementValue_min": "12.5", "measurementValue_max": "14.1"}, text) == "none"
    assert row_support({"verbatimTraitValue": "brown", "individualCount": "12"}, text) == "unchecked"
