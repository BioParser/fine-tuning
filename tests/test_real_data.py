"""Checks on the real client files. pytest skips them if BIOPARSER_ETS_DIR is not set.

BIOPARSER_ETS_DIR=fine_tuning_data/ets_tsv uv run pytest tests/test_real_data.py -s
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import pytest

from bioparser_ft.postprocess import infer_taxon_rank
from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.schema import MODEL_COLUMNS
from bioparser_ft.tsv import EtsTable, parse_model_tsv, read_ets_tsv, to_model_tsv

ETS_DIR = os.environ.get("BIOPARSER_ETS_DIR")
pytestmark = pytest.mark.skipif(not ETS_DIR, reason="set BIOPARSER_ETS_DIR to the client TSV folder")


@pytest.fixture(scope="module")
def tables() -> list[EtsTable]:
    assert ETS_DIR is not None
    paths = sorted(Path(ETS_DIR).glob("*.tsv"))
    assert paths, f"no .tsv files in {ETS_DIR}"
    return [read_ets_tsv(p) for p in paths]


def test_no_cell_breaks_the_model_dialect(tables: list[EtsTable]) -> None:
    for t in tables:
        for r in t.records:
            assert not any("\t" in v or "\n" in v or "\r" in v for v in r.values()), t.path.name


def test_taxon_rank_rule_agreement(tables: list[EtsTable]) -> None:
    agree = total = 0
    misses: Counter[tuple[str, str, str]] = Counter()
    for t in tables:
        for r in t.records:
            if not r["taxonRank"]:
                continue
            total += 1
            inferred = infer_taxon_rank(r["verbatimScientificName"])
            agree += inferred == r["taxonRank"]
            if inferred != r["taxonRank"]:
                misses[(r["verbatimScientificName"], r["taxonRank"], inferred)] += 1
    print(
        f"\ntaxonRank rule agreement {agree}/{total} = {agree / total:.3%}; top misses {misses.most_common(5)}"
    )
    assert agree / total > 0.995


def test_vocabularies_are_canonical(tables: list[EtsTable]) -> None:
    seen: dict[str, Counter[str]] = {
        c: Counter() for c in ("taxonRank", "sex", "lifeStage", "statisticalMethod")
    }
    for t in tables:
        for r in t.records:
            for c in seen:
                seen[c][r[c]] += 1
    print("\n" + "\n".join(f"{c}: {dict(v)}" for c, v in seen.items()))
    assert set(seen["taxonRank"]) <= {"", "Genus", "Species", "Subspecies"}
    assert set(seen["sex"]) <= {"", "Male", "Female", "Mixed", "Unknown"}


def test_link_pdfs_never_picks_a_wrong_paper(tmp_path: Path) -> None:
    """A synthetic PDF file of each real paper links to that paper, or goes to a person for review.

    Random title words never give a match. The text has no accents, like the text that
    pypdf extracts after norm().
    """
    pytest.importorskip("pypdf")
    pytest.importorskip("httpx")
    import random
    import unicodedata

    from conftest import FILLER, make_pdf

    from bioparser_ft.fetch.citations import group_papers
    from bioparser_ft.fetch.link import Target, decide

    def pdf(text: str) -> bytes:
        # Remove the accents. Other characters that make_pdf cannot write become spaces, as in real text.
        folded = unicodedata.normalize("NFKD", text)
        kept = (c if c.isascii() and c not in "()\\" else " " for c in folded if not unicodedata.combining(c))
        return make_pdf("".join(kept))

    assert ETS_DIR is not None
    papers = group_papers(Path(ETS_DIR))
    targets = [Target(p, p.doi, [p.title], False) for p in papers]
    path = tmp_path / "x.pdf"
    actions: Counter[str] = Counter()
    for p in papers:
        path.write_bytes(pdf(f"{p.title}. {p.first_author} et al. {p.year or ''}. {FILLER}"))
        d = decide(path, targets)
        assert d.action in ("move", "review"), p.key
        if d.action == "move":
            assert d.target is not None and d.target.paper.key == p.key
        actions[d.action] += 1
    assert actions["move"] >= 0.95 * len(papers)
    rng = random.Random(1)
    words = sorted({w for p in papers for w in p.title.split() if w.isalpha()})
    for _ in range(100):
        path.write_bytes(pdf(" ".join(rng.sample(words, 12)) + FILLER))
        assert decide(path, targets).action == "review"


def test_every_file_reads_and_round_trips(tables: list[EtsTable]) -> None:
    total = 0
    for t in tables:
        expected = [{c: r[c] for c in MODEL_COLUMNS} for r in t.records]
        parsed = parse_model_tsv(to_model_tsv(t.records))
        assert parsed.header_ok and parsed.malformed_rows == 0, t.path.name
        assert parsed.records == expected, t.path.name
        # The output format of the model. Without the curator columns, some rows of a file are equal:
        # the parser (and build_dataset) keep each record one time.
        seen: set[tuple[str, ...]] = set()
        unique = []
        for r in expected:
            if tuple(r.values()) not in seen:
                seen.add(tuple(r.values()))
                unique.append(r)
        keyed = parse_model_text(to_model_text(t.records))
        assert keyed.malformed_rows == 0 and keyed.records == unique, t.path.name
        total += len(t.records)
    print(f"\n{len(tables)} files, {total} records round-trip losslessly")
