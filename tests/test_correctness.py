"""Regression tests for Section 2 (Production Quality & Correctness Bugs)."""

from __future__ import annotations

import json
import random
import threading
import zipfile
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from bioparser_ft.analysis import document_errors
from bioparser_ft.augment import (
    Article,
    Block,
    Genus,
    negative_variant,
    simulate,
    table_permute_variant,
    taxon_variant,
    value_variant,
)
from bioparser_ft.blocks import enrich_head, label_blocks, prune_cells
from bioparser_ft.build_dataset import _citation_key, build
from bioparser_ft.contextfields import _STATISTIC_SE, article_context_fields
from bioparser_ft.coverage import invented_numbers, numbers_in, row_support
from bioparser_ft.decision import DecisionState, add_decision_loss
from bioparser_ft.distributed import barrier
from bioparser_ft.document import _TableParser, build_document, inline_text
from bioparser_ft.ensemble import pool_specimen_items
from bioparser_ft.evaluate import _norm, aggregate, score_document
from bioparser_ft.infer import extract_main
from bioparser_ft.maptask import (
    chain_first,
    continued_mapping,
    normalize_model_json,
)
from bioparser_ft.rft import rft_main
from bioparser_ft.schema import NO_RECORDS, EnrichedHead, user_message
from bioparser_ft.selection import vote_context
from bioparser_ft.tables import GroupLine, TableMapping, TraitLine, clean_cell, parse_cell
from bioparser_ft.taxonnames import _name_key, name_pattern
from bioparser_ft.train import MODEL_REVISIONS, TrainConfig, read_profile
from bioparser_ft.traitnames import _is_value, table_trait_name
from bioparser_ft.validate import record_warnings
from bioparser_ft.verifier_reward import _taxon_grounded_in_block, score_block_full
from bioparser_ft.vllm_client import VllmServer


# ------------------------------------------------------------------ Critical #1: doc-header + augment
def test_doc_header_augment_transforms_enriched_head_consistently() -> None:
    b0 = "# Materials and Methods\nAdult Myotis ater specimens were measured in mm (mean ± SD; FA 42.50 mm)."
    b1 = "<table><tr><td>Species</td><td>FA</td></tr><tr><td>Myotis ater</td><td>42.50</td></tr></table>"
    head = enrich_head([b0, b1], 1, "# Study of Myotis ater", doc_header=True)
    assert isinstance(head, EnrichedHead)
    row = {
        "references": "Doe, 2020. Myotis ater study.",
        "verbatimScientificName": "Myotis ater",
        "taxonRank": "Species",
        "verbatimTraitName": "FA",
        "verbatimTraitUnit": "mm",
        "verbatimTraitValue": "42.50",
    }
    blk = Block("a1", 2, 2, b1, head, (row,))

    val_var = value_variant(blk, random.Random(42))
    assert isinstance(val_var, Block)
    assert isinstance(val_var.head, EnrichedHead)
    assert "42.50" not in val_var.head  # scaled consistently in enriched <context>
    assert val_var.rows[0]["verbatimTraitValue"] in val_var.head
    msg = user_message(val_var.text, part=2, parts=2, head=val_var.head)
    assert "<context>\n" in msg

    pool = {"Pipistrellus": Genus(("kuhlii",), frozenset({"forearm"}))}
    tax_var = taxon_variant(blk, pool, {"Myotis"}, random.Random(7))
    assert isinstance(tax_var, Block)
    assert isinstance(tax_var.head, EnrichedHead)
    assert "Myotis" not in tax_var.head and "Myotis ater" not in tax_var.head
    assert "Pipistrellus kuhlii" in tax_var.head

    # Negative variant strips <context> so earlier measurement sentences are not re-injected
    long_prose = (
        "Introductory background about cave habitats and sampling design in the northern mountains. " * 6
    )
    neg_blk = Block("a1", 2, 2, f"{long_prose}\n\n{b1}", head, (row,))
    neg_var = negative_variant(neg_blk)
    assert isinstance(neg_var, Block)
    assert "<context>" not in neg_var.head

    # simulate(..., doc_header=True) propagates enriched heads into variants
    md = b0 + "\n\n" + ("Background text describing fieldwork sites across the region. " * 20) + "\n\n" + b1
    lab = label_blocks(md, [row], block_chars=1_000)
    assert len(lab.blocks) >= 2
    art = Article("a1", md, (row,), lab)
    variants, _ = simulate([art], real_examples=2, factor=2.0, methods=("value",), salt="s", doc_header=True)
    assert variants and all(isinstance(v.block.head, EnrichedHead) for v in variants if v.block.part > 1)


def test_build_dataset_citation_key_and_ets_targets_requires_zip(tmp_path: Path) -> None:
    assert _citation_key([{"references": ""}, {"references": "Doe, 2020"}]) == "doe, 2020"

    tsv_dir = tmp_path / "tsv"
    md_dir = tmp_path / "parsed"
    tsv_dir.mkdir()
    md_dir.mkdir()
    (tsv_dir / "ETS_Doe, 2020.tsv").write_text(
        "references\tverbatimScientificName\tverbatimTraitName\tverbatimTraitValue\n"
        "Doe, 2020\tMyotis ater\tFA\t42.5\n",
        encoding="utf-8",
    )
    (md_dir / "Doe, 2020.md").write_text("Myotis ater FA 42.5 mm\n", encoding="utf-8")
    rep = build(tsv_dir, md_dir, tmp_path / "out", ets_targets=True)
    assert rep["counts"]["excluded"] == 1
    assert "zip required" in rep["excluded"]["doe, 2020"]


# ------------------------------------------------------------------ Critical #2: verifier & rft
def test_verifier_reward_rejects_prose_fences_garbage_and_hallucinated_species() -> None:
    block = "Myotis blythii measured near water: FA = 58.2 mm."
    gold_row = "ref=Doe, 2020\ttaxon=Myotis blythii\ttrait=FA\tunit=mm\tvalue=58.2"

    # Prose containing substring "no records" must be penalized; exact "No records" accepted
    prose_empty = score_block_full("Sure! There are no records in this section.", NO_RECORDS, block)
    assert prose_empty.format_pen == -1.0 and "bad_format" in prose_empty.error_tags
    valid_cap = score_block_full("No records", NO_RECORDS, block)
    assert valid_cap.format_pen == 0.0 and valid_cap.total == pytest.approx(1.0)

    # Code fence / prose / unknown key must be penalized
    fenced = score_block_full(
        f"Here are the records:\n```\n{gold_row}\tgarbage_key=foo\n```", gold_row, block
    )
    assert fenced.format_pen < 0.0 and "bad_format" in fenced.error_tags

    # "ater" must NOT match "water"; hallucinated "Myotis unicornis" must NOT pass via genus "Myotis"
    water_sp = "ref=Doe, 2020\ttaxon=Myotis ater\ttrait=FA\tunit=mm\tvalue=58.2"
    r_water = score_block_full(water_sp, gold_row, block)
    assert r_water.taxon_pen < 0.0 and "ungrounded_taxon" in r_water.error_tags

    unicorn = "ref=Doe, 2020\ttaxon=Myotis unicornis\ttrait=FA\tunit=mm\tvalue=58.2"
    r_uni = score_block_full(unicorn, gold_row, block)
    assert r_uni.taxon_pen < 0.0 and "ungrounded_taxon" in r_uni.error_tags


def test_rft_checks_article_overlap_sample_leakage_and_copies_val(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    msg = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "Myotis ater FA 40.1 mm"},
        {"role": "assistant", "content": "ref=D\ttaxon=Myotis ater\ttrait=FA\tvalue=40.1"},
    ]
    # Different block IDs (#1 vs #2) of the SAME article_id "a1" -> must abort!
    (ds / "train.jsonl").write_text(
        json.dumps({"id": "a1#1", "article_id": "a1", "messages": msg}) + "\n", encoding="utf-8"
    )
    (ds / "test.jsonl").write_text(
        json.dumps({"id": "a1#2", "article_id": "a1", "messages": msg}) + "\n", encoding="utf-8"
    )
    samples = tmp_path / "samples.jsonl"
    samples.write_text(
        json.dumps({"id": "a1#1", "outputs": [msg[-1]["content"]], "complete": [True]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="leakage"):
        rft_main(["--dataset-dir", str(ds), "--samples", str(samples), "--out-dir", str(tmp_path / "out1")])

    # Clean split, but samples file contains a test article block -> must abort!
    (ds / "test.jsonl").write_text(
        json.dumps({"id": "a2#1", "article_id": "a2", "messages": msg}) + "\n", encoding="utf-8"
    )
    (ds / "val.jsonl").write_text(
        json.dumps({"id": "a3#1", "article_id": "a3", "messages": msg}) + "\n", encoding="utf-8"
    )
    bad_samples = tmp_path / "bad_samples.jsonl"
    bad_samples.write_text(
        json.dumps({"id": "a2#2", "outputs": ["no records"], "complete": [True]}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="test split leakage"):
        rft_main(
            ["--dataset-dir", str(ds), "--samples", str(bad_samples), "--out-dir", str(tmp_path / "out2")]
        )

    # Valid run copies val.jsonl alongside train.jsonl and test.jsonl
    out3 = tmp_path / "out3"
    rft_main(["--dataset-dir", str(ds), "--samples", str(samples), "--out-dir", str(out3)])
    assert (out3 / "val.jsonl").is_file() and "a3#1" in (out3 / "val.jsonl").read_text(encoding="utf-8")


# ------------------------------------------------------------------ Critical #3 & #4
def test_validate_accepts_mixed_sex_and_hyphenated_subadult() -> None:
    article = "myotis ater fa 40.1"
    item: dict[str, Any] = {
        "record": {
            "verbatimScientificName": "Myotis ater",
            "taxonRank": "Species",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "40.1",
            "sex": "Mixed",
            "lifeStage": "sub-adult",
        },
        "text": "40.1",
    }
    assert record_warnings(item, article) == []


def test_train_config_model_revision_float_alpha_and_distributed_barrier(tmp_path: Path) -> None:
    barrier()  # Safe no-op when distributed is not initialized
    cfg9 = replace(TrainConfig(), model_name="Qwen/Qwen3.5-9B")
    assert cfg9.model_revision == MODEL_REVISIONS["Qwen/Qwen3.5-9B"]
    cfg_other = replace(TrainConfig(), model_name="org/custom-model")
    assert cfg_other.model_revision is None

    prof = tmp_path / "p.toml"
    prof.write_text("lora_alpha = 22.6274\n", encoding="utf-8")
    assert read_profile(prof)["lora_alpha"] == pytest.approx(22.6274)


# ------------------------------------------------------------------ High #5: fetch/cli report & limit
def test_fetch_write_report_preserves_untouched_rows_and_limit_bounds(tmp_path: Path) -> None:
    pytest.importorskip("httpx")
    from bioparser_ft.fetch.citations import Paper
    from bioparser_ft.fetch.cli import Outcome, build_parser, read_report, run, write_report
    from bioparser_ft.fetch.scholarly import Resolution

    report = tmp_path / "report.tsv"
    p1 = Paper("Alpha, 2020", "Alpha 2020.", ["ETS_Alpha, 2020.tsv"])
    p2 = Paper("Beta, 2021", "Beta 2021.", ["ETS_Beta, 2021.tsv"])
    write_report(
        report,
        [
            Outcome(p1, Resolution(doi="10.1/a"), "downloaded"),
            Outcome(p2, Resolution(doi="10.1/b"), "not_found"),
        ],
    )
    # Re-running with --only Beta must NOT wipe Alpha!
    write_report(report, [Outcome(p2, Resolution(doi="10.1/b"), "downloaded")])
    rows = read_report(report)
    assert set(rows) == {"Alpha, 2020", "Beta, 2021"}
    assert rows["Alpha, 2020"]["doi"] == "10.1/a"
    assert rows["Beta, 2021"]["status"] == "downloaded"

    # --limit 0 runs 0 papers; --limit -1 raises SystemExit
    tsv_dir = tmp_path / "tsvs"
    tsv_dir.mkdir()
    (tsv_dir / "ETS_Alpha, 2020.tsv").write_text("references\nAlpha, 2020.\n", encoding="utf-8")
    args0 = build_parser().parse_args(
        [
            "--tsv-dir",
            str(tsv_dir),
            "--out-dir",
            str(tmp_path / "p"),
            "--report",
            str(tmp_path / "r0.tsv"),
            "--limit",
            "0",
        ]
    )
    assert run(args0) == []
    args_neg = build_parser().parse_args(
        [
            "--tsv-dir",
            str(tsv_dir),
            "--out-dir",
            str(tmp_path / "p"),
            "--report",
            str(tmp_path / "r1.tsv"),
            "--limit",
            "-1",
        ]
    )
    with pytest.raises(SystemExit, match="--limit"):
        run(args_neg)


# ------------------------------------------------------------------ High #6: coverage.py
def test_coverage_thousands_and_small_zero_decimals() -> None:
    # 5.0 mm must NOT be dropped even though Decimal("5.0").normalize() == "5" < 10
    assert "5" in numbers_in("Body mass 5.0 mm")
    assert "5" not in numbers_in("n = 5 specimens")
    assert "15" not in numbers_in("mass 1,5 g")
    assert "1.5" in numbers_in("mass 1,5 g")

    # "1,234" in a label cell against PDF "1234" must NOT be pruned or flagged as invented!
    rec = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "Mass",
        "verbatimTraitValue": "1,234",
    }
    pruned, removed = prune_cells(rec, "Myotis ater mass 1234 g")
    assert pruned["verbatimTraitValue"] == "1,234" and removed == []
    assert row_support(rec, numbers_in("mass 1234 g")) == "all"
    assert invented_numbers([rec], "mass 1234 g") == (0, 1)


# ------------------------------------------------------------------ High #7: contextfields, traitnames, taxonnames
def test_contextfields_multihop_lifestage_compass_se_and_case_insensitive_model() -> None:
    blocks = [
        {
            "type": "table",
            "bbox": [0.0, 0.0, 1.0, 0.3],
            "captions": [
                {
                    "bbox": [0, 0, 1, 1],
                    "content": "Table 1. Adult and juvenile specimens from SE Brazil (mean ± standard deviation).",
                }
            ],
            "footnotes": [],
            "content": "<table><tr><td>Species</td><td>FA</td></tr><tr><td>M. ater</td><td>40.1 ± 1.2</td></tr></table>",
        },
        {
            "type": "table",
            "bbox": [0.0, 0.3, 1.0, 0.6],
            "continues_prev": True,
            "captions": [{"bbox": [0, 0, 1, 1], "content": "Table 1 (continued)."}],
            "footnotes": [],
            "content": "<table><tr><td>Species</td><td>FA</td></tr><tr><td>M. ater</td><td>41.1 ± 1.3</td></tr></table>",
        },
        {
            "type": "table",
            "bbox": [0.0, 0.6, 1.0, 0.9],
            "continues_prev": True,
            "captions": [{"bbox": [0, 0, 1, 1], "content": "Table 1 (continued)."}],
            "footnotes": [],
            "content": "<table><tr><td>Species</td><td>FA</td></tr><tr><td>M. ater</td><td>42.1 ± 1.4</td></tr></table>",
        },
    ]
    doc = build_document({"pages": [{"page_idx": "0", "blocks": blocks}]}, key="t")
    item: dict[str, Any] = {
        "record": {
            "verbatimScientificName": "M. ater",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "42.1",
            "dispersion": "1.4",
            "lifeStage": "adult",  # lowercase model output!
        },
        "table": "T3",
        "cells": ((1, 1),),
        "text": "42.1 ± 1.4",
    }
    article_context_fields([item], doc, text="Table 1.")
    # 3-hop inherited caption -> Adult preserved (NOT clobbered to Juvenile!), stat = "standard deviation" (NOT compass "SE"!)
    assert item["record"]["lifeStage"] == "Adult"
    assert item["record"]["statisticalMethod"] == "standard deviation"
    assert not _STATISTIC_SE.search("specimens collected in SE USA and SE UK")
    assert _STATISTIC_SE.search("mean ± SE (n = 10)")
    assert _taxon_grounded_in_block("Pipistrellus kuhlii lepidus", frozenset({"lepidus"}))
    assert not _taxon_grounded_in_block(
        "Pipistrellus kuhlii unicornis", frozenset({"pipistrellus", "kuhlii"})
    )


def test_traitnames_and_taxonnames_no_false_renames() -> None:
    doc = build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {
                            "type": "table",
                            "bbox": [0.0, 0.0, 1.0, 1.0],
                            "captions": [],
                            "footnotes": [],
                            "content": "<table><tr><td>Species</td><td>BL</td></tr><tr><td>Myotis ater</td><td>55.0</td></tr></table>",
                        }
                    ],
                }
            ]
        },
        key="t",
    )
    # 2-word trait "body length" (BL) must NOT match "tail length" on "length" alone
    rec = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "tail length",
        "verbatimTraitValue": "55.0",
    }
    assert (
        table_trait_name(rec, doc.table("T1"), ((1, 1),), lambda lbl: "body length" if lbl == "BL" else "")
        == ""
    )

    # Taxon pattern must reject wrong genus prefix "Mi." for "Myotis"
    pat = name_pattern("Myotis ater")
    assert pat is not None
    assert pat.search("My. ater") and pat.search("M. ater")
    assert not pat.search("Mi. ater")
    assert _name_key("Myotis ater") != _name_key("Miniopterus ater")


# ------------------------------------------------------------------ High #8: document, tables, traitnames
def test_html_unclosed_cell_inequalities_caret_marks_and_negative_parse_cell() -> None:
    parser = _TableParser()
    parser.feed("<table><tr><td>A<td>B<tr><td>C</td><td>D</td></tr></table>")
    parser.close()
    assert [[c[0] for c in r] for r in parser.rows] == [["A", "B"], ["C", "D"]]
    assert inline_text("p < 0.05 and y > 0.01 <i>ok</i>") == "p < 0.05 and y > 0.01 ok"
    assert parse_cell("-0.3", "{mean}") == {"mean": "-0.3"}
    assert clean_cell("41.3^a-45.2") == "41.3-45.2"
    assert clean_cell("41.3 (38.0-45.2^a)") == "41.3 (38.0-45.2)"
    assert clean_cell("M^2-M^2") == "M^2-M^2"
    assert not _is_value("2^nd")


# ------------------------------------------------------------------ High #9, #10, #11
def test_extract_main_fails_fast_on_markdown_before_model_load(tmp_path: Path) -> None:
    md = tmp_path / "art.md"
    md.write_text("# Not a zip\n", encoding="utf-8")
    with pytest.raises((ValueError, zipfile.BadZipFile, OSError)):
        extract_main(
            [
                "--articles",
                str(md),
                "--models",
                str(tmp_path / "nonexistent"),
                "--min-votes",
                "1",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )


def test_decision_hook_cleanup_losses_shape_error_and_soup_guards(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from bioparser_ft.losses import fused_weighted_loss

    # DecisionState.close removes hook and clears hidden state on exception
    removed: list[bool] = []

    class FakeHandle:
        def remove(self) -> None:
            removed.append(True)

    class FakeDecoder:
        def register_forward_hook(self, fn: Any) -> FakeHandle:
            self.fn = fn
            return FakeHandle()

    class FakeModel:
        training = True

        def __init__(self) -> None:
            self.model = FakeDecoder()

        def get_output_embeddings(self) -> Any:
            return type("H", (), {"weight": torch.zeros(4, 4)})()

    class FakeTok:
        unk_token_id = None

        def convert_tokens_to_ids(self, s: str) -> int:
            return 0

        def __call__(self, s: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
            return {"input_ids": [0]}

    class FakeTrainer:
        model = FakeModel()
        args = type("A", (), {"per_device_train_batch_size": 1, "gradient_accumulation_steps": 4})()
        current_gradient_accumulation_steps = 2

        def compute_loss(self, model: Any, inputs: Any, **kw: Any) -> Any:
            model.model.fn(None, None, (torch.zeros(1, 3, 4),))
            raise RuntimeError("simulated OOM")

        def log(self, logs: Any, *a: Any, **kw: Any) -> Any:
            return None

    tr = FakeTrainer()
    state: DecisionState = add_decision_loss(tr, FakeTok(), 1.0)
    with pytest.raises(RuntimeError, match="OOM"):
        tr.compute_loss(
            tr.model,
            {"input_ids": torch.zeros(1, 3, dtype=torch.long), "labels": torch.zeros(1, 3, dtype=torch.long)},
        )
    assert state.hidden is None  # cleared in finally!
    state.close()
    assert removed == [True]

    # Unexpected log_probs shape must raise ValueError
    with pytest.raises(ValueError, match="unexpected fused log_probs shape"):
        fused_weighted_loss(torch.zeros(5), torch.tensor([[1, 2, 3]]), torch.ones(1, 2))

    # Soup guards: negative weights, mismatched base model, same-dir overwrite, distinct DARE masks per layer
    from safetensors.torch import save_file

    from bioparser_ft.soup import merge_lora_adapters

    a1, a2 = tmp_path / "a1", tmp_path / "a2"
    a1.mkdir()
    a2.mkdir()
    for d, base in ((a1, "Qwen/A"), (a2, "Qwen/B")):
        (d / "adapter_config.json").write_text(
            json.dumps({"r": 2, "lora_alpha": 2, "base_model_name_or_path": base}), encoding="utf-8"
        )
        save_file(
            {"m.lora_A.weight": torch.ones(2, 4), "m.lora_B.weight": torch.ones(4, 2)},
            str(d / "adapter_model.safetensors"),
        )
    with pytest.raises(ValueError, match="non-negative"):
        merge_lora_adapters([a1, a2], tmp_path / "out", weights=[2.0, -1.0])
    with pytest.raises(ValueError, match="different base models"):
        merge_lora_adapters([a1, a2], tmp_path / "out")

    # Matching base model + in-place out_dir == a1 succeeds without SameFileError
    (a2 / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "base_model_name_or_path": "Qwen/A"}), encoding="utf-8"
    )
    rep = merge_lora_adapters([a1, a2], a1, method="dare_ties")
    assert rep["modules"] == 1


def test_pool_specimen_items_ignores_empty_string_fields() -> None:
    i1 = {
        "record": {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "40.0",
            "individualCount": "1",
            "taxonRank": "",
        },
        "table": "T1",
        "page": 1,
        "cells": ((1, 1),),
        "text": "40.0",
    }
    i2 = {
        "record": {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "42.0",
            "individualCount": "1",
        },
        "table": "T1",
        "page": 1,
        "cells": ((2, 1),),
        "text": "42.0",
    }
    pooled = pool_specimen_items([i1, i2])
    assert len(pooled) == 1 and pooled[0]["record"]["individualCount"] == "2"


# ------------------------------------------------------------------ High #12 & Medium fixes
def test_fetch_medium_and_high_correctness_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    httpx_mod = pytest.importorskip("httpx")
    from bioparser_ft.fetch.citations import Paper, clean_doi
    from bioparser_ft.fetch.landing import pdf_links_from_html
    from bioparser_ft.fetch.matching import verify
    from bioparser_ft.fetch.net import PoliteClient
    from bioparser_ft.fetch.scholarly import Scholarly

    # clean_doi preserves balanced SICI ')'
    assert clean_doi("10.1002/(SICI)1096-8644(1999)1:1(12).") == "10.1002/(sici)1096-8644(1999)1:1(12)"
    assert clean_doi("10.1000/xyz).") == "10.1000/xyz"

    # matching word-bounded author: "Li" must NOT match "Williams"
    v = verify(
        "Li, 2020. Bats of Asia. J. Zool.", "Bats of Asia", "Li", 2020, "Bats of Asia", 2020, ["Williams, J."]
    )
    assert not v.author_ok

    # landing.py skips malformed IPv6 URLs cleanly
    html = '<a href="http://[bad/file.pdf">Download PDF</a><a href="/good.pdf">PDF</a>'
    assert pdf_links_from_html(html, "https://pub.example/art") == ["https://pub.example/good.pdf"]

    # scholarly._search preserves caught API exception notes
    c = PoliteClient(
        delay=0, sleep=lambda s: None, transport=httpx_mod.MockTransport(lambda r: httpx_mod.Response(404))
    )
    sch = Scholarly(c)
    monkeypatch.setattr(sch, "_crossref", lambda p: (_ for _ in ()).throw(RuntimeError("boom-crossref")))
    res = sch._search(Paper("A, 2020", "A 2020", ["a.tsv"]))
    assert any("boom-crossref" in n for n in res.notes)

    # get_web retries 429 and honors Retry-After
    calls = 0
    slept: list[float] = []

    def handler(req: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx_mod.Response(429, headers={"Retry-After": "3"})
        return httpx_mod.Response(200, content=b"%PDF-ok", headers={"content-type": "application/pdf"})

    c2 = PoliteClient(delay=0, sleep=slept.append, transport=httpx_mod.MockTransport(handler))
    got = c2.get_web("https://pub.example/a.pdf")
    assert got is not None and got.status == 200 and calls == 2 and any(s >= 2.5 for s in slept)


def test_maptask_symbol_fonts_selection_evaluate_augment_and_vllm_retry() -> None:
    # maptask: "NA" preserved, continued_mapping preserves pool/template/extra, chain_first cycle-safe
    norm = normalize_model_json({"fields": {"trait": "NA", "unit": "n/a"}})
    assert norm["fields"] == {"trait": "NA"}

    doc = build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {
                            "type": "table",
                            "bbox": [0, 0, 1, 0.5],
                            "captions": [],
                            "footnotes": [],
                            "content": "<table><tr><td>Sp</td><td>FA</td></tr><tr><td>A</td><td>10.0</td></tr></table>",
                        },
                        {
                            "type": "table",
                            "bbox": [0, 0.5, 1, 1],
                            "continues_prev": True,
                            "captions": [],
                            "footnotes": [],
                            "content": "<table><tr><td>B</td><td>11.0</td></tr></table>",
                        },
                    ],
                }
            ]
        },
        key="m",
    )
    first_m = TableMapping(
        table="T1",
        records=True,
        traits_in="columns",
        template="{mean}",
        traits=[TraitLine(((1, "", 0),), {})],
        groups=[GroupLine(1, {}, {"taxon": 0}, template="{mean}", extra=((1, "{mean}"),))],
        pool=True,
    )
    cont = continued_mapping(first_m, doc.table("T1"), doc.table("T2"))
    assert cont is not None and cont.pool is True and cont.groups[0].extra == ((1, "{mean}"),)
    doc.table("T1").continues = "T2"  # Introduce a cycle
    assert chain_first(doc, doc.table("T2")).id in {"T1", "T2"}

    # symbol_fonts: odd hex and unclosed '[' must not raise
    pytest.importorskip("pypdf")
    from bioparser_ft.symbol_fonts import parse_to_unicode

    assert parse_to_unicode(b"beginbfchar <1> <0041> endbfchar") == {1: "A"}
    assert parse_to_unicode(b"beginbfrange <01> <02> [<0041> endbfrange") == {}

    # selection.vote_context: case-insensitive voting + separate distinct SD rows
    r_m = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "FA",
        "verbatimTraitValue": "40.0",
        "dispersion": "1.0",
        "sex": "male",
    }
    r_f = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "FA",
        "verbatimTraitValue": "40.0",
        "dispersion": "1.0",
        "sex": "Male",
    }
    r_other_sd = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "FA",
        "verbatimTraitValue": "40.0",
        "dispersion": "5.0",
        "sex": "Female",
    }
    voted = vote_context([r_m], [[r_m], [r_f], [r_other_sd], [r_other_sd]])
    assert voted[0]["sex"].casefold() == "male"  # r_other_sd has different dispersion so cannot override!

    # evaluate & analysis: underscore not numeric, references_exact excludes empty gold blocks, canonical_field
    assert _norm("1_2") == "1_2"
    d_nonempty = score_document(
        [
            {
                "references": "Doe, 2020",
                "verbatimScientificName": "A",
                "verbatimTraitName": "FA",
                "verbatimTraitValue": "10",
            }
        ],
        [
            {
                "references": "Doe, 2020",
                "verbatimScientificName": "A",
                "verbatimTraitName": "FA",
                "verbatimTraitValue": "10",
            }
        ],
    )
    d_empty = score_document([], [])
    assert aggregate([d_nonempty, d_empty])["references_exact"] == pytest.approx(1.0)
    errs = document_errors(
        [{"verbatimScientificName": "A", "verbatimTraitName": "FA", "verbatimTraitValue": "10", "sex": "F"}],
        [
            {
                "verbatimScientificName": "A",
                "verbatimTraitName": "FA",
                "verbatimTraitValue": "10",
                "sex": "Female",
            }
        ],
    )
    assert errs["columns"]["sex"] == [1, 1]

    # augment: table_permute reorders target rows & skips tfoot; value_variant preserves % shared numbers
    tfoot_html = "<table><tr><td>Sp</td><td>FA</td></tr><tr><td>A</td><td>10.1</td></tr><tr><td>B</td><td>20.2</td></tr><tr><td>C</td><td>30.3</td></tr><tfoot><tr><td>Total</td><td>60.6</td></tr></tfoot></table>"
    assert isinstance(
        table_permute_variant(
            Block("a", 1, 1, tfoot_html, "", ({"verbatimTraitValue": "10.1"},)), random.Random(0)
        ),
        str,
    )

    perm_html = "<table><tr><td>Sp</td><td>FA</td></tr><tr><td>Myotis alpha</td><td>10.1</td></tr><tr><td>Myotis beta</td><td>20.2</td></tr><tr><td>Myotis gamma</td><td>30.3</td></tr></table>"
    p_rows = tuple(
        {"verbatimScientificName": sp, "verbatimTraitName": "FA", "verbatimTraitValue": val}
        for sp, val in (("Myotis alpha", "10.1"), ("Myotis beta", "20.2"), ("Myotis gamma", "30.3"))
    )
    p_var = table_permute_variant(Block("a", 1, 1, perm_html, "", p_rows), random.Random(1))
    assert isinstance(p_var, Block)
    positions = [p_var.text.index(r["verbatimTraitValue"]) for r in p_var.rows]
    assert positions == sorted(positions)

    # value_variant must not scale a number shared by a % row
    pct_blk = Block(
        "a",
        1,
        1,
        "Myotis ater: body fat 12.5 %, FA 12.5 mm, TL 40.5 mm.",
        "",
        (
            {
                "verbatimScientificName": "Myotis ater",
                "verbatimTraitName": "Fat",
                "verbatimTraitUnit": "%",
                "verbatimTraitValue": "12.5",
            },
            {
                "verbatimScientificName": "Myotis ater",
                "verbatimTraitName": "FA",
                "verbatimTraitUnit": "mm",
                "verbatimTraitValue": "12.5",
            },
            {
                "verbatimScientificName": "Myotis ater",
                "verbatimTraitName": "TL",
                "verbatimTraitUnit": "mm",
                "verbatimTraitValue": "40.5",
            },
        ),
    )
    v_pct = value_variant(pct_blk, random.Random(3))
    assert isinstance(v_pct, Block)
    assert "12.5" in v_pct.text and v_pct.rows[0]["verbatimTraitValue"] == "12.5"

    # VllmServer transient 503 retry succeeds on attempt 2
    hits = 0

    class Flaky(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal hits
            hits += 1
            if hits == 1:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": [{"id": "base"}]}')

    srv_http = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=srv_http.serve_forever, daemon=True).start()
    try:
        client = VllmServer(f"http://127.0.0.1:{srv_http.server_port}", max_retries=2, retry_backoff=0.0)
        assert client.models() == ["base"] and hits == 2
    finally:
        srv_http.shutdown()

    # VllmServer must NOT retry TimeoutError (avoids multiplying 1-4h completion timeouts)
    import urllib.error

    timeout_attempts = 0

    class _TimeoutOpener:
        def open(self, req: Any, timeout: float = 1.0) -> Any:
            nonlocal timeout_attempts
            timeout_attempts += 1
            raise urllib.error.URLError(TimeoutError("timed out"))

    tclient = VllmServer("http://127.0.0.1:1", max_retries=3, retry_backoff=0.0)
    tclient._opener = _TimeoutOpener()  # type: ignore[assignment]
    with pytest.raises(urllib.error.URLError):
        tclient.models()
    assert timeout_attempts == 1
