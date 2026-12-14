"""Regression and equivalence tests for Section 3 (Performance Bottlenecks)."""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bioparser_ft import evidence as ev_mod
from bioparser_ft import induce as induce_mod
from bioparser_ft import maptask as maptask_mod
from bioparser_ft import symbol_fonts as sf_mod
from bioparser_ft.analysis import align_rows, bootstrap, paired_bootstrap
from bioparser_ft.blocks import (
    all_block_doc_contexts,
    all_block_glossaries,
    block_doc_context,
    block_glossary,
    in_block,
    index_block,
    prune_cells,
)
from bioparser_ft.coverage import numbers_in
from bioparser_ft.document import build_document
from bioparser_ft.evaluate import score_document
from bioparser_ft.fetch.browser import BrowserFetcher
from bioparser_ft.fetch.citations import Paper
from bioparser_ft.fetch.cli import Got, Outcome, _apply, read_report, write_report
from bioparser_ft.fetch.pdfcheck import PdfCheck
from bioparser_ft.fetch.scholarly import Resolution
from bioparser_ft.infer import (
    LOOP_WINDOW,
    _LoopStop,
    adapter_fingerprint,
    weights_metadata,
)
from bioparser_ft.rowformat import parse_model_text, to_model_text
from bioparser_ft.selection import agreement, mbr_index
from bioparser_ft.tableform import LABELED_MAX_CHARS, labeled_table
from bioparser_ft.taxonnames import name_pattern
from bioparser_ft.verifier_reward import _WORD_RE, score_block_full
from bioparser_ft.vllm_client import VllmServer


# ------------------------------------------------------------------ High #1: GPU syncs & direct logits
def test_vectorized_losses_decision_and_direct_logits_p_no() -> None:
    torch = pytest.importorskip("torch")
    from bioparser_ft.decision import (
        IGNORE,
        add_decision_loss,
        decision_term,
        first_token_p_no,
    )
    from bioparser_ft.losses import SftLossConfig, compute_token_weights, fused_weighted_loss

    # compute_token_weights with decision_boost <= min weight and > max weight
    vocab_table = torch.tensor([1.0, 1.0, 1.5, 0.85, 1.25, 1.0, 1.0, 1.0], dtype=torch.float32)
    skip = frozenset({1, 2})
    labels = torch.tensor(
        [
            [IGNORE, IGNORE, 1, 2, 3, 4, 5],
            [IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE, IGNORE],  # all-ignored row
        ],
        dtype=torch.long,
    )
    cfg_hi = SftLossConfig(decision_boost=3.0, length_alpha=0.5, boilerplate_weight=0.85, salient_weight=1.25)
    w_hi = compute_token_weights(labels, vocab_table, skip, cfg_hi)
    assert w_hi[0, 3].item() > w_hi[0, 4].item()  # pos=4 -> shift idx 3 boosted to 3.0
    assert w_hi[1].sum().item() == 0.0

    cfg_lo = SftLossConfig(decision_boost=0.5, length_alpha=0.5, boilerplate_weight=0.85, salient_weight=1.25)
    w_lo = compute_token_weights(labels, vocab_table, skip, cfg_lo)
    assert w_lo[0, 3].item() < w_lo[0, 4].item()  # no boost applied

    lp = torch.full_like(w_hi, -0.4, requires_grad=True)
    loss = fused_weighted_loss(lp, labels, w_hi, dft=False, mean_seq_weight=2.0)
    assert torch.isfinite(loss)

    # decision_term returns None on all-ignored batch and exact CE otherwise
    hidden = torch.randn(2, 7, 4)
    head = torch.randn(8, 4)
    input_ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5], [0, 0, 0, 0, 0, 0, 0]])
    assert decision_term(hidden, head, input_ids, torch.full_like(labels, IGNORE), skip) is None
    res = decision_term(hidden, head, input_ids, labels, skip)
    assert res is not None and res[1] == 1

    # add_decision_loss accumulates on tensors and flushes on log()
    class _Dec(torch.nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(8, 4)

        def forward(self, input_ids: Any) -> Any:
            return SimpleNamespace(last_hidden_state=self.emb(input_ids))

    class _Mod(torch.nn.Module):  # type: ignore[misc, name-defined]
        device = "cpu"

        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = _Dec()
            self.head = torch.nn.Linear(4, 8, bias=False)

        def get_output_embeddings(self) -> Any:
            return self.head

        def forward(self, input_ids: Any, labels: Any = None, use_cache: bool = False) -> Any:
            logits = self.head(self.model.language_model(input_ids).last_hidden_state)
            if labels is None:
                return SimpleNamespace(logits=logits)
            return torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1), ignore_index=IGNORE
            )

    class _Tok:
        unk_token_id = None
        eos_token_id = 0
        pad_token_id = 0
        chat_template = "dummy"

        def convert_tokens_to_ids(self, t: str) -> int:
            return {"<think>": 1, "</think>": 2}.get(t, 0)

        def __call__(self, text: str, return_tensors: str = "", add_special_tokens: bool = False) -> Any:
            if return_tensors == "pt":

                class _Enc(dict[str, Any]):
                    def to(self, dev: Any) -> Any:
                        return self

                return _Enc(input_ids=torch.tensor([[1, 2, 3]]))
            return {"input_ids": [6] if "no" in text.lower() else []}

        def apply_chat_template(self, msgs: Any, **kw: Any) -> str:
            return "prompt"

    class _Tr:
        def __init__(self, m: Any) -> None:
            self.model = m
            self.args = SimpleNamespace(per_device_train_batch_size=2, gradient_accumulation_steps=1)
            self.logged: list[dict[str, float]] = []

        def compute_loss(self, m: Any, inp: dict[str, Any], **kw: Any) -> Any:
            return m(**inp)

        def log(self, logs: dict[str, float]) -> None:
            self.logged.append(dict(logs))

    mod = _Mod().train()
    tr = _Tr(mod)
    state = add_decision_loss(tr, _Tok(), weight=1.0)
    tr.compute_loss(mod, {"input_ids": input_ids, "labels": labels})
    assert state.count == 0 and state._acc_count is not None  # deferred until log()
    tr.log({"loss": 1.0})
    assert "decision_loss" in tr.logged[-1] and state.count == 0
    state.close()

    # first_token_p_no uses direct model(**enc, use_cache=False) without calling .generate()
    mod.eval()
    p = first_token_p_no(mod, _Tok(), [{"role": "user", "content": "x"}])
    assert 0.0 <= p <= 1.0


# ------------------------------------------------------------------ High #2: No global article/sentence LRU leaks
def test_no_global_lru_cache_leaks() -> None:
    assert not hasattr(induce_mod._defined_name, "cache_info")
    assert not hasattr(ev_mod._token_text, "cache_info")
    assert not hasattr(maptask_mod._body_definitions, "cache_info")


# ------------------------------------------------------------------ High #3: Drop Got.data & streaming soup
def test_fetch_cli_releases_pdf_bytes_and_writes_report(tmp_path: Path) -> None:
    payload = b"%PDF-1.4\n" + b"0" * 5000
    paper = Paper("Smith, 2020", "Smith 2020", ["t.tsv"], "Smith", 2020, "Bat traits")
    oc = Outcome(paper, Resolution(doi="10.1/x", title="Bat traits", source="crossref"))
    got = Got(
        payload, "https://example.org/a.pdf", "unpaywall", PdfCheck(True, True, pages=3, title_recall=0.9)
    )
    _apply(oc, got, tmp_path / "pdfs")
    assert oc.got is not None
    assert oc.got.data == b""  # Bytes released from RAM immediately after saving
    assert oc.got.n_bytes == len(payload)
    assert oc.got.sha256 == hashlib.sha256(payload).hexdigest()
    rep = tmp_path / "report.tsv"
    write_report(rep, [oc])
    rows = read_report(rep)
    assert rows["Smith, 2020"]["bytes"] == str(len(payload))
    assert rows["Smith, 2020"]["sha256"] == hashlib.sha256(payload).hexdigest()


# ------------------------------------------------------------------ High #4: Batch context/glossary, BlockIndex, Doc/Evidence/Analysis/Selection
def test_batch_doc_context_glossary_and_block_index_exact_equivalence() -> None:
    blocks = [
        "# Study of Myotis\nAdult specimens were collected in southern Finland and measured in mm (mean ± SD).\n\n"
        "Forearm length (FA) and greatest skull length (GSL) were measured.\n\n"
        "Table 1. Cranial measurements (mm) of Myotis ater.",
        "Table 1 (continued).\n\n<table><tr><td>Sp</td><td>FA</td><td>GSL</td></tr>"
        "<tr><td>Myotis ater</td><td>41.2</td><td>15.3</td></tr></table>",
        "Additional discussion of FA and GSL in juvenile males (n = 5, 42.0 mm).",
    ]
    head = "# Study of Myotis"
    assert all_block_doc_contexts(blocks, head) == [
        block_doc_context(blocks, i, head) for i in range(len(blocks))
    ]
    assert all_block_glossaries(blocks, head) == [block_glossary(blocks, i, head) for i in range(len(blocks))]

    bidx = index_block(blocks[1], head)
    rec = {
        "verbatimScientificName": "Myotis ater",
        "verbatimTraitName": "FA",
        "verbatimTraitValue": "41.2",
        "dispersion": "9.9",
        "statisticalMethod": "SD",
        "sex": "Male",
    }
    assert in_block(rec, blocks[1], head, _index=bidx) == in_block(rec, blocks[1], head)
    assert prune_cells(rec, blocks[1], head, _index=bidx) == prune_cells(rec, blocks[1], head)


def test_evidence_inverted_index_and_single_zip_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    doc = build_document(
        {
            "pages": [
                {
                    "page_idx": "0",
                    "blocks": [
                        {
                            "type": "table",
                            "bbox": [0.0, 0.0, 1.0, 0.5],
                            "captions": [{"bbox": [0, 0, 1, 1], "content": "Table 1. Diet."}],
                            "footnotes": [],
                            "content": "<table><tr><td>Species</td><td>Diet</td></tr><tr><td>Myotis ater</td><td>Aerial insectivore</td></tr></table>",
                        },
                        {
                            "type": "text",
                            "bbox": [0.0, 0.5, 1.0, 0.9],
                            "content": "Myotis ater is a strict nocturnal insectivore in forest edges.",
                        },
                    ],
                }
            ]
        },
        key="a1",
    )
    idx = ev_mod.index_document(doc)
    recs = [
        {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "Diet",
            "verbatimTraitValue": "Aerial insectivore",
        },
        {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "Activity",
            "verbatimTraitValue": "nocturnal",
        },
    ]
    linked = ev_mod.link_records(recs, idx)
    assert linked[0].kind == "table" and linked[1].kind == "text"
    # Precomputed name_forms avoids calling load_document a second time inside report()
    al = ev_mod.ArticleLinks(
        id="a1",
        path=tmp_path / "does_not_exist.zip",
        kind="original study",
        rows=recs,
        evidence=linked,
        excluded=None,
        name_forms=ev_mod._doc_name_forms(doc, recs),
    )

    def _boom(*a: Any, **kw: Any) -> Any:
        raise AssertionError("report() must not re-open zip when name_forms is populated")

    monkeypatch.setattr(ev_mod, "load_document", _boom)
    rep = ev_mod.report([al])
    assert rep["name_forms"]["as-is"] == 1.0


def test_fast_align_rows_bootstrap_evaluate_and_mbr_exact() -> None:
    pred = [
        {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "FA",
            "verbatimTraitValue": "40.1",
            "dispersion": "1.2",
        },
        {"verbatimScientificName": "Myotis blythii", "verbatimTraitName": "TL", "verbatimTraitValue": "55.0"},
    ]
    gold = [
        {
            "verbatimScientificName": "Myotis blythii",
            "verbatimTraitName": "tail length (TL)",
            "verbatimTraitValue": "55.0",
        },
        {
            "verbatimScientificName": "Myotis ater",
            "verbatimTraitName": "forearm (FA)",
            "verbatimTraitValue": "40.1",
            "dispersion": "1.2",
        },
    ]
    assert align_rows(pred, gold) == [(0, 1), (1, 0)]
    s = score_document(pred, gold)
    assert s["numbers"] == (3, 3, 3) and s["value_lenient"] == (3, 3, 3)

    # Bootstrap & paired_bootstrap smoke + determinism
    scores_a = {"a1#1": s, "a2#1": score_document(pred[:1], gold)}
    scores_b = {"a1#1": s, "a2#1": s}
    iv = bootstrap(scores_a)
    pb = paired_bootstrap(scores_a, scores_b)
    assert len(iv["numbers"]) == 2 and pb["numbers"]["difference"] > 0

    # MBR selection matches agreement()
    cands = [pred, pred[:1], pred]
    assert mbr_index(cands) == 0
    assert agreement(pred, gold) == pytest.approx(1.0)


# ------------------------------------------------------------------ Medium: fingerprint, LoopStop, browser, symbol_fonts, vLLM keep-alive, verifier, tableform, name_pattern
def test_adapter_fingerprint_uses_stored_metadata_without_reading_weights(tmp_path: Path) -> None:
    w = tmp_path / "model.safetensors"
    w.write_bytes(b"fake-weights-bytes")
    meta = weights_metadata(tmp_path)
    assert "weights_sha256" in meta and meta["weights_files"] == {
        "model.safetensors": len(b"fake-weights-bytes")
    }
    (tmp_path / "bioparser_ft.json").write_text(json.dumps(meta), encoding="utf-8")
    # Overwrite content with same length -> proves fast path trusted stored metadata (did not stream disk)
    w.write_bytes(b"DIFF-weights-bytes")
    assert adapter_fingerprint(tmp_path) == meta["weights_sha256"]


def test_incremental_loop_stop_handles_utf8_and_matches_loop_window() -> None:
    torch = pytest.importorskip("torch")

    class _ByteTok:
        """Byte-level tokenizer so multi-byte UTF-8 ('±' = 0xC2 0xB1) can be split across chunks."""

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return bytes(ids).decode("utf-8", errors="replace")

    tok = _ByteTok()
    prompt = [ord("p")] * 5
    line_bytes = list("taxon=M. ater\tvalue=40.1 ± 1.2\n".encode())
    gen = prompt + line_bytes * (LOOP_WINDOW + 2)
    stop = _LoopStop(tok, n_prompt=len(prompt))
    stopped_at = None
    for end in range(len(prompt) + 1, len(gen) + 1):
        res = stop(torch.tensor([gen[:end]]), None)
        if bool(res[0].item()):
            stopped_at = end
            break
    assert stopped_at is not None


def test_browser_collect_does_not_reread_non_pdf_responses(tmp_path: Path) -> None:
    bf = BrowserFetcher(profile_dir=tmp_path, headless=True, allow_private=True)
    calls = 0

    class _FakeResp:
        url = "https://example.org/fake.pdf"
        status = 200

        def __init__(self) -> None:
            self.headers = {"content-type": "application/pdf"}

        def body(self) -> bytes:
            nonlocal calls
            calls += 1
            return b"<html>not a pdf</html>"

    bf._responses.append(_FakeResp())
    assert bf._collect() is None
    assert bf._collect() is None
    assert bf._collect() is None
    assert calls == 1  # Read body only once instead of every 500 ms


def test_symbol_fonts_caches_none_font_fix_across_pages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    shared_font = writer._add_object(
        DictionaryObject(
            {NameObject("/Type"): NameObject("/Font"), NameObject("/BaseFont"): NameObject("/Helvetica")}
        )
    )
    for _ in range(3):
        page = writer.add_blank_page(width=200, height=200)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): shared_font})}
        )
    src = tmp_path / "src.pdf"
    dst = tmp_path / "dst.pdf"
    with src.open("wb") as fh:
        writer.write(fh)

    calls = 0
    orig = sf_mod.font_fix

    def _counting(font: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig(font)

    monkeypatch.setattr(sf_mod, "font_fix", _counting)
    sf_mod.repair_pdf(src, dst)
    assert calls == 1  # Normal shared font checked once across all 3 pages


def test_vllm_client_keep_alive_pool_reuses_connection_and_blocks_redirects() -> None:
    connections: set[tuple[str, int]] = set()
    req_count = 0

    class _KeepAliveHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal req_count
            req_count += 1
            connections.add(self.client_address)
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b'{"data": [{"id": "base"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with VllmServer(f"http://127.0.0.1:{srv.server_port}", max_retries=1) as client:
            assert client.models() == ["base"]
            assert client.models() == ["base"]
            assert client.models() == ["base"]
            assert req_count == 3
            assert len(connections) == 1  # Reused the exact same TCP connection!
            with pytest.raises(urllib.error.HTTPError) as ei:
                client._get("/redirect", timeout=5, retries=1)
            assert ei.value.code == 302
    finally:
        srv.shutdown()


def test_verifier_precomputed_tableform_fallback_and_name_pattern_cache() -> None:
    recs = [
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "40.1"}
    ]
    target = to_model_text(recs)
    block = "Myotis ater forearm length FA = 40.1 mm."
    want = parse_model_text(target).records
    bnums = frozenset(numbers_in(block, min_value=0))
    bwords = frozenset(_WORD_RE.findall(block.casefold()))
    r1 = score_block_full(target, target, block)
    r2 = score_block_full(target, target, block, want_records=want, block_numbers=bnums, block_words=bwords)
    assert r1 == r2

    # tableform labeled_table fallback to expanded produces valid HTML without double-parse crash
    wide_cells = "".join(f"<td>ColHeaderVeryLongName{i}</td>" for i in range(40))
    wide_vals = "".join(f"<td>{10.1 + i:.1f}</td>" for i in range(40))
    rows_html = f"<tr>{wide_cells}</tr>" + "".join(f"<tr>{wide_vals}</tr>" for _ in range(30))
    out = labeled_table(f"<table>{rows_html}</table>")
    assert len(out) > LABELED_MAX_CHARS or "<td>" in out

    # name_pattern is LRU-cached
    name_pattern.cache_clear()
    p1 = name_pattern("Myotis ater")
    p2 = name_pattern("Myotis ater")
    assert p1 is p2 and name_pattern.cache_info().hits >= 1
