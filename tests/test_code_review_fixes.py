"""Regression tests for codebase review fixes across training, RLVR, postprocessing, and serving."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from bioparser_ft.augment import Block, table_permute_variant
from bioparser_ft.blocks import prune_cells
from bioparser_ft.contextfields import _STATISTIC
from bioparser_ft.ets_targets import _has_unit
from bioparser_ft.gate import _logit
from bioparser_ft.grpo_v2 import gspo_token_weights
from bioparser_ft.infer import LOOP_WINDOW, adapter_fingerprint, stop_loop
from bioparser_ft.markdown import clean_markdown
from bioparser_ft.rowformat import parse_model_text
from bioparser_ft.soup import merge_lora_adapters
from bioparser_ft.tables import CellRecord, pool_records
from bioparser_ft.train import TrainConfig
from bioparser_ft.verifier_reward import score_block_full
from bioparser_ft.verify_loop import build_table_zoom_messages, merge_continuation_output


def test_clean_markdown_idempotent_with_zero_width_combining() -> None:
    raw = "Spermophilus e\u200b\u0301tude\r\n\r\nTable 1"
    once = clean_markdown(raw)
    twice = clean_markdown(once)
    assert once == twice
    assert "étude" in once


def test_stop_loop_catches_exact_loop_window_without_trailing_newline() -> None:
    line = "taxon=Myotis ater\ttrait=FA\tvalue=40.1"
    text = "\n".join([line] * LOOP_WINDOW)
    cut, looped = stop_loop(text)
    assert looped is True
    assert len(cut.splitlines()) == LOOP_WINDOW


def test_score_block_full_penalizes_exact_duplicate_spam() -> None:
    line = "ref=Smith, 2020\ttaxon=Myotis ater\ttrait=FA\tvalue=40.1\tunit=mm"
    spam = "\n".join([line] * 10)
    block = "Myotis ater FA = 40.1 mm (Smith, 2020)."
    parsed_raw = parse_model_text(spam, dedupe=False)
    assert len(parsed_raw.records) == 10
    r = score_block_full(spam, line, block)
    assert r.dup_pen < 0.0
    assert "duplicate_spam" in r.error_tags


def test_gspo_token_weights_length_normalized_and_gspo_clip() -> None:
    lp_pol = [-1.0] * 10
    lp_rol = [-1.0] * 10
    w, s_i = gspo_token_weights(lp_pol, lp_rol, advantage=2.0)
    assert math.isclose(s_i, 1.0, rel_tol=1e-6)
    assert math.isclose(sum(w), -2.0, rel_tol=1e-6)  # -A * s_i total across sequence
    # Ratio 1.001 exceeds GSPO eps_high=4e-4 -> clipped to 0
    w_clip, _ = gspo_token_weights([-0.999] * 10, [-1.0] * 10, advantage=1.0)
    assert all(x == 0.0 for x in w_clip)


def test_soup_skips_optimizer_state_and_updates_meta(tmp_path: Path) -> None:
    a1 = tmp_path / "a1"
    a2 = tmp_path / "a2"
    a1.mkdir()
    a2.mkdir()
    cfg = {"r": 4, "lora_alpha": 4, "use_rslora": True, "target_modules": ["q_proj"]}
    for d in (a1, a2):
        (d / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(
            {
                "base_model.model.q_proj.lora_A.weight": torch.randn(4, 8),
                "base_model.model.q_proj.lora_B.weight": torch.randn(6, 4),
            },
            str(d / "adapter_model.safetensors"),
        )
        (d / "bioparser_ft.json").write_text(
            json.dumps({"config": {"lora_r": 4, "lora_alpha": 4, "use_rslora": True, "target_modules": ["q_proj"]}}),
            encoding="utf-8",
        )
        (d / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    # Simulate Trainer checkpoint junk files inside a1
    (a1 / "optimizer.pt").write_bytes(b"junk")
    (a1 / "rng_state_0.pth").write_bytes(b"junk")
    (a1 / "trainer_state.json").write_text("{}", encoding="utf-8")

    out = tmp_path / "soup"
    merge_lora_adapters([a1, a2], out, out_rank=2)
    assert not (out / "optimizer.pt").exists()
    assert not (out / "rng_state_0.pth").exists()
    assert not (out / "trainer_state.json").exists()
    assert (out / "tokenizer_config.json").exists()
    meta = json.loads((out / "bioparser_ft.json").read_text(encoding="utf-8"))
    assert meta["config"]["lora_r"] == 2


def test_statistic_regex_case_insensitive_phrases() -> None:
    assert _STATISTIC.search("Mean ± Standard deviation") is not None
    assert _STATISTIC.search("Standard Error of the Mean") is not None
    assert _STATISTIC.search("SD") is not None
    # Spanish/French lowercase "se" must NOT trigger SE
    assert _STATISTIC.search("Los especímenes se midieron en mm") is None


def test_prune_cells_keeps_mixed_and_cell_code_sex() -> None:
    rec = {"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "40.1", "sex": "Mixed"}
    out, removed = prune_cells(rec, "Myotis ater males and females 40.1 mm")
    assert out["sex"] == "Mixed"
    assert "sex" not in removed

    rec_f = {"verbatimScientificName": "Myotis ater", "verbatimTraitValue": "40.1", "sex": "Female"}
    out_f, removed_f = prune_cells(rec_f, "<table><tr><th>F</th><td>40.1</td></tr></table>")
    assert out_f["sex"] == "Female"
    assert "sex" not in removed_f


def test_has_unit_rejects_missing_non_alpha_units() -> None:
    assert _has_unit("‰", ["body mass in g"], methods_text="") is False
    assert _has_unit("‰", ["salinity 35‰"], methods_text="") is True


def test_table_permute_skips_colspan_section_headers() -> None:
    html = (
        "<table>"
        "<tr><th>Trait</th><th>Mean</th></tr>"
        "<tr><td>FA</td><td>40.1</td></tr>"
        '<tr><td colspan="2">Myotis blythii</td></tr>'
        "<tr><td>TL</td><td>50.2</td></tr>"
        "<tr><td>HF</td><td>9.8</td></tr>"
        "</table>"
    )
    blk = Block("001", 1, 1, html, "", ({"verbatimScientificName": "Myotis blythii", "verbatimTraitValue": "40.1"},))
    res = table_permute_variant(blk, random.Random(0))
    assert isinstance(res, str)  # Skipped cleanly rather than corrupting rows across mid-table colspan divider


def test_pool_records_handles_empty_string_keys() -> None:
    r1 = CellRecord(
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "40.0", "dispersion": ""},
        "t1", 1, ((1, 1),), "40.0",
    )
    r2 = CellRecord(
        {"verbatimScientificName": "Myotis ater", "verbatimTraitName": "FA", "verbatimTraitValue": "42.0", "dispersion": ""},
        "t1", 1, ((2, 1),), "42.0",
    )
    pooled = pool_records([r1, r2], [0, 0])
    assert len(pooled) == 1
    assert pooled[0].record["verbatimTraitValue"] == "41.0"


def test_gate_logit_nan_and_train_packing_guard() -> None:
    assert _logit(float("nan")) == 0.0
    with pytest.raises(ValueError, match="packing=True"):
        TrainConfig(packing=True, length_alpha=0.5)


def test_verify_loop_merges_overlapping_table_zoom_and_drop_tail() -> None:
    body = "A" * 5000 + "<table><tr><td>1</td></tr></table>" + "B" * 200 + "<table><tr><td>2</td></tr></table>" + "C" * 5000
    msgs = [{"role": "user", "content": body}]
    zoomed = build_table_zoom_messages(msgs)
    assert zoomed is not None
    # Two nearby tables must be merged into one continuous snippet (no "---" separator duplicating B*200)
    assert "\n\n---\n\n" not in zoomed[0]["content"]
    merged = merge_continuation_output("line1\nline2", "line3", drop_tail=False)
    assert merged == "line1\nline2\nline3"


def test_adapter_fingerprint_hashes_sharded_merged_model(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}', encoding="utf-8")
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"shard1")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"shard2")
    fp1 = adapter_fingerprint(tmp_path)
    assert fp1 is not None and len(fp1) == 16
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"shard2-changed")
    fp2 = adapter_fingerprint(tmp_path)
    assert fp2 != fp1
