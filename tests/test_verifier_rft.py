"""Unit tests for Phase 3/4 full-record composite verifier and RFT / SimPO pair builders."""

from __future__ import annotations

import pytest

from bioparser_ft.rft import build_rft_examples, build_taxonomy_pairs
from bioparser_ft.schema import NO_RECORDS
from bioparser_ft.verifier_reward import score_block_full


def _rec(taxon: str, trait: str, val: str, unit: str = "mm", sex: str = "") -> str:
    parts = ["ref=Smith 2020", f"taxon={taxon}", f"trait={trait}", f"value={val}", f"unit={unit}"]
    if sex:
        parts.append(f"sex={sex}")
    return "\t".join(parts)


def test_score_block_full_penalizes_context_mismatch_invented_number_and_ungrounded_taxon() -> None:
    block = "Table 1. Myotis myotis forearm length (FA): male 58.2 mm; female 60.4 mm."
    gold = "\n".join(
        [
            _rec("Myotis myotis", "forearm length (FA)", "58.2", "mm", "Male"),
            _rec("Myotis myotis", "forearm length (FA)", "60.4", "mm", "Female"),
        ]
    )

    perfect = score_block_full(gold, gold, block)
    assert perfect.total == pytest.approx(1.0)
    assert perfect.error_tags == ()

    # Same numbers & traits, wrong sex & missing unit -> full verifier penalizes via cell_f1 + record_lenient_f1
    wrong_ctx = "\n".join(
        [
            _rec("Myotis myotis", "forearm length (FA)", "58.2", "cm", "Female"),
            _rec("Myotis myotis", "forearm length (FA)", "60.4", "cm", "Male"),
        ]
    )
    ctx_rew = score_block_full(wrong_ctx, gold, block)
    assert ctx_rew.numbers_f1 == pytest.approx(1.0)
    assert ctx_rew.cell_f1 < 0.7
    assert ctx_rew.total < 0.85
    assert "context_mismatch" in ctx_rew.error_tags

    # Invented number absent from block
    invented = _rec("Myotis myotis", "forearm length (FA)", "99.9", "mm", "Male")
    inv_rew = score_block_full(invented, gold, block)
    assert inv_rew.grounding_pen == pytest.approx(-1.0)
    assert "invented_number" in inv_rew.error_tags

    # Ungrounded taxon absent from block
    wrong_sp = _rec("Pipistrellus kuhlii", "forearm length (FA)", "58.2", "mm", "Male")
    sp_rew = score_block_full(wrong_sp, gold, block)
    assert sp_rew.taxon_pen < 0.0
    assert "ungrounded_taxon" in sp_rew.error_tags
    assert "species_mixup" in sp_rew.error_tags

    # Truncated completion gets explicit penalty
    trunc = score_block_full(gold, gold, block, complete=False)
    assert trunc.truncation_pen == pytest.approx(-0.25)
    assert "truncated" in trunc.error_tags

    # Empty block rules
    assert score_block_full(NO_RECORDS, NO_RECORDS, "Methods only.").total == pytest.approx(1.0)
    fp_empty = score_block_full(gold, NO_RECORDS, block)
    assert fp_empty.base == 0.0 and "false_positive_empty" in fp_empty.error_tags


def test_build_rft_examples_and_taxonomy_pairs() -> None:
    block = "Table 1. Myotis myotis forearm length (FA): male 58.2 mm; female 60.4 mm."
    gold = "\n".join(
        [
            _rec("Myotis myotis", "forearm length (FA)", "58.2", "mm", "Male"),
            _rec("Myotis myotis", "forearm length (FA)", "60.4", "mm", "Female"),
        ]
    )
    # Equivalent good trajectory (reordered rows, abbreviated trait "FA" -> lenient match high!)
    good_alt = "\n".join(
        [
            _rec("Myotis myotis", "forearm length (FA)", "60.4", "mm", "Female"),
            _rec("Myotis myotis", "forearm length (FA)", "58.2", "mm", "Male"),
        ]
    )
    bad_ctx = "\n".join(
        [
            _rec("Myotis myotis", "forearm length (FA)", "58.2", "cm", "Female"),
            _rec("Myotis myotis", "forearm length (FA)", "60.4", "cm", "Male"),
        ]
    )
    bad_empty = NO_RECORDS
    bad_inv = _rec("Myotis myotis", "forearm length (FA)", "99.9", "mm", "Male")

    rows = [
        {
            "id": "001#1",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": block},
                {"role": "assistant", "content": gold},
            ],
        }
    ]
    cands = {
        "001#1": [
            ("s0", good_alt, True),
            ("s1", bad_ctx, True),
            ("s2", bad_empty, True),
            ("s3", bad_inv, True),
            ("s4", good_alt, False),  # truncated -> must be rejected by RFT
        ]
    }
    rft_rows, rft_counts = build_rft_examples(rows, cands, min_reward=0.95, max_per_block=2)
    assert rft_counts["gold_rows"] == 1
    assert rft_counts["rft_rows_added"] == 1
    assert rft_rows[1]["rft"] is True and rft_rows[1]["messages"][-1]["content"] == good_alt

    pairs, rep = build_taxonomy_pairs(rows, cands, margin=0.06, max_per_block=2)
    assert len(pairs) == 2
    assert rep["pairs"] == 2
    # Diverse error tags selected rather than identical duplicates
    primary_tags = {p["error_tags"][0] for p in pairs}
    assert len(primary_tags) == 2
