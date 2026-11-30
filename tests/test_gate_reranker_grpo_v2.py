"""Unit tests for Phase 6 (gate.py, reranker.py) and Phase 4B (grpo_v2.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bioparser_ft.distill import build_consensus_distill_examples, chunked_topk_jsd_loss, generalized_jsd_topk
from bioparser_ft.gate import extract_block_features, fit_block_gate
from bioparser_ft.grpo_v2 import (
    _chunked_logps_from_hidden_no_grad,
    _restore_params_inplace,
    _snapshot_params_cpu,
    gspo_token_weights,
    k3_kl_grad_weights,
    sapo_token_weights,
)
from bioparser_ft.reranker import FactRerankerModel, fit_fact_reranker
from bioparser_ft.schema import NO_RECORDS
from bioparser_ft.verify_loop import (
    build_table_zoom_messages,
    diagnose_block_output,
    merge_continuation_output,
)


def test_block_gate_learns_asymmetric_separation_and_roundtrips(tmp_path: Path) -> None:
    pos_blocks = [
        ("<table><tr><td>Myotis myotis</td><td>58.2 mm</td><td>60.1 mm</td></tr></table>", 0.05),
        ("<table><tr><td>Pipistrellus kuhlii</td><td>33.4 ± 1.2 mm</td></tr></table>", 0.15),
        ("Myotis blythii forearm length mean 57.5 mm (range 54.0–61.0 mm, n=12).", 0.25),
        ("<table><tr><td>Eptesicus serotinus</td><td>51.0 mm</td><td>52.3 mm</td></tr></table>", 0.40),
        ("Table 2. Rhinolophus ferrumequinum body mass 22.4 g, SD 1.8 g.", 0.30),
        ("<table><tr><td>Nyctalus noctula</td><td>53.1 mm</td><td>55.0 mm</td></tr></table>", 0.10),
    ]
    empty_blocks = [
        ("References\nSmith et al., 2018. Mammalia pp. 12-30.\nJones (2019). Ecology.", 0.96),
        ("Methods: We followed standard acoustic procedures without reporting data.", 0.92),
        ("Acknowledgements: We thank the museum curators for specimen access.", 0.98),
        ("References\nBrown et al. (2020). Journal of Zoology pp. 1-14.", 0.99),
        ("Introduction: Bats exhibit diverse foraging ecologies across Europe.", 0.88),
        ("References\nDoe et al., 2021. Acta Chiropterologica pp. 45-60.", 0.95),
    ]
    feats = [extract_block_features(txt, p) for txt, p in (*pos_blocks, *empty_blocks)]
    labels = [False] * len(pos_blocks) + [True] * len(empty_blocks)
    gate = fit_block_gate(feats, labels, fn_cost=3.0, fp_cost=1.0)

    # All positive blocks kept (is_empty=False), all empty blocks skipped (is_empty=True)
    for txt, p in pos_blocks:
        skip, prob = gate.predict_empty(txt, p)
        assert not skip and prob < 0.5
    for txt, p in empty_blocks:
        skip, prob = gate.predict_empty(txt, p)
        assert skip and prob > 0.5

    saved = tmp_path / "gate.json"
    gate.save(saved)
    loaded = gate.load(saved)
    assert loaded.threshold == pytest.approx(gate.threshold)
    assert loaded.predict_empty(*pos_blocks[0]) == gate.predict_empty(*pos_blocks[0])


def test_fact_reranker_gbdt_learns_evidence_vote_interaction_and_roundtrips(tmp_path: Path) -> None:
    # Synthetic 18-feature facts: true facts have high vote_frac (col 0) OR (moderate vote + ev_taxon_line col 6)
    feats: list[list[float]] = []
    labels: list[bool] = []
    for i in range(60):
        vf = 0.85 if i < 20 else (0.45 if i < 40 else 0.15)
        ev_line = 1.0 if i < 40 else 0.0
        row = [vf, 1.0 if vf > 0.4 else 0.0, vf, 0.9, 1.0, 1.0, ev_line, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.05]
        feats.append(row)
        labels.append(i < 40)
    # Add false positives with moderate vote but NO line evidence
    for _ in range(20):
        row = [0.45, 0.0, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.3]
        feats.append(row)
        labels.append(False)

    model = fit_fact_reranker(feats, labels, n_estimators=25, max_depth=2, min_child_hess=2.0)
    probs = model.predict_proba(feats)
    preds = [float(p) >= model.threshold for p in probs]
    acc = sum(p == y for p, y in zip(preds, labels, strict=True)) / len(labels)
    assert acc >= 0.95

    path = tmp_path / "reranker.json"
    model.save(path)
    reloaded = FactRerankerModel.load(path)
    assert list(reloaded.predict_proba(feats[:5])) == pytest.approx(list(probs[:5]))


def test_sapo_gspo_and_k3_kl_math() -> None:
    # At exact on-policy r=1 (lp_pol == lp_rol), SAPO weight equals -advantage exactly
    w_on = sapo_token_weights([-1.0, -2.0], [-1.0, -2.0], advantage=0.5)
    assert w_on == pytest.approx([-0.5, -0.5])

    # Far off-policy ratio gets smoothly damped (smaller magnitude than unclipped r*A)
    w_off = sapo_token_weights([0.0], [-3.0], advantage=0.5, tau_pos=1.0)
    assert abs(w_off[0]) < 0.05

    # GSPO clips when sequence ratio > 1 + eps_high with positive advantage
    w_clip, ratio = gspo_token_weights([-0.5, -0.5], [-1.0, -1.0], advantage=0.4, eps_high=0.28)
    assert ratio == pytest.approx(math.exp(0.5))
    assert w_clip == [0.0, 0.0]

    # k3 KL is 0 with 0 gradient when policy == reference; positive and pulls back when drifted
    g0, kl0 = k3_kl_grad_weights([-1.0, -0.5], [-1.0, -0.5], beta_kl=0.05)
    assert kl0 == pytest.approx(0.0) and g0 == pytest.approx([0.0, 0.0])
    g1, kl1 = k3_kl_grad_weights([-0.5], [-1.0], beta_kl=0.1)  # policy > ref -> positive grad decreases logp_pol
    assert kl1 > 0.0 and g1[0] > 0.0


def test_grpo_v2_chunked_logps_and_inplace_ref_swap() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    h = torch.randn(5, 8, requires_grad=True)
    w = torch.randn(16, 8)
    targets = torch.tensor([0, 3, 7, 11, 15])
    got = _chunked_logps_from_hidden_no_grad(h, w, targets, chunk=2)
    ref = torch.log_softmax((h.detach() @ w.T).float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert got == pytest.approx(ref.tolist(), abs=1e-5)

    p1 = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    p2 = torch.nn.Parameter(torch.tensor([-3.0, 4.0]))
    params = [p1, p2]
    snap = _snapshot_params_cpu(params)
    with torch.no_grad():
        p1.add_(5.0)
        p2.mul_(0.0)
    _restore_params_inplace(params, snap)
    assert params[0] is p1 and params[1] is p2
    assert p1.tolist() == pytest.approx([1.0, 2.0])
    assert p2.tolist() == pytest.approx([-3.0, 4.0])


def test_verify_loop_diagnostics_and_table_zoom() -> None:
    filler = "Introductory text. " * 200
    tbl = "<table><tr><td>Species</td><td>FA</td></tr>" + "".join(
        f"<tr><td>Myotis myotis</td><td>{50.0 + i:.1f}</td></tr>" for i in range(12)
    ) + "</table>"
    block = filler + "\n" + tbl
    # Truncated + low coverage (only 1 of 12 numbers extracted)
    partial = "ref=Smith 2020\ttaxon=Myotis myotis\ttrait=FA\tvalue=50.0\nref=Smith 2020\ttaxon=Myo"
    diag = diagnose_block_output(block, partial, complete=False, p_no=0.05)
    assert diag.needs_pass2
    assert "truncated_or_looped" in diag.flags
    assert "low_table_coverage" in diag.flags

    # Empty table suspect
    diag_e = diagnose_block_output(block, NO_RECORDS, complete=True, p_no=0.60)
    assert "empty_table_suspect" in diag_e.flags

    # Table zoom strips unrelated filler
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": block}]
    zoomed = build_table_zoom_messages(msgs)
    assert zoomed is not None and len(zoomed[1]["content"]) < len(block)

    # Continuation merge drops broken tail line
    merged = merge_continuation_output(partial, "ref=Smith 2020\ttaxon=Myotis myotis\ttrait=FA\tvalue=51.0")
    assert merged.count("\n") == 1 and "51.0" in merged


def test_distill_jsd_and_consensus_builder() -> None:
    torch = pytest.importorskip("torch")
    lp = torch.log_softmax(torch.tensor([[2.0, 0.5, -1.0]]), dim=-1)
    assert generalized_jsd_topk(lp, lp, beta=0.7).item() == pytest.approx(0.0, abs=1e-6)
    lp2 = torch.log_softmax(torch.tensor([[-1.0, 0.5, 2.0]]), dim=-1)
    assert generalized_jsd_topk(lp, lp2, beta=0.7).item() > 0.1

    # Chunked top-K JSD loss runs backward cleanly
    h = torch.randn(4, 8, requires_grad=True)
    w = torch.randn(16, 8)
    t_ids = torch.tensor([[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 8]])
    t_lps = torch.full((4, 3), math.log(0.25))
    loss = chunked_topk_jsd_loss(h, w, t_ids, t_lps, beta=0.7, chunk=2)
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    block = "Myotis myotis FA 58.2 mm; BM 24.5 g."
    gold = (
        "ref=S\ttaxon=Myotis myotis\ttrait=FA\tvalue=58.2\tunit=mm\n"
        "ref=S\ttaxon=Myotis myotis\ttrait=BM\tvalue=24.5\tunit=g"
    )
    alt = (
        "ref=S\ttaxon=Myotis myotis\ttrait=BM\tvalue=24.5\tunit=g\n"
        "ref=S\ttaxon=Myotis myotis\ttrait=FA\tvalue=58.2\tunit=mm"
    )
    rows = [{"id": "001#1", "messages": [{"role": "user", "content": block}, {"role": "assistant", "content": gold}]}]
    out, counts = build_consensus_distill_examples(rows, {"001#1": [("t1", alt, True), ("t2", alt, True)]})
    assert counts["consensus_added"] == 1 and len(out) == 2
