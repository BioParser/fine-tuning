"""Unit tests for Phase 2 SFT v2 losses (losses.py) and exact Delta-SVD / TIES LoRA merging (soup.py)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from bioparser_ft.losses import (
    SftLossConfig,
    build_loraplus_param_groups,
    build_vocab_salience_table,
    compute_token_weights,
    fused_weighted_loss,
)
from bioparser_ft.soup import merge_lora_adapters


class _FakeTok:
    eos_token_id = 2
    unk_token_id = 0
    vocab_size = 12

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return {
            "<unk>": 0,
            "<think>": 1,
            "<eos>": 2,
            "\t": 3,
            "taxon=": 4,
            "value=": 5,
            "37": 6,
            "Myotis": 7,
            "no": 8,
            "</think>": 9,
            "\n": 10,
            "=": 11,
        }

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.get_vocab().get(tok, 0)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        mapping = {"\n": [10], "\n\n": [10], "\n\n\n": [10], " ": [], "  ": []}
        return {"input_ids": mapping.get(text, [])}


def test_salience_table_and_sublinear_length_weights() -> None:
    torch = pytest.importorskip("torch")
    tok = _FakeTok()
    cfg = SftLossConfig(
        dft=True, length_alpha=0.5, boilerplate_weight=0.5, salient_weight=1.5, decision_boost=2.0
    )
    table = build_vocab_salience_table(tok, cfg)
    assert table[3].item() == pytest.approx(1.0)  # TAB structural delimiter stays at 1.0
    assert table[4].item() == pytest.approx(0.5)  # taxon= boilerplate
    assert table[6].item() == pytest.approx(1.5)  # numeric token
    assert table[2].item() == pytest.approx(1.5)  # EOS token
    assert table[7].item() == pytest.approx(1.0)  # regular word

    # Batch of 2 sequences: seq0 has 2 trained tokens ("no", EOS), seq1 has 8 trained tokens
    labels = torch.tensor(
        [
            [-100, -100, -100, 8, 2, -100, -100, -100, -100, -100, -100],
            [-100, -100, -100, 4, 7, 3, 5, 6, 3, 7, 2],
        ],
        dtype=torch.long,
    )
    skip = frozenset({1, 9, 10})
    weights = compute_token_weights(labels, table, skip, cfg)
    # Sequence totals must equal L^0.5: sqrt(2) and sqrt(8) (ratio 2.0 instead of 4.0)
    assert weights[0].sum().item() == pytest.approx(math.sqrt(2.0), rel=1e-5)
    assert weights[1].sum().item() == pytest.approx(math.sqrt(8.0), rel=1e-5)
    # First answer token ("no" at shift index 2) gets boosted over EOS (shift index 3)
    assert weights[0, 2].item() > weights[0, 3].item()
    # Numeric token (6 at shift index 6) gets 3x weight of key= boilerplate (5 at shift index 5) and 1.5x TAB (3 at shift index 4)
    assert weights[1, 6].item() / weights[1, 5].item() == pytest.approx(3.0, rel=1e-5)
    assert weights[1, 6].item() / weights[1, 4].item() == pytest.approx(1.5, rel=1e-5)

    # Fused weighted DFT matches manual computation on both 2D and 1D packed shapes
    log_probs = torch.full_like(weights, -0.5, requires_grad=True)
    loss_2d = fused_weighted_loss(log_probs, labels, weights, dft=True)
    expected = 0.5 * math.exp(-0.5)
    assert loss_2d.item() == pytest.approx(expected, rel=1e-5)
    mask = labels[:, 1:] != -100
    loss_1d = fused_weighted_loss(log_probs[mask], labels, weights, dft=True)
    assert loss_1d.item() == pytest.approx(expected, rel=1e-5)

    # With B=1 micro-batches and dataset mean_seq_weight, L^0.5 ratio is preserved across grad_accum!
    mean_w = 0.5 * (math.sqrt(2.0) + math.sqrt(8.0))
    l0 = fused_weighted_loss(log_probs[:1], labels[:1], weights[:1], dft=True, mean_seq_weight=mean_w)
    l1 = fused_weighted_loss(log_probs[1:2], labels[1:2], weights[1:2], dft=True, mean_seq_weight=mean_w)
    assert l1.item() / l0.item() == pytest.approx(2.0, rel=1e-5)  # sqrt(8) / sqrt(2) == 2.0
    assert 0.5 * (l0.item() + l1.item()) == pytest.approx(expected, rel=1e-5)


def test_loraplus_param_groups_separate_lora_b_lr() -> None:
    torch = pytest.importorskip("torch")

    class _Dummy:
        def __init__(self) -> None:
            self._params = [
                ("layer.lora_A.weight", torch.nn.Parameter(torch.randn(4, 8))),
                ("layer.lora_B.weight", torch.nn.Parameter(torch.randn(8, 4))),
                ("layer.frozen.weight", torch.nn.Parameter(torch.randn(8, 8), requires_grad=False)),
            ]

        def named_parameters(self):  # type: ignore[no-untyped-def]
            return iter(self._params)

    groups = build_loraplus_param_groups(_Dummy(), lr=1e-4, lr_ratio=8.0, weight_decay=0.01)
    by_lr = {g["lr"]: len(g["params"]) for g in groups}
    assert by_lr == {1e-4: 1, 8e-4: 1}


def test_merge_lora_adapters_exact_svd_and_ties(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    load_file, save_file = st.load_file, st.save_file

    gen = torch.Generator().manual_seed(0)
    r, d_in, d_out, alpha = 4, 16, 12, 8.0
    scale = alpha / r
    adapters: list[Path] = []
    deltas = []
    for i in range(2):
        ad = tmp_path / f"ad{i}"
        ad.mkdir()
        a = torch.randn(r, d_in, generator=gen, dtype=torch.float32) * 0.1
        b = torch.randn(d_out, r, generator=gen, dtype=torch.float32) * 0.1
        deltas.append(scale * (b @ a))
        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": a.to(torch.bfloat16),
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": b.to(torch.bfloat16),
            },
            str(ad / "adapter_model.safetensors"),
        )
        (ad / "adapter_config.json").write_text(
            json.dumps({"r": r, "lora_alpha": alpha, "target_modules": ["q_proj"]})
        )
        (ad / "bioparser_ft.json").write_text(
            json.dumps({"prompt_version": "ets-v6", "decision": {"threshold": 0.9}})
        )
        adapters.append(ad)

    # Merging at rank 2*r must reconstruct the exact mean delta to bf16 precision!
    out_exact = tmp_path / "merged_exact"
    rep = merge_lora_adapters(adapters, out_exact, method="svd", out_rank=2 * r)
    assert rep["mean_svd_energy_retained"] == pytest.approx(1.0, abs=1e-4)
    merged_sd = load_file(str(out_exact / "adapter_model.safetensors"))
    cfg = json.loads((out_exact / "adapter_config.json").read_text(encoding="utf-8"))
    out_scale = cfg["lora_alpha"] / cfg["r"]
    recon = out_scale * (
        merged_sd["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"].float()
        @ merged_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"].float()
    )
    target = 0.5 * (deltas[0] + deltas[1])
    assert torch.allclose(recon, target, atol=2e-3)
    # Decision calibration must be cleared on merged metadata
    meta = json.loads((out_exact / "bioparser_ft.json").read_text(encoding="utf-8"))
    assert "decision" not in meta and meta["soup"]["method"] == "svd"

    # TIES and DARE-TIES also run cleanly
    for method in ("ties", "dare_ties"):
        out_m = tmp_path / f"merged_{method}"
        r_m = merge_lora_adapters(adapters, out_m, method=method, density=0.8)
        assert r_m["modules"] == 1 and (out_m / "adapter_model.safetensors").is_file()
