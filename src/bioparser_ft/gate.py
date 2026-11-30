"""Phase 6A: Leak-free OOF calibrated block gate combining P("no") and block structure (numpy/stdlib).

Replaces the 1-feature Platt threshold on P("no") with an L2-regularized logistic regression over
logit(P("no")) plus cheap block structural features (table presence, numeric table cells, binomial
taxa cues, reference-list cues, unit/stat markers, block length), calibrated with asymmetric
recall-safe cost (missing a positive block loses all its records, whereas a false-positive block is
further filtered by evidence linking and fact-level reranking).

Serializes to a compact (< 5 KiB) JSON model with zero external ML library dependencies.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .coverage import numbers_in
from .evidence import is_number_cell

_TABLE_RE = re.compile(r"<table\b", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b", re.IGNORECASE)
_TD_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_BINOMIAL_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b")
_REF_LINE_RE = re.compile(r"(?:\(\d{4}[a-z]?\)|,\s*\d{4}[a-z]?\.|\bet\s+al\.|\bpp?\.\s*\d+)", re.IGNORECASE)
_UNIT_STAT_RE = re.compile(
    r"(?:±|\+/-|\b(?:mm|cm|kg|mg|khz|hz|mean|sd|se|range|min|max|median|forearm|body\s+mass|skull)\b)",
    re.IGNORECASE,
)

FEATURE_NAMES: tuple[str, ...] = (
    "logit_p_no",
    "has_table",
    "log_table_rows",
    "log_number_cells",
    "log_total_numbers",
    "log_binomials",
    "ref_line_ratio",
    "log_chars",
    "log_unit_markers",
)


def _logit(p: float, eps: float = 1e-6) -> float:
    pf = float(p)
    if math.isnan(pf):
        pf = 0.5
    q = min(max(pf, eps), 1.0 - eps)
    return math.log(q / (1.0 - q))


def extract_block_features(block_text: str, p_no: float) -> list[float]:
    """Compute the 9 cheap structural + logit(P('no')) features for one extraction block."""
    has_table = 1.0 if _TABLE_RE.search(block_text) else 0.0
    n_tr = len(_TR_RE.findall(block_text)) if has_table else 0
    n_num_cells = 0
    if has_table:
        for m in _TD_RE.finditer(block_text):
            cell_text = " ".join(_TAG_RE.sub(" ", m.group(1)).split())
            if cell_text and is_number_cell(cell_text):
                n_num_cells += 1
    n_nums = len(numbers_in(block_text, min_value=0))
    n_binom = len(_BINOMIAL_RE.findall(block_text))
    lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
    ref_lines = sum(1 for ln in lines if _REF_LINE_RE.search(ln))
    ref_ratio = ref_lines / max(1, len(lines))
    n_units = len(_UNIT_STAT_RE.findall(block_text))
    return [
        _logit(p_no),
        has_table,
        math.log1p(n_tr),
        math.log1p(n_num_cells),
        math.log1p(n_nums),
        math.log1p(n_binom),
        ref_ratio,
        math.log1p(len(block_text)),
        math.log1p(n_units),
    ]


@dataclass(frozen=True)
class BlockGateModel:
    """Serialized L2-regularized logistic gate predicting P(NO_RECORDS | features)."""

    feature_names: tuple[str, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float
    fn_cost: float = 3.0
    fp_cost: float = 1.0

    def predict_proba(self, features: Sequence[float]) -> float:
        x = np.asarray(features, dtype=np.float64)
        mu = np.asarray(self.mean, dtype=np.float64)
        sd = np.asarray(self.std, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        z = float(np.dot((x - mu) / sd, w) + self.bias)
        if z >= 0.0:
            return 1.0 / (1.0 + math.exp(-z))
        ez = math.exp(z)
        return ez / (1.0 + ez)

    def predict_empty(self, block_text: str, p_no: float) -> tuple[bool, float]:
        prob = self.predict_proba(extract_block_features(block_text, p_no))
        return prob > self.threshold, prob

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BlockGateModel:
        data: Mapping[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            feature_names=tuple(data["feature_names"]),
            mean=tuple(float(v) for v in data["mean"]),
            std=tuple(float(v) for v in data["std"]),
            weights=tuple(float(v) for v in data["weights"]),
            bias=float(data["bias"]),
            threshold=float(data["threshold"]),
            fn_cost=float(data.get("fn_cost", 3.0)),
            fp_cost=float(data.get("fp_cost", 1.0)),
        )


def fit_block_gate(
    features: Sequence[Sequence[float]],
    is_empty: Sequence[bool],
    *,
    l2: float = 2.0,
    fn_cost: float = 3.0,
    fp_cost: float = 1.0,
    min_threshold: float = 0.50,
    max_iter: int = 60,
) -> BlockGateModel:
    """Fit an L2-regularized logistic block gate with Newton-Raphson and asymmetric cost threshold.

    Here `is_empty=True` is the positive class of the gate (skip extraction). A false positive of
    the gate (predicting empty when the block HAS records) incurs `fn_cost` (losing all records in
    the block!), while predicting non-empty on an empty block incurs `fp_cost`.
    """
    if not features or len(features) != len(is_empty):
        raise ValueError("features and is_empty must have identical non-zero length")
    x_raw = np.asarray(features, dtype=np.float64)
    y = np.asarray([1.0 if e else 0.0 for e in is_empty], dtype=np.float64)
    n, d = x_raw.shape
    mu = x_raw.mean(axis=0)
    sd = x_raw.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    x = (x_raw - mu) / sd

    # Augment with bias column (unregularized)
    xb = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[-1, -1] = 1e-6  # Tiny stabilizer on bias only

    def _sigmoid_vec(z: np.ndarray) -> np.ndarray:
        zc = np.clip(z, -500.0, 500.0)
        return np.asarray(1.0 / (1.0 + np.exp(-zc)), dtype=np.float64)

    for _ in range(max_iter):
        z = xb @ theta
        p = _sigmoid_vec(z)
        grad = xb.T @ (p - y) + reg @ theta
        w = np.clip(p * (1.0 - p), 1e-8, 0.25)
        hess = (xb.T * w) @ xb + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    probs = _sigmoid_vec(xb @ theta)
    # Choose threshold minimizing asymmetric expected cost:
    # gate_skip = (prob > t). Skipping a non-empty block (y == 0) costs fn_cost;
    # keeping an empty block (y == 1) costs fp_cost.
    cands = sorted({min_threshold, *(float(q) for q in np.linspace(min_threshold, 0.98, 97))})
    best_t = min_threshold
    best_cost = float("inf")
    for t in cands:
        skip = probs > t
        cost = float(fn_cost * np.sum(skip & (y < 0.5)) + fp_cost * np.sum((~skip) & (y >= 0.5)))
        if cost < best_cost:
            best_cost = cost
            best_t = t

    return BlockGateModel(
        feature_names=FEATURE_NAMES,
        mean=tuple(float(v) for v in mu),
        std=tuple(float(v) for v in sd),
        weights=tuple(float(v) for v in theta[:-1]),
        bias=float(theta[-1]),
        threshold=float(best_t),
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )
