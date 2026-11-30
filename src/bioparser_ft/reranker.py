"""Phase 6B: Zero-label Evidence-Grounded Fact-Level Reranker (stdlib + numpy, < 100 KiB JSON).

Replaces fixed integer `min_votes` thresholding with a calibrated fact-level classifier predicting
`P(fact is true | sample agreement + evidence grounding + record/block features)`.

Works with ONE single deployed 4B model (using its `1 greedy + K samples` outputs) OR with
multi-view adapters. Every feature is computed strictly without labels at inference time, using:
  - Sample consensus (`vote_frac`, `greedy_present`, `trait_vote_frac`, `context_agreement`)
  - Document evidence grounding (`evidence.linked_records`: `kind == "table"`, `taxon == "line"`,
    `taxon == "table"`, `values == "all"`, `trait == True`)
  - Column & structural cues (`verbatimTraitValue` vs `individualCount` vs `dispersion`, integer
    vs decimal, article candidate density, block `p_no`).

Model family: lightweight Gradient-Boosted Decision Trees (`max_depth=2`, logistic loss, L2 leaf
regularization) trained strictly out-of-fold in CV5 so there is zero leakage, plus optional L2
logistic baseline for comparison.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .document import Document
from .ensemble import Fact, _facts, drop_taxon_keys, with_taxon_keys
from .evaluate import TRAIT, _field, _norm, trait_keys
from .evidence import Evidence, index_document, link_records, linked_records
from .maptask import article_text
from .selection import CONTEXT_COLUMNS

Record = Mapping[str, str]

FACT_FEATURE_NAMES: tuple[str, ...] = (
    "vote_frac",
    "greedy_present",
    "trait_vote_frac",
    "context_agreement",
    "ev_found",
    "ev_is_table",
    "ev_taxon_line",
    "ev_taxon_table",
    "ev_taxon_article",
    "ev_values_all",
    "ev_trait_match",
    "is_main_value",
    "is_range_bound",
    "is_n_col",
    "is_dispersion",
    "value_is_integer",
    "log_article_facts",
    "mean_p_no",
)


@dataclass(frozen=True)
class CandidateFact:
    """One deduplicated (taxon, column, value) candidate fact instance with its record & features."""

    fact: Fact
    column: str
    record: dict[str, str]
    features: tuple[float, ...]
    evidence: Evidence | None = None


def _trait_sig(record: Record) -> str:
    keys = sorted(trait_keys(record.get(TRAIT, "")))
    return keys[0] if keys else _norm(record.get(TRAIT, ""))


def extract_article_candidates(
    doc: Document,
    runs: Sequence[Sequence[Record]],
    *,
    mean_p_no: float = 0.0,
) -> list[CandidateFact]:
    """Build candidate facts and their 18 zero-label features from `runs` (run 0 = greedy) + `doc`.

    Multiplicity handling: if a fact appears up to `m` times within a single run (e.g. two distinct
    populations with the same value), we create `m` candidate slots ranked by vote count (copy 1
    gets the votes of runs emitting >= 1 copy, copy 2 gets the votes of runs emitting >= 2 copies).
    """
    if not runs:
        return []
    n_runs = len(runs)
    text = article_text(doc)
    keyed_runs = with_taxon_keys(runs, text)

    # Count per-run fact multiplicities & collect supporting records per fact
    per_run_counts = [Counter(f for r in run for _, f in _facts(r)) for run in keyed_runs]
    greedy_counts = per_run_counts[0]
    all_facts = sorted(set().union(*per_run_counts)) if per_run_counts else []

    fact_records: dict[Fact, list[tuple[int, Record]]] = defaultdict(list)
    for run_idx, run in enumerate(keyed_runs):
        for rec in run:
            for _, fact in _facts(rec):
                fact_records[fact].append((run_idx, rec))

    # Build representative record list (union of all emitted copies across all runs) in O(total_records),
    # avoiding O(max_mult * len(fact_records)) blowups on high-multiplicity specimen tables (e.g. article 053).
    proto_slots: list[tuple[Fact, str, int, dict[str, str], float, float]] = []
    for fact in all_facts:
        recs_for_fact = fact_records[fact]
        # Group supporting records by copy rank across runs in a single linear pass
        by_copy: dict[int, Record] = {}
        seen_per_run: Counter[int] = Counter()
        trait_runs: dict[str, set[int]] = defaultdict(set)
        ctx_counters: list[Counter[str]] = [Counter() for _ in CONTEXT_COLUMNS]
        for r_idx, rec in recs_for_fact:
            seen_per_run[r_idx] += 1
            c_idx = seen_per_run[r_idx]
            if c_idx not in by_copy:
                by_copy[c_idx] = rec
            trait_runs[_trait_sig(rec)].add(r_idx)
            for ci, c_col in enumerate(CONTEXT_COLUMNS):
                ctx_counters[ci][_field(rec, c_col)] += 1

        n_sup = len(recs_for_fact)
        ctx_agree = (
            sum(cnt.most_common(1)[0][1] / n_sup for cnt in ctx_counters if cnt) / len(CONTEXT_COLUMNS)
            if n_sup
            else 1.0
        )
        # Precompute vote counts for copy_idx = 1..max_mult in O(n_runs)
        mults = sorted((c[fact] for c in per_run_counts if c[fact] > 0), reverse=True)
        max_mult = mults[0] if mults else 0
        # For each copy_idx, votes = count of runs with mult >= copy_idx
        vote_at: list[int] = [0] * (max_mult + 1)
        for m in mults:
            vote_at[m] += 1
        for k in range(max_mult - 1, 0, -1):
            vote_at[k] += vote_at[k + 1]

        for copy_idx in range(1, max_mult + 1):
            rep_rec = by_copy.get(copy_idx, recs_for_fact[0][1])
            trait_vf = len(trait_runs.get(_trait_sig(rep_rec), ())) / n_runs
            proto_slots.append((fact, fact[1], vote_at[copy_idx], dict(rep_rec), trait_vf, ctx_agree))

    # Link unique representative records to document evidence in one pass (avoids redundant linking
    # when one multi-column record spans 3-5 value facts or high-multiplicity identical rows)
    clean_reps = drop_taxon_keys([slot[3] for slot in proto_slots])
    unique_keys: list[tuple[tuple[str, str], ...]] = []
    key_to_u_idx: dict[tuple[tuple[str, str], ...], int] = {}
    slot_u_idx: list[int] = []
    unique_reps: list[dict[str, str]] = []
    for rec in clean_reps:
        rk = tuple(sorted(rec.items()))
        u_i = key_to_u_idx.get(rk)
        if u_i is None:
            u_i = len(unique_reps)
            key_to_u_idx[rk] = u_i
            unique_keys.append(rk)
            unique_reps.append(rec)
        slot_u_idx.append(u_i)
    doc_index = index_document(doc)
    u_evs = link_records(unique_reps, doc_index)
    ev_by_idx: dict[int, Evidence] = {
        idx: u_ev for idx, u_i in enumerate(slot_u_idx) if (u_ev := u_evs[u_i]).kind != "none"
    }

    log_article_facts = math.log1p(len(proto_slots))
    out: list[CandidateFact] = []
    copy_ranks: Counter[Fact] = Counter()
    for idx, (fact, col, votes, _rep_rec, trait_vote_frac, ctx_agree) in enumerate(proto_slots):
        _taxon_norm, _, val_norm = fact
        vote_frac = votes / n_runs
        copy_ranks[fact] += 1
        copy_rank = copy_ranks[fact]
        greedy_present = 1.0 if greedy_counts[fact] >= copy_rank else 0.0

        ev = ev_by_idx.get(idx)
        ev_found = 1.0 if ev is not None else 0.0
        ev_is_table = 1.0 if (ev is not None and ev.kind == "table") else 0.0
        ev_taxon_line = 1.0 if (ev is not None and ev.taxon == "line") else 0.0
        ev_taxon_table = 1.0 if (ev is not None and ev.taxon == "table") else 0.0
        ev_taxon_article = 1.0 if (ev is not None and ev.taxon == "article") else 0.0
        ev_values_all = 1.0 if (ev is not None and ev.values == "all") else 0.0
        ev_trait_match = 1.0 if (ev is not None and ev.trait) else 0.0

        is_main = 1.0 if col == "verbatimTraitValue" else 0.0
        is_range = 1.0 if col in ("measurementValue_min", "measurementValue_max") else 0.0
        is_n = 1.0 if col == "individualCount" else 0.0
        is_disp = 1.0 if col == "dispersion" else 0.0
        val_is_int = 1.0 if (val_norm.lstrip("-").isdigit()) else 0.0

        feats = (
            vote_frac,
            greedy_present,
            trait_vote_frac,
            ctx_agree,
            ev_found,
            ev_is_table,
            ev_taxon_line,
            ev_taxon_table,
            ev_taxon_article,
            ev_values_all,
            ev_trait_match,
            is_main,
            is_range,
            is_n,
            is_disp,
            val_is_int,
            log_article_facts,
            float(mean_p_no),
        )
        out.append(CandidateFact(fact=fact, column=col, record=clean_reps[idx], features=feats, evidence=ev))
    return out


# ---------------------------- Pure-numpy GBDT (depth-2 trees, logistic loss) -----------------------


@dataclass(frozen=True)
class _TreeNode:
    feature: int  # -1 for leaf
    threshold: float
    left: int  # child index
    right: int
    value: float  # leaf contribution


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -500.0, 500.0)
    return np.asarray(1.0 / (1.0 + np.exp(-zc)), dtype=np.float64)


def _fit_tree(
    x: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    *,
    max_depth: int = 2,
    min_child_hess: float = 5.0,
    l2_leaf: float = 5.0,
    min_gain: float = 1e-4,
) -> list[_TreeNode]:
    """Fit one XGBoost-style shallow regression tree on first/second order gradients (g, h)."""
    nodes: list[_TreeNode] = []

    def build(indices: np.ndarray, depth: int) -> int:
        g_sum = float(g[indices].sum())
        h_sum = float(h[indices].sum())
        leaf_val = -g_sum / (h_sum + l2_leaf)
        node_idx = len(nodes)
        nodes.append(_TreeNode(-1, 0.0, -1, -1, leaf_val))
        if depth >= max_depth or indices.size < 2 * max(2, int(min_child_hess)):
            return node_idx

        base_score = (g_sum * g_sum) / (h_sum + l2_leaf)
        best_gain = min_gain
        best_feat = -1
        best_thresh = 0.0

        n_feats = x.shape[1]
        g_sub = g[indices]
        h_sub = h[indices]
        for f in range(n_feats):
            vals = x[indices, f]
            order = np.argsort(vals, kind="mergesort")
            v_sorted = vals[order]
            if v_sorted[0] == v_sorted[-1]:
                continue
            g_cum = np.cumsum(g_sub[order])
            h_cum = np.cumsum(h_sub[order])
            # Valid split boundaries occur strictly where v_sorted[i] < v_sorted[i + 1]
            diff_pos = np.flatnonzero(v_sorted[:-1] < v_sorted[1:])
            if diff_pos.size == 0:
                continue
            g_l = g_cum[diff_pos]
            h_l = h_cum[diff_pos]
            h_r = h_sum - h_l
            valid = (h_l >= min_child_hess) & (h_r >= min_child_hess)
            if not np.any(valid):
                continue
            v_pos = diff_pos[valid]
            g_lv = g_l[valid]
            h_lv = h_l[valid]
            g_rv = g_sum - g_lv
            h_rv = h_sum - h_lv
            gains = 0.5 * (
                (g_lv * g_lv) / (h_lv + l2_leaf) + (g_rv * g_rv) / (h_rv + l2_leaf) - base_score
            )
            best_i = int(np.argmax(gains))
            gain_val = float(gains[best_i])
            if gain_val > best_gain:
                best_gain = gain_val
                best_feat = f
                p = int(v_pos[best_i])
                best_thresh = float(0.5 * (v_sorted[p] + v_sorted[p + 1]))

        if best_feat < 0:
            return node_idx
        left_mask = x[indices, best_feat] <= best_thresh
        left_id = build(indices[left_mask], depth + 1)
        right_id = build(indices[~left_mask], depth + 1)
        nodes[node_idx] = _TreeNode(best_feat, best_thresh, left_id, right_id, leaf_val)
        return node_idx

    build(np.arange(x.shape[0]), 0)
    return nodes


def _eval_tree(nodes: Sequence[_TreeNode], x: np.ndarray) -> np.ndarray:
    """Vectorized numpy evaluation of a shallow decision tree (~500x faster than Python row loop)."""
    out = np.empty(x.shape[0], dtype=np.float64)

    def _fill(node_idx: int, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        node = nodes[node_idx]
        if node.feature < 0:
            out[mask] = node.value
            return
        go_left = mask & (x[:, node.feature] <= node.threshold)
        _fill(node.left, go_left)
        _fill(node.right, mask & (~go_left))

    _fill(0, np.ones(x.shape[0], dtype=bool))
    return out


@dataclass(frozen=True)
class FactRerankerModel:
    """Compact serialized GBDT fact-level meta-classifier (`< 100 KiB` JSON, pure numpy)."""

    feature_names: tuple[str, ...]
    base_score: float
    learning_rate: float
    threshold: float
    trees: tuple[tuple[dict[str, Any], ...], ...]

    def predict_proba(self, features: Sequence[Sequence[float]]) -> np.ndarray:
        if not features:
            return np.zeros(0, dtype=np.float64)
        x = np.asarray(features, dtype=np.float64)
        logits = np.full(x.shape[0], self.base_score, dtype=np.float64)
        for raw_tree in self.trees:
            nodes = [
                _TreeNode(
                    int(n["feature"]),
                    float(n["threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                    float(n["value"]),
                )
                for n in raw_tree
            ]
            logits += self.learning_rate * _eval_tree(nodes, x)
        return _sigmoid_arr(logits)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FactRerankerModel:
        data: Mapping[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            feature_names=tuple(data["feature_names"]),
            base_score=float(data["base_score"]),
            learning_rate=float(data["learning_rate"]),
            threshold=float(data["threshold"]),
            trees=tuple(tuple(dict(n) for n in t) for t in data["trees"]),
        )


def fit_fact_reranker(
    features: Sequence[Sequence[float]],
    labels: Sequence[bool],
    *,
    sample_weights: Sequence[float] | None = None,
    group_ids: Sequence[str] | None = None,
    n_estimators: int = 35,
    learning_rate: float = 0.08,
    max_depth: int = 2,
    l2_leaf: float = 15.0,
    min_child_hess: float = 8.0,
    inner_folds: int = 4,
) -> FactRerankerModel:
    """Train a compact regularized GBDT fact reranker with article-balanced weights & inner-OOF threshold.

    - `sample_weights`: per-fact weights (e.g. `1 / sqrt(n_article_facts)` so one giant specimen
      article like 053 cannot dominate 45% of all splits).
    - `group_ids`: article IDs used for leak-free inner-CV threshold selection (optimizing balanced
      `0.5 * micro_f1 + 0.5 * macro_f1` on held-out inner folds, eliminating in-sample upward
      threshold bias).
    """
    if not features or len(features) != len(labels):
        raise ValueError("features and labels must have identical non-zero length")
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray([1.0 if lb else 0.0 for lb in labels], dtype=np.float64)
    sw = (
        np.ones(x.shape[0], dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    sw = sw * (x.shape[0] / max(1e-8, float(sw.sum())))  # Normalize mean weight to 1.0

    def _fit_trees(
        x_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray
    ) -> tuple[float, list[tuple[dict[str, Any], ...]]]:
        pos_rate = float(np.clip(np.sum(sw_tr * y_tr) / max(1e-8, float(np.sum(sw_tr))), 1e-4, 1.0 - 1e-4))
        base = math.log(pos_rate / (1.0 - pos_rate))
        logits = np.full(x_tr.shape[0], base, dtype=np.float64)
        out_trees: list[tuple[dict[str, Any], ...]] = []
        for _ in range(n_estimators):
            p = _sigmoid_arr(logits)
            g = (p - y_tr) * sw_tr
            h = np.clip(p * (1.0 - p), 1e-6, 0.25) * sw_tr
            nodes = _fit_tree(
                x_tr, g, h, max_depth=max_depth, min_child_hess=min_child_hess, l2_leaf=l2_leaf
            )
            if len(nodes) == 1 and abs(nodes[0].value) < 1e-6:
                break
            logits += learning_rate * _eval_tree(nodes, x_tr)
            out_trees.append(tuple(asdict(n) for n in nodes))
        return base, out_trees

    def _predict_raw(base: float, raw_trees: Sequence[Sequence[dict[str, Any]]], x_ev: np.ndarray) -> np.ndarray:
        logits = np.full(x_ev.shape[0], base, dtype=np.float64)
        for raw_tree in raw_trees:
            nodes = [
                _TreeNode(
                    int(n["feature"]),
                    float(n["threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                    float(n["value"]),
                )
                for n in raw_tree
            ]
            logits += learning_rate * _eval_tree(nodes, x_ev)
        return _sigmoid_arr(logits)

    # Fit full model
    base_score, trees = _fit_trees(x, y, sw)

    # Compute inner-OOF probabilities across article groups to calibrate threshold without upward bias
    if group_ids is not None and len(set(group_ids)) >= inner_folds:
        uniq_groups = sorted(set(group_ids))
        g_to_fold = {g_id: idx % inner_folds for idx, g_id in enumerate(uniq_groups)}
        folds_arr = np.asarray([g_to_fold[g_id] for g_id in group_ids], dtype=np.int64)
        oof_probs = np.zeros(x.shape[0], dtype=np.float64)
        for f in range(inner_folds):
            val_m = folds_arr == f
            tr_m = ~val_m
            if not np.any(val_m) or not np.any(tr_m):
                continue
            b_f, t_f = _fit_trees(x[tr_m], y[tr_m], sw[tr_m])
            oof_probs[val_m] = _predict_raw(b_f, t_f, x[val_m])
        cal_probs = oof_probs
    else:
        cal_probs = _predict_raw(base_score, trees, x)

    # Optimize balanced micro + macro F1 (weighted when no groups) over inner-OOF probabilities
    best_t, best_obj = 0.5, -1.0
    total_gold = float(y.sum())
    group_slices: list[np.ndarray] = []
    if group_ids is not None:
        by_g: dict[str, list[int]] = defaultdict(list)
        for i, g_id in enumerate(group_ids):
            by_g[g_id].append(i)
        group_slices = [np.asarray(idxs, dtype=np.int64) for idxs in by_g.values()]

    for t in np.linspace(0.20, 0.80, 61):
        pred = cal_probs >= t
        tp = float(np.sum(pred & (y > 0.5)))
        n_pred = float(np.sum(pred))
        micro_f1 = (2.0 * tp / (n_pred + total_gold)) if (n_pred + total_gold) > 0 else 0.0
        if group_slices:
            macro_vals = []
            for sl in group_slices:
                tp_g = float(np.sum(pred[sl] & (y[sl] > 0.5)))
                np_g = float(np.sum(pred[sl]))
                ng_g = float(np.sum(y[sl] > 0.5))
                if np_g + ng_g == 0:
                    macro_vals.append(1.0)
                else:
                    macro_vals.append(2.0 * tp_g / (np_g + ng_g))
            obj = 0.5 * micro_f1 + 0.5 * (sum(macro_vals) / len(macro_vals))
        else:
            obj = micro_f1
        if obj > best_obj:
            best_obj = obj
            best_t = float(t)

    return FactRerankerModel(
        feature_names=FACT_FEATURE_NAMES,
        base_score=base_score,
        learning_rate=learning_rate,
        threshold=round(best_t, 4),
        trees=tuple(trees),
    )


def rerank_article_records(
    doc: Document,
    runs: Sequence[Sequence[Record]],
    model: FactRerankerModel,
    *,
    threshold: float | None = None,
    mean_p_no: float = 0.0,
    context_vote: bool = True,
) -> list[dict[str, str]]:
    """Filter candidate facts across `runs` using `model` and reassemble clean records."""
    cands = extract_article_candidates(doc, runs, mean_p_no=mean_p_no)
    if not cands:
        return []
    probs = model.predict_proba([c.features for c in cands])
    thresh = model.threshold if threshold is None else threshold
    kept_counts: Counter[Fact] = Counter()
    for cand, prob in zip(cands, probs, strict=True):
        if float(prob) >= thresh:
            kept_counts[cand.fact] += 1
    if not kept_counts:
        return []

    text = article_text(doc)
    keyed_runs = with_taxon_keys(runs, text)
    out: list[dict[str, str]] = []
    left = Counter(kept_counts)
    for run in keyed_runs:
        for record in run:
            kept = dict(record)
            values = 0
            for column, fact in _facts(record):
                if left[fact] > 0:
                    left[fact] -= 1
                    values += 1
                else:
                    kept[column] = ""
            if values:
                out.append({k: v for k, v in kept.items() if v})
    if context_vote and out:
        from .selection import vote_context

        out = vote_context(out, keyed_runs)
    # Keep only records that have valid evidence link
    records = drop_taxon_keys(out)
    return [dict(r) for r, _ in linked_records(records, index_document(doc))]
