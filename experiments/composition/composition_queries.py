"""Frozen-probability compositional queries; no fitting or model loading.

The original R training support is SAME C, DIFFERENT M, SAME source.
Single-anchor mixed-M/C retrieval explicitly extends this support.  Parent/token
truth is used for design/evaluation ONLY, never to choose a scoring reference.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
from itertools import product
from math import isclose, isfinite, log
from typing import Mapping, Sequence


class ProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class Clip:
    sample_id: str
    source_key: str
    speaker_id: str
    M: str
    C: str
    parent_id: str


def adapt_original(row: Mapping) -> Clip:
    """Exact original CPS adapter. B alone is NOT silently treated as identity."""
    f = row.get("formation", {})
    parent = row.get("cps_factorial", {}).get("token_sha256")
    if not parent:
        raise ProtocolError(
            "Missing actual token_sha256; provide an explicit verified parent adapter"
        )
    return Clip(
        str(row["sample_id"]),
        str(row["source_key"]),
        str(row["speaker_id"]),
        str(f["decoder"]),
        str(f["channel"]),
        str(parent),
    )


def stable_key(*parts) -> str:
    return sha256("\0".join(map(str, parts)).encode()).hexdigest()


def same_parent(a: Clip, b: Clip) -> bool:
    return a.source_key == b.source_key and a.parent_id == b.parent_id


def original_r_support(a: Clip, b: Clip) -> bool:
    return a.source_key == b.source_key and a.C == b.C and a.M != b.M


def matching_count(allowed: Sequence[Sequence[bool]], cap: int = 2) -> int:
    """Count perfect matchings, capped at two; used ONLY on design truth."""
    n = len(allowed)
    dp = {0: 1}
    for i in range(n):
        nxt = {}
        for mask, count in dp.items():
            for j in range(n):
                if allowed[i][j] and not mask & (1 << j):
                    new = mask | (1 << j)
                    nxt[new] = min(cap, nxt.get(new, 0) + count)
        dp = nxt
    return dp.get((1 << n) - 1, 0)


def _compatible(query, attrs, factors=("M", "C", "R")):
    return all(query[f] == attrs[f] for f in factors)


def build_task(
    clips: Sequence[Clip],
    source_key: str,
    target_id: str,
    k: int = 8,
    seed: int = 20261204,
    anchor_id: str | None = None,
    alternative_C: str | None = None,
) -> dict:
    """K4 = target + three one-factor flips; K8 = complete binary cube.

    Default anchor is a known reference in the THIRD C, never a candidate.
    Thus R is an explicitly novel cross-C query, NOT an in-support R replay.
    Candidate ordering depends on metadata/hash only. All combinations must
    exist; incomplete sources are rejected, never silently relaxed.
    """
    if k not in (4, 8):
        raise ProtocolError("k must be 4 or 8")
    rows = [c for c in clips if c.source_key == source_key]
    by_id = {c.sample_id: c for c in rows}
    if len(by_id) != len(rows):
        raise ProtocolError("Duplicate sample_id")
    if len({c.speaker_id for c in rows}) != 1:
        raise ProtocolError("Source must map to one speaker")
    target = by_id[target_id]
    ms, cs, ps = (sorted({getattr(c, f) for c in rows}) for f in ("M", "C", "parent_id"))
    if len(ms) != 2 or len(ps) != 2 or len(cs) < 3:
        raise ProtocolError("Requires two M, two verified parents, >=3 C for disjoint anchor")
    alt_m = next(m for m in ms if m != target.M)
    alt_p = next(p for p in ps if p != target.parent_id)
    alt_c = alternative_C or next(c for c in cs if c != target.C)
    if alt_c not in cs or alt_c == target.C:
        raise ProtocolError("Invalid alternative_C")
    anchor_c = next(c for c in cs if c not in (target.C, alt_c))
    grid = {}
    for c in rows:
        key = (c.M, c.C, c.parent_id)
        if key in grid:
            raise ProtocolError("Ambiguous duplicate factorial cell")
        grid[key] = c
    anchor = by_id[anchor_id] if anchor_id else grid[(ms[0], anchor_c, ps[0])]
    tuples = (
        [
            (target.M, target.C, target.parent_id),
            (alt_m, target.C, target.parent_id),
            (target.M, alt_c, target.parent_id),
            (target.M, target.C, alt_p),
        ]
        if k == 4
        else list(product(ms, (target.C, alt_c), ps))
    )
    try:
        candidates = [grid[t] for t in tuples]
    except KeyError as e:
        raise ProtocolError(f"Missing registered cell {e}") from e
    if anchor.sample_id in {c.sample_id for c in candidates}:
        raise ProtocolError("Anchor must not occur among candidates (self-match shortcut)")
    candidates.sort(key=lambda c: stable_key(seed, source_key, target_id, k, c.sample_id))
    attrs = [{"M": c.M, "C": c.C, "R": same_parent(anchor, c)} for c in candidates]
    retrieval = {"M": target.M, "C": target.C, "R": same_parent(anchor, target)}
    query_order = sorted(
        range(k), key=lambda i: stable_key(seed, "query", candidates[i].sample_id)
    )
    assignment = [dict(attrs[i]) for i in query_order]
    support = [original_r_support(anchor, c) for c in candidates]
    request = {
        "schema": "composition_frozen_query_v1",
        "source_key": source_key,
        "speaker_id": target.speaker_id,
        "k": k,
        "task_id": stable_key(seed, source_key, target_id, k, alt_c, anchor.sample_id),
        "anchor_id": anchor.sample_id,
        "candidate_ids": [c.sample_id for c in candidates],
        "retrieval_query": retrieval,
        "assignment_queries": assignment,
        "r_scope": "original_support" if all(support) else "new_query_support_generalization",
    }
    # Kept separate: scorer cannot read candidate labels/parent IDs/truth IDs.
    truth = {
        "retrieval_answer": target.sample_id,
        "assignment_answers": [candidates[i].sample_id for i in query_order],
        "candidate_attributes": attrs,
        "r_in_original_support": support,
        "source_key": source_key,
        "speaker_id": target.speaker_id,
        "parent_semantics": "same_actual_upstream_token_within_source",
    }
    audit_truth(request, truth)
    return {
        "request": request,
        "truth": truth,
        "design": {
            "seed": seed,
            "anchor": asdict(anchor),
            "candidate_clips": [asdict(c) for c in candidates],
            "selection_uses_model_performance": False,
        },
    }


def audit_truth(request: Mapping, truth: Mapping) -> dict:
    """Require unique answer and all three necessary factors; no model scores."""
    attrs = truth["candidate_attributes"]
    q = request["retrieval_query"]
    exact = [i for i, a in enumerate(attrs) if _compatible(q, a)]
    if len(exact) != 1 or request["candidate_ids"][exact[0]] != truth["retrieval_answer"]:
        raise ProtocolError("Retrieval truth is not unique")
    witnesses = {}
    for dropped in ("M", "C", "R"):
        keep = tuple(f for f in ("M", "C", "R") if f != dropped)
        witnesses[dropped] = sum(_compatible(q, a, keep) for a in attrs)
        if witnesses[dropped] < 2:
            raise ProtocolError(f"{dropped} is not necessary for retrieval")
    queries = request["assignment_queries"]
    counts = {}
    for dropped in (None, "M", "C", "R"):
        keep = tuple(f for f in ("M", "C", "R") if f != dropped)
        counts[str(dropped)] = matching_count(
            [[_compatible(q, a, keep) for a in attrs] for q in queries]
        )
    if counts["None"] != 1 or any(counts[f] < 2 for f in ("M", "C", "R")):
        raise ProtocolError("Assignment lacks unique truth or global factor necessity")
    return {"retrieval_witness_counts": witnesses, "assignment_matching_counts_capped2": counts}


def require_original_r_support(task: Mapping) -> None:
    """Fail closed; do not use truth-selected references to repair support."""
    if not all(task["truth"]["r_in_original_support"]):
        raise ProtocolError(
            "Strict original R support incompatible with this mixed-M/C pool; "
            "truth-adaptive reference lookup is prohibited"
        )


def validate_registered_pairs(clips: Sequence[Clip], pairs: Sequence[Mapping]) -> int:
    """Optional audit that actual original pair labels agree with token truth."""
    by_id = {c.sample_id: c for c in clips}
    n = 0
    for row in pairs:
        if row["sample_id_a"] not in by_id or row["sample_id_b"] not in by_id:
            continue
        a, b = by_id[row["sample_id_a"]], by_id[row["sample_id_b"]]
        if not original_r_support(a, b):
            raise ProtocolError("Registered original pair outside declared R support")
        if bool(row["same_token_label"]) != same_parent(a, b):
            raise ProtocolError("Registered label disagrees with actual token identity")
        n += 1
    return n


def _prob(p: float) -> float:
    p = float(p)
    if not isfinite(p) or not 0 <= p <= 1:
        raise ProtocolError("Probabilities must be finite in [0,1]")
    return p


def probabilities_from_arrays(
    request: Mapping,
    sample_index: Mapping,
    p_M,
    p_C,
    r_probability,
    m_classes: Sequence[str],
    c_classes: Sequence[str],
):
    """Adapter for [N,2]/[N,3] arrays; R callable(index,index), ID-edge dict or [N,N].

    Class order MUST come from the frozen readout, never alphabetical guessing.
    Callable R permits on-demand edges and avoids allocating N squared.
    """
    pm, pc, pr = {}, {}, {}
    anchor = request["anchor_id"]
    ai = sample_index[anchor]
    for sid in request["candidate_ids"]:
        i = sample_index[sid]
        pm[sid] = {c: float(p_M[i][j]) for j, c in enumerate(m_classes)}
        pc[sid] = {c: float(p_C[i][j]) for j, c in enumerate(c_classes)}
        if callable(r_probability):
            value = r_probability(ai, i)
        elif isinstance(r_probability, Mapping):
            value = r_probability[(anchor, sid)]
        else:
            value = r_probability[ai][i]
        pr[(anchor, sid)] = float(value)
    return pm, pc, pr


def score_queries(
    request: Mapping, p_M: Mapping, p_C: Mapping, p_R: Mapping, factors=("M", "C", "R")
) -> dict:
    """NO truth argument. p_M[id][class], p_C[id][class], p_R[(anchor,id)].

    p_R is probability of same upstream token, supplied by a frozen predictor.
    Unweighted product of requested primitive probabilities, in log space.
    This is a ranking score, NOT a calibrated joint probability. No epsilon,
    clipping, query fitting, or metadata-based reference selection.
    """
    if not set(factors) <= {"M", "C", "R"} or not factors:
        raise ProtocolError("Invalid score factors")
    ids, anchor = request["candidate_ids"], request["anchor_id"]
    for table, factor in ((p_M, "M"), (p_C, "C")):
        if factor in factors:
            for sid in ids:
                if not isclose(
                    sum(_prob(p) for p in table[sid].values()), 1, rel_tol=0, abs_tol=1e-6
                ):
                    raise ProtocolError(f"{factor} class probabilities must sum to one")

    def one(q):
        out = []
        for sid in ids:
            vals = []
            if "M" in factors:
                vals.append(_prob(p_M[sid][q["M"]]))
            if "C" in factors:
                vals.append(_prob(p_C[sid][q["C"]]))
            if "R" in factors:
                same = _prob(p_R[(anchor, sid)])
                vals.append(same if q["R"] else 1 - same)
            out.append(sum(log(p) for p in vals) if all(p > 0 for p in vals) else float("-inf"))
        return out

    return {
        "retrieval": one(request["retrieval_query"]),
        "assignment": [one(q) for q in request["assignment_queries"]],
    }


def _top1(scores, ids):
    best = max(scores)
    ties = [i for i, s in enumerate(scores) if s == best]
    # Fixed metadata-independent hash order; never tune the tie rule on results.
    chosen = min(ties, key=lambda i: stable_key("tie-order-v1", ids[i]))
    return ids[chosen], len(ties) != 1 or not isfinite(best)


def predict(request: Mapping, scores: Mapping, tie_tolerance: float = 1e-12) -> dict:
    """Hungarian global assignment and independent-top1 control on same scores."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    ids = request["candidate_ids"]
    retrieval, rtie = _top1(scores["retrieval"], ids)
    independent = [_top1(row, ids) for row in scores["assignment"]]
    a = np.asarray(scores["assignment"], dtype=float)
    if a.shape != (len(ids), len(ids)) or np.isnan(a).any() or np.isposinf(a).any():
        raise ProtocolError("Invalid square log-score matrix")
    # Canonicalize both axes so chosen answers also survive input permutation.
    co = sorted(range(len(ids)), key=lambda i: stable_key("tie-order-v1", ids[i]))
    ro = sorted(
        range(len(ids)),
        key=lambda i: (
            request["assignment_queries"][i]["M"],
            request["assignment_queries"][i]["C"],
            request["assignment_queries"][i]["R"],
        ),
    )
    canonical = a[np.ix_(ro, co)]
    try:
        rr, cc = linear_sum_assignment(-canonical)
        optimum = float(canonical[rr, cc].sum())
    except ValueError:
        return {
            "retrieval_answer": retrieval,
            "retrieval_tie": rtie,
            "independent_answers": [x[0] for x in independent],
            "independent_ties": [x[1] for x in independent],
            "assignment_answers": None,
            "assignment_tie": True,
            "assignment_status": "no_positive_probability_perfect_matching",
        }
    tied = False
    for i, j in zip(rr, cc):
        alt = canonical.copy()
        alt[i, j] = -np.inf
        try:
            ar, ac = linear_sum_assignment(-alt)
            value = float(alt[ar, ac].sum())
            if isclose(value, optimum, rel_tol=0, abs_tol=tie_tolerance):
                tied = True
                break
        except ValueError:
            pass
    answers = [None] * len(ids)
    for i, j in zip(rr, cc):
        answers[ro[int(i)]] = ids[co[int(j)]]
    return {
        "retrieval_answer": retrieval,
        "retrieval_tie": rtie,
        "independent_answers": [x[0] for x in independent],
        "independent_ties": [x[1] for x in independent],
        "assignment_answers": answers,
        "assignment_tie": tied,
        "assignment_status": "ok",
        "assignment_log_score": optimum,
    }


def evaluate(task: Mapping, prediction: Mapping) -> dict:
    """Standard chosen-answer metrics, ties separately, and unambiguous metrics.

    Table 3 metrics: retrieval_top1 and assignment_exact. The separate
    *_unambiguous fields require a unique optimum.
    """
    t, p = task["truth"], prediction
    chosen_r = int(p["retrieval_answer"] == t["retrieval_answer"])
    chosen_a = int(p["assignment_answers"] == t["assignment_answers"])
    chosen_i = int(p["independent_answers"] == t["assignment_answers"])
    ua = int(not p["assignment_tie"] and chosen_a)
    ur = int(not p["retrieval_tie"] and chosen_r)
    ui = int(not any(p["independent_ties"]) and chosen_i)
    n = len(t["assignment_answers"])
    assigned = p["assignment_answers"] or [None] * n
    return {
        "task_id": task["request"]["task_id"],
        "source_key": t["source_key"],
        "speaker_id": t["speaker_id"],
        "retrieval_top1": chosen_r,
        "assignment_exact": chosen_a,
        "assignment_item": sum(x == y for x, y in zip(assigned, t["assignment_answers"])) / n,
        "independent_exact": chosen_i,
        "independent_item": sum(
            x == y for x, y in zip(p["independent_answers"], t["assignment_answers"])
        )
        / n,
        "retrieval_tie": int(p["retrieval_tie"]),
        "assignment_tie": int(p["assignment_tie"]),
        "independent_any_tie": int(any(p["independent_ties"])),
        "independent_item_tie_rate": sum(p["independent_ties"]) / n,
        "assignment_infeasible": int(p["assignment_status"] != "ok"),
        "retrieval_unambiguous": ur,
        "assignment_unambiguous_exact": ua,
        "independent_unambiguous_exact": ui,
        # Backward-compatible explicit unambiguous aliases, NOT primary.
        "retrieval_complete": ur,
        "assignment_complete": ua,
        "independent_complete": ui,
        "assignment_status": p["assignment_status"],
    }


def aggregate_units(records: Sequence[Mapping], unit="speaker_id") -> dict:
    """Average repeated tasks within source, then sources within speaker."""
    if unit not in ("source_key", "speaker_id") or not records:
        raise ProtocolError("Need records and source/speaker statistical unit")
    keys = (
        "retrieval_top1",
        "assignment_exact",
        "assignment_item",
        "independent_exact",
        "independent_item",
        "retrieval_tie",
        "assignment_tie",
        "independent_any_tie",
        "independent_item_tie_rate",
        "assignment_infeasible",
        "retrieval_unambiguous",
        "assignment_unambiguous_exact",
        "independent_unambiguous_exact",
    )
    sources = {}
    for r in records:
        sources.setdefault(r["source_key"], []).append(r)
    grouped = {}
    for source, rows in sources.items():
        if len({r["speaker_id"] for r in rows}) != 1:
            raise ProtocolError("Source mapped to multiple speakers")
        key = source if unit == "source_key" else rows[0]["speaker_id"]
        grouped.setdefault(key, []).append({k: sum(r[k] for r in rows) / len(rows) for k in keys})
    contributions = {
        u: {k: sum(x[k] for x in ss) / len(ss) for k in keys} for u, ss in grouped.items()
    }
    return {
        "unit": unit,
        "n_units": len(grouped),
        "n_sources": len(sources),
        "n_tasks_descriptive_only": len(records),
        "unit_contributions": contributions,
        "mean": {k: sum(x[k] for x in contributions.values()) / len(contributions) for k in keys},
    }
