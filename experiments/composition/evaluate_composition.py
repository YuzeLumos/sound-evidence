"""Evaluate frozen M/C/R predictions for one model and one query design."""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from composition_queries import (
    Clip,
    ProtocolError,
    aggregate_units,
    audit_truth,
    build_task,
    evaluate,
    original_r_support,
    predict,
    probabilities_from_arrays,
    same_parent,
    score_queries,
    stable_key,
)


def pair_units(clips, source):
    rows = [c for c in clips if c.source_key == source]
    ms = sorted({c.M for c in rows})
    cs = sorted({c.C for c in rows})
    ps = sorted({c.parent_id for c in rows})
    if len(ms) != 2 or len(cs) != 3 or len(ps) != 2:
        raise ValueError("Incomplete original factorial support")
    grid = {(c.M, c.C, c.parent_id): c for c in rows}
    if len(rows) != 12 or len(grid) != 12 or len({c.sample_id for c in rows}) != 12:
        raise ProtocolError(
            "Expected exactly one clip per (M, C, parent) cell and unique clip IDs"
        )
    if len({c.speaker_id for c in rows}) != 1:
        raise ProtocolError("A source must map to one speaker")
    # One fixed, hash-selected left parent per source. It is not a task outcome.
    pi = int(stable_key(20261204, "left-parent-panel", source), 16) % 2
    panel = ps[pi]
    other = ps[1 - pi]
    out = {}
    for m, c, r in product(ms, cs, (False, True)):
        a = grid[(m, c, panel)]
        b = grid[(next(x for x in ms if x != m), c, panel if r else other)]
        if not original_r_support(a, b) or same_parent(a, b) != r:
            raise ValueError("Primitive support or parent truth")
        pid = stable_key("ordered-recording-pair", a.sample_id, b.sample_id)
        out[(m, c, r)] = {
            "pair_id": pid,
            "sample_id_a": a.sample_id,
            "sample_id_b": b.sample_id,
            "M": m,
            "C": c,
            "R": r,
            "source_key": source,
            "speaker_id": a.speaker_id,
        }
    return out


def task_for(grid, target, k, alt_c):
    m, c, r = target
    ms = sorted({x[0] for x in grid})
    other_m = next(x for x in ms if x != m)
    keys = (
        [target, (other_m, c, r), (m, alt_c, r), (m, c, not r)]
        if k == 4
        else list(product(ms, (c, alt_c), (False, True)))
    )
    target_unit = grid[target]
    source = target_unit["source_key"]
    units = sorted(
        [grid[x] for x in keys],
        key=lambda x: stable_key(20261204, source, target, alt_c, k, x["pair_id"]),
    )
    attrs = [{f: u[f] for f in ("M", "C", "R")} for u in units]
    order = sorted(
        range(k), key=lambda i: stable_key(20261204, "assignment", units[i]["pair_id"])
    )
    ids = [u["pair_id"] for u in units]
    request = {
        "schema": "supported-recording-pair-composition/v1",
        "query_unit": "ordered_recording_pair",
        "source_key": source,
        "speaker_id": target_unit["speaker_id"],
        "k": k,
        "task_id": stable_key(20261204, "pair-query", source, target, alt_c, k),
        # Internal relation slot; it is not a reference recording or a truth lookup.
        "anchor_id": "pair_internal_relation",
        "candidate_ids": ids,
        "candidate_pairs": [
            {
                "pair_id": u["pair_id"],
                "sample_id_a": u["sample_id_a"],
                "sample_id_b": u["sample_id_b"],
            }
            for u in units
        ],
        "retrieval_query": {"M": m, "C": c, "R": r},
        "assignment_queries": [dict(attrs[i]) for i in order],
        "r_scope": "original_same-C_cross-M_within-source_primitive_support",
    }
    truth = {
        "retrieval_answer": target_unit["pair_id"],
        "assignment_answers": [ids[i] for i in order],
        "candidate_attributes": attrs,
        "r_in_original_support": [True] * k,
        "source_key": source,
        "speaker_id": target_unit["speaker_id"],
        "parent_semantics": "actual_token_identity_inside_each_ordered_recording_pair",
    }
    audit_truth(request, truth)
    return {"request": request, "truth": truth}


def pair_probabilities(request, sample_index, p_M, p_C, r_probability, m_classes, c_classes):
    pm = {}
    pc = {}
    pr = {}
    # These inputs contain known object IDs and requested conditions, no labels.
    for unit in request["candidate_pairs"]:
        pid = unit["pair_id"]
        ia = sample_index[unit["sample_id_a"]]
        ib = sample_index[unit["sample_id_b"]]
        pm[pid] = {c: float(p_M[ia, j]) for j, c in enumerate(m_classes)}
        pc[pid] = {c: float(p_C[ia, j]) for j, c in enumerate(c_classes)}
        pr[("pair_internal_relation", pid)] = float(r_probability(ia, ib))
    return pm, pc, pr


def tasks(clips, k=8, study="pairs"):
    """Build the 24 tasks per source for a fixed candidate count."""
    if not clips or k not in (4, 8) or study not in ("pairs", "stress"):
        raise ProtocolError("Expected one complete source, K=4 or 8 and a known study")
    source = clips[0].source_key
    if any(c.source_key != source for c in clips):
        raise ProtocolError("Supply one source at a time")
    grid = pair_units(clips, source)
    states = sorted({c.C for c in clips})
    if study == "pairs":
        for target in sorted(grid):
            for alt in states:
                if alt != target[1]:
                    yield task_for(grid, target, k, alt)
    else:
        for target in sorted(clips, key=lambda c: c.sample_id):
            for alt in states:
                if alt != target.C:
                    yield build_task(clips, source, target.sample_id, k, alternative_C=alt)


def evaluate_source(row, k=8, study="pairs", factors="MCR"):
    """Evaluate one complete source. Each matrix follows the input clip order."""
    clips = [Clip(**item) for item in row["clips"]]
    if not all(isinstance(v, str) and v for c in clips for v in vars(c).values()):
        raise ProtocolError("Every clip field must be a nonempty string")
    index = {c.sample_id: i for i, c in enumerate(clips)}
    ms, cs = row["m_classes"], row["c_classes"]
    pm, pc, pr = (np.asarray(row[name], dtype=float) for name in ("p_M", "p_C", "p_R"))
    if (
        len(ms) != 2
        or set(ms) != {c.M for c in clips}
        or len(cs) != 3
        or set(cs) != {c.C for c in clips}
    ):
        raise ProtocolError("Class lists must cover each registered label exactly once")
    if pm.shape != (12, 2) or pc.shape != (12, 3) or pr.shape != (12, 12):
        raise ProtocolError("Expected M, C, R shapes (12,2), (12,3), (12,12)")
    for matrix in (pm, pc, pr):
        if not np.isfinite(matrix).all() or (matrix < 0).any() or (matrix > 1).any():
            raise ProtocolError("Expected finite probabilities in [0,1]")
    for matrix in (pm, pc):
        if not np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-6):
            raise ProtocolError("Each class distribution must sum to one")
    adapter = pair_probabilities if study == "pairs" else probabilities_from_arrays
    for task in tasks(clips, k, study):
        request = task["request"]
        probs = adapter(request, index, pm, pc, lambda a, b: pr[a, b], ms, cs)
        scores = score_queries(request, *probs, factors=tuple(factors))
        yield evaluate(task, predict(request, scores))


def report(rows, k=8, study="pairs", factors="MCR"):
    records = []
    seen = set()
    for row in rows:
        group = list(evaluate_source(row, k, study, factors))
        source = group[0]["source_key"]
        if source in seen:
            raise ProtocolError("Repeated source in one model run")
        seen.add(source)
        records.extend(group)
    totals = aggregate_units(records, unit="source_key")
    return {
        "study": study,
        "k": k,
        "factors": factors,
        "sources": totals["n_sources"],
        "tasks": len(records),
        "mean": totals["mean"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="One JSON record per source")
    parser.add_argument("--study", choices=["pairs", "stress"], default="pairs")
    parser.add_argument("--k", type=int, choices=[4, 8], default=8)
    parser.add_argument("--factors", choices=["MCR", "MC", "MR", "CR", "R"], default="MCR")
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8-sig") as f:
        rows = (json.loads(line) for line in f if line.strip())
        print(json.dumps(report(rows, args.k, args.study, args.factors), indent=2))


if __name__ == "__main__":
    main()
