"""Small synthetic fixture only: no real test, audio, features, or weights."""

import copy
import unittest
from itertools import product
from composition_queries import (
    Clip,
    ProtocolError,
    adapt_original,
    aggregate_units,
    audit_truth,
    build_task,
    evaluate,
    predict,
    require_original_r_support,
    score_queries,
    validate_registered_pairs,
    probabilities_from_arrays,
)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.clips = [
            Clip(f"s:{m}:{c}:{b}", "source", "speaker", m, c, b)
            for m, c, b in product(
                ("native", "vocos"), ("aac", "none", "opus"), ("token0", "token1")
            )
        ]

    def probabilities(self, task):
        by = {c.sample_id: c for c in self.clips}
        anchor = by[task["request"]["anchor_id"]]
        pm, pc, pr = {}, {}, {}
        for sid in task["request"]["candidate_ids"]:
            c = by[sid]
            pm[sid] = {m: 0.99 if m == c.M else 0.01 for m in ("native", "vocos")}
            pc[sid] = {v: 0.98 if v == c.C else 0.01 for v in ("aac", "none", "opus")}
            pr[(anchor.sample_id, sid)] = 0.99 if anchor.parent_id == c.parent_id else 0.01
        return pm, pc, pr

    def test_k4_k8_truth_all_centres_and_oracle(self):
        for k in (4, 8):
            for clip in self.clips:
                task = build_task(self.clips, "source", clip.sample_id, k)
                a = audit_truth(task["request"], task["truth"])
                self.assertTrue(all(n >= 2 for n in a["retrieval_witness_counts"].values()))
                pm, pc, pr = self.probabilities(task)
                pred = predict(task["request"], score_queries(task["request"], pm, pc, pr))
                result = evaluate(task, pred)
                self.assertEqual(
                    [
                        result[x]
                        for x in (
                            "retrieval_complete",
                            "assignment_complete",
                            "independent_complete",
                        )
                    ],
                    [1, 1, 1],
                )

    def test_each_dropped_factor_leaves_ambiguity(self):
        for k in (4, 8):
            t = build_task(self.clips, "source", self.clips[0].sample_id, k)
            p = self.probabilities(t)
            for dropped in ("M", "C", "R"):
                scores = score_queries(
                    t["request"], *p, factors=tuple(f for f in ("M", "C", "R") if f != dropped)
                )
                pred = predict(t["request"], scores)
                self.assertTrue(pred["retrieval_tie"])
                self.assertTrue(pred["assignment_tie"])

    def test_candidate_and_query_permutation_invariance(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 8)
        p = self.probabilities(t)
        old = predict(t["request"], score_queries(t["request"], *p))
        r = copy.deepcopy(t["request"])
        r["candidate_ids"].reverse()
        r["assignment_queries"].reverse()
        new = predict(r, score_queries(r, *p))
        self.assertEqual(old["retrieval_answer"], new["retrieval_answer"])
        self.assertEqual(old["assignment_answers"], list(reversed(new["assignment_answers"])))

    def test_support_rejects_and_registered_truth_checks(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 4)
        self.assertEqual(t["request"]["r_scope"], "new_query_support_generalization")
        with self.assertRaises(ProtocolError):
            require_original_r_support(t)
        pair = {
            "sample_id_a": "s:native:aac:token0",
            "sample_id_b": "s:vocos:aac:token0",
            "same_token_label": 1,
        }
        self.assertEqual(validate_registered_pairs(self.clips, [pair]), 1)
        pair["same_token_label"] = 0
        with self.assertRaises(ProtocolError):
            validate_registered_pairs(self.clips, [pair])

    def test_no_silent_identity_fallback_or_missing_cell(self):
        with self.assertRaises(ProtocolError):
            adapt_original({"formation": {"bandwidth_kbps": 1.5}})
        with self.assertRaises(ProtocolError):
            build_task(
                [c for c in self.clips if c.sample_id != "s:vocos:none:token1"],
                "source",
                self.clips[0].sample_id,
                8,
            )

    def test_zero_probabilities_not_clipped(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 8)
        pm, pc, pr = self.probabilities(t)
        for sid in pm:
            pm[sid] = {"native": 1, "vocos": 0}
        pred = predict(t["request"], score_queries(t["request"], pm, pc, pr))
        self.assertEqual(pred["assignment_status"], "no_positive_probability_perfect_matching")
        self.assertEqual(evaluate(t, pred)["assignment_complete"], 0)

    def test_cluster_unit_not_candidate_count(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 4)
        p = predict(t["request"], score_queries(t["request"], *self.probabilities(t)))
        record = evaluate(t, p)
        a = aggregate_units([record, record])
        self.assertEqual(a["n_units"], 1)
        self.assertEqual(a["n_tasks_descriptive_only"], 2)

    def test_array_adapter_preserves_readout_class_order(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 8)
        pm, pc, pr = self.probabilities(t)
        ids = [c.sample_id for c in self.clips]
        ix = {sid: i for i, sid in enumerate(ids)}
        # Deliberately reverse order, so alphabetical assumptions would fail.
        ms, cs = ["vocos", "native"], ["opus", "none", "aac"]
        ma = [[pm.get(sid, {m: 0.5 for m in ms})[m] for m in ms] for sid in ids]
        ca = [[pc.get(sid, {c: 1 / 3 for c in cs})[c] for c in cs] for sid in ids]
        out = probabilities_from_arrays(
            t["request"], ix, ma, ca, lambda a, b: pr[(ids[a], ids[b])], ms, cs
        )
        self.assertEqual(out, (pm, pc, pr))

    def test_tied_chosen_assignment_is_permutation_invariant(self):
        t = build_task(self.clips, "source", self.clips[0].sample_id, 8)
        probs = self.probabilities(t)
        scores = score_queries(t["request"], *probs, factors=("R",))
        old = predict(t["request"], scores)
        r = copy.deepcopy(t["request"])
        r["candidate_ids"].reverse()
        r["assignment_queries"].reverse()
        new = predict(r, score_queries(r, *probs, factors=("R",)))
        self.assertTrue(old["assignment_tie"])
        self.assertEqual(old["retrieval_answer"], new["retrieval_answer"])
        self.assertEqual(old["assignment_answers"], list(reversed(new["assignment_answers"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
