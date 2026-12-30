"""Synthetic predictions for a complete toy factorial grid."""

from dataclasses import asdict
from itertools import product
import unittest
from composition_queries import Clip, ProtocolError
from evaluate_composition import report, tasks


def synthetic_row(source="toy"):
    """Make idealized primitive predictions with deliberately unsorted class lists."""
    ms, cs = ["m1", "m0"], ["c2", "c0", "c1"]
    clips = [
        Clip(str(i), source, "speaker", m, c, p)
        for i, (m, c, p) in enumerate(product(ms, cs, ["p0", "p1"]))
    ]
    return {
        "clips": [asdict(c) for c in clips],
        "m_classes": ms,
        "c_classes": cs,
        "p_M": [[0.99 if m == c.M else 0.01 for m in ms] for c in clips],
        "p_C": [[0.98 if state == c.C else 0.01 for state in cs] for c in clips],
        "p_R": [[0.99 if a.parent_id == b.parent_id else 0.01 for b in clips] for a in clips],
    }


class PairTests(unittest.TestCase):
    def test_pair_design(self):
        clips = [Clip(**c) for c in synthetic_row()["clips"]]
        by = {c.sample_id: c for c in clips}
        for k in (4, 8):
            batch = list(tasks(clips, k))
            self.assertEqual(len(batch), 24)
            for task in batch:
                req = task["request"]
                self.assertEqual(len(set(req["candidate_ids"])), k)
                for pair in req["candidate_pairs"]:
                    a, b = by[pair["sample_id_a"]], by[pair["sample_id_b"]]
                    self.assertEqual(a.C, b.C)
                    self.assertNotEqual(a.M, b.M)
                    self.assertEqual(set(pair), {"pair_id", "sample_id_a", "sample_id_b"})

    def test_perfect_predictions(self):
        for study in ("pairs", "stress"):
            for k in (4, 8):
                result = report([synthetic_row()], k, study)
                self.assertEqual(result["tasks"], 24)
                self.assertEqual(result["mean"]["retrieval_top1"], 1)
                self.assertEqual(result["mean"]["assignment_exact"], 1)

    def test_inverted_relation(self):
        row = synthetic_row()
        row["p_R"] = [[1 - x for x in line] for line in row["p_R"]]
        result = report([row])["mean"]
        self.assertEqual(result["retrieval_top1"], 0)
        self.assertEqual(result["assignment_exact"], 0)
        both = report([row, synthetic_row("other")])
        self.assertEqual(both["mean"]["assignment_exact"], 0.5)

    def test_factor_omission(self):
        for keep in ("MC", "MR", "CR"):
            self.assertEqual(report([synthetic_row()], factors=keep)["mean"]["assignment_tie"], 1)

    def test_invalid_inputs(self):
        for key, value in [("p_R", []), ("m_classes", ["m0", "m0"])]:
            with self.assertRaises(ProtocolError):
                report([{**synthetic_row(), key: value}])
        row = synthetic_row()
        row["clips"][1] = row["clips"][0]
        with self.assertRaises(ProtocolError):
            report([row])
        with self.assertRaises(ProtocolError):
            report([synthetic_row(), synthetic_row()])


if __name__ == "__main__":
    unittest.main()
