"""Recalculate CPS from the released gains and compare aggregate values with the paper."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
SEEDS = {"20260713", "20260714", "20260715"}
CUES = ("M", "C", "R")

# Table 2, restricted to the 300-speaker registry (CPS, Path-Chg. Macro-F1).
PUBLISHED = {
    ("main", "Joint CE"): (0.001, 0.671),
    ("main", "Joint + SupCon"): (0.001, 0.672),
    ("main", "Joint + Pair"): (-0.009, 0.669),
    ("matched", "Same-semantics CE"): (0.316, 0.747),
    ("matched", "FAR"): (0.672, 0.821),
    ("main", "FAR"): (0.670, 0.816),
    ("ablation", "w/o state"): (0.046, 0.714),
    ("ablation", "w/o transition"): (0.022, 0.692),
    ("ablation", "Random groups"): (0.750, 0.812),
    ("ablation", "Label shuffle"): (0.019, 0.686),
}


def read_rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_close(actual, expected, message):
    check(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
          f"{message} ({actual} vs. {expected})")


def score(row):
    name = row["method"]
    path = float(row["Path_F1"])
    check(0 <= path <= 1, f"Invalid Path F1 for {name}")
    result = {"Path_F1": path}
    if row["cohort"] == "ablation":
        # The ablation summaries retain minima but omit individual cue gains.
        result["CPS"] = float(row["CPS"])
        return result

    for cue in CUES:
        field = f"rho_{cue}"
        ratio = float(row[field])
        if row["cohort"] in ("main", "matched"):
            ref = float(row[f"reference_{cue}"])
            check(math.isfinite(ref) and ref > 0, f"Undefined reference for {name}, {cue}")
            computed = float(row[f"gain_{cue}"]) / ref
            check_close(computed, ratio, f"Inconsistent ratio for {name}, {cue}")
            ratio = computed
        result[field] = ratio

    if name == "Endpoint-specific":
        check(row["CPS"] == "", "Separate encoders have no joint CPS")
    else:
        result["CPS"] = min(result[f"rho_{cue}"] for cue in CUES)
        check_close(result["CPS"], float(row["CPS"]), f"Inconsistent CPS for {name}")
    return result


def main():
    groups = defaultdict(dict)
    for row in read_rows("seed_metrics.csv"):
        key = row["cohort"], row["method"]
        seed = row["seed"]
        check(seed not in groups[key], f"Duplicate seed {seed} for {key}")
        groups[key][seed] = score(row)

    expected = set(PUBLISHED) | {("reference", "Endpoint-specific"), ("reference", "Frozen WavLM")}
    check(set(groups) == expected, "Unexpected or missing methods")
    means = {}
    for key, models in groups.items():
        seeds = {""} if key[1] == "Frozen WavLM" else SEEDS
        check(set(models) == seeds, f"Wrong replicates for {key}")
        metrics = next(iter(models.values()))
        means[key] = {k: fmean(r[k] for r in models.values()) for k in metrics}

    table = list(read_rows("table1.csv"))
    check(len(table) == 5 and {r["method"] for r in table} ==
          {"Endpoint-specific", "Frozen WavLM", "Joint CE", "Joint + Pair", "FAR"},
          "Unexpected Table 1 rows")
    for row in table:
        name = row["method"]
        cohort = "reference" if name in ("Endpoint-specific", "Frozen WavLM") else "main"
        for metric, value in means[cohort, name].items():
            check_close(value, float(row[metric]), f"Table 1 mismatch for {name}, {metric}")
        if name == "Endpoint-specific":
            check(row["CPS"] == "", "Unexpected joint CPS in Table 1")

    print(f"{'Cohort':<12}{'Method':<22}{'CPS':>8}{'Path F1':>10}")
    for key, published in PUBLISHED.items():
        scores = means[key]
        pair = (scores["CPS"], scores["Path_F1"])
        check(tuple(round(x, 3) for x in pair) == published, f"Table 2 mismatch for {key}")
        print(f"{key[0]:<12}{key[1]:<22}{pair[0]:8.3f}{pair[1]:10.3f}")

    far, ce = groups["matched", "FAR"], groups["matched", "Same-semantics CE"]
    for metric, target in (("CPS", 0.356), ("Path_F1", 0.074)):
        delta = fmean(far[s][metric] - ce[s][metric] for s in sorted(SEEDS))
        check(round(delta, 3) == target, f"Mismatch in matched {metric} difference")
        print(f"Paired FAR minus CE, {metric} = {delta:+.6f}")


if __name__ == "__main__":
    main()
