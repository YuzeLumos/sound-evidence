"""Recalculate the 75-speaker, reuse, assignment and backbone point estimates."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def read(name, identifiers, metrics):
    groups = defaultdict(dict)
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != [*identifiers, "seed", *metrics]:
            raise ValueError(f"{name}: unexpected column names")
        for row in reader:
            key = tuple(row[col] for col in identifiers)
            seed = row["seed"]
            if not seed or seed in groups[key]:
                raise ValueError(f"Missing or duplicate seed in {key}: {seed}")
            values = {m: float(row[m]) for m in metrics}
            for m, value in values.items():
                if not math.isfinite(value):
                    raise ValueError(f"{key} {m} is not finite")
                if m != "CPS" and not m.startswith("rho_") and not 0 <= value <= 1:
                    raise ValueError(f"{key} {m} outside [0,1]")
            groups[key][seed] = values
    return dict(groups)


def verify(groups, metrics, targets):
    if set(groups) != set(targets):
        raise ValueError("Unexpected or missing method / cohort")
    print(" | ".join(metrics))
    for key, (n, *expected) in targets.items():
        models = groups[key]
        means = [fmean(r[m] for r in models.values()) for m in metrics]
        if len(models) != n or [round(m, 3) for m in means] != expected:
            raise ValueError(f"{key}: observed n={len(models)}, means={means}")
        print(" / ".join(key), " ".join(f"{m:.3f}" for m in means))


def paired(far, ce, metric, expected, digits, all_positive=False):
    if far.keys() != ce.keys():
        raise ValueError("The methods must have identical seed sets")
    diffs = [far[k][metric] - ce[k][metric] for k in sorted(far)]
    if round(fmean(diffs), digits) != expected or (all_positive and min(diffs) <= 0):
        raise ValueError(f"Unexpected paired effect for {metric}: {diffs}")
    print(f"  FAR minus CE: {metric} {fmean(diffs):+.6f}")


def check_dac():
    print("\nTable 2: DAC/HiFi, 75 speakers")
    rho = ["rho_M", "rho_C", "rho_R"]
    metrics = ["CPS", "PathF1"]
    arms = read("table2_dac75.csv", ["method"], rho + metrics)
    for models in arms.values():
        for r in models.values():
            if not math.isclose(r["CPS"], min(r[k] for k in rho), abs_tol=1e-10):
                raise ValueError("CPS must be the minimum within a run")
    verify(arms, metrics, {
        ("SameSemCE",): (10, .298, .793),
        ("FAR",): (10, .419, .825),
    })
    paired(arms["FAR",], arms["SameSemCE",], "CPS", .121, 3)
    paired(arms["FAR",], arms["SameSemCE",], "PathF1", .032, 3)


def check_reuse():
    print("\nTable 3: reuse with a frozen encoder")
    metrics = ["AD", "SA", "SV", "PI", "Open", "top1", "exact"]
    groups = read("table3_reuse.csv", ["cohort", "method"],
                  metrics + ["stress_top1", "stress_exact"])
    verify(groups, metrics, {
        ("pretrained1", "Frozen WavLM"): (1, .988, .980, .606, .610, .591, .696, .837),
        ("canonical3", "Joint CE"): (3, .810, .972, .764, .702, .529, .509, .095),
        ("canonical3", "Joint + Pair"): (3, .827, .974, .774, .717, .531, .522, .095),
        ("canonical3", "FAR"): (3, .825, .975, .781, .704, .532, .790, .562),
        ("prefix50_paired10", "SameSemCE"): (10, .826, .976, .753, .674, .504, .712, .389),
        ("prefix50_paired10", "FAR"): (10, .837, .977, .770, .700, .516, .850, .645),
    })
    far = groups["prefix50_paired10", "FAR"]
    ce = groups["prefix50_paired10", "SameSemCE"]
    paired(far, ce, "top1", .1379, 4, all_positive=True)
    paired(far, ce, "exact", .2559, 4, all_positive=True)
    for group, expected in [(far, .0014), (ce, .0346)]:
        if round(fmean(r["stress_exact"] for r in group.values()), 4) != expected:
            raise ValueError("Cross-state stress result changed")
    return groups


def check_composition(reuse):
    metrics = ["retrieval_top1", "assignment_exact", "assignment_tie"]
    by_query = read("composition.csv", ["panel", "factors", "k", "method"], metrics)
    for panel, prefix in [("ordered_recording_pair", ""), ("single_anchor_stress", "stress_")]:
        for method in ["FAR", "SameSemCE"]:
            ref = reuse["prefix50_paired10", method]
            for k in ["4", "8"]:
                for factors in ["MCR", "MC", "MR", "CR", "R"]:
                    data = by_query[panel, factors, k, method]
                    if data.keys() != ref.keys():
                        raise ValueError("Unexpected seed cohort in composition")
                    if factors == "MCR" and k == "8":
                        for seed, model in data.items():
                            if (model["retrieval_top1"] != ref[seed][prefix + "top1"]
                                    or model["assignment_exact"] != ref[seed][prefix + "exact"]):
                                raise ValueError("Contradictory K=8 results")
                    if factors in ["MC", "MR", "CR"] and k == "8" and not prefix:
                        if any(m["assignment_tie"] != 1 for m in data.values()):
                            raise ValueError("Two-cue assignment tie rate changed")
    mc = by_query["ordered_recording_pair", "MC", "8", "FAR"]
    if len(by_query) != 40 or round(fmean(v["retrieval_top1"] for v in mc.values()), 4) != .4971:
        raise ValueError("Unexpected ablation results")
    print("  Cross-state Exact: 0.14% vs 3.46%. Without R, FAR Top-1: 49.71%.")


def check_backbone():
    print("\nTable 4: five paired training runs, development-selected checkpoints")
    metrics = ["BAcc_M", "BAcc_C", "SourceAUROC_R", "CPS", "PathF1"]
    groups = read("table4_backbone.csv", ["registry", "features", "dimension", "objective"], metrics)
    source, dac = "CPSFactorial-v2", "DAC/HiFi"
    verify(groups, metrics, {
        (source, "Late", "256", "CE"): (5, .736, .394, .954, .015, .674),
        (source, "Late", "256", "FAR"): (5, .730, .397, .964, .015, .667),
        (source, "Late + late", "320", "CE"): (5, .732, .392, .886, -.729, .598),
        (source, "Late + late", "320", "FAR"): (5, .732, .392, .949, .010, .654),
        (source, "Late + early", "320", "CE"): (5, .952, .691, .942, .356, .875),
        (source, "Late + early", "320", "FAR"): (5, .948, .688, .957, .356, .898),
        (dac, "Late", "256", "CE"): (5, .596, .533, .998, .011, .702),
        (dac, "Late", "256", "FAR"): (5, .580, .534, .999, .012, .711),
        (dac, "Late + late", "320", "CE"): (5, .590, .520, .994, .009, .688),
        (dac, "Late + late", "320", "FAR"): (5, .586, .531, .988, .009, .682),
        (dac, "Late + early", "320", "CE"): (5, .901, .578, 1., .070, .844),
        (dac, "Late + early", "320", "FAR"): (5, .906, .598, 1., .076, .830),
    })
    if any(set(row) != {str(n) for n in range(2026120501, 2026120506)} for row in groups.values()):
        raise ValueError("Unmatched backbone seeds")
    arms = [groups[source, "Late + early", "320", objective] for objective in ["FAR", "CE"]]
    paired(*arms, "PathF1", .0228, 4, all_positive=True)
    paired(*arms, "SourceAUROC_R", .0148, 4)


if __name__ == "__main__":
    check_dac()
    check_composition(check_reuse())
    check_backbone()
    print("\nAll point-estimate checks passed.")
