# CPSFactorial-v2 on 300 held-out speakers

Run the numerical check from the repository root with Python 3.11+ and its standard library.

```sh
python experiments/audit300/check.py
```

The evaluation uses 300 sources from 300 speakers, 3,600 clips, 3,600
relation pairs, and 5,400 path-change pairs. The three paired training
seeds are 20260713, 20260714, and 20260715.

## Which FAR result should I expect?

| Comparison | CPS | Path-change Macro-F1 |
| --- | ---: | ---: |
| FAR with paired heads, Table 2 | 0.672 | 0.821 |
| Same-semantics CE, Table 2 | 0.316 | 0.747 |
| FAR in the main comparison, Tables 1 and 2 | 0.670 | 0.816 |

The first two rows compare geometric supervision with classification
using the same structural labels. Subtracting the CE result within each
seed and then averaging gives +0.355561 CPS and +0.073674 Macro-F1
(7.4 percentage points). The last row belongs to the separate main
comparison. The paired runs have distinct checkpoints even though their
seed numbers coincide with those in the main comparison.

## How the check works

For each audited cue (M, C, R), the embedding gain is the reduction in
cross-entropy relative to the label prior. Divide by the corresponding
waveform-reference gain. Take the smallest of the three ratios **within
each seed**, then average these minima across seeds. Leave ratios outside
[0, 1] intact. The three minima for paired FAR are approximately 0.957
(C), 0.084 (R), and 0.975 (C). Taking the minimum of the three column
averages would hide the second seed's weak relation signal.

[seed_metrics.csv](seed_metrics.csv) contains aggregate score records
from the expanded evaluation. Empty fields indicate unavailable or
inapplicable values. The `main` and `matched` rows provide both sets
of gains. The `reference` rows provide retention ratios directly.
Endpoint-specific models use separate encoders and have no joint CPS.
Frozen WavLM contributes a single fixed model. The `ablation` rows
provide per-seed CPS and path scores directly.

[table1.csv](table1.csv) gives the five aggregate rows of Table 1.
The check recomputes mean retention ratios, CPS where defined, and mean
path-change Macro-F1 against this file. It also checks all ten rows in
the 300-speaker portion of Table 2 against the paper's rounded results.
M/C balanced accuracies and R AUROC are supplied as aggregates. The PI,
LT and chain verification columns are the separately reported values at
paper precision.

These files contain no audio, identities, or individual predictions.
The script checks aggregation of the archived results. Recomputing
per-seed F1 from predictions, refitting probes, and reproducing joint
source/seed confidence intervals require additional data. See
[Supplement S2](../../docs/supplementary_material.pdf) for the protocol.
The 75-speaker DAC/HiFi experiment uses a different registry and is outside
this check.
