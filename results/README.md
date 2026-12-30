# Recalculate the reported results

From the repository root, run both checks with Python 3.11 or newer. Only the
standard library is needed. These checks start from model-level measurements,
so you can use them without downloading checkpoints or speech.

```sh
python experiments/audit300/check.py
python results/check.py
```

The first command checks the [300-speaker audit](../experiments/audit300/).
The second checks the independent registry, the public and compositional queries,
and the feature controls. All CSV scores here are fractions. Means are computed
before rounding. Each paired comparison matches seeds within its own cohort.

## Reading the files

| File | Rows | Unit of observation |
| --- | ---: | --- |
| [table2_dac75.csv](table2_dac75.csv) | 20 | One objective and seed under the primary cross-fitted calibration on 75 new speakers. |
| [table3_reuse.csv](table3_reuse.csv) | 30 | One frozen encoder evaluated on five public queries and two eight-candidate composition settings. |
| [composition.csv](composition.csv) | 400 | One of 20 matched encoders, two panels, five cue sets and two pool sizes. |
| [table4_backbone.csv](table4_backbone.csv) | 60 | One of five paired training seeds, two registries, three feature choices and two objectives. |

### Table 2. Independent registry

The 75-speaker DAC/HiFi/MP3 audit uses its own fitted readouts and calibration
protocol. For each encoder, take the minimum of the three retention ratios
before averaging over seeds. FAR and same-semantics CE yield mean CPS of
0.419 and 0.298. The corresponding path-change Macro-F1 scores are 0.825 and
0.793. Supplement S1 describes the data split and paired intervals.

### Table 3. One encoder per row of measurements

The `pretrained1` cohort contains one frozen WavLM model. The three training
seeds in `canonical3` compare Joint CE, Joint + Pair and FAR. The separate
`prefix50_paired10` cohort pairs FAR with CE using the same state and
transition labels. Pooling the two FAR rows would change the comparison.

AD is evaluated on ASVspoof 2019 LA. SA, SV and Open use MLAAD. PI uses
CodecFake+. AD, SA and PI fit linear readouts on target training data.
SV uses cosine similarity to verify a shared generator. Open uses a
known-class neighbor bank with development-selected k. All five columns
report AUROC. Figure 4 follows a different task-wise training protocol.

The two composition panels use frozen primitive probabilities. In
`ordered_recording_pair` both endpoints share a processing state.
`single_anchor_stress` tests cross-state pairs. The top1 and exact columns
in the reuse CSV refer to the supported eight-candidate setting with all
three cues. The stress columns are separate. The second check also compares
these values with the corresponding per-seed records in the full composition CSV.

| Eight-candidate task | FAR | Same-semantics CE |
| --- | ---: | ---: |
| Retrieval Top-1 | 84.97% | 71.18% |
| Complete assignment Exact | 64.48% | 38.89% |
| Cross-state stress test, Exact | 0.14% | 3.46% |

M denotes mechanism, C processing state and R the relation between endpoints.
Dropping R lowers FAR retrieval to 49.71%. The assignment tie rate records
how often the optimum is nonunique. See the [scoring code](../experiments/composition/)
to evaluate your own primitive predictions.

### Table 4. WavLM features

The development-selected 256-dimensional model is frozen before adding a
64-dimensional late or early feature branch. The two 320-dimensional arms
control for capacity. M and C use balanced accuracy. R uses mean within-source
AUROC. The DAC readouts use 96 labeled target sources. This differs from the
Table 2 transfer protocol. Negative CPS values are retained because finite
probes can perform worse than the prior.

These files support point estimates and paired differences. Repeating the
source-level bootstrap requires source-level predictions. No audio, identity
lists, individual predictions or private checkpoint paths appear in these files.
