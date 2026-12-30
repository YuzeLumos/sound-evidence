# Experiments and released resources

Use this guide to choose a starting point. The [supplement](supplementary_material.pdf)
documents the protocols in audits S1–S6 and the historical analyses in
Appendices A–I. See [all seven figures](../figures/) for the paper artwork,
the numeric inputs to the plots and the offline drawing script.

## What can I run?

| Question | Start here | Inputs and scope |
| --- | --- | --- |
| Can I extract embedding vectors? | [Demo and prediction commands](../README.md#install-and-run-a-real-checkpoint) | Three original 256-d FAR checkpoints with their native M/C heads and paired configs. |
| How are the variants and pairs made? | [Factorial audio preparation](../experiments/factorial/) | Supply licensed source audio, compatible metadata, codec models and tools. |
| How do I train and evaluate the core? | [Registered CLI](../README.md#registered-training-and-mcr-evaluation) | Full-grid sample and relation manifests and the corresponding controlled audio. |
| Can I check the 300-speaker comparison? | [Tables 1 and 2](../experiments/audit300/) | The script recomputes the within-run minimum and cohort means from the released measurements. |
| Is the improvement present with a different mechanism? | [Table 2 on DAC/HiFi](../results/table2_dac75.csv) | Ten paired runs on 75 new speakers. See S1 for calibration and transfer conditions. |
| What happens when one encoder is reused? | [Table 3](../results/table3_reuse.csv) | Five public AUROC columns plus retrieval and assignment. The [composition evaluator](../experiments/composition/) accepts frozen predictions. |
| What happens when the relation is omitted? | [Cue combinations](../results/composition.csv) | Two panels with four or eight candidates and five subsets of M, C and R. |
| What does the WavLM feature control show? | [Table 4](../results/table4_backbone.csv) | Five paired runs per configuration. See [256-d training](../experiments/wavlm/) and [feature controls](../experiments/wavlm_features/) for implementation details. |
| How do the probes, capacity and recording conditions affect the results? | [Figures 5–7](../figures/) | Rebuild the plots from the released summary measurements. |

Run the [two standard-library checks](../results/) to calculate the numbers
without model downloads. The [composition tests](../experiments/composition/)
use synthetic probabilities to check how scores and ties are handled.

## Scope

The bundled model weights come from the original controlled training run.
The later matched FAR/CE, independent-registry, public-query and WavLM
experiments include additional model cohorts. The model-level CSV files
support recalculation of reported point estimates. Training all models or
repeating the joint source/seed uncertainty analysis requires additional
inputs. The supplementary sensitivity, sparse registry, appended processing
and matching protocols are described in S3–S6.

## Provenance

[SOURCE_BINDINGS.json](../SOURCE_BINDINGS.json) identifies the original core
and its model sources. [VERIFY.json](../VERIFY.json) records validation of
that original release. [RELEASE_MANIFEST.json](../RELEASE_MANIFEST.json)
lists distribution files and SHA-256 checksums, with payload hashes for
Git LFS files. See [NOTICE](../NOTICE) for the scope of the license.
