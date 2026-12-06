# Experiments and released resources

This guide distinguishes executable code, pretrained models, and written
protocols. The [supplementary material](supplementary_material.pdf) is the
current paper supplement, dated 6 December 2026. Its S1–S6 audits extend the
historical analyses in Appendices A–I.

| Experiment | Available here | Scope |
| --- | --- | --- |
| Original CPSFactorial-v2 FAR core | Installed `sound-evidence` CLI, `src/sound_evidence/_core.py`, three `models/far_full_seed*.pt` files and paired configs | Training, embedding export, native M/C heads, and fixed M/C/R probes. These are the original 256-d models. |
| Paired WavLM backbone training | [Original scripts and usage](../experiments/wavlm/) | The 256-d paired FAR/CE stage. Supply the official WavLM checkpoint and registered manifests/audio. The later 64-d feature branch and its checkpoints are not included. |
| Expanded 300-speaker audit | Supplement S2 | Test construction, readouts, and uncertainty protocol. The later matched FAR/CE checkpoint cohort and complete evaluation inputs are not bundled. |
| Independent DAC/HiFi/MP3 audit | Supplement S1 | Ten paired models, fixed readouts/calibration, and 75-speaker confirmation. The target audio, 512-d evaluation pipeline, and matched checkpoints are not bundled. |
| Public task-wise comparison and single-encoder query reuse | Historical Appendix C and the main paper | Endpoint-specific task-wise checkpoints and single-encoder public-query reuse are distinct experiments. The current core checkpoints are not substitutes for those models. |
| Sensitivity, incomplete registries, appended processing, and matching | Supplements S3–S6 | Protocols, results, and limitations; these additional pipelines are not exposed through the packaged core CLI. |

## Running the released core

Start with the [README](../README.md). Checkpoint loading verifies SHA256
against the paired model JSON. Download the Git LFS files before inference.

Training and formal evaluation require compatible sample and relation
manifests and controlled audio; the synthetic demo only checks execution.
The original core verification is recorded in [VERIFY.json](../VERIFY.json).
The supplementary PDF reports paper results and does not imply that every
reported model or dataset is included in this repository.

## Licenses and provenance

The repository's code and bundled original FAR checkpoints use the
[MIT License](../LICENSE). Obtain third-party datasets and pretrained
backbones from their original providers under their own terms. The manuscript
PDF is a separate scholarly document.

[SOURCE_BINDINGS.json](../SOURCE_BINDINGS.json) records the original core
and checkpoint provenance. [RELEASE_MANIFEST.json](../RELEASE_MANIFEST.json)
lists distribution files and their SHA256 checksums; checkpoint sizes and
hashes describe the LFS payloads, rather than the small Git pointer files.
