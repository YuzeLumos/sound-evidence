# Sound Evidence: A Unified Evidence Framework for Audio Forensics

**Accepted at AAAI 2027.**

Ze Yu, Haiwei Wu, Gao Chang, Yuanman Li, Jiantao Zhou

Corresponding author: Haiwei Wu (haiweiwu@uestc.edu.cn)

A detector can recognize one manipulation and still discard the evidence needed
to answer a second question about the same recording. We study which cues
survive encoding and how to combine them without fitting a new query head.

![Source-matched variants and the FAR training objectives](figures/rendered/Figure_3.png)

## Check the paper results

These two commands use only Python's standard library. Run them from the
repository root to recompute point estimates from archived measurements.

```sh
python experiments/audit300/check.py
python results/check.py
```

| Matched comparison | FAR | Same-semantics CE |
| --- | ---: | ---: |
| 300 held-out speakers · operational CPS | 0.672 | 0.316 |
| 300 held-out speakers · path-change Macro-F1 | 0.821 | 0.747 |
| 75 new speakers · DAC/HiFi/MP3 CPS | 0.419 | 0.298 |
| 75 new speakers · DAC/HiFi/MP3 path-change Macro-F1 | 0.825 | 0.793 |

The 300-speaker comparison uses three paired training seeds. The independent
registry uses ten pairs. See [results](results/) for per-seed measurements,
the five public queries, composition experiments and backbone controls.
[Supplementary material](docs/supplementary_material.pdf) describes the
protocols and uncertainty estimates.

## Reproduce a component

| Resource | What you can do |
| --- | --- |
| [FAR core](src/sound_evidence/) and [three original checkpoints](models/) | Run the CPU demo, export embeddings or train on a registered manifest. |
| [CPSFactorial-v2](experiments/factorial/) | Prepare controlled variants from your own audio and check pair construction offline. |
| [Frozen composition](experiments/composition/) | Score retrieval and one-to-one assignment from primitive probabilities. |
| [WavLM training](experiments/wavlm/) and [feature controls](experiments/wavlm_features/) | Inspect the paired training setup and compare 256-d and 320-d representations. |
| [Seven figures](figures/) | Edit the diagrams, inspect the data or redraw the five statistical plots. |

The [experiment guide](docs/EXPERIMENTS.md) maps each release to the
evaluations it supports. The three original checkpoints come from the core
experiment. The matched results above use later model cohorts. The
[original validation record](VERIFY.json) describes the core at
`v0.1.0-rc2`. Raw audio and third-party backbone weights must be obtained
from their providers.

## Retrieve the pretrained checkpoints

The three `.pt` files use Git LFS. After cloning, run:

```sh
git lfs install
git lfs pull
```

## Install and run a real checkpoint

Python 3.11–3.13 is supported by the package metadata; the recorded verification
used Python 3.13 on Windows and the exact versions in `requirements-tested.txt`.
Only that recorded environment was tested. Install a compatible Torch/
Torchaudio pair first if you need a particular CPU/CUDA wheel, then:

```sh
python -m pip install -e ".[test]"
sound-evidence demo --checkpoint models/far_full_seed20260713.pt --config models/far_full_seed20260713.json --output demo-output
python -m pytest -q
```

The demo creates two deterministic synthetic signals and runs CPU inference.
Expected shapes: `embeddings [2,256]`, `M_probs [2,2]`, `C_probs [2,3]`.
The synthetic signals test the executable pipeline; their predictions do not
measure forensic accuracy. Nothing is downloaded and no dataset audio is used.
The `.pt` files are external to the Python wheel; keep `models/` from this
repository and pass the model/config paths explicitly.

Every `demo`, `make-demo` and `evaluate` output directory must be new, including
when an existing directory is empty. `predict` requires a new `.npz` path and a
new matching `.json` sidecar. Existing results are refused. Directory outputs
are prepared in temporary siblings and published only on success; failed input
does not leave a partially completed result directory.

## Features and native query heads on your audio

Use JSONL with one row per clip, for example:

```json
{"sample_id":"clip-a","path":"audio/a.wav","group_id":"same-source-variants"}
```

`path` is relative to `--data-root`, or to the manifest directory if omitted.
Absolute user-supplied paths also work. `sample_id` must be unique. `group_id`
marks variants of a common source: they share the shortest support, crop
location and peak gain, matching the core's full-grid crop math. If omitted,
each clip is its own group. Do not group unrelated clips to emulate a factorial
audit. Start/middle/end crops are averaged by default; there is no per-clip
gain when multiple variants share a group.

```sh
sound-evidence predict --checkpoint models/far_full_seed20260713.pt --config models/far_full_seed20260713.json --manifest samples.jsonl --data-root my-audio --output features.npz
```

The NPZ has `sample_ids`, raw and L2-normalized `embeddings`, `M_logits`,
`C_logits`, and mean crop-wise softmax `M_probs`/`C_probs`. M classes are
`encodec_native`, `vocos_encodec`; C classes are `none`, `opus_24kbps`,
`aac_64kbps`. These are **native trained heads**, not the paper's frozen linear
probes. There is deliberately no bandwidth head or direct R head in `far_full`.
Predictions outside the registered formation conditions are unvalidated.

## Registered training and M/C/R evaluation

`src/sound_evidence/_core.py` is an unchanged copy of the research runner.
Its factor, loss, early-selection and readout behavior is preserved. The
wrapper accepts portable copies of the original sample/pair manifest schemas.
You must obtain or regenerate the controlled audio yourself; this package does
not bundle LibriTTS or codec datasets. The [audio preparation scripts](experiments/factorial/)
require your own authorized inputs and locally available weights. The
sample manifest needs `sample_id`, `path`, `split`, `source_key`, `labels`, and
the original `cps_factorial` factor contract. Pair rows need the original
source/sample identifiers, factor metadata, split, partition and relation label.
The core validates complete source groups and source-disjoint splits.

```sh
# Existing checkpoint: exact full-grid crop/export and fixed train-only probes
sound-evidence evaluate --checkpoint models/far_full_seed20260713.pt --config models/far_full_seed20260713.json --samples factorial_samples.jsonl --pairs factorial_pairs.jsonl --data-root controlled-audio --output evaluation-output

# Training: additional original runner arguments follow --
sound-evidence train --samples factorial_samples.jsonl --pairs factorial_pairs.jsonl --data-root controlled-audio --output training-output --variant far_full -- --device cpu --seed 20260713 --validate-only
```

Remove `--validate-only` to train. Training is substantial and was not rerun for
this candidate. `evaluate` exports the unchanged frozen embeddings and fits
the registered StandardScaler/logistic readouts on **train only**. It produces
M/C/R metrics and probe parameters (undefined single-class segment metrics are
JSON `null`); it does not claim to reconstruct every
paper table or the separately registered zero-training Path-Chg endpoint.
CPU smoke tests are not a full-dataset result reproduction. Source-relative
training configs and checkpoint hashes are in `models/` and
`SOURCE_BINDINGS.json`; inference configs include every construction parameter
missing from the historical checkpoint schema.

## Integrity and scope

The loader verifies a checkpoint's SHA256 from its paired JSON config and loads
the registered state dict strictly. It uses `torch.load(weights_only=True)`.
The source implementation has module-level factor configuration, so use separate
processes for concurrent datasets with different factor registries. Tests cover
the legacy scientific invariants, actual checkpoint compatibility, relocation
of relative audio paths, hash rejection, and wrapper/legacy output agreement.
No original project file or server is required at runtime.

## Citation

Ze Yu, Haiwei Wu, Gao Chang, Yuanman Li, and Jiantao Zhou.
**Sound Evidence: A Unified Evidence Framework for Audio Forensics.**
Accepted at the 41st AAAI Conference on Artificial Intelligence (AAAI-27).

The [MIT license](LICENSE) covers the released code and the three bundled FAR
checkpoints. See [NOTICE](NOTICE) for the scope of the release.
