# CPSFactorial-v2 audio and relation manifests

The renderer, relation builder and common trim come from the authors'
factorial generation scripts. This distribution fixes the v2 settings,
extracts the two FFmpeg transcodes from the chain runner and requires
an explicit source registry. It excludes speakers, recordings and weights.

## Offline check

From this directory, with Python 3.11+, NumPy and SoundFile installed, run

```sh
python smoke.py
```

The check creates temporary silent FLACs of unequal length. It verifies
the source plan, 12 cells, 6 positive and 6 negative relations, balanced
endpoint bandwidths, common-length cropping and rejection of inconsistent
token identities. It needs no codecs beyond libsndfile, no GPU and no
weights. The neural rendering stage was not rerun for this release.

## Prepare your own data

Use audio you have permission to process. Put one JSON object per line in
`stage1.jsonl`. Supply unique sample IDs and source keys. Keep each
speaker in one split (`train`, `dev` or `test`). The example assumes a
three-second input. Paths are relative to the working directory or absolute.

```json
{"sample_id":"example","split":"test","path":"inputs/example.flac","duration_sec":3.0,"stage1":{"source_key":"example","speaker_id":"speaker-a","formation_class":"original_recording"}}
```

List the desired source keys in `registry.jsonl`, one per line.

```json
{"source_key":"example","split":"test"}
```

This example generates one source group. For an evaluation use disjoint
splits and a prespecified registry. The published expanded test used 300
distinct speakers, one recording per speaker, with durations from 2 to 8 s.
The generator follows the supplied registry and checks speaker overlap
between splits. The original source selection and history exclusions must
be established separately.

```sh
python generate_cps_factorial_audio.py --stage1-manifest stage1.jsonl --selected-sources registry.jsonl --out-root run/raw --manifest-root run/metadata --plan-only
```

Inspect `run/metadata/plan.json` before rendering. Each original recording
is encoded at 1.5 and 12 kbps. Both the native EnCodec decoder and Vocos
decode the same tokens for each bandwidth. The three final channel states
are unchanged, Opus 24 kbps and AAC 64 kbps. Within a source and channel,
a native–Vocos pair has label 1 when both token tensors match. Crossing
the two bandwidths in both directions gives the negative pairs.

## Render and trim

Rendering additionally requires compatible PyTorch and torchaudio,
`encodec`, `vocos`, and FFmpeg with libopus and AAC. Supply the official
weights separately under their providers' terms. The generator expects
`encodec_24khz-d7cc33bc.th` inside the PyTorch Hub checkpoints directory
and a local Hugging Face cache for `charactr/vocos-encodec-24khz` at
revision `4e61d082c08045a4c11e5b148ad93b1d0c591a14`. Set `TORCH_HOME`
and `HF_HOME` if using custom caches. The renderer checks the EnCodec
cache before initialization and sets `HF_HUB_OFFLINE=1`.

Use new output directories for a new registry. Remove `--plan-only` from
the previous command to render. Append `--device cpu` for CPU execution.
Then run

```sh
python common_trim_cps_factorial_audio.py --sample-manifest run/metadata/cps_factorial_samples.jsonl --pair-manifest run/metadata/cps_factorial_relation_pairs.jsonl --audio-out-root run/trimmed --manifest-out-dir run/final
```

The trim stage verifies checksums and writes each source group at its
shortest common frame count. Use `run/final/cps_factorial_samples.jsonl`
and `run/final/cps_factorial_relation_pairs.jsonl` for the M/C/R protocol.
Generated manifests include local paths and source identifiers. Keep them
with the corresponding data outside the repository. These relation pairs
are distinct from the three-way path-change task.
