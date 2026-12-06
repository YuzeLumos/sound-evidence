# Initial 256-dimensional WavLM paired-training experiment

This directory preserves the original source bytes for the initial WavLM-Base-Plus comparison of FAR (`far_full_shadow_heads`) and same-semantics CE (`ce_state_transition_heads`), with paired seeds 2026120401–2026120405. The model uses a 256-dimensional projection, updates the last two Transformer blocks and the heads, and freezes the remaining pretrained prefix. The registered budget is 50 epochs with development-only checkpoint selection.

The later 64-dimensional feature branches, 320-dimensional controls, and DAC/HiFi/MP3 evaluation pipeline are not included. See [Experiments and released resources](../../docs/EXPERIMENTS.md) for the relationship to the final paper.

## Dependencies and inputs

Python 3.10+; mutually compatible `torch` and `torchaudio`; `numpy`, `soundfile`, and `scikit-learn`. The historical execution environment recorded torch/torchaudio 2.6.0+cu124. Install the appropriate PyTorch builds for your platform; CPU interface tests do not require CUDA.

The author or reproducer must supply:

- The official torchaudio WavLM-Base-Plus checkpoint, SHA-256 `136a3e720c04f2c77bf7a4dc6a3868b14d5a2c145a988114b733cb1a8428be98`. It is not bundled or downloaded by these scripts. Its upstream license remains applicable.
- Source-disjoint sample and relation-pair JSONL manifests in the original CPSFactorial-v2 schema, with paths to audio they are entitled to use. The registered training/development protocol uses 96/24 sources, 24-kHz input, four-second crops and the complete 12-state source groups. Dataset audio and third-party weights are not part of this package.
- A writable output directory on a data volume. Training requires a new empty directory; use `--resume` only for an interrupted run of the same registered configuration.

`run_cps_factorial_same_semantics_ce.py` is the self-contained historical loader/loss implementation. Its SHA-256 is fixed to `82a76e22ad930fde08fc82a7a04268a89d35aad51f5e0fa3437d0a445d5bdced`. Always pass the relative `--legacy-script` argument shown below: the preserved original default contains an author-machine path.

## Commands

Run from this directory. Replace the three input paths and choose a new output location before running a real experiment. The following command shows the registered FAR arm; use the same inputs, initialization seed and budget with `--variant ce_state_transition_heads` and a separate output directory for the paired CE arm.

```bash
python -B train_wavlm_paired.py \
  --legacy-script ./run_cps_factorial_same_semantics_ce.py \
  --sample-manifest /path/to/cps_samples.jsonl \
  --pair-manifest /path/to/cps_pairs.jsonl \
  --backbone-checkpoint /path/to/wavlm_base_plus.pth \
  --variant far_full_shadow_heads --seed 2026120401 \
  --mode train --device cuda --epochs 50 \
  --group-batch-size 4 --eval-group-batch-size 4 \
  --num-workers 2 --cpu-threads 4 \
  --backbone-learning-rate 1e-5 --learning-rate 3e-4 \
  --output-dir /data/your-project/wavlm/far_seed2026120401
```

Inspect CLI arguments without loading a backbone or reading audio:

```bash
python -B train_wavlm_paired.py \
  --legacy-script ./run_cps_factorial_same_semantics_ce.py --help
```

Optional existing CPU checks are provided as source. They are synthetic interface checks, not evidence of task performance. The first performs tiny synthetic gradient/update checks; the second exercises interrupted-run recovery on a toy model. They write only to the specified output directories. Neither was executed during this packaging task.

```bash
python -B test_wavlm_factorial.py \
  --legacy-script ./run_cps_factorial_same_semantics_ce.py \
  --output /data/your-project/wavlm-checks/interface.json
python -B test_epoch_resume.py \
  --output-dir /data/your-project/wavlm-checks/resume
```

`load_gradient_smoke.py` additionally requires the separately supplied official checkpoint. No datasets, model checkpoints, feature arrays, remote queue controllers or private authentication material are bundled. Source identity and the packaging verification are recorded in `PACKAGE_RECORD.json`. This directory follows the repository's MIT license; upstream dependencies, datasets and pretrained weights retain their own terms.
