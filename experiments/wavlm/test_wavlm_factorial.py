"""Small real-torchaudio CPU interface check; no audio or pretrained weights."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torchaudio

from wavlm_factorial import WavLMFactorial, load_legacy, parameter_digest
from train_wavlm_paired import gradient_audit, batch_identity, run_benchmark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-script", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    legacy = load_legacy(args.legacy_script)
    legacy.configure_factor_levels({"O": ("original",), "B": (1.5, 12.),
        "M": ("encodec_native", "vocos_encodec"), "C": ("none", "opus_24kbps", "aac_64kbps")})
    torch.manual_seed(100)
    cfg = dict(torchaudio.pipelines.WAVLM_BASE_PLUS._params)
    cfg.update(extractor_conv_layer_config=[(4, 3, 2), (4, 3, 2)], encoder_embed_dim=24,
        encoder_pos_conv_kernel=8, encoder_pos_conv_groups=3, encoder_num_heads=3,
        encoder_ff_interm_features=48, encoder_num_buckets=8, encoder_max_distance=16,
        encoder_layer_drop=.2)
    backbone = torchaudio.models.wavlm_model(**cfg)
    models = []
    for _ in range(2):
        torch.manual_seed(101)
        models.append(WavLMFactorial(copy.deepcopy(backbone), legacy, structural_head_seed=9274,
                                    expected_input_samples=240))
    assert parameter_digest(models[0]) == parameter_digest(models[1])
    G, S = 2, 12
    states = [(b, m, c) for b in range(2) for m in range(2) for c in range(3)]
    index = {s: i for i, s in enumerate(states)}
    pa, pb, labels, ba = [], [], [], []
    for c in range(3):
        for a in range(2):
            for b in range(2):
                pa.append(index[a, 0, c]); pb.append(index[b, 1, c])
                labels.append(float(a == b)); ba.append(a)
    rep = lambda v, dtype=torch.long: torch.tensor(v, dtype=dtype).repeat(G, 1)
    batch = {"waveform": torch.randn(G, S, 240), "O": torch.zeros(G, S, dtype=torch.long),
        "M": rep([s[1] for s in states]), "C": rep([s[2] for s in states]),
        "B": rep([s[0] for s in states]), "state": rep(list(range(S))),
        "pair_index_a": rep(pa), "pair_index_b": rep(pb),
        "pair_label": rep(labels, torch.float32), "pair_bandwidth_a": rep(ba)}
    report = {"status": "pass", "device": "cpu", "pretrained_checkpoint_loaded": False,
              "real_audio_used": False, "real_torchaudio_12_layer_model": True, "variants": {}}
    for variant, model in zip(legacy.MATCHED_CONTROL_VARIANTS, models):
        a = SimpleNamespace(variant=variant, seed=101, supcon_weight=.1, offset_weight=.2,
                            transition_weight=.2, pair_bce_weight=1., supcon_temperature=.1,
                            offset_temperature=.1, transition_temperature=.1)
        model.train()
        model.assert_modes()
        frozen = parameter_digest(model, frozen_only=True)
        before = parameter_digest(model, representation_only=True)
        out = legacy.forward_group(model, batch["waveform"])
        assert out["embedding_grouped"].shape == (G, S, 256)
        loss, components = legacy.compute_training_loss(model, batch, a,
                                                        legacy.variant_weights(variant, a))
        assert bool(torch.isfinite(loss))
        loss.backward()
        grads = gradient_audit(model)
        torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001).step()
        assert parameter_digest(model, frozen_only=True) == frozen
        assert parameter_digest(model, representation_only=True) != before
        model.eval()
        with torch.no_grad():
            x = model(batch["waveform"].flatten(0, 1))["embedding"]
            y = model(batch["waveform"].flatten(0, 1))["embedding"]
        assert torch.equal(x, y)
        model.train()
        model.assert_modes()
        model.drop_training_only_structural_heads()
        assert not any(n.startswith("structural_") for n, p in model.named_parameters())
        report["variants"][variant] = {"loss_finite": True, "gradients": grads,
            "frozen_parameters_unchanged": True, "representation_parameters_updated": True,
            "eval_deterministic": True, "training_only_heads_removed": True}
    assert batch_identity({"source_key": ["a"], "start": [0], "gain": [1.]})["start"] == [0]
    # Exercise the exact 3-warmup + 20-timed-update controller on tiny tensors.
    tiny = WavLMFactorial(copy.deepcopy(backbone), legacy, structural_head_seed=9274,
                         expected_input_samples=240)
    a = SimpleNamespace(variant="far_full_shadow_heads", seed=101, supcon_weight=.1,
        offset_weight=.2, transition_weight=.2, pair_bce_weight=1., supcon_temperature=.1,
        offset_temperature=.1, transition_temperature=.1, grad_clip=5.,
        benchmark_warmup_steps=3, benchmark_steps=20, benchmark_full_dev=False,
        output_dir=args.output.parent / "tiny_benchmark_interface")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    raw = dict(batch, source_key=["synthetic0", "synthetic1"], start=[0, 0], gain=[1., 1.])
    class TinyDataset:
        def set_epoch(self, epoch):
            self.epoch = epoch
    optimizer = torch.optim.SGD([p for p in tiny.parameters() if p.requires_grad], lr=.0001)
    result = run_benchmark(legacy, tiny, TinyDataset(), [raw] * 24, [], optimizer, a,
        legacy.variant_weights(a.variant, a), torch.device("cpu"),
        {"frozen_parameter_sha256": parameter_digest(tiny, frozen_only=True)})
    assert result["timed_updates"] == 20 and result["warmup_updates"] == 3
    report["benchmark_controller_3_warmup_plus_20_updates"] = "pass_on_tiny_synthetic_inputs"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
