"""CPU strict checkpoint load + one synthetic waveform gradient check.

No dataset reads, optimizer steps, or checkpoint writes. This is an API and
autograd smoke, not an experiment metric. Output is a small JSON receipt only.
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from wavlm_factorial import (OFFICIAL_SHA256, build_from_checkpoint, load_legacy,
                            parameter_digest)
from train_wavlm_paired import gradient_audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--legacy-script", required=True, type=Path)
    p.add_argument("--backbone-checkpoint", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cpu-threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.cpu_threads)
    torch.manual_seed(2026120400)
    legacy = load_legacy(a.legacy_script)
    legacy.configure_factor_levels({"O": ("original",), "B": (1.5, 12.),
        "M": ("encodec_native", "vocos_encodec"), "C": ("none", "opus_24kbps", "aac_64kbps")})
    cfg = SimpleNamespace(checkpoint_sha256=OFFICIAL_SHA256, embedding_dim=256,
                          dropout=.1, seed=2026120400, sample_rate=24000, clip_seconds=4.)
    started = time.perf_counter()
    model, checkpoint = build_from_checkpoint(a.backbone_checkpoint, legacy, cfg)
    load_seconds = time.perf_counter() - started
    model.train()
    before = parameter_digest(model, frozen_only=True)
    x = torch.randn(1, 96000)
    x = x / x.abs().max()
    start = time.perf_counter()
    out = model(x)
    loss = out["embedding"].square().mean() + out["M_logits"].square().mean() + out["C_logits"].square().mean()
    loss.backward()
    gradient_seconds = time.perf_counter() - start
    proof = gradient_audit(model)
    assert parameter_digest(model, frozen_only=True) == before
    result = {"status": "pass", "device": "cpu", "checkpoint": checkpoint,
        "strict_load_seconds": load_seconds, "one_synthetic_clip_forward_backward_seconds": gradient_seconds,
        "embedding_shape": list(out["embedding"].shape), "loss_finite": bool(torch.isfinite(loss)),
        "gradient_audit": proof, "frozen_parameters_unchanged": True,
        "real_audio_used": False, "optimizer_steps": 0, "checkpoint_written": False,
        "no_GPU_model_or_tensor_created": True}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
