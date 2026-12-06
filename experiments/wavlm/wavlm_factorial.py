"""Trainable WavLM adapter for the registered FAR/same-semantics objectives.

No downloads. The production factory strictly loads the existing torchaudio
checkpoint. A supplied backbone is permitted only for small CPU interface tests.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torchaudio

OFFICIAL_SHA256 = "136a3e720c04f2c77bf7a4dc6a3868b14d5a2c145a988114b733cb1a8428be98"
LEGACY_SHA256 = "82a76e22ad930fde08fc82a7a04268a89d35aad51f5e0fa3437d0a445d5bdced"
RESAMPLE = dict(lowpass_filter_width=64, rolloff=0.9475937167399596,
                resampling_method="sinc_interp_kaiser", beta=14.769656459379492)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_legacy(path: Path, expected_sha256: str = LEGACY_SHA256):
    path = path.resolve()
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"legacy source SHA mismatch: {actual} != {expected_sha256}")
    # Keep the actual filename importable for DataLoader spawn workers too.
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parameter_digest(model: nn.Module, *, frozen_only: bool = False,
                     representation_only: bool = False) -> str:
    """Stable name/shape/dtype/value hash; no full checkpoint byte copy."""
    h = hashlib.sha256(b"wavlm-factorial-parameter-digest/v1\n")
    for name, p in sorted(model.named_parameters()):
        if frozen_only and p.requires_grad:
            continue
        if representation_only and not name.startswith(("backbone.", "projection.")):
            continue
        a = p.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, list(a.shape), str(a.dtype)], separators=(",", ":")).encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


class WavLMFactorial(nn.Module):
    def __init__(self, backbone: nn.Module, legacy: Any, *, embedding_dim: int = 256,
                 dropout: float = 0.1, structural_head_seed: int = 0,
                 trainable_last_layers: int = 2, input_sample_rate: int = 24000,
                 model_sample_rate: int = 16000, expected_input_samples: int = 96000):
        super().__init__()
        self.backbone = backbone
        self.factor_levels = {"O": list(legacy.ORIGINS), "B": list(legacy.BANDWIDTHS),
                              "M": list(legacy.DECODERS), "C": list(legacy.CHANNELS)}
        layers = self.backbone.encoder.transformer.layers
        if len(layers) != 12 or trainable_last_layers != 2:
            raise ValueError("registered adapter requires 12 layers and updates exactly the final two")
        self.trainable_last_layers = trainable_last_layers
        self.expected_input_samples = expected_input_samples
        self.input_sample_rate = input_sample_rate
        self.model_sample_rate = model_sample_rate
        self.backbone_dim = int(self.backbone.encoder.feature_projection.projection.out_features)
        self.resampler = torchaudio.transforms.Resample(input_sample_rate, model_sample_rate, **RESAMPLE)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for layer in layers[-trainable_last_layers:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        self.projection = nn.Sequential(nn.Linear(self.backbone_dim, embedding_dim),
                                       nn.LayerNorm(embedding_dim), nn.GELU(), nn.Dropout(dropout))
        self.o_head = (nn.Linear(embedding_dim, len(legacy.ORIGINS))
                       if "O" in legacy.ACTIVE_SINGLE_CLIP_QUERIES else None)
        self.m_head = nn.Linear(embedding_dim, len(legacy.DECODERS))
        self.c_head = nn.Linear(embedding_dim, len(legacy.CHANNELS))
        self.pair_head = None
        # Match the original dormant-shadow-head initialization and preserve RNG.
        cpu_rng = torch.get_rng_state()
        try:
            self.structural_state_head = nn.Linear(embedding_dim, len(legacy.ALL_STATES))
            self.structural_transition_head = nn.Linear(embedding_dim, len(legacy.BANDWIDTHS))
        finally:
            torch.set_rng_state(cpu_rng)
        generator = torch.Generator(device="cpu").manual_seed(structural_head_seed)
        with torch.no_grad():
            for head in (self.structural_state_head, self.structural_transition_head):
                nn.init.kaiming_uniform_(head.weight, a=math.sqrt(5), generator=generator)
                bound = 1 / math.sqrt(head.weight.shape[1])
                nn.init.uniform_(head.bias, -bound, bound, generator=generator)
        self.train(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # Frozen dropout / layerdrop must remain disabled, even after every call
        # from the legacy train loop. Last two blocks still perform autograd.
        self.backbone.eval()
        if mode:
            for layer in self.backbone.encoder.transformer.layers[-self.trainable_last_layers:]:
                layer.train(True)
        return self

    def assert_modes(self) -> None:
        layers = self.backbone.encoder.transformer.layers
        if any(m.training for m in self.backbone.feature_extractor.modules()):
            raise AssertionError("frozen frontend unexpectedly in training mode")
        for layer in layers[:-self.trainable_last_layers]:
            if any(m.training for m in layer.modules()):
                raise AssertionError("frozen transformer layer unexpectedly in training mode")
        if self.backbone.encoder.transformer.training:
            raise AssertionError("parent transformer layerdrop must remain disabled")
        if any(layer.training != self.training for layer in layers[-self.trainable_last_layers:]):
            raise AssertionError("trainable block mode mismatch")

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        if waveform.ndim != 2 or waveform.shape[-1] != self.expected_input_samples:
            raise ValueError(f"expected [clips,{self.expected_input_samples}], got {tuple(waveform.shape)}")
        if waveform.dtype != torch.float32:
            raise ValueError("registered adapter expects float32 waveform inputs")
        self.assert_modes()
        x = self.resampler(waveform)
        # No inference_mode, no detach, no NumPy: gradients reach the final blocks.
        sequence, lengths = self.backbone(x)
        if sequence.ndim != 3 or sequence.shape[-1] != self.backbone_dim:
            raise RuntimeError("unexpected WavLM final sequence shape")
        if lengths is not None and not torch.all(lengths == sequence.shape[1]):
            raise RuntimeError("registered fixed-length inputs require complete-sequence mean pooling")
        z = self.projection(sequence.mean(dim=1))
        out = {"embedding": z, "M_logits": self.m_head(z), "C_logits": self.c_head(z)}
        if self.o_head is not None:
            out["O_logits"] = self.o_head(z)
        return out

    def relation_logits(self, left, right):
        raise RuntimeError("neither matched variant has a direct pair training head")

    def drop_training_only_structural_heads(self):
        self.structural_state_head = None
        self.structural_transition_head = None

    def audit(self) -> dict[str, Any]:
        self.assert_modes()
        schema = [{"name": n, "shape": list(p.shape), "trainable": p.requires_grad}
                  for n, p in self.named_parameters()]
        return {
            "schema": "wavlm-factorial-model/v1", "backbone": "WavLM-Base-Plus",
            "trainable_transformer_layers_zero_based": [10, 11],
            "frozen_parent_eval_disables_layerdrop": True,
            "global_projection_dimension": self.projection[0].out_features,
            "backbone_dimension": self.backbone_dim,
            "parameter_count": sum(p.numel() for p in self.parameters()),
            "trainable_parameter_count": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
            "parameter_schema": schema, "resample": RESAMPLE,
            "input_sample_rate": self.input_sample_rate, "model_sample_rate": self.model_sample_rate,
            "expected_input_samples": self.expected_input_samples,
            "pooling": "time mean of final transformer sequence, then learned 256 projection",
            "waveform_extra_normalization": False,
            "factor_levels": self.factor_levels,
        }


def build_from_checkpoint(checkpoint: Path, legacy: Any, args) -> tuple[WavLMFactorial, dict]:
    checkpoint = checkpoint.resolve()
    actual = sha256_file(checkpoint)
    if actual != args.checkpoint_sha256:
        raise ValueError(f"pretrained checkpoint SHA mismatch: {actual}")
    bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
    if bundle.sample_rate != 16000 or bundle._normalize_waveform:
        raise RuntimeError("bundle contract changed: expected 16k and no external normalization")
    backbone = torchaudio.models.wavlm_model(**dict(bundle._params))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    backbone.load_state_dict(state, strict=True)
    del state
    model = WavLMFactorial(backbone, legacy, embedding_dim=args.embedding_dim,
                          dropout=args.dropout, structural_head_seed=args.seed + 9173,
                          expected_input_samples=round(args.sample_rate * args.clip_seconds))
    receipt = {"path": str(checkpoint), "sha256": actual, "bytes": checkpoint.stat().st_size,
               "strict_load": True, "download_attempted": False,
               "bundle_parameters": dict(bundle._params)}
    return model, receipt
