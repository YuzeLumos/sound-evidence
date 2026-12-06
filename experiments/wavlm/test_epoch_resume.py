"""CPU-only interrupted-epoch equivalence test with tiny stochastic toy model."""
import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import train_wavlm_paired as runner
from wavlm_factorial import parameter_digest


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Parameter(torch.ones(2), requires_grad=False)
        self.projection = nn.Linear(2, 2)
        self.drop = nn.Dropout(.3)
        self.structural_state_head = nn.Linear(2, 2)
        self.factor_levels = {"O": ["original"], "B": [1.5, 12], "M": [0, 1], "C": [0, 1, 2]}
    def forward(self, x):
        return self.projection(self.drop(x))
    def drop_training_only_structural_heads(self):
        self.structural_state_head = None


class Data(Dataset):
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __len__(self):
        return 4
    def __getitem__(self, i):
        return {"x": torch.tensor([i / 4, self.epoch / 50]),
                "source_key": str(i), "start": self.epoch, "gain": 1.}


class Legacy:
    @staticmethod
    def evaluate_dev_head_ce(model, dev, a, device):
        # Advance all three global RNG streams, as well as the loader generator
        # consumed separately by iteration and shuffling.
        value = float(model.projection.weight.square().mean())
        value += random.random() / 10 + float(np.random.rand()) / 10 + float(torch.rand(())) / 10
        return {"selection_head_ce": value}


def toy_step(legacy, model, raw, optimizer, a, weights, device, epoch, batch_index, audit=False):
    optimizer.zero_grad(set_to_none=True)
    loss = (model(raw["x"]) - .2).square().mean()
    loss += (random.random() + float(np.random.rand())) * model.projection.weight.square().mean() / 100
    loss.backward()
    optimizer.step()
    return {"loss": float(loss.detach())}, {"toy_gradient": True} if audit else None


def setup(directory, manifest, resume=False):
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    model, dataset = Tiny(), Data()
    loader = DataLoader(dataset, batch_size=2, shuffle=True,
                        generator=torch.Generator().manual_seed(123))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    a = SimpleNamespace(output_dir=directory, resume=resume, variant="far_full_shadow_heads", seed=123,
        min_delta=.0001, checkpoint_sha256="synthetic_test", sample_manifest=manifest,
        pair_manifest=manifest, cuda_memory_fraction=.12)
    initial = {"frozen_parameter_sha256": parameter_digest(model, frozen_only=True)}
    directory.mkdir(parents=True, exist_ok=True)
    return model, dataset, loader, opt, a, initial


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = a.output_dir / "synthetic_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    original_step, original_save = runner.step, runner.save_latest
    runner.step = toy_step
    def execute(directory, resume=False):
        model, dataset, loader, opt, args, initial = setup(directory, manifest, resume)
        return runner.run_training(Legacy, model, dataset, loader, [], opt, args, {},
                                   torch.device("cpu"), initial)
    baseline = a.output_dir / "uninterrupted"
    interrupted = a.output_dir / "interrupted_then_resumed"
    execute(baseline)
    class Interrupted(RuntimeError):
        pass
    def interrupt_after_commit(path, payload):
        original_save(path, payload)
        if payload["epoch"] == 7:
            raise Interrupted("injected after epoch 7 atomic commit")
    runner.save_latest = interrupt_after_commit
    try:
        execute(interrupted)
    except Interrupted:
        pass
    else:
        raise AssertionError("interruption did not happen")
    runner.save_latest = original_save
    execute(interrupted, resume=True)
    left = torch.load(baseline / "deployment_model.pt", map_location="cpu", weights_only=False)
    right = torch.load(interrupted / "deployment_model.pt", map_location="cpu", weights_only=False)
    assert left["epoch"] == right["epoch"]
    assert all(torch.equal(v, right["model_state"][k]) for k, v in left["model_state"].items())
    hl = json.loads((baseline / "training_history.json").read_text())
    hr = json.loads((interrupted / "training_history.json").read_text())
    for x, y in zip(hl, hr):
        for k in ["epoch", "train", "dev", "selected", "source_crop_order_sha256"]:
            assert x[k] == y[k], (x["epoch"], k)
    result = {"status": "pass", "CPU_synthetic_only": True, "epochs": 50,
        "interruption_after_committed_epoch": 7, "all_deployment_tensors_bit_identical": True,
        "all_epoch_losses_selection_and_source_crop_order_identical": True,
        "python_numpy_torch_loader_rng_and_optimizer_restored": True}
    runner.step = original_step
    (a.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
