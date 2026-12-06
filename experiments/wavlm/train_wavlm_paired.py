"""Independent WavLM paired-training / 20-step timing entry point.

Imports the hash-bound historical loader and losses, never its CNN builder or
canonical-seed replay. Does not open test audio or fit any downstream probes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from wavlm_factorial import (LEGACY_SHA256, OFFICIAL_SHA256, build_from_checkpoint,
                            load_legacy, parameter_digest, sha256_file)


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def default_legacy():
    if os.name == "nt":
        return Path("F:/B-硕士论文实验/2026下半年/Ⅵ 音频取证/scripts/run_cps_factorial_same_semantics_ce.py")
    return Path("/share/users/yz/sound-evidence-rebuttal-20261025-01/code/scripts/run_cps_factorial_same_semantics_ce.py")


def parse_args():
    boot = argparse.ArgumentParser(add_help=False)
    boot.add_argument("--legacy-script", type=Path, default=default_legacy())
    boot.add_argument("--legacy-sha256", default=LEGACY_SHA256)
    b, _ = boot.parse_known_args()
    legacy = load_legacy(b.legacy_script, b.legacy_sha256)
    parser = legacy.build_parser()
    parser.description = __doc__
    parser.add_argument("--legacy-script", type=Path, default=b.legacy_script)
    parser.add_argument("--legacy-sha256", default=b.legacy_sha256)
    parser.add_argument("--backbone-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", default=OFFICIAL_SHA256)
    parser.add_argument("--mode", choices=("benchmark", "train"), default="benchmark")
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--benchmark-steps", type=int, default=20)
    parser.add_argument("--benchmark-warmup-steps", type=int, default=3)
    parser.add_argument("--benchmark-full-dev", action="store_true")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--cuda-memory-fraction", type=float, default=.12)
    parser.add_argument("--resume", action="store_true",
                        help="resume last completed epoch; incomplete epoch is replayed from its start")
    parser.set_defaults(seed=2026120401, epochs=50, num_workers=2)
    return parser.parse_args(), legacy


def validate_args(a):
    if a.sample_rate != 24000 or a.clip_seconds != 4 or a.embedding_dim != 256:
        raise ValueError("fixed input/output contract: 24kHz, 4 seconds, embedding256")
    if a.train_cell_policy != "full" or a.group_batch_size != 4 or a.eval_group_batch_size != 4:
        raise ValueError("registered primary requires full cells and four source groups per batch")
    if a.dev_crops != 3 or a.final_eval_crops != 3:
        raise ValueError("registered protocol requires three development/final crops")
    if a.epochs != 50:
        raise ValueError("new paired family has a fixed 50-epoch budget")
    if a.mode == "benchmark" and (a.benchmark_steps <= 0 or a.benchmark_warmup_steps < 0):
        raise ValueError("invalid benchmark step count")
    if not 0 < a.cuda_memory_fraction <= .12:
        raise ValueError("memory fraction must be positive and at most the measured .12 cap")
    if a.resume and a.mode != "train":
        raise ValueError("only formal epoch training supports resume")
    if a.output_dir.exists() and any(a.output_dir.iterdir()) and not a.resume:
        raise FileExistsError("output directory must be new and empty; historical --overwrite is deliberately unsupported")
    if a.validate_only or a.export_layer_embeddings:
        raise ValueError("CNN-only --validate-only/--export-layer-embeddings are unsupported; use the CPU interface test")


def create_loader(legacy, train_groups, a, device):
    dataset = legacy.SourceGroupDataset(train_groups, a.sample_rate, a.clip_seconds,
        train=True, cell_policy=a.train_cell_policy, gain_policy=a.train_cell_policy, seed=a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(dataset, batch_size=a.group_batch_size, shuffle=True,
        generator=generator, num_workers=a.num_workers, pin_memory=device.type == "cuda",
        collate_fn=legacy.collate_source_groups)
    return dataset, loader, generator


def optimizer_for(model, a):
    encoder = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    heads = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    return torch.optim.AdamW([
        {"params": encoder, "lr": a.backbone_learning_rate, "name": "last_two_transformer_blocks"},
        {"params": heads, "lr": a.learning_rate, "name": "projection_and_matched_heads"},
    ], weight_decay=a.weight_decay)


def gradient_audit(model):
    bad_frozen = [n for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None]
    if bad_frozen:
        raise AssertionError(f"frozen parameters have gradients: {bad_frozen[:3]}")
    blocks = {}
    for i in (10, 11):
        ps = list(model.backbone.encoder.transformer.layers[i].parameters())
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in ps)
        nonzero = any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in ps)
        if not finite or not nonzero:
            raise AssertionError(f"last block {i} gradient failed: finite={finite}, nonzero={nonzero}")
        blocks[str(i)] = {"finite": finite, "nonzero": nonzero}
    return {"frozen_gradients_absent": True, "last_blocks": blocks,
            "dormant_shadow_heads_may_have_no_gradient": True}


def step(legacy, model, raw, optimizer, a, weights, device, epoch, batch_index, audit=False):
    batch = legacy.move_training_batch(raw, device)
    optimizer.zero_grad(set_to_none=True)
    loss, components = legacy.compute_training_loss(model, batch, a, weights,
                                                    epoch=epoch, batch_index=batch_index)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("non-finite training loss")
    loss.backward()
    proof = gradient_audit(model) if audit else None
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], a.grad_clip)
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("non-finite gradient norm")
    optimizer.step()
    return components, proof


def batch_identity(raw):
    def values(x):
        return x.tolist() if hasattr(x, "tolist") else list(x)
    return {"sources": raw["source_key"], "start": values(raw["start"]),
            "gain": values(raw["gain"])}


def run_benchmark(legacy, model, dataset, loader, dev, optimizer, a, weights, device, initial):
    total = a.benchmark_warmup_steps + a.benchmark_steps
    if total > len(loader):
        raise ValueError("benchmark must fit one epoch, without recycling source groups")
    dataset.set_epoch(1)
    model.train()
    iterator = iter(loader)
    times, order, proof = [], [], None
    for i in range(total):
        if i == a.benchmark_warmup_steps and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        start = time.perf_counter()
        raw = next(iterator)
        components, check = step(legacy, model, raw, optimizer, a, weights, device, 1, i, audit=(i == 0))
        sync(device)
        elapsed = time.perf_counter() - start
        if i >= a.benchmark_warmup_steps:
            times.append(elapsed)
        order.append(batch_identity(raw))
        proof = check or proof
        print(json.dumps({"event": "benchmark_step", "step": i + 1,
                          "warmup": i < a.benchmark_warmup_steps, "seconds": elapsed}), flush=True)
    dev_seconds = None
    if a.benchmark_full_dev:
        sync(device)
        start = time.perf_counter()
        legacy.evaluate_dev_head_ce(model, dev, a, device)
        sync(device)
        dev_seconds = time.perf_counter() - start
    frozen = parameter_digest(model, frozen_only=True)
    if frozen != initial["frozen_parameter_sha256"]:
        raise AssertionError("frozen WavLM prefix changed during benchmark")
    result = {"status": "complete", "mode": "timing_only_not_a_formal_training_replicate",
        "variant": a.variant, "seed": a.seed, "warmup_updates": a.benchmark_warmup_steps,
        "timed_updates": len(times), "step_seconds": times,
        "step_seconds_mean": statistics.mean(times), "step_seconds_median": statistics.median(times),
        "step_seconds_max": max(times), "full_dev_seconds": dev_seconds,
        "training_steps_per_epoch": len(loader), "planned_steps_all_ten_runs": len(loader) * 50 * 10,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "frozen_parameter_sha256_after": frozen, "frozen_parameters_unchanged": True,
        "gradient_audit": proof,
        "source_crop_order_sha256": hashlib.sha256(json.dumps(order, sort_keys=True).encode()).hexdigest(),
        "benchmark_models_are_not_used_for_formal_results": True, "test_audio_accessed": False}
    if dev_seconds is not None:
        result["projected_ten_run_training_plus_dev_seconds"] = 12000 * statistics.mean(times) + 500 * dev_seconds
    write_json(a.output_dir / "benchmark.json", result)
    return result


def save_full(path, model, a, epoch, development):
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    torch.save({"schema": "wavlm-factorial-training-checkpoint/v1", "model_state": model.state_dict(),
                "variant": a.variant, "seed": a.seed, "epoch": epoch,
                "dev_selection": development, "backbone_checkpoint_sha256": a.checkpoint_sha256,
                "trainable_last_layers": 2, "embedding_dim": 256,
                "factor_levels": model.factor_levels,
                "training_only_structural_heads_removed": model.structural_state_head is None}, tmp)
    os.replace(tmp, path)


def rng_state(generator, device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(), "loader_generator": generator.get_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}


def restore_rng(state, generator, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    generator.set_state(state["loader_generator"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])


def science_signature(a):
    excluded = {"output_dir", "resume", "mode", "benchmark_steps", "benchmark_warmup_steps",
                "benchmark_full_dev", "overwrite", "legacy_script", "backbone_checkpoint"}
    config = {k: str(v) if isinstance(v, Path) else v
              for k, v in vars(a).items() if k not in excluded}
    config["sample_manifest_sha256"] = sha256_file(a.sample_manifest)
    config["pair_manifest_sha256"] = sha256_file(a.pair_manifest)
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save_latest(path, payload):
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_training(legacy, model, dataset, loader, dev, optimizer, a, weights, device, initial):
    history, best, best_epoch, first_proof = [], math.inf, -1, None
    best_trainable, best_dev, start_epoch = None, None, 1
    signature = science_signature(a)
    latest = a.output_dir / "latest_epoch.pt"
    if a.resume and latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["science_signature"] != signature or saved["initial"] != initial:
            raise ValueError("resume configuration / initialization differs from committed epoch")
        model.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        history, best, best_epoch = saved["history"], saved["best_value"], saved["best_epoch"]
        best_trainable, best_dev = saved["best_trainable_state"], saved["best_dev"]
        first_proof = saved["gradient_audit_first_step"]
        start_epoch = int(saved["epoch"]) + 1
        restore_rng(saved["rng"], loader.generator, device)
        print(json.dumps({"event": "resumed_epoch_boundary", "completed_epoch": start_epoch - 1}), flush=True)
    # New five-pair family, not the old 20260713/14/15 epoch-replay contract.
    for epoch in range(start_epoch, 51):
        dataset.set_epoch(epoch)
        model.train()
        sums, order = {}, []
        sync(device)
        started = time.perf_counter()
        for i, raw in enumerate(loader):
            components, proof = step(legacy, model, raw, optimizer, a, weights, device,
                                      epoch, i, audit=(epoch == 1 and i == 0))
            first_proof = proof or first_proof
            for k, v in components.items():
                sums[k] = sums.get(k, 0.) + v
            order.append(batch_identity(raw))
        sync(device)
        training_seconds = time.perf_counter() - started
        start_dev = time.perf_counter()
        development = legacy.evaluate_dev_head_ce(model, dev, a, device)
        sync(device)
        dev_seconds = time.perf_counter() - start_dev
        value = float(development["selection_head_ce"])
        if not math.isfinite(value):
            raise FloatingPointError("non-finite development selection score")
        improved = value < best - a.min_delta
        if improved:
            best, best_epoch = value, epoch
            best_trainable = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            best_dev = development
            save_full(a.output_dir / "best_model.pt", model, a, epoch, development)
        row = {"epoch": epoch, "train": {k: v / len(loader) for k, v in sums.items()},
               "dev": development, "selected": improved,
               "train_seconds": training_seconds, "dev_seconds": dev_seconds,
               "optimizer_steps": len(loader),
               "source_crop_order_sha256": hashlib.sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()}
        history.append(row)
        sync(device)
        save_latest(latest, {"schema": "wavlm-epoch-resume/v1", "epoch": epoch,
            "science_signature": signature, "initial": initial,
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "rng": rng_state(loader.generator, device), "history": history,
            "best_value": best, "best_epoch": best_epoch,
            "best_trainable_state": best_trainable, "best_dev": best_dev,
            "gradient_audit_first_step": first_proof})
        write_json(a.output_dir / "training_history.json", history)
        print(json.dumps({"event": "epoch", "epoch": epoch, "selected": improved,
                          "dev_head_ce": value, "train_seconds": training_seconds,
                          "dev_seconds": dev_seconds}), flush=True)
    frozen = parameter_digest(model, frozen_only=True)
    if frozen != initial["frozen_parameter_sha256"]:
        raise AssertionError("frozen WavLM prefix changed during training")
    if len(history) != 50 or best_trainable is None:
        raise AssertionError("formal run must complete all 50 committed epochs")
    selected = model.state_dict()
    selected.update(best_trainable)
    model.load_state_dict(selected, strict=True)
    # Recreate best from the committed snapshot, even after a partial write/crash.
    save_full(a.output_dir / "best_model.pt", model, a, best_epoch, best_dev)
    model.drop_training_only_structural_heads()
    save_full(a.output_dir / "deployment_model.pt", model, a, best_epoch, best_dev)
    selection = {"status": "complete", "mode": "formal_fixed_budget_training", "variant": a.variant,
        "seed": a.seed, "criterion": "original uncalibrated mean native M/C development CE",
        "scope": "source_registry_dev/full", "best_epoch": best_epoch, "best_value": best,
        "fixed_epoch_budget": 50, "actual_epochs": len(history),
        "actual_optimizer_steps": len(loader) * len(history), "early_stopping": False,
        "DAC_or_test_used_for_checkpoint_selection": False, "test_audio_accessed": False,
        "training_only_structural_heads_removed": True,
        "frozen_parameters_unchanged": True, "frozen_parameter_sha256_after": frozen,
        "epoch_resume_supported": True, "latest_committed_epoch": 50,
        "cuda_memory_fraction": a.cuda_memory_fraction,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "gradient_audit_first_step": first_proof,
        "deployment_checkpoint_sha256": sha256_file(a.output_dir / "deployment_model.pt")}
    write_json(a.output_dir / "selection.json", selection)
    return selection


def main():
    a, legacy = parse_args()
    validate_args(a)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.cpu_threads)
    legacy.set_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = legacy.resolve_device(a.device)
    if device.type == "cuda":
        memory_device = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction, memory_device)
        torch.cuda.reset_peak_memory_stats(device)
    samples, pairs = legacy.read_jsonl(a.sample_manifest), legacy.read_jsonl(a.pair_manifest)
    manifest = legacy.validate_manifests(samples, pairs)
    train = legacy.build_source_groups(samples, pairs, "train")
    dev = legacy.build_source_groups(samples, pairs, "dev")
    if len(train) != 96 or len(dev) != 24 or len(legacy.ALL_STATES) != 12:
        raise ValueError("registered source training requires 96 train,24 dev,12 states")
    model, checkpoint = build_from_checkpoint(a.backbone_checkpoint, legacy, a)
    model_audit = model.audit()
    initial = {"representation_parameter_sha256": parameter_digest(model, representation_only=True),
               "all_parameter_sha256": parameter_digest(model),
               "frozen_parameter_sha256": parameter_digest(model, frozen_only=True)}
    receipt = {"schema": "wavlm-paired-run/v1", "config": legacy.serializable_args(a),
        "legacy_sha256": sha256_file(a.legacy_script), "entry_sha256": sha256_file(Path(__file__)),
        "adapter_sha256": sha256_file(Path(__file__).with_name("wavlm_factorial.py")),
        "checkpoint": checkpoint, "model": model_audit, "initial": initial,
        "manifests": {"samples_sha256": sha256_file(a.sample_manifest),
                      "pairs_sha256": sha256_file(a.pair_manifest), "audit": manifest},
        "software": {"python": sys.version, "torch": torch.__version__,
                     "platform": platform.platform()},
        "no_test_audio_or_DAC_audio_in_training_entry": True,
        "no_downloads": True, "precision": "float32", "new_seed_family_not_historical_replay": True}
    receipt["science_signature"] = science_signature(a)
    receipt_path = a.output_dir / "run_receipt.json"
    if a.resume:
        if not receipt_path.exists():
            raise ValueError("resume requires the original initialization receipt")
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("science_signature") != receipt["science_signature"] or previous["initial"] != initial:
            raise ValueError("resume disagrees with original run receipt")
        write_json(a.output_dir / ("resume_receipt_" + uuid.uuid4().hex + ".json"), receipt)
    else:
        write_json(receipt_path, receipt)
    model.to(device)
    dataset, loader, generator = create_loader(legacy, train, a, device)
    optimizer = optimizer_for(model, a)
    weights = legacy.variant_weights(a.variant, a)
    write_json(a.output_dir / "objective_weights.json", weights)
    fn = run_benchmark if a.mode == "benchmark" else run_training
    result = fn(legacy, model, dataset, loader, dev, optimizer, a, weights, device, initial)
    print(json.dumps({"event": "complete", "mode": a.mode,
                      "output_dir": str(a.output_dir), "status": result["status"]}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Preserve stdout/stderr and existing partial receipts. Never retry or
        # replace models, sources, or numerical settings automatically.
        traceback.print_exc()
        raise
