#!/usr/bin/env python3
"""Physically common-trim every registered CPS factorial source group.

The original audio is never modified.  Each group is trimmed to its shortest
frame count and written atomically under a new audio root.  The tool rewrites
both sample and relation-pair manifests, records original-to-normalized SHA256
lineage, and maintains an append-only progress ledger so interrupted runs can
resume without repeating valid work.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import soundfile as sf


ORIGINS = ("original",)
BANDWIDTHS = (1.5, 12.0)
DECODERS = ("encodec_native", "vocos_encodec")
CHANNELS = ("none", "opus_24kbps", "aac_64kbps")
EXPECTED_CELLS = set(itertools.product(ORIGINS, BANDWIDTHS, DECODERS, CHANNELS))


class CommonTrimError(RuntimeError):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CommonTrimError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise CommonTrimError(f"{path}:{line_no}: row must be an object")
            rows.append(row)
    return rows


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def short_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def cell_tuple(row: dict[str, Any]) -> tuple[str, float, str, str]:
    factor = row.get("cps_factorial") or {}
    try:
        return (
            str(factor["origin"]),
            float(factor["bandwidth_kbps"]),
            str(factor["decoder"]),
            str(factor["channel"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise CommonTrimError(f"sample {row.get('sample_id')}: incomplete cps_factorial cell") from exc


def infer_factor_levels(rows: Sequence[dict[str, Any]]) -> dict[str, tuple[Any, ...]]:
    if not rows:
        raise CommonTrimError("sample manifest is empty")
    cells = [cell_tuple(row) for row in rows]
    levels: dict[str, tuple[Any, ...]] = {
        "origin": tuple(sorted({cell[0] for cell in cells})),
        "bandwidth_kbps": tuple(sorted({cell[1] for cell in cells})),
        "decoder": tuple(sorted({cell[2] for cell in cells})),
        "channel": tuple(sorted({cell[3] for cell in cells})),
    }
    wrong: dict[str, list[Any]] = {}
    if len(levels["origin"]) not in (1, 2):
        wrong["origin"] = list(levels["origin"])
    for axis, size in {"bandwidth_kbps": 2, "decoder": 2, "channel": 3}.items():
        if len(levels[axis]) != size:
            wrong[axis] = list(levels[axis])
    if wrong:
        raise CommonTrimError(f"factorial axis cardinality mismatch: {wrong}")
    protocols = {str(row.get("cps_factorial", {}).get("protocol") or "") for row in rows}
    datasets = {str(row.get("dataset") or "") for row in rows}
    nested_datasets = {
        str(row.get("cps_factorial", {}).get("dataset_id") or "") for row in rows
    }
    protocols.discard("")
    datasets.discard("")
    nested_datasets.discard("")
    if len(protocols) > 1:
        raise CommonTrimError(f"sample manifest mixes protocol IDs: {sorted(protocols)}")
    if len(datasets) > 1:
        raise CommonTrimError(f"sample manifest mixes dataset IDs: {sorted(datasets)}")
    if len(nested_datasets) > 1:
        raise CommonTrimError(
            f"sample manifest mixes nested dataset IDs: {sorted(nested_datasets)}"
        )
    if datasets and nested_datasets and datasets != nested_datasets:
        raise CommonTrimError(
            "sample dataset identity disagrees between top-level dataset and "
            f"cps_factorial.dataset_id: {sorted(datasets)} != {sorted(nested_datasets)}"
        )

    registered_contracts = {
        canonical_json(row.get("cps_factorial", {}).get("factor_contract"))
        for row in rows
        if row.get("cps_factorial", {}).get("factor_contract") is not None
    }
    if len(registered_contracts) > 1:
        raise CommonTrimError("sample rows mix incompatible factor_contract registries")
    if registered_contracts:
        contract = json.loads(next(iter(registered_contracts)))
        axis_levels = contract.get("axis_levels", {})
        observed = {
            "origin": list(levels["origin"]),
            "bandwidth_kbps": list(levels["bandwidth_kbps"]),
            "decoder": list(levels["decoder"]),
            "channel": list(levels["channel"]),
        }
        for axis, values in observed.items():
            registered = axis_levels.get(axis)
            if registered is not None and set(registered) != set(values):
                raise CommonTrimError(
                    f"observed {axis} levels disagree with factor_contract: "
                    f"{values} != {registered}"
                )
    return levels


def load_progress(path: Path) -> dict[str, dict[str, Any]]:
    progress: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return progress
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # An interrupted append can only damage the final line.  It is
                # ignored; that sample will be regenerated safely.
                continue
            sample_id = row.get("sample_id")
            if sample_id:
                progress[str(sample_id)] = row
    return progress


def validate_groups(
    rows: Sequence[dict[str, Any]], sample_rate: int
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ids: set[str] = set()
    paths: set[str] = set()
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        source = str(row.get("source_key") or "")
        path_text = str(row.get("path") or "")
        if not sample_id or not source or not path_text:
            raise CommonTrimError("every sample row requires sample_id, source_key, and path")
        if sample_id in ids:
            raise CommonTrimError(f"duplicate sample_id: {sample_id}")
        ids.add(sample_id)
        normalized_input_path = os.path.normcase(os.path.normpath(path_text))
        if normalized_input_path in paths:
            raise CommonTrimError(f"duplicate input audio path: {path_text}")
        paths.add(normalized_input_path)
        groups[source].append(row)

    contracts = [
        row.get("cps_factorial", {}).get("factor_contract")
        for row in rows
        if row.get("cps_factorial", {}).get("factor_contract") is not None
    ]
    expected_count = len(EXPECTED_CELLS)
    if contracts:
        axis_levels = contracts[0].get("axis_levels", {})
        try:
            expected_count = math.prod(
                len(axis_levels[axis])
                for axis in ("origin", "bandwidth_kbps", "decoder", "channel")
            )
        except (KeyError, TypeError) as exc:
            raise CommonTrimError("factor_contract has incomplete axis_levels") from exc
    short_groups = {
        source: len(group) for source, group in groups.items() if len(group) != expected_count
    }
    if short_groups:
        source, count = next(iter(sorted(short_groups.items())))
        raise CommonTrimError(
            f"source {source}: expected exactly {expected_count} registered cells; rows={count}"
        )
    levels = infer_factor_levels(rows)
    inferred_count = (
        len(levels["origin"])
        * len(levels["bandwidth_kbps"])
        * len(levels["decoder"])
        * len(levels["channel"])
    )
    if inferred_count != expected_count:
        raise CommonTrimError(
            f"factor_contract expects {expected_count} cells but observed axes imply {inferred_count}"
        )
    expected_cells = set(
        itertools.product(
            levels["origin"],
            levels["bandwidth_kbps"],
            levels["decoder"],
            levels["channel"],
        )
    )

    targets: dict[str, int] = {}
    for source, group in sorted(groups.items()):
        cells = [cell_tuple(row) for row in group]
        if (
            len(group) != expected_count
            or len(set(cells)) != expected_count
            or set(cells) != expected_cells
        ):
            missing = sorted(expected_cells - set(cells))
            extra = sorted(set(cells) - expected_cells)
            raise CommonTrimError(
                f"source {source}: expected exactly {expected_count} registered cells; rows={len(group)}, "
                f"unique={len(set(cells))}, missing={missing[:3]}, extra={extra[:3]}"
            )
        splits = {str(row.get("split")) for row in group}
        speakers = {str(row.get("speaker_id")) for row in group}
        if len(splits) != 1:
            raise CommonTrimError(f"source {source}: cells cross splits: {sorted(splits)}")
        if len(speakers) != 1:
            raise CommonTrimError(f"source {source}: cells have inconsistent speakers: {sorted(speakers)}")
        frame_counts: list[int] = []
        for row in group:
            path = Path(str(row["path"]))
            if not path.exists():
                raise CommonTrimError(f"missing input audio: {path}")
            info = sf.info(path)
            if int(info.samplerate) != sample_rate or int(info.channels) != 1:
                raise CommonTrimError(
                    f"{path}: expected mono {sample_rate} Hz, got {info.channels} ch {info.samplerate} Hz"
                )
            if int(info.frames) <= 0:
                raise CommonTrimError(f"{path}: zero frames")
            manifest_sha = str(row.get("sha256") or "")
            if len(manifest_sha) != 64:
                raise CommonTrimError(f"sample {row['sample_id']}: missing manifest SHA256")
            frame_counts.append(int(info.frames))
        targets[source] = min(frame_counts)
    return groups, targets


def output_audio_path(audio_root: Path, row: dict[str, Any]) -> Path:
    origin, bandwidth, decoder, channel = cell_tuple(row)
    split = str(row["split"])
    source_slug = short_id(str(row["source_key"]))
    if split not in ("train", "dev", "test") or origin != "original" or decoder not in DECODERS or channel not in CHANNELS:
        raise CommonTrimError("Unexpected path component in factorial sample")
    return audio_root / split / source_slug / origin / f"b{bandwidth:g}" / decoder / f"{channel}.flac"


def receipt_is_valid(
    receipt: dict[str, Any] | None,
    output_path: Path,
    input_sha: str,
    target_frames: int,
    sample_rate: int,
) -> tuple[bool, str | None]:
    if not receipt or not output_path.exists():
        return False, None
    if (
        receipt.get("input_sha256") != input_sha
        or int(receipt.get("common_trim_frames", -1)) != target_frames
        or Path(str(receipt.get("normalized_path", ""))) != output_path
    ):
        return False, None
    info = sf.info(output_path)
    if int(info.frames) != target_frames or int(info.samplerate) != sample_rate or int(info.channels) != 1:
        return False, None
    output_sha = sha256_file(output_path)
    if output_sha != receipt.get("normalized_sha256"):
        return False, None
    return True, output_sha


def atomic_trim(input_path: Path, output_path: Path, frames: int, sample_rate: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if input_path.resolve() == output_path.resolve():
        raise CommonTrimError(f"refusing to overwrite input audio: {input_path}")
    temporary = output_path.with_name(f".{output_path.stem}.tmp-{os.getpid()}.flac")
    try:
        with sf.SoundFile(input_path, mode="r") as source:
            audio = source.read(frames=frames, dtype="int16", always_2d=True)
        if audio.shape != (frames, 1):
            raise CommonTrimError(f"{input_path}: expected {(frames, 1)} samples, got {audio.shape}")
        sf.write(temporary, audio, sample_rate, format="FLAC", subtype="PCM_16")
        check = sf.info(temporary)
        if int(check.frames) != frames or int(check.samplerate) != sample_rate or int(check.channels) != 1:
            raise CommonTrimError(f"temporary output validation failed: {temporary}")
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()


def normalize_sample_row(
    row: dict[str, Any],
    output_path: Path,
    input_sha: str,
    output_sha: str,
    input_frames: int,
    target_frames: int,
    sample_rate: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = copy.deepcopy(row)
    original_path = str(row["path"])
    manifest_input_sha = str(row["sha256"])
    normalized["path"] = str(output_path)
    normalized["sha256"] = output_sha
    normalized["duration_sec"] = target_frames / sample_rate
    normalized["sample_rate"] = sample_rate
    normalized["channels"] = 1
    audio = normalized.setdefault("audio", {})
    audio.update({"container": "flac", "codec": "flac", "bit_depth": 16})
    factor = normalized.setdefault("cps_factorial", {})
    factor["common_trim_frames"] = target_frames
    factor["group_gain"] = 1.0
    factor["normalization"] = "physical_common_prefix_trim_v1"
    provenance = normalized.setdefault("provenance", {})
    provenance["common_trim"] = {
        "tool": "common_trim_cps_factorial_audio.py",
        "version": 1,
        "operation": "common_prefix_trim_to_source_minimum",
        "original_path": original_path,
        "manifest_original_sha256": manifest_input_sha,
        "verified_original_sha256": input_sha,
        "normalized_sha256": output_sha,
        "original_frames": input_frames,
        "common_trim_frames": target_frames,
        "trimmed_frames": input_frames - target_frames,
        "group_gain": 1.0,
        "amplitude_modified": False,
    }
    lineage = {
        "sample_id": str(row["sample_id"]),
        "source_key": str(row["source_key"]),
        "split": str(row["split"]),
        "original_path": original_path,
        "original_sha256": input_sha,
        "normalized_path": str(output_path),
        "normalized_sha256": output_sha,
        "original_frames": input_frames,
        "common_trim_frames": target_frames,
        "trimmed_frames": input_frames - target_frames,
        "sample_rate": sample_rate,
        "channels": 1,
        "group_gain": 1.0,
    }
    return normalized, lineage


def normalize_pairs(
    pair_rows: Sequence[dict[str, Any]],
    original_by_id: dict[str, dict[str, Any]],
    normalized_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    pair_ids: set[str] = set()
    normalized_pairs: list[dict[str, Any]] = []
    for row in pair_rows:
        pair_id = str(row.get("pair_id") or "")
        if not pair_id or pair_id in pair_ids:
            raise CommonTrimError(f"missing or duplicate pair_id: {pair_id}")
        pair_ids.add(pair_id)
        sample_a = str(row.get("sample_id_a") or "")
        sample_b = str(row.get("sample_id_b") or "")
        if sample_a not in normalized_by_id or sample_b not in normalized_by_id:
            raise CommonTrimError(f"pair {pair_id}: endpoint sample missing from normalized manifest")
        original_a = original_by_id[sample_a]
        original_b = original_by_id[sample_b]
        normalized_a = normalized_by_id[sample_a]
        normalized_b = normalized_by_id[sample_b]
        updated = copy.deepcopy(row)
        updated["path_a"] = normalized_a["path"]
        updated["path_b"] = normalized_b["path"]
        updated["audio_sha256_a"] = normalized_a["sha256"]
        updated["audio_sha256_b"] = normalized_b["sha256"]
        updated["common_trim_frames_a"] = normalized_a["cps_factorial"]["common_trim_frames"]
        updated["common_trim_frames_b"] = normalized_b["cps_factorial"]["common_trim_frames"]
        updated["group_gain_a"] = 1.0
        updated["group_gain_b"] = 1.0
        updated["audio_normalization_lineage"] = {
            "original_path_a": original_a["path"],
            "original_path_b": original_b["path"],
            "original_sha256_a": original_a["sha256"],
            "original_sha256_b": original_b["sha256"],
            "normalized_path_a": normalized_a["path"],
            "normalized_path_b": normalized_b["path"],
            "normalized_sha256_a": normalized_a["sha256"],
            "normalized_sha256_b": normalized_b["sha256"],
            "operation": "physical_common_prefix_trim_v1",
        }
        if updated["path_a"] == row.get("path_a") or updated["path_b"] == row.get("path_b"):
            raise CommonTrimError(f"pair {pair_id}: normalized endpoint path still points to original audio")
        normalized_pairs.append(updated)
    normalized_pairs.sort(key=lambda item: str(item["pair_id"]))
    return normalized_pairs


def validate_pair_identity(
    sample_rows: Sequence[dict[str, Any]], pair_rows: Sequence[dict[str, Any]]
) -> None:
    sample_protocols = {
        str(row.get("cps_factorial", {}).get("protocol") or "") for row in sample_rows
    }
    sample_datasets = {str(row.get("dataset") or "") for row in sample_rows}
    pair_protocols = {str(row.get("protocol") or "") for row in pair_rows}
    pair_datasets = {str(row.get("dataset") or "") for row in pair_rows}
    for values, name in (
        (sample_protocols, "sample protocol"),
        (sample_datasets, "sample dataset"),
        (pair_protocols, "pair protocol"),
        (pair_datasets, "pair dataset"),
    ):
        nonempty = values - {""}
        if len(nonempty) > 1 or (nonempty and "" in values):
            raise CommonTrimError(f"manifest has partial or mixed {name} IDs: {sorted(values)}")
    sample_protocols.discard("")
    sample_datasets.discard("")
    pair_protocols.discard("")
    pair_datasets.discard("")
    if pair_protocols and pair_protocols != sample_protocols:
        raise CommonTrimError(
            f"sample/pair protocol ID mismatch: {sorted(sample_protocols)} != {sorted(pair_protocols)}"
        )
    if pair_datasets and pair_datasets != sample_datasets:
        raise CommonTrimError(
            f"sample/pair dataset ID mismatch: {sorted(sample_datasets)} != {sorted(pair_datasets)}"
        )


def normalize_dataset(
    sample_manifest: Path,
    pair_manifest: Path,
    audio_out_root: Path,
    manifest_out_dir: Path,
    sample_rate: int = 24000,
    force: bool = False,
    progress_every_groups: int = 8,
) -> dict[str, Any]:
    sample_manifest = sample_manifest.resolve()
    pair_manifest = pair_manifest.resolve()
    audio_out_root = audio_out_root.resolve()
    manifest_out_dir = manifest_out_dir.resolve()
    samples = read_jsonl(sample_manifest)
    pairs = read_jsonl(pair_manifest)
    factor_levels = infer_factor_levels(samples)
    if {cell_tuple(row) for row in samples} != EXPECTED_CELLS:
        raise CommonTrimError("Expected the v2 factorial grid")
    validate_pair_identity(samples, pairs)
    groups, targets = validate_groups(samples, sample_rate)

    original_by_id = {str(row["sample_id"]): row for row in samples}
    output_paths = [output_audio_path(audio_out_root, row).resolve() for row in samples]
    if len(set(output_paths)) != len(output_paths):
        raise CommonTrimError("normalized output path collision")
    original_paths = {Path(str(row["path"])).resolve() for row in samples}
    overlap = original_paths.intersection(output_paths)
    if overlap:
        raise CommonTrimError(f"output root overlaps original audio paths: {next(iter(overlap))}")

    manifest_out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = manifest_out_dir / "normalization_progress.jsonl"
    progress = {} if force else load_progress(progress_path)
    normalized_rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    processed = 0
    reused = 0
    with progress_path.open("a", encoding="utf-8", newline="\n") as progress_handle:
        for group_index, (source, group) in enumerate(sorted(groups.items()), start=1):
            target = targets[source]
            for row in sorted(group, key=lambda item: str(item["sample_id"])):
                sample_id = str(row["sample_id"])
                input_path = Path(str(row["path"])).resolve()
                output_path = output_audio_path(audio_out_root, row).resolve()
                input_info = sf.info(input_path)
                input_frames = int(input_info.frames)
                input_sha = sha256_file(input_path)
                if input_sha != str(row["sha256"]):
                    raise CommonTrimError(
                        f"sample {sample_id}: input SHA mismatch; manifest={row['sha256']} actual={input_sha}"
                    )
                valid, output_sha = receipt_is_valid(
                    progress.get(sample_id), output_path, input_sha, target, sample_rate
                ) if not force else (False, None)
                if valid:
                    reused += 1
                else:
                    atomic_trim(input_path, output_path, target, sample_rate)
                    output_sha = sha256_file(output_path)
                    receipt = {
                        "sample_id": sample_id,
                        "input_sha256": input_sha,
                        "normalized_path": str(output_path),
                        "normalized_sha256": output_sha,
                        "common_trim_frames": target,
                    }
                    progress_handle.write(canonical_json(receipt) + "\n")
                    progress[sample_id] = receipt
                    processed += 1
                assert output_sha is not None
                normalized, lineage = normalize_sample_row(
                    row, output_path, input_sha, output_sha, input_frames, target, sample_rate
                )
                normalized_rows.append(normalized)
                lineage_rows.append(lineage)
            progress_handle.flush()
            os.fsync(progress_handle.fileno())
            if group_index % max(1, progress_every_groups) == 0 or group_index == len(groups):
                print(canonical_json({
                    "event": "common_trim_progress",
                    "groups_done": group_index,
                    "groups_total": len(groups),
                    "files_written": processed,
                    "files_reused": reused,
                }), flush=True)

    normalized_rows.sort(key=lambda item: str(item["sample_id"]))
    lineage_rows.sort(key=lambda item: str(item["sample_id"]))
    normalized_by_id = {str(row["sample_id"]): row for row in normalized_rows}
    normalized_pairs = normalize_pairs(pairs, original_by_id, normalized_by_id)

    # Final cross-artifact verification before publishing manifests.
    for row in normalized_rows:
        info = sf.info(row["path"])
        target = int(row["cps_factorial"]["common_trim_frames"])
        if int(info.frames) != target or int(info.samplerate) != sample_rate or int(info.channels) != 1:
            raise CommonTrimError(f"final output validation failed: {row['path']}")
        if abs(float(row["duration_sec"]) - target / sample_rate) > 1e-12:
            raise CommonTrimError(f"duration mismatch: {row['sample_id']}")
    for row in normalized_pairs:
        if normalized_by_id[str(row["sample_id_a"])]["path"] != row["path_a"]:
            raise CommonTrimError(f"pair path_a stale: {row['pair_id']}")
        if normalized_by_id[str(row["sample_id_b"])]["path"] != row["path_b"]:
            raise CommonTrimError(f"pair path_b stale: {row['pair_id']}")

    sample_out = manifest_out_dir / "cps_factorial_samples.jsonl"
    pair_out = manifest_out_dir / "cps_factorial_relation_pairs.jsonl"
    lineage_out = manifest_out_dir / "normalization_lineage.jsonl"
    write_jsonl_atomic(sample_out, normalized_rows)
    write_jsonl_atomic(pair_out, normalized_pairs)
    write_jsonl_atomic(lineage_out, lineage_rows)
    target_distribution = Counter(targets.values())
    summary = {
        "schema_version": 1,
        "operation": "physical_common_prefix_trim_v1",
        "input_sample_manifest": str(sample_manifest),
        "input_sample_manifest_sha256": sha256_file(sample_manifest),
        "input_pair_manifest": str(pair_manifest),
        "input_pair_manifest_sha256": sha256_file(pair_manifest),
        "normalized_audio_root": str(audio_out_root),
        "normalized_sample_manifest": str(sample_out),
        "normalized_sample_manifest_sha256": sha256_file(sample_out),
        "normalized_pair_manifest": str(pair_out),
        "normalized_pair_manifest_sha256": sha256_file(pair_out),
        "lineage_manifest": str(lineage_out),
        "lineage_manifest_sha256": sha256_file(lineage_out),
        "source_groups": len(groups),
        "sample_rows": len(normalized_rows),
        "pair_rows": len(normalized_pairs),
        "files_written_this_run": processed,
        "files_reused_from_valid_receipts": reused,
        "sample_rate": sample_rate,
        "channels": 1,
        "group_gain": 1.0,
        "factor_levels": {key: list(values) for key, values in factor_levels.items()},
        "protocol_ids": sorted({str(row.get("cps_factorial", {}).get("protocol") or "") for row in samples}),
        "dataset_ids": sorted({str(row.get("dataset") or "") for row in samples}),
        "amplitude_modified": False,
        "target_frame_distribution": {str(key): value for key, value in sorted(target_distribution.items())},
        "trimmed_sample_count": sum(row["trimmed_frames"] > 0 for row in lineage_rows),
        "total_trimmed_frames": sum(int(row["trimmed_frames"]) for row in lineage_rows),
        "pair_endpoint_paths_synchronized": True,
        "original_audio_overwritten": False,
    }
    write_json_atomic(manifest_out_dir / "common_trim_summary.json", summary)
    return summary


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--sample-manifest", type=Path, required=True)
    out.add_argument("--pair-manifest", type=Path, required=True)
    out.add_argument("--audio-out-root", type=Path, required=True)
    out.add_argument("--manifest-out-dir", type=Path, required=True)
    out.add_argument("--sample-rate", type=int, default=24000)
    out.add_argument("--force", action="store_true", help="Regenerate output audio even when a valid receipt exists.")
    out.add_argument("--progress-every-groups", type=int, default=8)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        summary = normalize_dataset(
            sample_manifest=args.sample_manifest,
            pair_manifest=args.pair_manifest,
            audio_out_root=args.audio_out_root,
            manifest_out_dir=args.manifest_out_dir,
            sample_rate=args.sample_rate,
            force=args.force,
            progress_every_groups=args.progress_every_groups,
        )
    except (CommonTrimError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
