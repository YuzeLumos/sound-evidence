#!/usr/bin/env python3
"""Generate a source-matched v2 factorial CPS benchmark.

The benchmark crosses registered automatically known factors for every utterance:

* origin: one fixed nuisance level;
* bandwidth: two registered EnCodec bandwidths;
* decoder: EnCodec native vs. Vocos-EnCodec;
* channel: none, Opus 24 kbps, or AAC 64 kbps.

The bandwidth factor is intentionally not an ordinary task label.  It supports
a relation query whose positive pairs share the exact upstream token tensor and
whose negative pairs use different bandwidths.  Positive and negative pairs
have identical source/origin/channel/decoder endpoints and balanced bandwidth
marginals at both endpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from encodec import EncodecModel

import numpy as np
import soundfile as sf

from factorial_channels import apply_operation, detect_ffmpeg


DEFAULT_ORIGIN_CLASSES = {
    "original_recording": "original",
}
DEFAULT_BANDWIDTHS = (1.5, 12.0)
DEFAULT_PROTOCOL_ID = "cps_factorial_source_matched_protocol_v2"
DEFAULT_DATASET_ID = "CPSFactorial-v2"
SUPPORTED_BANDWIDTHS = (1.5, 3.0, 6.0, 12.0)

# Backward-compatible public constants used by existing tests and utilities.
ORIGIN_CLASSES = DEFAULT_ORIGIN_CLASSES
BANDWIDTHS = DEFAULT_BANDWIDTHS
DECODERS = ("encodec_native", "vocos_encodec")
CHANNELS = ("none", "opus_24kbps", "aac_64kbps")
CHANNEL_LABELS = {name: index for index, name in enumerate(CHANNELS)}
DECODER_LABELS = {name: index for index, name in enumerate(DECODERS)}
SPLITS = ("train", "dev", "test")


def parse_origin_classes(value: str) -> dict[str, str]:
    """Parse ordered ``formation_class=origin_id`` entries."""
    entries = [entry.strip() for entry in value.split(",") if entry.strip()]
    mapping: dict[str, str] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"origin class entry must be FORMATION_CLASS=ORIGIN_ID: {entry!r}")
        formation, origin = (part.strip() for part in entry.split("=", 1))
        if not formation or not origin or formation in mapping:
            raise ValueError(f"invalid or duplicate origin class entry: {entry!r}")
        mapping[formation] = origin
    if len(mapping) not in (1, 2) or len(set(mapping.values())) != len(mapping):
        raise ValueError(
            "--origin-classes requires one fixed origin or two unique O-query origins"
        )
    return mapping


def parse_bandwidths(value: str) -> tuple[float, float]:
    try:
        levels = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"invalid --bandwidths value: {value!r}") from exc
    if len(levels) != 2 or len(set(levels)) != 2:
        raise ValueError("--bandwidths requires exactly two distinct levels")
    if tuple(sorted(levels)) != levels:
        raise ValueError("--bandwidths must be strictly increasing")
    unsupported = [level for level in levels if level not in SUPPORTED_BANDWIDTHS]
    if unsupported:
        raise ValueError(
            f"unsupported bandwidths {unsupported}; expected two from {list(SUPPORTED_BANDWIDTHS)}"
        )
    return levels[0], levels[1]


def normalize_path_text(value: str) -> str:
    return value.replace("\\", "/").rstrip("/")


def parse_path_maps(values: list[str]) -> list[tuple[str, str]]:
    mappings: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"path map must be OLD=NEW: {value!r}")
        old, new = value.split("=", 1)
        mappings.append((normalize_path_text(old), normalize_path_text(new)))
    return sorted(mappings, key=lambda item: len(item[0]), reverse=True)


def resolve_manifest_path(value: str, mappings: list[tuple[str, str]]) -> Path:
    normalized = normalize_path_text(value)
    for old, new in mappings:
        if normalized == old or normalized.startswith(old + "/"):
            normalized = new + normalized[len(old):]
            break
    return Path(normalized)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def stable_digest(seed: int, *parts: object) -> str:
    text = "|".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def source_key(row: dict[str, Any]) -> str:
    return str(row.get("stage1", {}).get("source_key") or row.get("sample_id"))


def formation_class(row: dict[str, Any]) -> str:
    return str(row.get("stage1", {}).get("formation_class") or row.get("formation", {}).get("mechanism"))


def split_name(row: dict[str, Any]) -> str:
    return str(row.get("split") or row.get("stage1", {}).get("original_split") or "")


def speaker_id(row: dict[str, Any]) -> str:
    return str(row.get("speaker_id") or row.get("stage1", {}).get("speaker_id") or "")


def index_stage1_rows(
    rows: list[dict[str, Any]],
    origin_classes: dict[str, str],
    path_maps: list[tuple[str, str]],
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for original in rows:
        cls = formation_class(original)
        if cls not in origin_classes:
            continue
        row = dict(original)
        row["path"] = str(resolve_manifest_path(str(row["path"]), path_maps))
        grouped[source_key(row)][cls] = row
    return grouped


def excluded_speakers_from_registries(
    paths: list[Path],
    stage1_rows: list[dict[str, Any]],
) -> tuple[set[str], dict[str, Any]]:
    speaker_by_source: dict[str, str] = {}
    for row in stage1_rows:
        key = source_key(row)
        speaker = speaker_id(row)
        if key and speaker:
            previous = speaker_by_source.setdefault(key, speaker)
            if previous != speaker:
                raise ValueError(f"stage1 source {key!r} has inconsistent speaker IDs")
    excluded: set[str] = set()
    audit: dict[str, Any] = {}
    for path in paths:
        rows = read_jsonl(path)
        before = len(excluded)
        unresolved: list[str] = []
        for row in rows:
            speaker = speaker_id(row)
            key = str(
                row.get("source_key")
                or row.get("source_key_a")
                or row.get("stage1", {}).get("source_key")
                or ""
            )
            if not speaker and key:
                speaker = speaker_by_source.get(key, "")
            if speaker:
                excluded.add(speaker)
            elif key:
                unresolved.append(key)
        if unresolved:
            raise ValueError(
                f"could not resolve speakers for {len(unresolved)} rows in {path}; first={unresolved[0]}"
            )
        audit[str(path)] = {
            "rows": len(rows),
            "new_excluded_speakers": len(excluded) - before,
        }
    return excluded, audit


def validate_candidate_group(
    key: str,
    by_class: dict[str, dict[str, Any]],
    origin_classes: dict[str, str],
    min_duration: float,
    max_duration: float,
    excluded_speakers: set[str],
) -> tuple[bool, str, str]:
    required = set(origin_classes)
    if not required.issubset(by_class):
        return False, "missing_upstream_asset", ""
    original_class = next(iter(origin_classes))
    split = split_name(by_class[original_class])
    if split not in SPLITS or any(split_name(by_class[cls]) != split for cls in required):
        return False, "split_mismatch", ""
    speakers = {speaker_id(by_class[cls]) for cls in required}
    if len(speakers) != 1 or "" in speakers:
        return False, "speaker_mismatch", ""
    speaker = next(iter(speakers))
    if speaker in excluded_speakers:
        return False, "excluded_speaker", speaker
    durations = [float(by_class[cls].get("duration_sec") or 0.0) for cls in required]
    if any(duration < min_duration or duration > max_duration for duration in durations):
        return False, "duration_out_of_range", speaker
    if any(not Path(str(by_class[cls]["path"])).exists() for cls in required):
        return False, "missing_local_file", speaker
    return True, "eligible", speaker


def select_groups_from_registry(
    registry_rows: list[dict[str, Any]],
    stage1_rows: list[dict[str, Any]],
    *,
    origin_classes: dict[str, str],
    path_maps: list[tuple[str, str]],
    min_duration: float,
    max_duration: float,
    excluded_speakers: set[str],
) -> list[dict[str, Any]]:
    indexed = index_stage1_rows(stage1_rows, origin_classes, path_maps)
    selected: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for registry in registry_rows:
        key = str(registry["source_key"])
        if key in seen_sources:
            raise ValueError(f"duplicate source in selected registry: {key}")
        seen_sources.add(key)
        if key not in indexed:
            raise ValueError(f"selected registry source is absent from stage1: {key}")
        by_class = {cls: dict(row) for cls, row in indexed[key].items()}
        origin_paths = registry.get("origin_paths", {})
        upstream_paths = registry.get("upstream_paths", {})
        for cls, origin in origin_classes.items():
            override = origin_paths.get(origin) or upstream_paths.get(cls) or upstream_paths.get(origin)
            if override:
                by_class[cls]["path"] = str(resolve_manifest_path(str(override), path_maps))
        eligible, reason, speaker = validate_candidate_group(
            key,
            by_class,
            origin_classes,
            min_duration,
            max_duration,
            excluded_speakers,
        )
        if not eligible:
            raise ValueError(f"selected registry source {key} is ineligible: {reason}")
        split = str(registry.get("split") or split_name(by_class[next(iter(origin_classes))]))
        if split != split_name(by_class[next(iter(origin_classes))]):
            raise ValueError(f"selected registry split disagrees with stage1 for {key}")
        selected.append(
            {"source_key": key, "split": split, "speaker_id": speaker, "rows": by_class}
        )
    return selected


def source_selection_audit(
    selected: list[dict[str, Any]],
    excluded_speakers: set[str],
    exclusion_inputs: dict[str, Any],
    seed: int,
    min_duration: float,
    max_duration: float,
    registry_used: bool,
) -> dict[str, Any]:
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    for item in selected:
        speaker_splits[str(item["speaker_id"])].add(str(item["split"]))
    overlaps = {speaker: splits for speaker, splits in speaker_splits.items() if len(splits) > 1}
    selected_speakers = set(speaker_splits)
    if overlaps:
        raise ValueError(f"selected speakers cross splits: {list(overlaps.items())[:5]}")
    if selected_speakers & excluded_speakers:
        raise ValueError("selected source registry contains an excluded pilot speaker")
    return {
        "algorithm": (
            "frozen registry order" if registry_used
            else "within each frozen stage1 split, sort sources by SHA256(seed|split|source_key)"
        ),
        "seed": seed,
        "duration_range_seconds": [min_duration, max_duration],
        "complete_upstream_assets_required": True,
        "excluded_speaker_count": len(excluded_speakers),
        "exclusion_inputs": exclusion_inputs,
        "selected_source_counts": dict(sorted(Counter(item["split"] for item in selected).items())),
        "selected_speaker_counts": {
            split: len({item["speaker_id"] for item in selected if item["split"] == split})
            for split in SPLITS
        },
        "speaker_overlap_across_splits": 0,
        "excluded_speaker_overlap": 0,
        "selected_registry_used": registry_used,
    }


def load_audio(path: Path, model: EncodecModel, device: torch.device) -> torch.Tensor:
    audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    import torch
    from encodec.utils import convert_audio

    waveform = torch.from_numpy(audio.T.copy())
    waveform = convert_audio(waveform, int(sample_rate), model.sample_rate, model.channels)
    return waveform.unsqueeze(0).to(device)


def bandwidth_to_id(bandwidth: float) -> int:
    supported = [1.5, 3.0, 6.0, 12.0]
    if bandwidth not in supported:
        raise ValueError(f"unsupported Vocos bandwidth {bandwidth}; expected one of {supported}")
    return supported.index(bandwidth)


def save_flac(path: Path, waveform: torch.Tensor, sample_rate: int, force: bool) -> None:
    if path.exists() and path.stat().st_size > 64 and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp-{os.getpid()}.flac")
    array = waveform.detach().cpu().squeeze().clamp(-1.0, 1.0).numpy().astype(np.float32)
    sf.write(tmp, array, sample_rate, format="FLAC", subtype="PCM_16")
    os.replace(tmp, path)


def audio_info(path: Path) -> tuple[float, int, int]:
    info = sf.info(path)
    return float(info.frames / info.samplerate), int(info.samplerate), int(info.channels)


def cell_id(origin: str, bandwidth: float, decoder: str, channel: str) -> str:
    return f"O={origin}|B={bandwidth:g}|M={decoder}|C={channel}"


def heldout_combination(decoder: str, channel: str) -> bool:
    # A preregistered compositional holdout: all individual factor levels remain
    # visible during training, while this terminal decoder/channel combination does not.
    return decoder == "vocos_encodec" and channel == "aac_64kbps"


def make_sample_row(
    *,
    source: dict[str, Any],
    origin_row: dict[str, Any],
    origin: str,
    bandwidth: float,
    decoder: str,
    channel: str,
    path: Path,
    token_sha: str,
    token_shape: list[int],
    created_utc: str,
    origin_class: str | None = None,
    origin_labels: dict[str, int] | None = None,
    origin_classes: dict[str, str] | None = None,
    bandwidths: tuple[float, float] = BANDWIDTHS,
    protocol_id: str = DEFAULT_PROTOCOL_ID,
    dataset_id: str = DEFAULT_DATASET_ID,
) -> dict[str, Any]:
    duration, sample_rate, channels = audio_info(path)
    key = str(source["source_key"])
    state = cell_id(origin, bandwidth, decoder, channel)
    if origin_labels is None:
        origin_labels = {"original": 0}
    if origin_classes is None:
        origin_classes = ORIGIN_CLASSES
    if origin not in origin_labels:
        raise ValueError(f"origin {origin!r} is absent from the registered label mapping")
    origin_is_query = len(origin_labels) > 1
    ordinary_task_factors = (["origin"] if origin_is_query else []) + ["decoder", "channel"]
    active_queries = (["O"] if origin_is_query else []) + ["M", "C", "R"]
    labels = {
        "sa_decoder": DECODER_LABELS[decoder],
        "pi_channel": CHANNEL_LABELS[channel],
    }
    if origin_is_query:
        labels["ad_origin"] = origin_labels[origin]
    sample_id = f"{dataset_id}:{short_id(key)}:{origin}:b{bandwidth:g}:{decoder}:{channel}"
    return {
        "sample_id": sample_id,
        "dataset": dataset_id,
        "role": "controlled_factorial",
        "split": source["split"],
        "source_key": key,
        "speaker_id": str(origin_row.get("stage1", {}).get("speaker_id") or "unknown"),
        "path": str(path),
        "sha256": sha256_file(path),
        "duration_sec": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "audio": {"container": "flac", "codec": "flac", "bit_depth": 16},
        "formation": {
            "origin": origin,
            "origin_source_class": origin_class,
            "tokenizer": "encodec_24khz",
            "bandwidth_kbps": bandwidth,
            "decoder": decoder,
            "channel": channel,
        },
        "labels": labels,
        "cps_factorial": {
            "protocol": protocol_id,
            "dataset_id": dataset_id,
            "cell_id": state,
            "origin": origin,
            "bandwidth_kbps": bandwidth,
            "decoder": decoder,
            "channel": channel,
            "token_sha256": token_sha,
            "token_shape": token_shape,
            "ordinary_task_factors": ordinary_task_factors,
            "structure_only_factor": "bandwidth_kbps",
            "combination_partition": "heldout_mxc" if heldout_combination(decoder, channel) else "seen_mxc",
            "factor_contract": {
                "axis_levels": {
                    "origin": list(origin_labels),
                    "bandwidth_kbps": list(bandwidths),
                    "decoder": list(DECODERS),
                    "channel": list(CHANNELS),
                },
                "origin_source_classes": {
                    origin_id: source_class for source_class, origin_id in origin_classes.items()
                },
                "factor_roles": {
                    "origin": "query" if origin_is_query else "fixed_nuisance",
                    "bandwidth_kbps": "relation_only",
                    "decoder": "query",
                    "channel": "query",
                },
                "active_queries": active_queries,
                "ordinary_task_factors": ordinary_task_factors,
                "structure_only_factor": "bandwidth_kbps",
                "relation_definition": "same_bandwidth_across_native_to_vocos_transition",
            },
        },
        "provenance": {
            "created_utc": created_utc,
            "generator": "generate_cps_factorial_audio.py",
            "origin_sample_id": origin_row.get("sample_id"),
            "origin_path": origin_row.get("path"),
            "origin_sha256": origin_row.get("sha256"),
            "source_sample_id": origin_row.get("provenance", {}).get("source_sample_id")
            or origin_row.get("sample_id"),
            "source_sha256": origin_row.get("provenance", {}).get("source_sha256")
            or origin_row.get("sha256"),
            "encoded_once_per_origin_bandwidth": True,
        },
    }


def build_relation_pairs(
    rows: list[dict[str, Any]],
    bandwidths: tuple[float, float] | None = None,
    dataset_id: str | None = None,
    protocol_id: str | None = None,
) -> list[dict[str, Any]]:
    if not rows:
        return []
    observed_bandwidths = tuple(sorted({float(row["cps_factorial"]["bandwidth_kbps"]) for row in rows}))
    if bandwidths is None:
        if len(observed_bandwidths) != 2:
            raise ValueError(
                f"relation construction requires two observed bandwidths, got {observed_bandwidths}"
            )
        bandwidths = observed_bandwidths[0], observed_bandwidths[1]
    if len(bandwidths) != 2 or tuple(sorted(bandwidths)) != tuple(bandwidths):
        raise ValueError(f"relation construction requires two increasing bandwidths, got {bandwidths}")
    low, high = bandwidths
    dataset_id = dataset_id or str(rows[0].get("dataset") or DEFAULT_DATASET_ID)
    protocol_id = protocol_id or str(rows[0]["cps_factorial"].get("protocol") or DEFAULT_PROTOCOL_ID)
    row_datasets = {str(row.get("dataset") or "") for row in rows}
    row_protocols = {str(row.get("cps_factorial", {}).get("protocol") or "") for row in rows}
    if row_datasets != {dataset_id}:
        raise ValueError(
            f"sample rows do not share relation dataset ID {dataset_id!r}: {sorted(row_datasets)}"
        )
    if row_protocols != {protocol_id}:
        raise ValueError(
            f"sample rows do not share relation protocol ID {protocol_id!r}: {sorted(row_protocols)}"
        )
    index: dict[tuple[str, str, str, float, str], dict[str, Any]] = {}
    for row in rows:
        factor = row["cps_factorial"]
        key = (
            row["source_key"],
            factor["origin"],
            factor["channel"],
            float(factor["bandwidth_kbps"]),
            factor["decoder"],
        )
        if key in index:
            raise ValueError(f"duplicate relation endpoint cell: {key}")
        index[key] = row

    pairs: list[dict[str, Any]] = []
    group_keys = sorted({(row["source_key"], row["cps_factorial"]["origin"], row["cps_factorial"]["channel"]) for row in rows})
    patterns = [(low, low, 1), (high, high, 1), (low, high, 0), (high, low, 0)]
    for key, origin, channel in group_keys:
        for left_bw, right_bw, label in patterns:
            left = index[(key, origin, channel, left_bw, "encodec_native")]
            right = index[(key, origin, channel, right_bw, "vocos_encodec")]
            left_token = left["cps_factorial"]["token_sha256"]
            right_token = right["cps_factorial"]["token_sha256"]
            if bool(left_token == right_token) != bool(label):
                raise ValueError(f"token lineage/label disagreement for {key}, {origin}, {channel}, {left_bw}->{right_bw}")
            pair_id = f"{dataset_id}:R:{short_id(key)}:{origin}:{channel}:b{left_bw:g}_to_b{right_bw:g}"
            pairs.append({
                "pair_id": pair_id,
                "pair_type": "same_upstream_encodec_token",
                "dataset": dataset_id,
                "protocol": protocol_id,
                "split": left["split"],
                "source_key_a": key,
                "source_key_b": key,
                "sample_id_a": left["sample_id"],
                "sample_id_b": right["sample_id"],
                "path_a": left["path"],
                "path_b": right["path"],
                "same_token_label": label,
                "origin_a": origin,
                "origin_b": origin,
                "channel_a": channel,
                "channel_b": channel,
                "decoder_a": "encodec_native",
                "decoder_b": "vocos_encodec",
                "bandwidth_a_kbps": left_bw,
                "bandwidth_b_kbps": right_bw,
                "token_sha256_a": left_token,
                "token_sha256_b": right_token,
                "registered_bandwidth_levels_kbps": list(bandwidths),
                "combination_partition": (
                    "heldout_mxc" if (
                        left["cps_factorial"]["combination_partition"] == "heldout_mxc"
                        or right["cps_factorial"]["combination_partition"] == "heldout_mxc"
                    ) else "seen_mxc"
                ),
            })
    return pairs


def pair_balance_audit(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in SPLITS:
        subset = [row for row in pairs if row["split"] == split]
        result[split] = {
            "pairs": len(subset),
            "labels": dict(sorted(Counter(str(row["same_token_label"]) for row in subset).items())),
            "bandwidth_a_by_label": {
                str(label): dict(sorted(Counter(str(row["bandwidth_a_kbps"]) for row in subset if row["same_token_label"] == label).items()))
                for label in (0, 1)
            },
            "bandwidth_b_by_label": {
                str(label): dict(sorted(Counter(str(row["bandwidth_b_kbps"]) for row in subset if row["same_token_label"] == label).items()))
                for label in (0, 1)
            },
            "source_mismatch_count": sum(row["source_key_a"] != row["source_key_b"] for row in subset),
            "origin_mismatch_count": sum(row["origin_a"] != row["origin_b"] for row in subset),
            "channel_mismatch_count": sum(row["channel_a"] != row["channel_b"] for row in subset),
        }
    return result


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--stage1-manifest", type=Path, required=True)
    out.add_argument("--out-root", type=Path, required=True)
    out.add_argument("--manifest-root", type=Path, required=True)
    out.add_argument(
        "--origin-classes",
        default="original_recording=original",
        help="v2 uses original_recording=original",
    )
    out.add_argument("--bandwidths", default="1.5,12", help="v2 uses 1.5,12")
    out.add_argument("--protocol-id", default=DEFAULT_PROTOCOL_ID)
    out.add_argument("--dataset-id", default=DEFAULT_DATASET_ID)
    out.add_argument(
        "--selected-sources",
        type=Path,
        required=True,
        help="JSONL registry of the sources to render",
    )
    out.add_argument(
        "--exclude-speakers-from",
        type=Path,
        action="append",
        default=[],
        help="JSONL registry/manifest whose speakers must be excluded",
    )
    out.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    out.add_argument("--min-duration", type=float, default=2.0)
    out.add_argument("--max-duration", type=float, default=8.0)
    out.add_argument("--seed", type=int, default=20260714)
    out.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    out.add_argument("--vocos-repo-id", default="charactr/vocos-encodec-24khz")
    out.add_argument("--ffmpeg-bin", default=None)
    out.add_argument("--ffmpeg-timeout-seconds", type=int, default=300)
    out.add_argument("--progress-every", type=int, default=8)
    out.add_argument("--plan-only", action="store_true")
    out.add_argument("--force", action="store_true")
    return out


def main() -> int:
    args = parser().parse_args()
    origin_classes = parse_origin_classes(args.origin_classes)
    origin_labels = {origin: index for index, origin in enumerate(origin_classes.values())}
    bandwidths = parse_bandwidths(args.bandwidths)
    if not args.protocol_id.strip() or not args.dataset_id.strip():
        raise ValueError("--protocol-id and --dataset-id must be non-empty")
    if (origin_classes != {"original_recording": "original"} or bandwidths != (1.5, 12.0)
            or args.protocol_id != DEFAULT_PROTOCOL_ID or args.dataset_id != DEFAULT_DATASET_ID):
        raise ValueError("This entry point is for the fixed v2 registry only")
    path_maps = parse_path_maps(args.path_map)
    stage1_rows = read_jsonl(args.stage1_manifest)
    excluded_speakers, exclusion_audit = excluded_speakers_from_registries(
        args.exclude_speakers_from, stage1_rows
    )
    selected = select_groups_from_registry(
        read_jsonl(args.selected_sources),
        stage1_rows,
        origin_classes=origin_classes,
        path_maps=path_maps,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        excluded_speakers=excluded_speakers,
    )
    if not selected:
        raise ValueError("Empty source registry")
    selection_audit = source_selection_audit(
        selected,
        excluded_speakers,
        exclusion_audit,
        args.seed,
        args.min_duration,
        args.max_duration,
        args.selected_sources is not None,
    )
    selected_rows = [
        {
            "source_key": item["source_key"],
            "split": item["split"],
            "speaker_id": item["speaker_id"],
            "origin_sample_ids": {
                origin_classes[cls]: item["rows"][cls]["sample_id"] for cls in origin_classes
            },
            "origin_paths": {
                origin_classes[cls]: item["rows"][cls]["path"] for cls in origin_classes
            },
            "origin_source_classes": {
                origin_classes[cls]: cls for cls in origin_classes
            },
            "selection_seed": args.seed,
        }
        for item in selected
    ]
    args.manifest_root.mkdir(parents=True, exist_ok=True)
    selected_path = args.manifest_root / "selected_sources.jsonl"
    write_jsonl_atomic(selected_path, selected_rows)
    origin_is_query = len(origin_classes) > 1
    ordinary_task_labels = (["ad_origin"] if origin_is_query else []) + ["sa_decoder", "pi_channel"]
    active_queries = (["O"] if origin_is_query else []) + ["M", "C", "R"]
    cells_per_source = len(origin_classes) * len(bandwidths) * len(DECODERS) * len(CHANNELS)
    pairs_per_source = len(origin_classes) * len(CHANNELS) * 4
    plan = {
        "protocol": args.protocol_id,
        "dataset_id": args.dataset_id,
        "seed": args.seed,
        "source_counts": dict(sorted(Counter(item["split"] for item in selected).items())),
        "origin_levels": list(origin_classes.values()),
        "origin_source_classes": {
            origin: cls for cls, origin in origin_classes.items()
        },
        "origin_index_registry": origin_labels,
        "origin_labels": origin_labels if origin_is_query else {},
        "ad_origin_emitted": origin_is_query,
        "bandwidth_levels_kbps": list(bandwidths),
        "decoder_levels": list(DECODERS),
        "channel_levels": list(CHANNELS),
        "cells_per_source": cells_per_source,
        "relation_pairs_per_source": pairs_per_source,
        "planned_samples": len(selected) * cells_per_source,
        "planned_relation_pairs": len(selected) * pairs_per_source,
        "origin_role": "query" if origin_is_query else "fixed_nuisance",
        "ordinary_task_labels": ordinary_task_labels,
        "active_queries": active_queries,
        "structure_only_factor": "bandwidth_kbps",
        "heldout_combination": {"decoder": "vocos_encodec", "channel": "aac_64kbps"},
        "selected_sources": str(selected_path),
        "selected_sources_sha256": sha256_file(selected_path),
        "source_selection": selection_audit,
        "path_maps": path_maps,
        "plan_only": bool(args.plan_only),
    }
    write_json_atomic(args.manifest_root / "plan.json", plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.plan_only:
        return 0

    ffmpeg = detect_ffmpeg(args.ffmpeg_bin)
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for Opus/AAC channel generation")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / "encodec_24khz-d7cc33bc.th"
    if not checkpoint.is_file() or not sha256_file(checkpoint).startswith("d7cc33bc"):
        raise FileNotFoundError(f"Provide the original EnCodec 24 kHz checkpoint at {checkpoint}")
    from encodec import EncodecModel
    from vocos import Vocos

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    encodec_model = EncodecModel.encodec_model_24khz().to(device).eval()
    vocos_model = Vocos.from_pretrained(args.vocos_repo_id, revision="4e61d082c08045a4c11e5b148ad93b1d0c591a14").to(device).eval()
    created_utc = datetime.now(timezone.utc).isoformat()
    sample_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for source_index, source in enumerate(selected, start=1):
            source_slug = short_id(str(source["source_key"]))
            for cls, origin in origin_classes.items():
                origin_row = source["rows"][cls]
                waveform = load_audio(Path(str(origin_row["path"])), encodec_model, device)
                for bandwidth in bandwidths:
                    encodec_model.set_target_bandwidth(bandwidth)
                    encoded_frames = encodec_model.encode(waveform)
                    if len(encoded_frames) != 1:
                        raise ValueError(f"expected one EnCodec frame for {source['source_key']}, got {len(encoded_frames)}")
                    codes = encoded_frames[0][0]
                    token_sha = sha256_tensor(codes)
                    token_shape = list(codes.shape)
                    native_audio = encodec_model.decode(encoded_frames).squeeze(0).cpu()
                    vocos_codes = codes.permute(1, 0, 2).contiguous()
                    vocos_features = vocos_model.codes_to_features(vocos_codes)
                    bandwidth_id = torch.tensor([bandwidth_to_id(bandwidth)], device=device)
                    vocos_audio = vocos_model.decode(vocos_features, bandwidth_id=bandwidth_id).cpu()
                    decoded = {"encodec_native": native_audio, "vocos_encodec": vocos_audio}
                    for decoder, audio in decoded.items():
                        base_dir = args.out_root / source["split"] / source_slug / origin / f"b{bandwidth:g}" / decoder
                        none_path = base_dir / "none.flac"
                        save_flac(none_path, audio, encodec_model.sample_rate, args.force)
                        for channel in CHANNELS:
                            out_path = none_path if channel == "none" else base_dir / f"{channel}.flac"
                            if channel != "none":
                                apply_operation(
                                    ffmpeg,
                                    none_path,
                                    out_path,
                                    channel,
                                    args.force,
                                    args.ffmpeg_timeout_seconds,
                                    int(stable_digest(args.seed, source["source_key"], origin, bandwidth, decoder, channel)[:16], 16),
                                )
                            sample_rows.append(make_sample_row(
                                source=source,
                                origin_row=origin_row,
                                origin=origin,
                                bandwidth=bandwidth,
                                decoder=decoder,
                                channel=channel,
                                path=out_path,
                                token_sha=token_sha,
                                token_shape=token_shape,
                                created_utc=created_utc,
                                origin_class=cls,
                                origin_labels=origin_labels,
                                origin_classes=origin_classes,
                                bandwidths=bandwidths,
                                protocol_id=args.protocol_id,
                                dataset_id=args.dataset_id,
                            ))
            if source_index % max(1, args.progress_every) == 0:
                print(json.dumps({"event": "progress", "sources_done": source_index, "samples": len(sample_rows)}, ensure_ascii=False), flush=True)

    sample_rows.sort(key=lambda row: row["sample_id"])
    pair_rows = build_relation_pairs(
        sample_rows,
        bandwidths=bandwidths,
        dataset_id=args.dataset_id,
        protocol_id=args.protocol_id,
    )
    pair_rows.sort(key=lambda row: row["pair_id"])
    sample_manifest = args.manifest_root / "cps_factorial_samples.jsonl"
    pair_manifest = args.manifest_root / "cps_factorial_relation_pairs.jsonl"
    write_jsonl_atomic(sample_manifest, sample_rows)
    write_jsonl_atomic(pair_manifest, pair_rows)
    summary = {
        **plan,
        "plan_only": False,
        "created_utc": created_utc,
        "device": str(device),
        "ffmpeg": ffmpeg,
        "sample_manifest": str(sample_manifest),
        "pair_manifest": str(pair_manifest),
        "samples": len(sample_rows),
        "pairs": len(pair_rows),
        "samples_by_split": dict(sorted(Counter(row["split"] for row in sample_rows).items())),
        "samples_by_cell": dict(sorted(Counter(row["cps_factorial"]["cell_id"] for row in sample_rows).items())),
        "pair_balance": pair_balance_audit(pair_rows),
    }
    write_json_atomic(args.manifest_root / "generation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
