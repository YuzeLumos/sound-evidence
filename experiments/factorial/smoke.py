"""Exercise v2 planning, pair balance, lineage rejection and trimming on synthetic silence."""

import contextlib
import hashlib
import io
import itertools
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

import generate_cps_factorial_audio as gen
import common_trim_cps_factorial_audio as trim


def check(root):
    stage = root / "input.jsonl"
    registry = root / "selected.jsonl"
    audio = root / "example.flac"
    sf.write(audio, np.zeros(48000), 24000, subtype="PCM_16")
    source = {"source_key": "example", "split": "test"}
    anchor = {
        "sample_id": "example", "path": str(audio), "duration_sec": 2.0,
        "split": "test", "stage1": {"source_key": "example", "speaker_id": "demo",
                                    "formation_class": "original_recording"},
    }
    gen.write_jsonl_atomic(stage, [anchor])
    gen.write_jsonl_atomic(registry, [source])
    args = ["generate", "--stage1-manifest", str(stage), "--selected-sources", str(registry),
            "--manifest-root", str(root / "metadata"), "--out-root", str(root / "raw"),
            "--plan-only"]
    with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
        status = gen.main()
    assert status == 0 and not (root / "raw").exists()
    rows = []
    for idx, (bw, decoder, channel) in enumerate(itertools.product(
            (1.5, 12.0), gen.DECODERS, gen.CHANNELS)):
        path = root / f"cell_{idx}.flac"
        sf.write(path, np.zeros(48000 + idx), 24000, subtype="PCM_16")
        rows.append(gen.make_sample_row(
            source=source, origin_row=anchor, origin="original",
            bandwidth=bw, decoder=decoder, channel=channel, path=path,
            token_sha=hashlib.sha256(str(bw).encode()).hexdigest(),
            token_shape=[], created_utc="synthetic",
            origin_class="original_recording", origin_labels={"original": 0},
            origin_classes={"original_recording": "original"}, bandwidths=(1.5, 12.0),
        ))
    pairs = gen.build_relation_pairs(rows)
    assert len(rows) == len(pairs) == 12
    audit = gen.pair_balance_audit(pairs)["test"]
    assert audit["labels"] == {"0": 6, "1": 6}
    for side in ("a", "b"):
        counts = audit[f"bandwidth_{side}_by_label"]
        assert counts["0"] == counts["1"] == {"1.5": 3, "12.0": 3}
    samples, relations = root / "cells.jsonl", root / "pairs.jsonl"
    gen.write_jsonl_atomic(samples, rows)
    gen.write_jsonl_atomic(relations, pairs)
    output = root / "trimmed"
    trim.normalize_dataset(samples, relations, root / "normalized", output)
    normalized = gen.read_jsonl(output / "cps_factorial_samples.jsonl")
    assert len(normalized) == 12
    assert {sf.info(row["path"]).frames for row in normalized} == {48000}
    assert sf.info(rows[-1]["path"]).frames == 48011
    rows[0]["cps_factorial"]["token_sha256"] = "mismatch"
    try:
        gen.build_relation_pairs(rows)
    except ValueError as exc:
        assert "lineage" in str(exc)
    else:
        raise AssertionError("A mismatched token identity was accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))
    print("Passed: offline planning, 12 cells, balanced pairs, common trim and lineage rejection.")
