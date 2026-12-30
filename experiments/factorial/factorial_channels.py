"""Channel operations used by the factorial audio generator."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path


def detect_ffmpeg(explicit: str | None) -> str | None:
    candidates = [explicit, os.environ.get("FFMPEG_BINARY"), shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists() or shutil.which(candidate):
            return str(path if path.exists() else candidate)
    return None


def run_ffmpeg(ffmpeg: str, args: list[str], timeout_seconds: int) -> None:
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg exit={proc.returncode}: {(proc.stderr or '')[-2000:]}")


def apply_operation(
    ffmpeg: str,
    src: Path,
    dst: Path,
    operation: str,
    force: bool,
    timeout_seconds: int,
    job_seed: int,
) -> str:
    if dst.exists() and dst.stat().st_size > 64 and not force:
        return "existing"
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    final_tmp = dst.with_name(f".{dst.stem}.tmp-{os.getpid()}-{threading.get_ident()}.flac")
    if final_tmp.exists():
        final_tmp.unlink()
    try:
        # Keep transcode scratch beside the destination. This avoids cross-volume
        # renames and works in restricted environments where the OS temp root is
        # intentionally not writable.
        with tempfile.TemporaryDirectory(prefix=".e3-chain-", dir=str(dst.parent), ignore_cleanup_errors=True) as tmp_name:
            tmpdir = Path(tmp_name)
            if operation in {"opus_24kbps", "aac_64kbps"}:
                extension = {"opus_24kbps": ".opus", "aac_64kbps": ".m4a"}[operation]
                codec = {"opus_24kbps": "libopus", "aac_64kbps": "aac"}[operation]
                bitrate = "24k" if operation == "opus_24kbps" else "64k"
                compressed = tmpdir / f"compressed{extension}"
                run_ffmpeg(
                    ffmpeg,
                    ["-y", "-i", str(src), "-ac", "1", "-ar", "24000", "-c:a", codec, "-b:a", bitrate, str(compressed)],
                    timeout_seconds,
                )
                run_ffmpeg(ffmpeg, ["-y", "-i", str(compressed), "-ac", "1", "-ar", "24000", "-c:a", "flac", str(final_tmp)], timeout_seconds)
            else:
                raise ValueError(f"unsupported chain operation: {operation}")
        if not final_tmp.exists() or final_tmp.stat().st_size <= 64:
            raise RuntimeError(f"operation produced no valid output: {final_tmp}")
        os.replace(final_tmp, dst)
        return "generated"
    finally:
        if final_tmp.exists():
            final_tmp.unlink()
