#!/usr/bin/env python3
"""Automated Gate 1 / Gate 2 media validator using ffprobe and volumedetect.

Checks every requirement from specs/constitution.md section 3.2:
- Video codec, resolution, and duration match reference (tolerance +-0.5s).
- Output audio is 5.1 (6 ch) or 7.1 (8 ch) at 48000 Hz using allowed codecs.
- Every active channel has valid audio signal (no muted channels).
- No clipping (max_volume <= 0.0 dB) on any channel.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

CHANNEL_NAMES = {
    "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"],
    "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
}
ALLOWED_CODECS = {"eac3", "ac3", "flac"}
EXPECTED_SAMPLE_RATE = 48000
DURATION_TOLERANCE_SEC = 0.5
MUTE_THRESHOLD_DB = -80.0


def ffprobe_json(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def _first_stream(info: dict[str, Any], codec_type: str) -> dict[str, Any] | None:
    return next((s for s in info.get("streams", []) if s.get("codec_type") == codec_type), None)


def _get_duration(info: dict[str, Any], stream: dict[str, Any] | None = None) -> float | None:
    for candidate in (
        (stream or {}).get("duration"),
        info.get("format", {}).get("duration"),
    ):
        if candidate is not None:
            try:
                return float(candidate)
            except (TypeError, ValueError):
                pass
    return None


def measure_channel_volumes(path: Path, expected_channels: str, max_seconds: int = 0) -> list[dict[str, Any]]:
    names = CHANNEL_NAMES[expected_channels]
    # Run per-channel volumedetect so FFmpeg cleanly reports mean/max volume per channel.
    results: list[dict[str, Any]] = []
    for idx, ch_name in enumerate(names):
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
        ]
        if max_seconds > 0:
            cmd.extend(["-t", str(max_seconds)])
        cmd.extend(
            [
                "-map",
                "0:a:0",
                "-af",
                f"pan=mono|c0=c{idx},volumedetect",
                "-f",
                "null",
                "-",
            ]
        )
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        mean_match = re.search(r"mean_volume:\s*([-\d.]+|-inf)\s*dB", proc.stderr)
        max_match = re.search(r"max_volume:\s*([-\d.]+|-inf)\s*dB", proc.stderr)
        mean_db = float("-inf") if (not mean_match or mean_match.group(1) == "-inf") else float(mean_match.group(1))
        max_db = float("-inf") if (not max_match or max_match.group(1) == "-inf") else float(max_match.group(1))
        muted = mean_db <= MUTE_THRESHOLD_DB
        clipping = max_db > 0.0
        results.append(
            {
                "channel": ch_name,
                "index": idx,
                "mean_volume_db": mean_db,
                "max_volume_db": max_db,
                "muted": muted,
                "clipping": clipping,
                "ok": (not muted) and (not clipping),
            }
        )
    return results


def validate_output(
    reference_path: Path,
    output_path: Path,
    expected_channels: str = "5.1",
    tolerance_sec: float = DURATION_TOLERANCE_SEC,
    volume_sample_sec: int = 0,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add_check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    if not reference_path.exists():
        add_check("reference_exists", False, f"Missing reference file: {reference_path}")
        return {"passed": False, "checks": checks, "channels": []}
    if not output_path.exists():
        add_check("output_exists", False, f"Missing output file: {output_path}")
        return {"passed": False, "checks": checks, "channels": []}

    ref_info = ffprobe_json(reference_path)
    out_info = ffprobe_json(output_path)

    ref_v = _first_stream(ref_info, "video")
    out_v = _first_stream(out_info, "video")
    if not ref_v or not out_v:
        add_check("video_stream_present", False, "Video stream missing in reference or output.")
    else:
        add_check(
            "video_codec_match",
            ref_v.get("codec_name") == out_v.get("codec_name"),
            f"ref={ref_v.get('codec_name')} out={out_v.get('codec_name')}",
        )
        add_check(
            "video_resolution_match",
            ref_v.get("width") == out_v.get("width") and ref_v.get("height") == out_v.get("height"),
            f"ref={ref_v.get('width')}x{ref_v.get('height')} out={out_v.get('width')}x{out_v.get('height')}",
        )

    ref_dur = _get_duration(ref_info, ref_v)
    out_dur = _get_duration(out_info, out_v)
    if ref_dur is not None and out_dur is not None:
        diff = abs(out_dur - ref_dur)
        add_check(
            "duration_sync",
            diff <= tolerance_sec,
            f"ref={ref_dur:.3f}s out={out_dur:.3f}s diff={diff:.3f}s (max={tolerance_sec}s)",
        )
    else:
        add_check("duration_sync", False, "Could not determine duration from ffprobe.")

    out_a = _first_stream(out_info, "audio")
    expected_ch_count = 6 if expected_channels == "5.1" else 8
    if not out_a:
        add_check("audio_stream_present", False, "No audio stream in output.")
        return {"passed": False, "checks": checks, "channels": []}

    actual_ch = int(out_a.get("channels") or 0)
    add_check(
        "audio_channel_count",
        actual_ch == expected_ch_count,
        f"expected={expected_ch_count} actual={actual_ch}",
    )

    layout = str(out_a.get("channel_layout") or "")
    layout_ok = layout.startswith(expected_channels)
    add_check(
        "audio_channel_layout",
        layout_ok,
        f"expected_prefix={expected_channels} actual={layout}",
    )

    sr = int(out_a.get("sample_rate") or 0)
    add_check(
        "audio_sample_rate",
        sr == EXPECTED_SAMPLE_RATE,
        f"expected={EXPECTED_SAMPLE_RATE} actual={sr}",
    )

    codec = str(out_a.get("codec_name") or "").lower()
    add_check(
        "audio_codec_allowed",
        codec in ALLOWED_CODECS,
        f"codec={codec} allowed={sorted(ALLOWED_CODECS)}",
    )

    ch_stats = measure_channel_volumes(output_path, expected_channels, max_seconds=volume_sample_sec)
    all_active = all(not c["muted"] for c in ch_stats)
    no_clip = all(not c["clipping"] for c in ch_stats)
    add_check(
        "no_muted_channels",
        all_active,
        ", ".join(f"{c['channel']}={c['mean_volume_db']:.1f}dB" for c in ch_stats),
    )
    add_check(
        "no_clipping",
        no_clip,
        ", ".join(f"{c['channel']}_max={c['max_volume_db']:.1f}dB" for c in ch_stats),
    )

    passed = all(c["ok"] for c in checks)
    return {"passed": passed, "checks": checks, "channels": ch_stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate surround MKV output against specs/constitution.md.")
    parser.add_argument("--reference", required=True, help="Original reference video (or smoke_input.mkv).")
    parser.add_argument("--output", required=True, help="Generated surround video to audit.")
    parser.add_argument("--channels", choices=["5.1", "7.1"], default="5.1", help="Expected surround layout.")
    parser.add_argument("--tolerance-sec", type=float, default=DURATION_TOLERANCE_SEC, help="Max duration drift.")
    parser.add_argument("--volume-sample-sec", type=int, default=0, help="Seconds to scan for volumedetect (0=all).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    result = validate_output(
        Path(args.reference),
        Path(args.output),
        expected_channels=args.channels,
        tolerance_sec=args.tolerance_sec,
        volume_sample_sec=args.volume_sample_sec,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("=== Surround Output Validation (validator.py) ===")
        for chk in result["checks"]:
            mark = "PASS" if chk["ok"] else "FAIL"
            print(f"[{mark}] {chk['check']}: {chk['detail']}")
        print(f"\nOVERALL: {'APPROVED' if result['passed'] else 'REJECTED'}")

    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
