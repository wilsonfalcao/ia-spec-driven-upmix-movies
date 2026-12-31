#!/usr/bin/env python3
"""Automated Stereo (2.0) to Surround (5.1 / 7.1) movie upmix pipeline.

Follows specs/constitution.md, specs/spec.md, and specs/plan.md:
- Never modifies the input video.
- Transfers video losslessly via stream copy (-c:v copy).
- Separates stems with Demucs htdemucs (4 native stems: vocals, drums, bass, other)
  or BS-Roformer (2-stem fallback: vocals, instrumental).
- Cleans vocals only via DeepFilterNet (with FFmpeg DSP fallback if missing).
- Routes channels via explicit FFmpeg filter_complex with Mid/Side ambience,
  asymmetric delay/allpass decorrelation, tighter LFE filtering, and EBU R128 loudnorm.
- Supports CPU-safe chunked inference to prevent OOM Kill in VMs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

try:
    from src.env_check import BS_ROFORMER_FILENAME, run_audit
except ImportError:
    from env_check import BS_ROFORMER_FILENAME, run_audit

SAMPLE_RATE = 48000
DEMUCS_STEMS = ("vocals", "drums", "bass", "other")


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y", "on"}:
        return True
    if lowered in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got: {value!r}")


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, step_name: str = "") -> None:
    label = f"[{step_name}] " if step_name else ""
    print(f"{label}$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label}Command failed with exit code {proc.returncode}")


def probe_json(media_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(media_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {media_path}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def get_audio_duration_seconds(wav_path: Path) -> float:
    info = probe_json(wav_path)
    dur = info.get("format", {}).get("duration")
    if dur is not None:
        return float(dur)
    for st in info.get("streams", []):
        if st.get("duration") is not None:
            return float(st["duration"])
    raise RuntimeError(f"Could not determine duration for {wav_path}")


def extract_smoke_clip(
    input_video: Path,
    smoke_input: Path,
    start: str,
    duration: int,
) -> Path:
    """Create a keyframe-aligned stream-copy clip for accurate Gate 1 validation."""
    smoke_input.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-ss",
        start,
        "-i",
        str(input_video),
        "-t",
        str(duration),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-map",
        "0:s?",
        "-c",
        "copy",
        str(smoke_input),
    ]
    run_cmd(cmd, step_name="smoke-clip")
    return smoke_input


def extract_audio_wav(
    input_video: Path,
    output_wav: Path,
    audio_track: int = 0,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(input_video),
        "-map",
        f"0:a:{audio_track}",
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s24le",
        str(output_wav),
    ]
    run_cmd(cmd, step_name="extract-wav")
    return output_wav


def split_wav_into_chunks(input_wav: Path, chunks_dir: Path, chunk_sec: int) -> list[Path]:
    """Split a long WAV file into fixed-duration chunks to cap peak AI RAM usage."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old in chunks_dir.glob("chunk_*.wav"):
        old.unlink()
    pattern = str(chunks_dir / "chunk_%04d.wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(input_wav),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_sec),
        "-c:a",
        "pcm_s24le",
        pattern,
    ]
    run_cmd(cmd, step_name="split-chunks")
    chunks = sorted(chunks_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError(f"No chunks were produced from {input_wav}")
    return chunks


def concat_wavs(wav_files: list[Path], output_wav: Path, sample_rate: int = SAMPLE_RATE) -> Path:
    list_file = output_wav.parent / f".concat_{output_wav.stem}.txt"
    lines = [f"file '{p.resolve().as_posix()}'" for p in wav_files]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(output_wav),
        ]
        run_cmd(cmd, step_name=f"concat-{output_wav.stem}")
    finally:
        if list_file.exists():
            list_file.unlink()
    return output_wav


def _cpu_safe_env(threads: int) -> dict[str, str]:
    env = os.environ.copy()
    t = str(max(1, threads))
    env["OMP_NUM_THREADS"] = t
    env["MKL_NUM_THREADS"] = t
    env["OPENBLAS_NUM_THREADS"] = t
    env["NUMEXPR_NUM_THREADS"] = t
    env["TORCH_NUM_THREADS"] = t
    return env


def _separate_chunk_demucs(
    chunk_wav: Path,
    out_dir: Path,
    device: str,
    threads: int,
    segment_sec: int = 7,
    overlap: float = 0.25,
) -> dict[str, Path]:
    """Separate a chunk into the 4 native htdemucs stems (vocals, drums, bass, other)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "-n",
        "htdemucs",
        "-d",
        device,
        "--segment",
        str(segment_sec),
        "--overlap",
        str(overlap),
        "--jobs",
        "1",
        "--int24",
        "-o",
        str(out_dir),
        str(chunk_wav),
    ]
    run_cmd(cmd, env=_cpu_safe_env(threads), step_name=f"demucs-{chunk_wav.stem}")
    stem_dir = out_dir / "htdemucs" / chunk_wav.stem
    stems = {name: stem_dir / f"{name}.wav" for name in DEMUCS_STEMS}
    missing = [name for name, path in stems.items() if not path.exists()]
    if missing:
        raise RuntimeError(f"Expected Demucs stems missing in {stem_dir}: {missing}")
    return stems


def _separate_chunk_bs_roformer(
    chunk_wav: Path,
    out_dir: Path,
    threads: int,
    model_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    sep_bin = shutil.which("audio-separator")
    if sep_bin:
        cmd = [
            sep_bin,
            str(chunk_wav),
            "--model_filename",
            BS_ROFORMER_FILENAME,
            "--model_file_dir",
            str(model_dir),
            "--output_dir",
            str(out_dir),
            "--output_format",
            "WAV",
        ]
    else:
        cmd = [
            sys.executable,
            "-c",
            (
                "from audio_separator.separator import Separator; "
                f"s = Separator(model_file_dir={str(model_dir)!r}, output_dir={str(out_dir)!r}, output_format='WAV'); "
                f"s.load_model(model_filename={BS_ROFORMER_FILENAME!r}); "
                f"s.separate({str(chunk_wav)!r})"
            ),
        ]
    run_cmd(cmd, env=_cpu_safe_env(threads), step_name=f"bs-roformer-{chunk_wav.stem}")
    candidates = sorted(out_dir.glob(f"{chunk_wav.stem}*.wav"))
    vocals = next((p for p in candidates if "(vocals)" in p.name.lower()), None)
    instrumental = next((p for p in candidates if "(instrumental)" in p.name.lower()), None)
    if not vocals or not instrumental:
        raise RuntimeError(f"Expected BS-Roformer stems missing in {out_dir}; found: {candidates}")
    return vocals, instrumental


def separate_stems(
    input_wav: Path,
    work_dir: Path,
    model: str,
    use_gpu: bool,
    threads: int,
    chunk_sec: int,
    demucs_segment: int = 7,
    demucs_overlap: float = 0.25,
) -> dict[str, Path]:
    """Separate input_wav into 4 stems (demucs) or 2 stems (bs-roformer).

    Returns:
        - demucs:      {"vocals": ..., "drums": ..., "bass": ..., "other": ...}
        - bs-roformer: {"vocals": ..., "instrumental": ...}
    """
    if model == "demucs":
        stem_names: tuple[str, ...] = DEMUCS_STEMS
    elif model == "bs-roformer":
        stem_names = ("vocals", "instrumental")
    else:
        raise ValueError(f"Unsupported model: {model}")

    final_outputs = {name: work_dir / f"{name}.wav" for name in stem_names}
    duration = get_audio_duration_seconds(input_wav)
    device = "cuda" if use_gpu else "cpu"
    model_dir = work_dir / "models"

    use_chunking = (not use_gpu) and (chunk_sec > 0) and (duration > chunk_sec * 1.2)
    chunks_dir = work_dir / "chunks"
    stems_dir = work_dir / "stems_tmp"

    try:
        if use_chunking:
            existing_chunks = sorted(chunks_dir.glob("chunk_*.wav"))
            if existing_chunks:
                print(
                    f"[separate] Resuming with {len(existing_chunks)} existing chunks in {chunks_dir}",
                    flush=True,
                )
                chunks = existing_chunks
            else:
                print(
                    f"[separate] CPU anti-OOM chunking active: duration={duration:.1f}s, chunk={chunk_sec}s",
                    flush=True,
                )
                chunks = split_wav_into_chunks(input_wav, chunks_dir, chunk_sec)
        else:
            chunks = [input_wav]

        stem_parts: dict[str, list[Path]] = {name: [] for name in stem_names}
        processed_times: list[float] = []

        for idx, chunk in enumerate(chunks, start=1):
            norm_paths = {name: stems_dir / f"{name}_{idx:04d}.wav" for name in stem_names}
            all_done = use_chunking and all(
                p.exists() and p.stat().st_size > 1024 for p in norm_paths.values()
            )
            if all_done:
                print(f"[separate] Skipping completed chunk {idx}/{len(chunks)}: {chunk.name}", flush=True)
                for name in stem_names:
                    stem_parts[name].append(norm_paths[name])
                continue

            t0 = time.time()
            chunk_stem_dir = stems_dir / f"part_{idx:04d}"
            print(f"[separate] Processing chunk {idx}/{len(chunks)}: {chunk.name}", flush=True)

            if model == "demucs":
                chunk_stems = _separate_chunk_demucs(
                    chunk, chunk_stem_dir, device, threads, demucs_segment, demucs_overlap
                )
            else:
                v_path, i_path = _separate_chunk_bs_roformer(chunk, chunk_stem_dir, threads, model_dir)
                chunk_stems = {"vocals": v_path, "instrumental": i_path}

            if use_chunking:
                for name in stem_names:
                    run_cmd(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "warning",
                            "-i",
                            str(chunk_stems[name]),
                            "-ar",
                            str(SAMPLE_RATE),
                            "-ac",
                            "2",
                            "-c:a",
                            "pcm_s24le",
                            str(norm_paths[name]),
                        ],
                        step_name=f"normalize-{name}",
                    )
                    stem_parts[name].append(norm_paths[name])
                shutil.rmtree(chunk_stem_dir, ignore_errors=True)
            else:
                for name in stem_names:
                    stem_parts[name].append(chunk_stems[name])

            dt = time.time() - t0
            processed_times.append(dt)
            avg_dt = sum(processed_times) / len(processed_times)
            remaining = len(chunks) - idx
            eta_min = (remaining * avg_dt) / 60.0
            print(
                f"[separate] Chunk {idx}/{len(chunks)} finished in {dt:.1f}s "
                f"(avg={avg_dt:.1f}s, ETA={eta_min:.1f} min)",
                flush=True,
            )

        for name in stem_names:
            parts = stem_parts[name]
            dst = final_outputs[name]
            if len(parts) == 1:
                run_cmd(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "warning",
                        "-i",
                        str(parts[0]),
                        "-ar",
                        str(SAMPLE_RATE),
                        "-ac",
                        "2",
                        "-c:a",
                        "pcm_s24le",
                        str(dst),
                    ],
                    step_name=f"finalize-{name}",
                )
            else:
                concat_wavs(parts, dst)

        # Clean chunk intermediates only after concat succeeds.
        shutil.rmtree(chunks_dir, ignore_errors=True)
        shutil.rmtree(stems_dir, ignore_errors=True)
    except Exception:
        # Preserve completed chunk outputs on interruption for safe resume.
        raise

    return final_outputs


def _run_deepfilter_chunk(df_bin: str, chunk_wav: Path, df_out_dir: Path, norm_out: Path, threads: int) -> None:
    df_out_dir.mkdir(parents=True, exist_ok=True)
    try:
        cmd = [df_bin, str(chunk_wav), "-o", str(df_out_dir)]
        run_cmd(cmd, env=_cpu_safe_env(threads), step_name=f"deepfilternet-{chunk_wav.stem}")
        produced = sorted(df_out_dir.glob("*.wav"))
        if not produced:
            raise RuntimeError(f"DeepFilterNet produced no output for {chunk_wav}")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-i",
                str(produced[0]),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(norm_out),
            ],
            step_name="finalize-df-chunk",
        )
    finally:
        shutil.rmtree(df_out_dir, ignore_errors=True)


def enhance_vocals(
    vocals_wav: Path,
    output_wav: Path,
    enabled: bool,
    threads: int,
    chunk_sec: int = 180,
) -> Path:
    """Restore dialogue clarity on vocals.wav using chunked DeepFilterNet or DSP fallback."""
    if not enabled:
        print("[enhance] Disabled; using raw vocals.wav", flush=True)
        return vocals_wav

    df_bin = shutil.which("deepFilter")
    df_work_dir = output_wav.parent / "df_tmp"
    if df_bin:
        try:
            duration = get_audio_duration_seconds(vocals_wav)
            if chunk_sec > 0 and duration > chunk_sec * 1.2:
                print(
                    f"[enhance] DeepFilterNet anti-OOM chunking active: duration={duration:.1f}s, chunk={chunk_sec}s",
                    flush=True,
                )
                in_chunks = split_wav_into_chunks(vocals_wav, df_work_dir / "in_chunks", chunk_sec)
                out_chunks: list[Path] = []
                for idx, ch in enumerate(in_chunks, start=1):
                    norm_out = df_work_dir / f"clean_{idx:04d}.wav"
                    _run_deepfilter_chunk(df_bin, ch, df_work_dir / f"run_{idx:04d}", norm_out, threads)
                    ch.unlink(missing_ok=True)
                    out_chunks.append(norm_out)
                concat_wavs(out_chunks, output_wav)
            else:
                _run_deepfilter_chunk(df_bin, vocals_wav, df_work_dir / "single", output_wav, threads)
            return output_wav
        except Exception as exc:
            print(f"[enhance] DeepFilterNet failed ({exc}); falling back to FFmpeg DSP.", flush=True)
        finally:
            shutil.rmtree(df_work_dir, ignore_errors=True)
    else:
        print("[enhance] deepFilter binary not found; using FFmpeg DSP vocal restoration chain.", flush=True)

    # Gentle DSP restoration (high-pass rumble cut + subtle noise reduction + light dynamics).
    dsp_filter = "highpass=f=80,afftdn=nf=-25:tn=1,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            str(vocals_wav),
            "-af",
            dsp_filter,
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(output_wav),
        ],
        step_name="enhance-dsp",
    )
    return output_wav


def build_surround_filter_complex(channels: str, four_stems: bool = True) -> str:
    """Build spatial FFmpeg filter_complex with Mid/Side ambience & decorrelation.

    When four_stems=True, expects inputs:
      [0] vocals_clean.wav (stereo 48 kHz)
      [1] drums.wav        (stereo 48 kHz)
      [2] bass.wav         (stereo 48 kHz)
      [3] other.wav        (stereo 48 kHz)

    When four_stems=False (bs-roformer fallback), expects inputs:
      [0] vocals_clean.wav (stereo 48 kHz)
      [1] instrumental.wav (stereo 48 kHz)
    """
    if four_stems:
        if channels == "5.1":
            return (
                "[0:a]asplit=2[voc_fc][voc_flfr];"
                "[1:a]asplit=2[drv_flfr][drv_lfe];"
                "[3:a]asplit=2[oth_flfr][oth_back];"
                # FC: mono dialogue anchor with presence EQ and light compression
                "[voc_fc]pan=mono|c0=0.5*c0+0.5*c1,"
                "highpass=f=85,"
                "equalizer=f=3000:t=q:w=1.2:g=1.5,"
                "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180[fc];"
                # LFE: clean bass (<100 Hz) + subtle kick punch from drums (<80 Hz)
                "[2:a]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=100:poles=2[bass_lfe];"
                "[drv_lfe]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=80:poles=2[kick_lfe];"
                "[bass_lfe][kick_lfe]amix=inputs=2:weights='1 0.35':normalize=0,volume=1.05[lfe];"
                # FL/FR: crisp drums + stereo other + 12% vocals_clean for front stage naturalness
                "[drv_flfr][oth_flfr][voc_flfr]amix=inputs=3:weights='1 1 0.12':normalize=0[flfr];"
                # BL/BR: 'other' only via Mid/Side (L-R) extraction, bandpass depth & asymmetric delay
                "[oth_back]pan=stereo|c0=0.80*c0-0.60*c1|c1=0.80*c1-0.60*c0,"
                "highpass=f=140,lowpass=f=7000,"
                "allpass=f=800:t=q:w=0.707,"
                "adelay=14|21,volume=0.85[blbr];"
                "[flfr][fc][lfe][blbr]join=inputs=4:channel_layout=5.1:"
                "map=0.0-FL|0.1-FR|1.0-FC|2.0-LFE|3.0-BL|3.1-BR,"
                "loudnorm=I=-23:TP=-2.0:LRA=11,"
                f"aresample={SAMPLE_RATE}[aout]"
            )
        if channels == "7.1":
            return (
                "[0:a]asplit=2[voc_fc][voc_flfr];"
                "[1:a]asplit=2[drv_flfr][drv_lfe];"
                "[3:a]asplit=3[oth_flfr][oth_side][oth_back];"
                "[voc_fc]pan=mono|c0=0.5*c0+0.5*c1,"
                "highpass=f=85,"
                "equalizer=f=3000:t=q:w=1.2:g=1.5,"
                "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180[fc];"
                "[2:a]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=100:poles=2[bass_lfe];"
                "[drv_lfe]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=80:poles=2[kick_lfe];"
                "[bass_lfe][kick_lfe]amix=inputs=2:weights='1 0.35':normalize=0,volume=1.05[lfe];"
                "[drv_flfr][oth_flfr][voc_flfr]amix=inputs=3:weights='1 1 0.12':normalize=0[flfr];"
                # SL/SR: side ambience from 'other'
                "[oth_side]pan=stereo|c0=0.85*c0-0.55*c1|c1=0.85*c1-0.55*c0,"
                "highpass=f=120,lowpass=f=8500,"
                "adelay=10|14,volume=0.80[slsr];"
                # BL/BR: deeper, diffused rear ambience from 'other'
                "[oth_back]pan=stereo|c0=0.70*c0-0.70*c1|c1=0.70*c1-0.70*c0,"
                "highpass=f=160,lowpass=f=6000,"
                "allpass=f=600:t=q:w=0.707,"
                "adelay=22|28,volume=0.75[blbr];"
                "[flfr][fc][lfe][blbr][slsr]join=inputs=5:channel_layout=7.1:"
                "map=0.0-FL|0.1-FR|1.0-FC|2.0-LFE|3.0-BL|3.1-BR|4.0-SL|4.1-SR,"
                "loudnorm=I=-23:TP=-2.0:LRA=11,"
                f"aresample={SAMPLE_RATE}[aout]"
            )
        raise ValueError(f"Unsupported surround layout: {channels} (expected '5.1' or '7.1')")

    # 2-stem fallback (BS-Roformer)
    if channels == "5.1":
        return (
            "[0:a]asplit=2[voc_fc][voc_flfr];"
            "[1:a]asplit=3[inst_flfr][inst_lfe][inst_back];"
            "[voc_fc]pan=mono|c0=0.5*c0+0.5*c1,"
            "highpass=f=85,"
            "equalizer=f=3000:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180[fc];"
            "[inst_lfe]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=100:poles=2,volume=1.10[lfe];"
            "[inst_flfr][voc_flfr]amix=inputs=2:weights='1 0.12':normalize=0[flfr];"
            "[inst_back]pan=stereo|c0=0.80*c0-0.60*c1|c1=0.80*c1-0.60*c0,"
            "highpass=f=140,lowpass=f=7000,"
            "allpass=f=800:t=q:w=0.707,"
            "adelay=14|21,volume=0.85[blbr];"
            "[flfr][fc][lfe][blbr]join=inputs=4:channel_layout=5.1:"
            "map=0.0-FL|0.1-FR|1.0-FC|2.0-LFE|3.0-BL|3.1-BR,"
            "loudnorm=I=-23:TP=-2.0:LRA=11,"
            f"aresample={SAMPLE_RATE}[aout]"
        )
    if channels == "7.1":
        return (
            "[0:a]asplit=2[voc_fc][voc_flfr];"
            "[1:a]asplit=4[inst_flfr][inst_lfe][inst_side][inst_back];"
            "[voc_fc]pan=mono|c0=0.5*c0+0.5*c1,"
            "highpass=f=85,"
            "equalizer=f=3000:t=q:w=1.2:g=1.5,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180[fc];"
            "[inst_lfe]pan=mono|c0=0.5*c0+0.5*c1,lowpass=f=100:poles=2,volume=1.10[lfe];"
            "[inst_flfr][voc_flfr]amix=inputs=2:weights='1 0.12':normalize=0[flfr];"
            "[inst_side]pan=stereo|c0=0.85*c0-0.55*c1|c1=0.85*c1-0.55*c0,"
            "highpass=f=120,lowpass=f=8500,"
            "adelay=10|14,volume=0.80[slsr];"
            "[inst_back]pan=stereo|c0=0.70*c0-0.70*c1|c1=0.70*c1-0.70*c0,"
            "highpass=f=160,lowpass=f=6000,"
            "allpass=f=600:t=q:w=0.707,"
            "adelay=22|28,volume=0.75[blbr];"
            "[flfr][fc][lfe][blbr][slsr]join=inputs=5:channel_layout=7.1:"
            "map=0.0-FL|0.1-FR|1.0-FC|2.0-LFE|3.0-BL|3.1-BR|4.0-SL|4.1-SR,"
            "loudnorm=I=-23:TP=-2.0:LRA=11,"
            f"aresample={SAMPLE_RATE}[aout]"
        )
    raise ValueError(f"Unsupported surround layout: {channels} (expected '5.1' or '7.1')")


def mux_surround_video(
    input_video: Path,
    vocals_clean: Path,
    stems: dict[str, Path],
    output_video: Path,
    channels: str,
    codec: str,
    audio_track: int = 0,
    keep_original_audio: bool = False,
    work_dir: Path | None = None,
) -> Path:
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if codec == "flac" and channels != "7.1":
        raise ValueError("FLAC surround output is configured for 7.1 mode; use eac3 or ac3 for 5.1.")
    bitrate = "768k" if channels == "7.1" else "640k"
    four_stems = all(k in stems for k in ("drums", "bass", "other"))
    filter_complex = build_surround_filter_complex(channels, four_stems=four_stems)

    # 2-step encode + remux: produces clean standalone bitstream with proper MKV channel_layout metadata
    # and avoids loudnorm/interleaving timestamp jumps.
    tmp_dir = work_dir if work_dir is not None else output_video.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    encoded_audio = tmp_dir / f"surround_{channels.replace('.', '_')}.{codec}"

    encode_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(vocals_clean),
    ]
    if four_stems:
        encode_cmd.extend(
            [
                "-i",
                str(stems["drums"]),
                "-i",
                str(stems["bass"]),
                "-i",
                str(stems["other"]),
            ]
        )
    else:
        encode_cmd.extend(["-i", str(stems["instrumental"])])

    encode_cmd.extend(["-filter_complex", filter_complex, "-map", "[aout]"])
    if codec == "flac":
        encode_cmd.extend(["-c:a", "flac", "-ar", str(SAMPLE_RATE)])
    else:
        encode_cmd.extend(["-c:a", codec, "-b:a", bitrate, "-ar", str(SAMPLE_RATE)])
    encode_cmd.append(str(encoded_audio))
    run_cmd(encode_cmd, step_name=f"encode-{channels}-{codec}")

    mux_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        str(input_video),
        "-i",
        str(encoded_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]
    if keep_original_audio:
        mux_cmd.extend(["-map", f"0:a:{audio_track}"])
    mux_cmd.extend(["-map", "0:s?", "-map_chapters", "0", "-map_metadata", "0"])

    # Mandatory zero-loss video stream copy (specs/constitution.md section 1.2)
    mux_cmd.extend(["-c:v", "copy", "-c:a:0", "copy"])
    mux_cmd.extend(
        [
            "-metadata:s:a:0",
            f"title=Surround {channels} ({codec.upper()})",
            "-disposition:a:0",
            "default",
        ]
    )
    if keep_original_audio:
        mux_cmd.extend(["-c:a:1", "copy", "-disposition:a:1", "0"])
    mux_cmd.extend(["-c:s", "copy", str(output_video)])

    try:
        run_cmd(mux_cmd, step_name=f"mux-{channels}-{codec}")
    finally:
        encoded_audio.unlink(missing_ok=True)
    return output_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Stereo-to-Surround (5.1/7.1) AI upmix pipeline.")
    parser.add_argument("--input", required=True, help="Path to original stereo video (read-only).")
    parser.add_argument("--output", required=True, help="Path to output surround MKV.")
    parser.add_argument("--channels", choices=["5.1", "7.1"], default="5.1", help="Target layout.")
    parser.add_argument("--model", choices=["auto", "bs-roformer", "demucs"], default="auto", help="AI separator.")
    parser.add_argument("--codec", choices=["eac3", "ac3", "flac"], default="eac3", help="Output audio codec.")
    parser.add_argument("--enhance", type=parse_bool, default=True, help="Apply vocal restoration.")
    parser.add_argument("--smoke-test", type=parse_bool, default=False, help="Run 120s Gate 1 pilot.")
    parser.add_argument("--smoke-start", default="00:10:00", help="Start timestamp for smoke test.")
    parser.add_argument("--smoke-duration", type=int, default=120, help="Duration (s) for smoke test.")
    parser.add_argument("--audio-track", type=int, default=0, help="0-based audio stream index.")
    parser.add_argument("--keep-original-audio", type=parse_bool, default=False, help="Keep original stereo track.")
    parser.add_argument("--work-dir", default="work_tmp", help="Local temporary directory.")
    parser.add_argument("--threads", type=int, default=0, help="CPU thread limit (0 = auto).")
    parser.add_argument("--chunk-sec", type=int, default=120, help="Chunk duration (s) for CPU anti-OOM.")
    parser.add_argument("--demucs-segment", type=int, default=7, help="Demucs --segment value on CPU.")
    parser.add_argument(
        "--demucs-overlap",
        type=float,
        default=0.25,
        help="Demucs --overlap value (e.g. 0.1 for faster CPU).",
    )
    parser.add_argument("--allow-low-disk", action="store_true", help="Override 25 GB minimum disk gate.")
    args = parser.parse_args()

    input_video = Path(args.input).resolve()
    output_video = Path(args.output).resolve()
    work_dir = Path(args.work_dir).resolve()

    if not input_video.exists():
        print(f"ERROR: Input video not found: {input_video}", file=sys.stderr)
        return 1
    if input_video == output_video:
        print("ERROR: Output path must NEVER equal input path (constitution immutability rule).", file=sys.stderr)
        return 1

    work_dir.mkdir(parents=True, exist_ok=True)
    audit = run_audit(work_dir)
    if not audit["tools"]["ffmpeg"]["installed"] or not audit["tools"]["ffprobe"]["installed"]:
        print("ERROR: ffmpeg and ffprobe must be installed before running the pipeline.", file=sys.stderr)
        return 2

    if not args.smoke_test and not audit["disk_ok"] and not args.allow_low_disk:
        print(
            f"ERROR: Aborting full production run — only {audit['disk']['free_gib']:.2f} GiB free "
            f"(< {audit['min_disk_gb']:.1f} GB required by specs/constitution.md section 2.3).",
            file=sys.stderr,
        )
        return 2

    use_gpu = bool(audit["gpu"]["available"])
    selected_model = audit["profile_settings"]["model"] if args.model == "auto" else args.model
    threads = args.threads if args.threads > 0 else int(audit["profile_settings"]["threads"])
    work_dir.mkdir(parents=True, exist_ok=True)

    stem_mode = "4-stem (vocals/drums/bass/other)" if selected_model == "demucs" else "2-stem (vocals/instrumental)"
    print(
        f"=== Upmix Pipeline Start ===\n"
        f"Input:    {input_video}\n"
        f"Output:   {output_video}\n"
        f"Mode:     {'SMOKE TEST (120s)' if args.smoke_test else 'FULL PRODUCTION'}\n"
        f"Profile:  {audit['recommended_profile']} (model={selected_model}, stems={stem_mode}, gpu={use_gpu}, threads={threads})\n"
        f"Target:   {args.channels} {args.codec} @ {SAMPLE_RATE} Hz\n"
        f"Enhance:  {args.enhance}\n",
        flush=True,
    )

    t_start = time.time()
    source_for_mux = input_video
    if args.smoke_test:
        source_for_mux = extract_smoke_clip(
            input_video,
            work_dir / "smoke_input.mkv",
            start=args.smoke_start,
            duration=args.smoke_duration,
        )

    extracted_wav = extract_audio_wav(
        source_for_mux,
        work_dir / "extracted_48k.wav",
        audio_track=args.audio_track,
    )
    stems = separate_stems(
        extracted_wav,
        work_dir=work_dir,
        model=selected_model,
        use_gpu=use_gpu,
        threads=threads,
        chunk_sec=args.chunk_sec,
        demucs_segment=args.demucs_segment,
        demucs_overlap=args.demucs_overlap,
    )
    # Remove raw extracted WAV before enhancement/mux to reduce peak disk usage.
    extracted_wav.unlink(missing_ok=True)

    vocals_clean_wav = enhance_vocals(
        stems["vocals"],
        work_dir / "vocals_clean.wav",
        enabled=args.enhance,
        threads=threads,
    )
    mux_surround_video(
        source_for_mux,
        vocals_clean_wav,
        stems,
        output_video,
        channels=args.channels,
        codec=args.codec,
        audio_track=args.audio_track,
        keep_original_audio=args.keep_original_audio,
        work_dir=work_dir,
    )

    elapsed = time.time() - t_start
    print(f"=== Pipeline Completed in {elapsed:.1f}s -> {output_video} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())