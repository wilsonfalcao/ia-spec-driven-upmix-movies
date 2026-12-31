#!/usr/bin/env python3
"""Hardware, disk, dependency, and model cache audit for the upmix pipeline.

Implements Gate checks from specs/constitution.md and profile selection from
specs/tasks.md (T01, T02, T06).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MIN_DISK_GB_DEFAULT = 25.0
BS_ROFORMER_FILENAME = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def _run_cmd(cmd: list[str], timeout: int = 10) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return 127, "", str(exc)


def get_cpu_info() -> dict[str, Any]:
    cores = os.cpu_count() or 1
    model = "Unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="replace").splitlines():
            if line.lower().startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    return {"cores": cores, "model": model}


def get_memory_info() -> dict[str, float]:
    total_kb = 0
    avail_kb = 0
    swap_total_kb = 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            key, val = parts[0], int(parts[1])
            if key == "MemTotal:":
                total_kb = val
            elif key == "MemAvailable:":
                avail_kb = val
            elif key == "SwapTotal:":
                swap_total_kb = val
    return {
        "total_gib": round(total_kb / (1024**2), 2),
        "available_gib": round(avail_kb / (1024**2), 2),
        "swap_total_gib": round(swap_total_kb / (1024**2), 2),
    }


def get_disk_info(workspace: Path) -> dict[str, float | str]:
    usage = shutil.disk_usage(workspace)
    return {
        "path": str(workspace.resolve()),
        "total_gb": round(usage.total / 1e9, 2),
        "used_gb": round(usage.used / 1e9, 2),
        "free_gb": round(usage.free / 1e9, 2),
        "free_gib": round(usage.free / (1024**3), 2),
    }


def get_gpu_info() -> dict[str, Any]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False, "backend": "none", "name": None, "vram_mib": None}
    rc, out, _ = _run_cmd(
        [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    if rc == 0 and out:
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0] if parts else "NVIDIA GPU"
        vram = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        return {"available": True, "backend": "cuda", "name": name, "vram_mib": vram}
    return {"available": False, "backend": "none", "name": None, "vram_mib": None}


def get_tool_info(tool: str) -> dict[str, Any]:
    path = shutil.which(tool)
    if not path:
        return {"installed": False, "path": None, "version": None}
    rc, out, err = _run_cmd([path, "-version"])
    version_line = (out or err).splitlines()[0] if (out or err) else "unknown"
    return {"installed": rc == 0, "path": path, "version": version_line}


def get_python_packages() -> dict[str, dict[str, Any]]:
    modules = {
        "audio-separator": "audio_separator",
        "demucs": "demucs",
        "deepfilternet": "df",
        "torch": "torch",
        "torchaudio": "torchaudio",
        "onnxruntime": "onnxruntime",
        "soundfile": "soundfile",
        "scipy": "scipy",
        "numpy": "numpy",
        "librosa": "librosa",
    }
    results: dict[str, dict[str, Any]] = {}
    for dist_name, mod_name in modules.items():
        try:
            mod = __import__(mod_name)
            version = getattr(mod, "__version__", "installed")
            results[dist_name] = {"installed": True, "version": str(version)}
        except Exception:
            results[dist_name] = {"installed": False, "version": None}
    return results


def find_cached_models() -> dict[str, str | None]:
    search_roots = [
        Path.home() / ".cache",
        Path("/tmp/audio-separator-models"),
        Path("work_tmp/models"),
    ]
    bs_roformer: str | None = None
    htdemucs: str | None = None
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            if p.name == BS_ROFORMER_FILENAME and bs_roformer is None:
                bs_roformer = str(p)
            if "htdemucs" in p.name.lower() and p.suffix in {".th", ".pt", ".yaml"} and htdemucs is None:
                htdemucs = str(p)
    return {"bs_roformer": bs_roformer, "htdemucs": htdemucs}


def recommend_profile(
    cpu: dict[str, Any],
    memory: dict[str, float],
    gpu: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    if gpu.get("available"):
        return "gpu_bs_roformer", {
            "model": "bs-roformer",
            "threads": min(cpu["cores"], 8),
            "segment_sec": None,
            "reason": f"NVIDIA GPU detected ({gpu['name']}); using CUDA BS-Roformer.",
        }
    if memory["total_gib"] >= 12.0 and cpu["cores"] >= 8:
        return "cpu_bs_roformer_chunked", {
            "model": "bs-roformer",
            "threads": max(1, cpu["cores"] - 1),
            "segment_sec": 120,
            "reason": "No GPU, sufficient CPU/RAM for chunked BS-Roformer.",
        }
    return "cpu_demucs", {
        "model": "demucs",
        "threads": max(1, cpu["cores"] - 1),
        "segment_sec": 120,
        "demucs_segment": 7,
        "reason": (
            f"No GPU and limited VM resources ({cpu['cores']} vCPUs, "
            f"{memory['total_gib']} GiB RAM); using safe chunked Demucs htdemucs."
        ),
    }


def run_audit(workspace: Path = Path("."), min_disk_gb: float = MIN_DISK_GB_DEFAULT) -> dict[str, Any]:
    cpu = get_cpu_info()
    memory = get_memory_info()
    disk = get_disk_info(workspace)
    gpu = get_gpu_info()
    ffmpeg = get_tool_info("ffmpeg")
    ffprobe = get_tool_info("ffprobe")
    packages = get_python_packages()
    models = find_cached_models()
    profile, profile_settings = recommend_profile(cpu, memory, gpu)

    disk_ok = float(disk["free_gib"]) >= min_disk_gb or float(disk["free_gb"]) >= min_disk_gb
    # Strict check uses GiB (binary GB) so 21 GiB < 25 GiB always triggers the gate.
    strict_disk_ok = float(disk["free_gib"]) >= min_disk_gb

    blockers: list[str] = []
    if not strict_disk_ok:
        blockers.append(
            f"Insufficient local disk space: {disk['free_gib']:.2f} GiB "
            f"({disk['free_gb']:.2f} GB) free < {min_disk_gb:.1f} GB required "
            "(specs/constitution.md section 2.3)."
        )
    if not ffmpeg["installed"]:
        blockers.append("Missing required binary: ffmpeg")
    if not ffprobe["installed"]:
        blockers.append("Missing required binary: ffprobe")

    return {
        "python_version": sys.version.split()[0],
        "cpu": cpu,
        "memory": memory,
        "disk": disk,
        "disk_ok": strict_disk_ok,
        "disk_ok_decimal_only": disk_ok and not strict_disk_ok,
        "min_disk_gb": min_disk_gb,
        "gpu": gpu,
        "tools": {"ffmpeg": ffmpeg, "ffprobe": ffprobe},
        "packages": packages,
        "models": models,
        "recommended_profile": profile,
        "profile_settings": profile_settings,
        "blockers": blockers,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=== Environment Audit (env_check.py) ===")
    print(f"Python:   {report['python_version']}")
    print(f"CPU:      {report['cpu']['cores']} cores ({report['cpu']['model']})")
    mem = report["memory"]
    print(f"RAM:      {mem['available_gib']:.2f} / {mem['total_gib']:.2f} GiB available (swap: {mem['swap_total_gib']:.2f} GiB)")
    disk = report["disk"]
    status = "OK" if report["disk_ok"] else "FAIL (< required)"
    print(f"Disk:     {disk['free_gib']:.2f} GiB ({disk['free_gb']:.2f} GB) free / {disk['total_gb']:.2f} GB total [{status}]")
    gpu = report["gpu"]
    gpu_desc = f"{gpu['name']} ({gpu['vram_mib']} MiB)" if gpu["available"] else "None (CPU-only mode)"
    print(f"GPU:      {gpu_desc}")
    print(f"Profile:  {report['recommended_profile']} -> {report['profile_settings']['reason']}")
    print("\nTools:")
    for name, info in report["tools"].items():
        print(f"  - {name}: {'OK (' + info['path'] + ')' if info['installed'] else 'MISSING'}")
    print("\nPython Packages:")
    for name, info in report["packages"].items():
        print(f"  - {name}: {info['version'] if info['installed'] else 'MISSING'}")
    print("\nCached Models:")
    for name, path in report["models"].items():
        print(f"  - {name}: {path or 'NOT FOUND'}")
    if report["blockers"]:
        print("\nBLOCKERS:")
        for b in report["blockers"]:
            print(f"  [!] {b}")


def parse_ffmpeg_duration_seconds(value: str) -> float:
    """Helper accepting either float seconds or HH:MM:SS(.ms)."""
    if re.match(r"^\d+(\.\d+)?$", value.strip()):
        return float(value)
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid duration format: {value}")
    hours, minutes, seconds = float(parts[0]), float(parts[1]), float(parts[2])
    return hours * 3600.0 + minutes * 60.0 + seconds


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit VM hardware, disk, and dependencies.")
    parser.add_argument("--workspace", default=".", help="Workspace directory to inspect.")
    parser.add_argument("--min-disk-gb", type=float, default=MIN_DISK_GB_DEFAULT, help="Minimum free disk required.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    parser.add_argument("--warn-only", action="store_true", help="Exit 0 even if blockers are detected.")
    args = parser.parse_args()

    report = run_audit(Path(args.workspace), min_disk_gb=args.min_disk_gb)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)

    if not args.warn_only and not report["disk_ok"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
