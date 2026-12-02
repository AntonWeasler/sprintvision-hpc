"""FFmpeg-based 9:16 portrait conversion with audio preservation."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def has_audio_stream(input_path: str | Path) -> bool:
    """Return whether ffprobe finds an audio stream in the input."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(input_path)],
        capture_output=True, text=True, check=False,
    )
    return result.returncode == 0 and "audio" in result.stdout.lower()


def convert_to_portrait(
    input_path: str | Path,
    output_path: str | Path,
    mode: str = "Blurred background + full frame",
    width: int = 1080,
    height: int = 1920,
    crop_x: float = 0.5,
) -> dict[str, object]:
    """Convert an existing video into 9:16 while preserving audio if present.

    `Blurred background + full frame` is the safe default for sprint footage:
    it keeps the whole athlete visible instead of cropping off limbs.
    `Crop to fill` is a true full-bleed portrait crop; crop_x selects the
    horizontal position for landscape source clips (0=left, 0.5=center, 1=right).
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is not installed. Use the Docker deployment (FFmpeg is included) "
            "or install FFmpeg and add it to PATH."
        )
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(f"Input video not found or empty: {source}")

    width = max(2, int(width) // 2 * 2)
    height = max(2, int(height) // 2 * 2)
    crop_x = max(0.0, min(1.0, float(crop_x)))
    if mode == "Crop to fill":
        filter_graph = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height}:(in_w-{width})*{crop_x:.4f}:(in_h-{height})/2,"
            "setsar=1"
        )
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", filter_graph, "-map", "0:v:0", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(target),
        ]
    else:
        filter_graph = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},boxblur=24:12[bgblur];"
            f"[fg]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos[fgfit];"
            "[bgblur][fgfit]overlay=(W-w)/2:(H-h)/2,setsar=1[v]"
        )
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-filter_complex", filter_graph, "-map", "[v]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", str(target),
        ]

    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not target.exists() or target.stat().st_size == 0:
        target.unlink(missing_ok=True)
        message = result.stderr.strip() or "FFmpeg did not produce an output file."
        raise RuntimeError(f"Portrait conversion failed: {message[-1800:]}")

    return {
        "output_path": str(target),
        "width": width,
        "height": height,
        "mode": mode,
        "audio_present": has_audio_stream(source),
        "audio_preserved_when_present": True,
        "size_bytes": target.stat().st_size,
    }
