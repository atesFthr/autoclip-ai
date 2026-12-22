"""Anime OVA 80s-90s Enhancer (0 API tokens): 4:3 black-bar auto-crop, FFmpeg restoration & Real-ESRGAN Vulkan."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import BASE_DIR
from core.media_utils import get_ffmpeg_exe


@dataclass
class AnimeEnhanceConfig:
    mode: str = "Выкл"  # "Выкл" | "Быстрая аниме-реставрация (FFmpeg)" | "AI Апскейл (Real-ESRGAN Vulkan)"
    auto_crop_4_3: bool = True
    preserve_native_fps: bool = True
    strength: float = 1.0  # 0.5 .. 1.5
    upscale_factor: int = 2  # 2 or 4
    model_name: str = "realesr-animevideov3"


def find_realesrgan_exe() -> Optional[Path]:
    """Find portable realesrgan-ncnn-vulkan.exe in tools/ or system PATH."""
    candidates = [
        BASE_DIR / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan.exe",
        BASE_DIR / "tools" / "realesrgan-ncnn-vulkan.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    found = shutil.which("realesrgan-ncnn-vulkan")
    return Path(found) if found else None


def detect_black_bars(
    video_path: str,
    start_sec: float,
    end_sec: float,
    dark_threshold: int = 16,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect pillarbox (4:3 inside 16:9) or letterbox black bars. Returns (w, h, x, y) or None."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    sample_times = np.linspace(start_sec, max(start_sec, end_sec - 0.1), num=5)
    frames = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    if not frames:
        return None

    # Use max across sampled frames so dark scenes aren't mistaken for permanent black bars
    merged = np.max(np.stack(frames, axis=0), axis=0)
    h, w = merged.shape[:2]

    col_means = merged.mean(axis=0)
    row_means = merged.mean(axis=1)

    non_dark_x = np.where(col_means > dark_threshold)[0]
    non_dark_y = np.where(row_means > dark_threshold)[0]

    if len(non_dark_x) < w * 0.4 or len(non_dark_y) < h * 0.4:
        return None

    x1 = int(non_dark_x[0])
    x2 = int(non_dark_x[-1]) + 1
    y1 = int(non_dark_y[0])
    y2 = int(non_dark_y[-1]) + 1

    # Only crop if meaningful black bars (>3% of dimension) exist
    bar_x = x1 + (w - x2)
    bar_y = y1 + (h - y2)
    if bar_x < w * 0.03 and bar_y < h * 0.03:
        return None

    cw = (x2 - x1) - ((x2 - x1) % 2)
    ch = (y2 - y1) - ((y2 - y1) % 2)
    if cw < 64 or ch < 64:
        return None
    return (cw, ch, x1, y1)


def build_anime_restore_filters(strength: float = 1.0) -> List[str]:
    """FFmpeg filter chain tuned for blurry 80s-90s cel-animated OVAs (0 extra deps, native FPS)."""
    s = max(0.4, min(1.6, float(strength)))
    # 1. Gentle temporal/spatial denoise for VHS & YouTube blockiness without smearing ink lines
    dn_luma = round(1.6 * s, 2)
    dn_chroma = round(1.8 * s, 2)
    # 2. De-haze + restore deep cel-anime blacks & vivid colors
    contrast = round(1.0 + 0.09 * s, 3)
    saturation = round(1.0 + 0.14 * s, 3)
    gamma = round(1.0 - 0.04 * s, 3)
    # 3. AMD Contrast Adaptive Sharpening (crisp ink outlines without ugly white halos)
    cas_amt = round(min(0.85, 0.45 * s), 2)

    return [
        f"hqdn3d={dn_luma}:{dn_chroma}:3.5:3.5",
        f"eq=contrast={contrast}:saturation={saturation}:gamma={gamma}:brightness=-0.01",
        f"cas=strength={cas_amt}",
    ]


def upscale_segment_realesrgan(
    input_mp4: Path,
    output_mp4: Path,
    fps: float,
    scale: int = 2,
    model_name: str = "realesr-animevideov3",
) -> bool:
    """Upscale a short cut segment frame-by-frame via Real-ESRGAN Vulkan (works on AMD RX 570, native FPS)."""
    exe = find_realesrgan_exe()
    if exe is None:
        return False

    ffmpeg = get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        in_dir = tmp / "in_frames"
        out_dir = tmp / "out_frames"
        in_dir.mkdir()
        out_dir.mkdir()

        # 1) Extract frames at native FPS (zero frame interpolation!)
        res_ext = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(input_mp4),
                "-qscale:v", "2",
                str(in_dir / "frame_%06d.jpg"),
            ],
            capture_output=True,
            check=False,
        )
        if res_ext.returncode != 0 or not any(in_dir.iterdir()):
            return False

        # 2) Run Real-ESRGAN Vulkan on GPU (realesr-animevideov3)
        models_dir = exe.parent / "models"
        cmd = [
            str(exe),
            "-i", str(in_dir),
            "-o", str(out_dir),
            "-n", model_name,
            "-s", str(scale),
            "-f", "jpg",
        ]
        if models_dir.exists():
            cmd += ["-m", str(models_dir)]

        res_ai = subprocess.run(cmd, capture_output=True, check=False)
        if res_ai.returncode != 0 or not any(out_dir.iterdir()):
            return False

        # 3) Reassemble upscaled frames at exact native FPS
        res_enc = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-framerate", f"{fps:.4f}",
                "-i", str(out_dir / "frame_%06d.jpg"),
                "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                "-pix_fmt", "yuv420p",
                str(output_mp4),
            ],
            capture_output=True,
            check=False,
        )
        return res_enc.returncode == 0 and output_mp4.exists() and output_mp4.stat().st_size > 0
