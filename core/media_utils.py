"""Media utilities: FFmpeg discovery, hardware encoder detection, metadata & caching."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import get_cache_dir


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    frame_count: int
    has_audio: bool = True


_CACHED_FFMPEG: Optional[str] = None
_CACHED_ENCODER: Optional[str] = None


def get_ffmpeg_exe() -> str:
    """Locate FFmpeg binary: prefer system PATH, fallback to imageio-ffmpeg bundle."""
    global _CACHED_FFMPEG
    if _CACHED_FFMPEG:
        return _CACHED_FFMPEG

    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        _CACHED_FFMPEG = sys_ffmpeg
        return _CACHED_FFMPEG

    try:
        import imageio_ffmpeg

        _CACHED_FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
        return _CACHED_FFMPEG
    except Exception as exc:
        raise RuntimeError(
            "FFmpeg не найден. Установите ffmpeg в PATH или пакет imageio-ffmpeg."
        ) from exc


def detect_best_h264_encoder(preferred: str = "auto") -> str:
    """Detect best available H.264 encoder (AMF for AMD, NVENC for NVIDIA, QSV, else libx264)."""
    global _CACHED_ENCODER
    if preferred != "auto":
        return preferred
    if _CACHED_ENCODER:
        return _CACHED_ENCODER

    ffmpeg = get_ffmpeg_exe()
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        encoders_out = proc.stdout + proc.stderr
    except Exception:
        _CACHED_ENCODER = "libx264"
        return _CACHED_ENCODER

    # Verify hardware encoder actually initializes on this machine with a tiny null test
    for candidate in ("h264_amf", "h264_nvenc", "h264_qsv"):
        if candidate in encoders_out:
            test_cmd = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.1",
                "-c:v",
                candidate,
                "-f",
                "null",
                "-",
            ]
            try:
                res = subprocess.run(
                    test_cmd,
                    capture_output=True,
                    timeout=8,
                    check=False,
                )
                if res.returncode == 0:
                    _CACHED_ENCODER = candidate
                    return _CACHED_ENCODER
            except Exception:
                continue

    _CACHED_ENCODER = "libx264"
    return _CACHED_ENCODER


def probe_video(video_path: str) -> VideoInfo:
    """Read video metadata via OpenCV and check audio stream presence via FFmpeg."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0 or fps > 240:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if frame_count > 0 else 0.0
    cap.release()

    has_audio = _check_has_audio(video_path)
    return VideoInfo(
        path=str(video_path),
        width=width,
        height=height,
        fps=fps,
        duration=duration,
        frame_count=frame_count,
        has_audio=has_audio,
    )


def _check_has_audio(video_path: str) -> bool:
    ffmpeg = get_ffmpeg_exe()
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", video_path],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return "Audio:" in proc.stderr
    except Exception:
        return False


def extract_frame_at(video_path: str, timestamp_sec: float) -> Optional[np.ndarray]:
    """Extract a single RGB frame at timestamp_sec for UI preview."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_sec) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def extract_audio_wav(
    video_path: str,
    out_wav: Path,
    sr: int = 16000,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> bool:
    """Extract mono WAV audio track from video for analysis/VAD."""
    ffmpeg = get_ffmpeg_exe()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(video_path)]
    if end_sec is not None and start_sec is not None and end_sec > start_sec:
        cmd += ["-t", f"{end_sec - start_sec:.3f}"]
    elif end_sec is not None and end_sec > 0:
        cmd += ["-t", f"{end_sec:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", str(out_wav)]

    res = subprocess.run(cmd, capture_output=True, check=False)
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 44


def make_cache_key(
    video_path: str,
    ranges: List[Tuple[float, float]],
    extra: str = "",
) -> Path:
    """Build deterministic .npz cache path based on file stats and selected ranges."""
    p = Path(video_path)
    stat = p.stat()
    raw = f"{p.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{ranges}|{extra}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return get_cache_dir() / f"analysis_{digest}.npz"


def format_time(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def make_clip_preview(
    video_path: str,
    start_sec: float,
    end_sec: float,
    out_path: Path,
) -> Optional[Path]:
    """Create a fast frame-accurate low-res MP4 preview (<0.5s) for the UI mini-player."""
    dur = max(0.3, float(end_sec) - float(start_sec))
    ffmpeg = get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-vf",
        "scale='min(640,iw)':-2,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "26",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1000:
        return out_path
    return None


def make_fast_buffer_mp4(
    video_path: str,
    buf_start: float,
    buf_end: float,
    out_path: Path,
) -> Optional[Path]:
    """Create a fast stream-copied MP4 buffer with +faststart so browser players always show exact duration (no NaN:NaN)."""
    dur = max(1.0, float(buf_end) - float(buf_start))
    ffmpeg = get_ffmpeg_exe()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, buf_start):.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 2000:
        return out_path
    # Fallback to fast re-encode if source container/codec can't stream-copy to MP4
    return make_clip_preview(video_path, buf_start, buf_end, out_path)
