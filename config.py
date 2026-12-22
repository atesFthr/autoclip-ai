"""Configuration presets and constants for AutoClip AI."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
OUTPUT_DIR = BASE_DIR / "outputs"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FormatPreset:
    name: str
    width: int
    height: int
    fps: int
    default_duration: float
    min_clip_len: float
    max_clip_len: float
    pre_roll: float
    post_roll: float


FORMAT_PRESETS: Dict[str, FormatPreset] = {
    "Shorts / Reels (9:16)": FormatPreset(
        name="shorts",
        width=1080,
        height=1920,
        fps=30,
        default_duration=45.0,
        min_clip_len=1.0,
        max_clip_len=3.5,
        pre_roll=0.6,
        post_roll=0.5,
    ),
    "Полноценное видео (16:9)": FormatPreset(
        name="long_16_9",
        width=1920,
        height=1080,
        fps=30,
        default_duration=300.0,  # 5 minutes default (user can set 5-15 min)
        min_clip_len=4.0,
        max_clip_len=14.0,
        pre_roll=1.5,
        post_roll=1.0,
    ),
}

# Semantic prompt anchors for OpenCLIP / SigLIP zero-shot scoring (0 API tokens)
POSITIVE_ANCHORS: List[str] = [
    "exciting dynamic action scene, intense movement, dramatic climax",
    "epic cinematic shot, vibrant lighting, visually stunning moment",
    "expressive human emotion, celebration, surprise, energy",
    "fast sport action, explosion, high speed chase, highlight moment",
]

NEGATIVE_ANCHORS: List[str] = [
    "boring static empty room, nothing happening",
    "blurry out of focus camera shake, motion smear",
    "black screen, fade transition, loading screen, software menu",
    "static text slide, paused screen, low quality dark frame",
]

# Scoring weights for fusing physical dynamics + vector intelligence
DEFAULT_SCORE_WEIGHTS: Dict[str, float] = {
    "motion": 0.35,
    "audio": 0.20,
    "semantic": 0.25,
    "novelty": 0.20,
}

# Analysis proxy settings (fast on CPU 16 threads)
ANALYSIS_WIDTH: int = 320
ANALYSIS_SAMPLE_FPS: float = 2.0  # 2 frames/sec for motion & embeddings
SCENE_CUT_THRESHOLD: float = 0.42
MIN_SHARPNESS_LAPLACIAN: float = 18.0
MIN_BRIGHTNESS: float = 14.0
MAX_BRIGHTNESS: float = 245.0
DEDUP_COSINE_THRESHOLD: float = 0.88

# Audio / Speech Guard (VAD) settings
VAD_SNAP_WINDOW_SEC: float = 1.2
DEFAULT_ORIG_AUDIO_MIX: float = 0.15  # 15% original audio when music is enabled
CROSSFADE_AUDIO_SEC: float = 0.25
MUSIC_FADE_IN_SEC: float = 1.0
MUSIC_FADE_OUT_SEC: float = 2.0
