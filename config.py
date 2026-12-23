"""Configuration presets and constants for AutoClip AI."""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
SETTINGS_PATH = BASE_DIR / "user_settings.json"
CACHE_DIR = BASE_DIR / ".cache"
OUTPUT_DIR = BASE_DIR / "outputs"

REFERENCE_SUBFOLDERS: Dict[str, str] = {
    "Аниме / OVA 80–90х (references/anime_ova)": "references/anime_ova",
    "YouTube исходники (references/youtube_clips)": "references/youtube_clips",
    "Музыка для клипов (references/music)": "references/music",
    "Общая папка референсов (references/inbox)": "references/inbox",
}


def get_storage_root() -> Path:
    """Return user's chosen storage root (e.g. F:/монтаж) or BASE_DIR if not set."""
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            raw = str(data.get("storage_root") or "").strip()
            if raw:
                p = Path(raw)
                # Ensure drive/anchor exists before using it (safe on CI/other machines)
                if p.anchor and Path(p.anchor).exists():
                    return p
        except Exception:
            pass
    return BASE_DIR


def ensure_storage_structure(root: Path) -> Dict[str, Path]:
    """Create all standard workspace subfolders (references/*, outputs, .cache) inside root."""
    root = Path(root).expanduser().resolve()
    paths: Dict[str, Path] = {
        "root": root,
        "outputs": root / "outputs",
        "cache": root / ".cache",
    }
    for label, rel in REFERENCE_SUBFOLDERS.items():
        paths[label] = root / rel

    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def set_storage_root(root_path: str | Path) -> Dict[str, Path]:
    """Persist storage root in user_settings.json and immediately create all subfolders."""
    root = Path(root_path).expanduser().resolve()
    created = ensure_storage_structure(root)

    data: Dict[str, object] = {}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["storage_root"] = str(root)
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return created


def get_cache_dir() -> Path:
    d = get_storage_root() / ".cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_output_dir() -> Path:
    d = get_storage_root() / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_editor_settings() -> Dict[str, object]:
    """Load all persisted editor/slider settings (audio, framing, anime, batch) from user_settings.json."""
    defaults: Dict[str, object] = {
        "speech_guard": True,
        "keep_orig_audio": True,
        "orig_audio_vol": DEFAULT_ORIG_AUDIO_MIX,
        "dedup_threshold": DEDUP_COSINE_THRESHOLD,
        "crop_mode": "Чёрные полосы сверху и снизу (кино-формат, чётче)",
        "crop_zoom": 115,
        "crop_pan_x": 0,
        "crop_pan_y": 0,
        "anime_mode": "Быстрая аниме-реставрация (FFmpeg)",
        "anime_crop_4_3": True,
        "anime_native_fps": True,
        "anime_strength": 1.0,
        "anime_scale": 2,
        "split_multi": True,
        "max_batch_sec": 58,
        "montage_mode": "🎬 Цельные сцены (без дробления, авто-кол-во)",
        "scene_min_sec": 20,
        "scene_max_sec": 52,
    }
    if not SETTINGS_PATH.exists():
        return defaults
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        for key in ("audio_settings", "editor_settings"):
            saved = data.get(key)
            if isinstance(saved, dict):
                defaults.update(saved)
    except Exception:
        pass
    return defaults


def save_editor_settings(updates: Dict[str, object]) -> None:
    """Persist any subset of editor/slider settings into user_settings.json."""
    data: Dict[str, object] = {}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    cur = data.get("editor_settings")
    if not isinstance(cur, dict):
        cur = {}
    cur.update(updates)
    data["editor_settings"] = cur
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_audio_settings() -> Dict[str, object]:
    """Backward-compatible wrapper returning persisted audio & vector settings."""
    return load_editor_settings()


def save_audio_settings(
    speech_guard: bool,
    keep_orig_audio: bool,
    orig_audio_vol: float,
    dedup_threshold: float,
) -> None:
    save_editor_settings(
        {
            "speech_guard": bool(speech_guard),
            "keep_orig_audio": bool(keep_orig_audio),
            "orig_audio_vol": float(orig_audio_vol),
            "dedup_threshold": float(dedup_threshold),
        }
    )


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
