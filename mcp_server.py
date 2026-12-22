"""MCP (Model Context Protocol) server for AutoClip AI.

Allows AI agents (Antigravity, Claude Code, Cursor, Claude Desktop, Cline, etc.)
to analyze videos via local vectors (0 LLM tokens), sync cuts to music dynamics,
remove watermarks, and render Shorts (9:16) or 5-15 min videos (16:9).

Run over stdio:
    python mcp_server.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServer

from config import DEFAULT_ORIG_AUDIO_MIX, FORMAT_PRESETS, get_output_dir
from core.anime_enhancer import AnimeEnhanceConfig, find_realesrgan_exe
from core.downloader import (
    DownloadConfig,
    download_batch,
    get_folder_presets,
    load_saved_download_dir,
)
from core.matcher import build_edit_plan
from core.media_utils import detect_best_h264_encoder, probe_video
from core.music_analyzer import MusicAnalysis, analyze_music, prepare_music_track
from core.renderer import render_edit_plan
from core.vector_engine import VectorEngine
from core.video_analyzer import AnalyzedVideo, analyze_video
from core.watermark_remover import WatermarkConfig

mcp = _MCPServer(
    "autoclip-ai",
    instructions=(
        "Local zero-token AI video editor. Use autoclip_probe_video or autoclip_list_presets "
        "to inspect inputs/options, autoclip_analyze_video to inspect top dynamic highlights "
        "inside optional source ranges, and autoclip_create_clip to render Shorts (9:16) "
        "or 5-15 min videos (16:9) with optional music beat-sync and watermark removal."
    ),
)

_VECTOR_ENGINE: Optional[VectorEngine] = None


def _get_vector_engine() -> VectorEngine:
    global _VECTOR_ENGINE
    if _VECTOR_ENGINE is None:
        _VECTOR_ENGINE = VectorEngine(use_openclip=True)
    return _VECTOR_ENGINE


@mcp.tool()
def autoclip_list_presets() -> Dict[str, Any]:
    """List supported output formats, montage modes, crop modes, watermark modes, and hardware encoder."""
    return {
        "formats": {
            k: {
                "width": v.width,
                "height": v.height,
                "fps": v.fps,
                "default_duration_sec": v.default_duration,
            }
            for k, v in FORMAT_PRESETS.items()
        },
        "montage_modes": [
            "Пересортица / Клип (Remix)",
            "Один лучший отрезок (Peak Highlight)",
            "Сюжетная выжимка (Smart Digest)",
        ],
        "crop_modes": ["smart_track", "blur_bg"],
        "watermark_modes": [
            "Выкл",
            "FFmpeg delogo (быстро)",
            "Лёгкий зум/кроп краёв",
            "Мягкое размытие",
            "Свой логотип поверх",
            "Inpainting (Telea / прыгающий WM)",
        ],
        "anime_enhance_modes": [
            "Выкл",
            "Быстрая аниме-реставрация (FFmpeg)",
            "AI Апскейл (Real-ESRGAN Vulkan)",
        ],
        "realesrgan_vulkan_ready": find_realesrgan_exe() is not None,
        "default_reference_folders": {k: str(v.resolve()) for k, v in get_folder_presets().items()},
        "hardware_encoder": detect_best_h264_encoder("auto"),
        "vector_backend": _get_vector_engine().backend,
    }


@mcp.tool()
def autoclip_download_media(
    urls: List[str],
    output_dir: Optional[str] = None,
    quality: str = "1080p",
    playlist_mode: str = "single",
    cookies_from_browser: Optional[str] = None,
) -> Dict[str, Any]:
    """Download video or audio (quality='audio' for MP3) from YouTube/URLs into a reference folder."""
    target_dir = Path(output_dir) if output_dir else Path(load_saved_download_dir())
    cfg = DownloadConfig(
        urls=urls,
        output_dir=target_dir,
        quality=quality,
        playlist_mode=playlist_mode,
        cookies_from_browser=cookies_from_browser,
    )
    res = download_batch(cfg)
    return {
        "output_dir": str(target_dir.resolve()),
        "succeeded": [str(p.resolve()) for p in res.succeeded],
        "failed": [{"url": u, "error": e} for u, e in res.failed],
    }


@mcp.tool()
def autoclip_probe_video(video_path: str) -> Dict[str, Any]:
    """Inspect video metadata (width, height, fps, duration, audio presence)."""
    info = probe_video(video_path)
    return {
        "path": info.path,
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 2),
        "duration_sec": round(info.duration, 2),
        "frame_count": info.frame_count,
        "has_audio": info.has_audio,
    }


@mcp.tool()
def autoclip_analyze_video(
    video_path: str,
    ranges: Optional[List[List[float]]] = None,
    top_k_peaks: int = 8,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Analyze a video locally (0 tokens) inside optional [start, end] ranges and return top dynamic peaks."""
    norm_ranges = [(float(r[0]), float(r[1])) for r in ranges] if ranges else None
    av = analyze_video(
        video_path=video_path,
        ranges=norm_ranges,
        vector_engine=_get_vector_engine(),
        use_cache=use_cache,
    )

    peaks: List[Dict[str, float]] = []
    if len(av.timestamps) > 0:
        order = av.combined_scores.argsort()[::-1]
        for idx in order:
            t = float(av.timestamps[idx])
            if all(abs(t - p["time_sec"]) >= 2.5 for p in peaks):
                peaks.append(
                    {
                        "time_sec": round(t, 2),
                        "combined_score": round(float(av.combined_scores[idx]), 3),
                        "motion_score": round(float(av.motion_scores[idx]), 3),
                        "audio_score": round(float(av.audio_scores[idx]), 3),
                        "novelty_score": round(float(av.novelty_scores[idx]), 3),
                    }
                )
                if len(peaks) >= max(1, int(top_k_peaks)):
                    break

    return {
        "video_path": av.info.path,
        "duration_sec": round(av.info.duration, 2),
        "analyzed_ranges": [[round(s, 2), round(e, 2)] for s, e in av.ranges],
        "vector_backend": av.vector_backend,
        "samples_analyzed": int(len(av.timestamps)),
        "scene_cuts_count": int(len(av.scene_cuts)),
        "speech_pauses_count": int(len(av.speech_pauses)),
        "top_peaks": peaks,
    }


@mcp.tool()
def autoclip_analyze_music(
    music_paths: List[str],
    target_duration: float = 45.0,
    min_slot_sec: float = 1.0,
    max_slot_sec: float = 3.5,
) -> Dict[str, Any]:
    """Analyze 1 or more music tracks (auto-playlist/loop) for BPM, energy phases, and beat-synced slots."""
    out_wav = get_output_dir() / f"_mcp_music_{int(time.time())}.wav"
    prepare_music_track(music_paths, target_duration=float(target_duration), out_wav_path=out_wav)
    ma = analyze_music(
        str(out_wav),
        min_slot_sec=float(min_slot_sec),
        max_slot_sec=float(max_slot_sec),
        target_duration=float(target_duration),
    )
    phase_counts = {"calm": 0, "buildup": 0, "drop": 0}
    for s in ma.slots:
        phase_counts[s.phase] = phase_counts.get(s.phase, 0) + 1

    return {
        "prepared_wav": str(out_wav),
        "duration_sec": round(ma.duration, 2),
        "bpm": round(ma.bpm, 1),
        "slots_count": len(ma.slots),
        "phase_counts": phase_counts,
        "slots_preview": [
            {
                "start": round(s.start, 2),
                "end": round(s.end, 2),
                "energy": round(s.energy, 2),
                "phase": s.phase,
            }
            for s in ma.slots[:20]
        ],
    }


@mcp.tool()
def autoclip_create_clip(
    video_paths: List[str],
    output_path: Optional[str] = None,
    music_paths: Optional[List[str]] = None,
    ranges: Optional[List[List[float]]] = None,
    format_name: str = "Shorts / Reels (9:16)",
    mode: str = "Пересортица / Клип (Remix)",
    target_duration: float = 45.0,
    crop_mode: str = "smart_track",
    watermark_mode: str = "Выкл",
    watermark_boxes: Optional[List[List[int]]] = None,
    watermark_track_jumping: bool = False,
    watermark_logo_path: Optional[str] = None,
    watermark_zoom_percent: float = 10.0,
    anime_enhance_mode: str = "Выкл",
    auto_crop_4_3: bool = True,
    preserve_native_fps: bool = True,
    anime_strength: float = 1.0,
    use_speech_guard: bool = True,
    keep_original_audio: bool = True,
    orig_audio_volume: float = DEFAULT_ORIG_AUDIO_MIX,
    dedup_threshold: float = 0.88,
) -> Dict[str, Any]:
    """End-to-end tool: analyze 1..N videos in optional ranges, match to music/dynamics, remove watermark & render MP4."""
    if not video_paths:
        raise ValueError("video_paths must contain at least one video file path.")

    primary_ranges = [(float(r[0]), float(r[1])) for r in ranges] if ranges else None
    ve = _get_vector_engine()

    analyzed: List[AnalyzedVideo] = []
    for idx, vp in enumerate(video_paths):
        av = analyze_video(
            video_path=vp,
            ranges=primary_ranges if idx == 0 else None,
            vector_engine=ve,
            use_cache=True,
        )
        analyzed.append(av)

    music_analysis: Optional[MusicAnalysis] = None
    if music_paths:
        preset = FORMAT_PRESETS.get(format_name, FORMAT_PRESETS["Shorts / Reels (9:16)"])
        prepared_wav = get_output_dir() / f"_mcp_music_{int(time.time())}.wav"
        prepare_music_track(music_paths, target_duration=float(target_duration), out_wav_path=prepared_wav)
        music_analysis = analyze_music(
            str(prepared_wav),
            min_slot_sec=preset.min_clip_len,
            max_slot_sec=preset.max_clip_len,
            target_duration=float(target_duration),
        )

    plan = build_edit_plan(
        analyzed_videos=analyzed,
        mode=mode,
        format_key=format_name,
        target_duration=float(target_duration),
        music=music_analysis,
        use_speech_guard=bool(use_speech_guard),
        dedup_threshold=float(dedup_threshold),
    )

    boxes = [tuple(int(v) for v in b[:4]) for b in (watermark_boxes or []) if len(b) >= 4]
    wm_cfg = WatermarkConfig(
        mode=watermark_mode,
        boxes=boxes,
        track_jumping=bool(watermark_track_jumping),
        logo_path=watermark_logo_path,
        zoom_percent=float(watermark_zoom_percent),
    )

    anime_cfg = AnimeEnhanceConfig(
        mode=anime_enhance_mode,
        auto_crop_4_3=bool(auto_crop_4_3),
        preserve_native_fps=bool(preserve_native_fps),
        strength=float(anime_strength),
    )

    out_file = Path(output_path) if output_path else (get_output_dir() / f"autoclip_mcp_{int(time.time())}.mp4")
    render_edit_plan(
        plan=plan,
        output_path=out_file,
        crop_mode=crop_mode,
        watermark=wm_cfg,
        anime_enhance=anime_cfg,
        keep_original_audio=bool(keep_original_audio),
        orig_audio_volume=float(orig_audio_volume),
    )

    out_info = probe_video(str(out_file))
    return {
        "status": "ok",
        "output_path": str(out_file.resolve()),
        "resolution": f"{out_info.width}x{out_info.height}",
        "duration_sec": round(out_info.duration, 2),
        "encoder": detect_best_h264_encoder("auto"),
        "mode": mode,
        "bpm": round(music_analysis.bpm, 1) if music_analysis else None,
        "clips_count": len(plan.clips),
        "clips": [
            {
                "id": c.clip_id,
                "video": Path(c.video_path).name,
                "start": round(c.start, 2),
                "end": round(c.end, 2),
                "phase": c.phase,
                "score": round(c.score, 2),
            }
            for c in plan.clips
        ],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
