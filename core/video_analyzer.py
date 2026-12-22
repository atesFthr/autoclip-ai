"""Video analyzer: multi-video & source-range proxy analysis, motion, vectors, audio & caching."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import soundfile as sf

from config import (
    ANALYSIS_SAMPLE_FPS,
    ANALYSIS_WIDTH,
    DEFAULT_SCORE_WEIGHTS,
    MAX_BRIGHTNESS,
    MIN_BRIGHTNESS,
    MIN_SHARPNESS_LAPLACIAN,
    SCENE_CUT_THRESHOLD,
)
from core.media_utils import VideoInfo, extract_audio_wav, make_cache_key, probe_video
from core.speech_guard import detect_speech_pauses
from core.vector_engine import VectorEngine


@dataclass
class AnalyzedVideo:
    info: VideoInfo
    ranges: List[Tuple[float, float]]
    timestamps: np.ndarray        # [N] seconds in original video
    motion_scores: np.ndarray     # [N] 0..1
    audio_scores: np.ndarray      # [N] 0..1
    semantic_scores: np.ndarray   # [N] 0..1
    novelty_scores: np.ndarray    # [N] 0..1
    quality_mask: np.ndarray      # [N] bool (True = clean frame, False = blurry/dark/trash)
    combined_scores: np.ndarray   # [N] 0..1 final fused interestingness
    scene_cuts: np.ndarray        # [K] timestamps of scene boundaries
    embeddings: np.ndarray        # [N, D] L2-normalized vectors
    speech_pauses: List[float]    # timestamps of safe pauses for VAD snapping
    vector_backend: str = "perceptual"


def normalize_ranges(
    duration: float,
    ranges: Optional[List[Tuple[float, float]]] = None,
) -> List[Tuple[float, float]]:
    """Sanitize, clamp, sort, and merge overlapping source ranges."""
    if duration <= 0:
        return []
    if not ranges:
        return [(0.0, duration)]

    cleaned = []
    for s, e in ranges:
        s_c = max(0.0, min(float(s), duration))
        e_c = max(0.0, min(float(e), duration))
        if e_c - s_c >= 0.5:
            cleaned.append((s_c, e_c))

    if not cleaned:
        return [(0.0, duration)]

    cleaned.sort(key=lambda x: x[0])
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 0.25:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def analyze_video(
    video_path: str,
    ranges: Optional[List[Tuple[float, float]]] = None,
    vector_engine: Optional[VectorEngine] = None,
    use_cache: bool = True,
    sample_fps: float = ANALYSIS_SAMPLE_FPS,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> AnalyzedVideo:
    """Analyze a video strictly inside selected source ranges and cache results to .npz."""
    info = probe_video(video_path)
    norm_ranges = normalize_ranges(info.duration, ranges)

    if vector_engine is None:
        vector_engine = VectorEngine(use_openclip=True)

    cache_path = make_cache_key(
        video_path,
        norm_ranges,
        extra=f"fps={sample_fps}|vec={vector_engine.backend}|v1",
    )

    if use_cache and cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            if progress_cb:
                progress_cb(1.0, f"Загружен кэш анализа: {Path(video_path).name}")
            return AnalyzedVideo(
                info=info,
                ranges=norm_ranges,
                timestamps=data["timestamps"],
                motion_scores=data["motion_scores"],
                audio_scores=data["audio_scores"],
                semantic_scores=data["semantic_scores"],
                novelty_scores=data["novelty_scores"],
                quality_mask=data["quality_mask"],
                combined_scores=data["combined_scores"],
                scene_cuts=data["scene_cuts"],
                embeddings=data["embeddings"],
                speech_pauses=data["speech_pauses"].tolist(),
                vector_backend=vector_engine.backend,
            )
        except Exception:
            pass

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видео: {video_path}")

    timestamps_list: List[float] = []
    frames_bgr: List[np.ndarray] = []
    motion_raw: List[float] = []
    quality_list: List[bool] = []
    scene_cuts: List[float] = []

    step_sec = 1.0 / max(0.5, sample_fps)
    total_range_sec = sum(e - s for s, e in norm_ranges)
    processed_sec = 0.0

    for r_idx, (r_start, r_end) in enumerate(norm_ranges):
        prev_gray: Optional[np.ndarray] = None
        prev_hist: Optional[np.ndarray] = None
        t = r_start
        scene_cuts.append(r_start)

        while t < r_end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            h, w = frame.shape[:2]
            scale = ANALYSIS_WIDTH / float(max(w, 1))
            small = cv2.resize(
                frame,
                (ANALYSIS_WIDTH, max(16, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            # Quality check: blur & black/overexposed frame filter
            brightness = float(gray.mean())
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            is_clean = (
                MIN_BRIGHTNESS <= brightness <= MAX_BRIGHTNESS
                and sharpness >= MIN_SHARPNESS_LAPLACIAN
            )

            # Motion via dense optical flow / frame diff
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                diff_score = float(diff.mean()) / 255.0
                # Check scene cut via histogram correlation
                hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
                cv2.normalize(hist, hist)
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                if 1.0 - corr > SCENE_CUT_THRESHOLD:
                    scene_cuts.append(t)
                    # Don't mistake a hard scene cut for pure camera motion
                    diff_score *= 0.35
                motion_raw.append(diff_score)
                prev_hist = hist
            else:
                motion_raw.append(0.0)
                hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
                cv2.normalize(hist, hist)
                prev_hist = hist

            prev_gray = gray
            timestamps_list.append(t)
            frames_bgr.append(small)
            quality_list.append(is_clean)

            t += step_sec
            processed_sec += step_sec
            if progress_cb and total_range_sec > 0 and len(timestamps_list) % 20 == 0:
                progress_cb(
                    min(0.6, 0.6 * processed_sec / total_range_sec),
                    f"Анализ кадров ({Path(video_path).name}, диапазон {r_idx + 1}/{len(norm_ranges)})",
                )

        scene_cuts.append(r_end)

    cap.release()

    timestamps = np.asarray(timestamps_list, dtype=np.float32)
    quality_mask = np.asarray(quality_list, dtype=bool)
    motion_scores = _normalize_01(np.asarray(motion_raw, dtype=np.float32))

    # Vector embeddings & semantic/novelty scores
    if progress_cb:
        progress_cb(0.65, f"Векторный анализ ({vector_engine.backend})...")
    embeddings, semantic_scores = vector_engine.encode_frames(frames_bgr)
    novelty_scores = vector_engine.compute_novelty(embeddings)

    # Audio energy & Speech Guard (VAD)
    if progress_cb:
        progress_cb(0.85, "Анализ звука и пауз речи (VAD)...")
    audio_scores, speech_pauses = _analyze_video_audio(video_path, timestamps, norm_ranges)

    # Fuse all signals into final interestingness score (0..1)
    w = DEFAULT_SCORE_WEIGHTS
    combined = (
        w["motion"] * motion_scores
        + w["audio"] * audio_scores
        + w["semantic"] * semantic_scores
        + w["novelty"] * novelty_scores
    ).astype(np.float32)

    # Penalize blurry/black frames softly so they never win peak selection
    if len(combined) > 0:
        combined = np.where(quality_mask, combined, combined * 0.25)
        combined = _normalize_01(combined)

    scene_cuts_arr = np.unique(np.asarray(scene_cuts, dtype=np.float32))

    if use_cache and len(timestamps) > 0:
        try:
            np.savez_compressed(
                cache_path,
                timestamps=timestamps,
                motion_scores=motion_scores,
                audio_scores=audio_scores,
                semantic_scores=semantic_scores,
                novelty_scores=novelty_scores,
                quality_mask=quality_mask,
                combined_scores=combined,
                scene_cuts=scene_cuts_arr,
                embeddings=embeddings,
                speech_pauses=np.asarray(speech_pauses, dtype=np.float32),
            )
        except Exception:
            pass

    if progress_cb:
        progress_cb(1.0, f"Готово: {Path(video_path).name}")

    return AnalyzedVideo(
        info=info,
        ranges=norm_ranges,
        timestamps=timestamps,
        motion_scores=motion_scores,
        audio_scores=audio_scores,
        semantic_scores=semantic_scores,
        novelty_scores=novelty_scores,
        quality_mask=quality_mask,
        combined_scores=combined,
        scene_cuts=scene_cuts_arr,
        embeddings=embeddings,
        speech_pauses=speech_pauses,
        vector_backend=vector_engine.backend,
    )


def _analyze_video_audio(
    video_path: str,
    timestamps: np.ndarray,
    ranges: List[Tuple[float, float]],
) -> Tuple[np.ndarray, List[float]]:
    n = len(timestamps)
    if n == 0:
        return np.zeros((0,), dtype=np.float32), []

    audio_scores = np.full((n,), 0.5, dtype=np.float32)
    all_pauses: List[float] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, (r_start, r_end) in enumerate(ranges):
            wav_path = Path(tmpdir) / f"seg_{idx}.wav"
            ok = extract_audio_wav(video_path, wav_path, sr=16000, start_sec=r_start, end_sec=r_end)
            if not ok:
                continue

            # Speech pauses (offset by r_start)
            pauses = detect_speech_pauses(wav_path)
            all_pauses.extend(r_start + p for p in pauses)

            try:
                y, sr = sf.read(str(wav_path), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                win = int(sr * 0.5)
                in_range = np.where((timestamps >= r_start) & (timestamps <= r_end))[0]
                for ti in in_range:
                    center = int((timestamps[ti] - r_start) * sr)
                    lo = max(0, center - win // 2)
                    hi = min(len(y), center + win // 2)
                    if hi > lo:
                        audio_scores[ti] = float(np.sqrt(np.mean(y[lo:hi] ** 2) + 1e-10))
            except Exception:
                continue

    return _normalize_01(audio_scores), sorted(all_pauses)


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr.astype(np.float32)
    lo = float(np.percentile(arr, 5))
    hi = float(np.percentile(arr, 95))
    if hi - lo < 1e-6:
        return np.full_like(arr, 0.5, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
