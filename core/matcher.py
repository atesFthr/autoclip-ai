"""Smart montage matcher: Remix (beat-synced), Peak Highlight, and Smart Digest (5-15 min)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import DEDUP_COSINE_THRESHOLD, FORMAT_PRESETS, VAD_SNAP_WINDOW_SEC, FormatPreset
from core.music_analyzer import MusicAnalysis, MusicSlot
from core.speech_guard import snap_to_speech_pause
from core.vector_engine import VectorEngine
from core.video_analyzer import AnalyzedVideo


@dataclass
class ClipDecision:
    clip_id: int
    video_path: str
    start: float
    end: float
    score: float
    motion: float
    target_energy: float
    phase: str  # "calm" | "buildup" | "drop" | "highlight" | "digest"
    embedding: np.ndarray
    enabled: bool = True

    @property
    def duration(self) -> float:
        return max(0.1, self.end - self.start)


@dataclass
class EditPlan:
    mode: str
    format_name: str
    clips: List[ClipDecision]
    music_path: Optional[str] = None
    bpm: Optional[float] = None
    notes: str = ""

    @property
    def total_duration(self) -> float:
        return sum(c.duration for c in self.clips if c.enabled)


def split_plan_into_batches(plan: EditPlan, max_batch_sec: float = 58.0) -> List[EditPlan]:
    """Group enabled clips sequentially into multiple EditPlans, each <= max_batch_sec."""
    enabled = [c for c in plan.clips if c.enabled]
    if not enabled:
        return []

    limit = max(5.0, float(max_batch_sec))
    batches: List[EditPlan] = []
    current_clips: List[ClipDecision] = []
    current_dur = 0.0

    for clip in enabled:
        if current_clips and (current_dur + clip.duration) > limit:
            batches.append(
                EditPlan(
                    mode=plan.mode,
                    format_name=plan.format_name,
                    clips=current_clips,
                    music_path=plan.music_path,
                    bpm=plan.bpm,
                    notes=f"Ролик #{len(batches) + 1} ({len(current_clips)} сцен, ~{current_dur:.1f}с)",
                )
            )
            current_clips = []
            current_dur = 0.0
        current_clips.append(clip)
        current_dur += clip.duration

    if current_clips:
        batches.append(
            EditPlan(
                mode=plan.mode,
                format_name=plan.format_name,
                clips=current_clips,
                music_path=plan.music_path,
                bpm=plan.bpm,
                notes=f"Ролик #{len(batches) + 1} ({len(current_clips)} сцен, ~{current_dur:.1f}с)",
            )
        )
    return batches


@dataclass
class _CandidateSegment:
    video_path: str
    start: float
    end: float
    peak_t: float
    score: float
    motion: float
    embedding: np.ndarray
    range_bounds: Tuple[float, float]
    speech_pauses: List[float]


def build_edit_plan(
    analyzed_videos: List[AnalyzedVideo],
    mode: str,
    format_key: str,
    target_duration: float,
    music: Optional[MusicAnalysis] = None,
    use_speech_guard: bool = True,
    dedup_threshold: float = DEDUP_COSINE_THRESHOLD,
    scene_min_sec: float = 40.0,
    scene_max_sec: float = 90.0,
) -> EditPlan:
    """Create an EditPlan across 1..N analyzed videos using the chosen montage mode."""
    preset = FORMAT_PRESETS.get(format_key, FORMAT_PRESETS["Shorts / Reels (9:16)"])
    target_duration = max(3.0, float(target_duration))

    if not analyzed_videos:
        raise ValueError("Нет проанализированных видео.")

    if mode == "🎬 Цельные сцены (без дробления, авто-кол-во)":
        clips = _match_whole_scenes(
            analyzed_videos=analyzed_videos,
            scene_min_sec=float(scene_min_sec),
            scene_max_sec=float(scene_max_sec),
            use_speech_guard=use_speech_guard and music is None,
            dedup_threshold=dedup_threshold,
        )
    elif mode == "Один лучший отрезок (Peak Highlight)":
        clips = _match_peak_highlight(
            analyzed_videos=analyzed_videos,
            preset=preset,
            target_duration=target_duration,
            use_speech_guard=use_speech_guard and music is None,
        )
    elif mode == "Сюжетная выжимка (Smart Digest)":
        clips = _match_smart_digest(
            analyzed_videos=analyzed_videos,
            preset=preset,
            target_duration=target_duration,
            use_speech_guard=use_speech_guard and music is None,
            dedup_threshold=dedup_threshold,
        )
    else:
        # Default: "Пересортица / Клип (Remix)"
        clips = _match_remix(
            analyzed_videos=analyzed_videos,
            preset=preset,
            target_duration=target_duration,
            music=music,
            use_speech_guard=use_speech_guard and music is None,
            dedup_threshold=dedup_threshold,
        )

    return EditPlan(
        mode=mode,
        format_name=format_key,
        clips=clips,
        music_path=music.audio_path if music else None,
        bpm=music.bpm if music else None,
        notes=f"Выбрано {len(clips)} сцен, итого ~{sum(c.duration for c in clips):.1f}с",
    )


def compute_proportional_scene_count(total_analyzed_seconds: float, minutes_per_scene: float = 3.5) -> int:
    """Compute proportional number of whole scenes: ~12m -> 3-4, ~24m -> 7, ~2h -> 34."""
    mins = max(0.1, float(total_analyzed_seconds) / 60.0)
    return max(1, int(round(mins / max(1.0, float(minutes_per_scene)))))


def _match_whole_scenes(
    analyzed_videos: List[AnalyzedVideo],
    scene_min_sec: float = 40.0,
    scene_max_sec: float = 90.0,
    use_speech_guard: bool = True,
    dedup_threshold: float = DEDUP_COSINE_THRESHOLD,
) -> List[ClipDecision]:
    """Detect proportional number of whole dynamic 'event islands' (no 1-second chopping!).

    Uses wide smoothing (~10s) on combined vector+motion+audio scores so natural action/story
    scenes stay intact, expands each peak to its natural start/end within [scene_min_sec, scene_max_sec],
    and snaps boundaries to scene cuts and speech pauses.
    """
    s_min = max(5.0, float(scene_min_sec))
    s_max = max(s_min + 2.0, float(scene_max_sec))
    target_mid = 0.5 * (s_min + s_max)

    total_sec = sum(max(0.0, e - s) for av in analyzed_videos for s, e in av.ranges)
    desired_count = compute_proportional_scene_count(total_sec, minutes_per_scene=3.5)

    # Collect smoothed peak islands across all videos & ranges
    islands: List[Tuple[float, AnalyzedVideo, Tuple[float, float], float, float, float, np.ndarray]] = []
    # tuple: (island_score, av, range_bounds, start, end, motion_mean, emb)

    for av in analyzed_videos:
        if len(av.timestamps) < 2:
            continue
        ts = av.timestamps
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.5
        dt = max(0.1, dt)

        # Wide smoothing (~10s window) so brief pauses inside a fight/dialogue don't fragment the scene
        win_pts = max(3, int(round(10.0 / dt)))
        kernel = np.ones(win_pts, dtype=np.float32) / float(win_pts)
        smooth = np.convolve(av.combined_scores, kernel, mode="same")

        for r_start, r_end in av.ranges:
            r_len = r_end - r_start
            if r_len < 2.0:
                continue
            r_mask = (ts >= r_start) & (ts <= r_end)
            r_idxs = np.where(r_mask)[0]
            if len(r_idxs) == 0:
                continue

            # If the range itself is shorter than s_max, take it as one whole scene
            if r_len <= s_max:
                emb = av.embeddings[r_idxs].mean(axis=0).astype(np.float32)
                norm = float(np.linalg.norm(emb))
                if norm > 1e-6:
                    emb /= norm
                islands.append(
                    (
                        float(smooth[r_idxs].mean()),
                        av,
                        (r_start, r_end),
                        float(r_start),
                        float(r_end),
                        float(av.motion_scores[r_idxs].mean()),
                        emb,
                    )
                )
                continue

            # Slide a window of target_mid with stride ~s_min*0.5 to find candidate whole-scene humps
            stride_sec = max(4.0, s_min * 0.5)
            t = r_start
            while t + min(s_min, r_len) <= r_end + 0.1:
                w_end = min(r_end, t + target_mid)
                w_mask = (ts >= t) & (ts <= w_end)
                w_idxs = np.where(w_mask)[0]
                if len(w_idxs) > 0:
                    peak_idx = w_idxs[int(np.argmax(smooth[w_idxs]))]
                    peak_val = float(smooth[peak_idx])
                    mean_val = float(smooth[w_idxs].mean())

                    # Expand left/right from peak while curve stays above 60% of peak, clamped to [s_min, s_max]
                    thresh = peak_val * 0.62
                    lo_i = peak_idx
                    hi_i = peak_idx
                    while lo_i > r_idxs[0] and smooth[lo_i - 1] >= thresh and (ts[hi_i] - ts[lo_i - 1]) < s_max:
                        lo_i -= 1
                    while hi_i < r_idxs[-1] and smooth[hi_i + 1] >= thresh and (ts[hi_i + 1] - ts[lo_i]) < s_max:
                        hi_i += 1

                    sc_start = float(ts[lo_i])
                    sc_end = float(ts[hi_i])

                    # Ensure at least s_min duration (balanced pre-roll & post-roll around peak)
                    if sc_end - sc_start < s_min:
                        need = s_min - (sc_end - sc_start)
                        sc_start = max(r_start, sc_start - need * 0.45)
                        sc_end = min(r_end, sc_start + s_min)
                        sc_start = max(r_start, sc_end - s_min)

                    # Snap gently to nearest scene cut (±2.0s) so clips start/end cleanly on shot boundaries
                    if len(av.scene_cuts) > 0:
                        sc_start = _snap_to_nearest(sc_start, av.scene_cuts, 2.0, (r_start, sc_end - s_min * 0.8))
                        sc_end = _snap_to_nearest(sc_end, av.scene_cuts, 2.0, (sc_start + s_min * 0.8, min(r_end, sc_start + s_max)))

                    if use_speech_guard and av.speech_pauses:
                        sc_start = snap_to_speech_pause(sc_start, av.speech_pauses, VAD_SNAP_WINDOW_SEC, (r_start, sc_end - s_min * 0.7))
                        sc_end = snap_to_speech_pause(sc_end, av.speech_pauses, VAD_SNAP_WINDOW_SEC, (sc_start + s_min * 0.7, min(r_end, sc_start + s_max)))

                    seg_idxs = np.where((ts >= sc_start) & (ts <= sc_end))[0]
                    if len(seg_idxs) > 0:
                        emb = av.embeddings[seg_idxs].mean(axis=0).astype(np.float32)
                        norm = float(np.linalg.norm(emb))
                        if norm > 1e-6:
                            emb /= norm
                        score = 0.55 * mean_val + 0.45 * peak_val
                        islands.append(
                            (
                                score,
                                av,
                                (r_start, r_end),
                                sc_start,
                                sc_end,
                                float(av.motion_scores[seg_idxs].mean()),
                                emb,
                            )
                        )
                t += stride_sec

    if not islands:
        return []

    # Sort best islands first and greedily pick desired_count well-spaced, non-duplicate whole scenes
    islands.sort(key=lambda x: x[0], reverse=True)
    # Minimum gap between chosen scenes so they cover different parts of a long episode/movie
    min_gap = max(10.0, min(60.0, total_sec / max(2.0, desired_count * 2.5)))

    chosen = []
    used_intervals: Dict[str, List[Tuple[float, float]]] = {}
    selected_embs: List[np.ndarray] = []

    for gap_scale, dedup_t in ((1.0, dedup_threshold), (0.25, 0.96), (0.05, 1.01)):
        for sc, av, r_bounds, s, e, mot, emb in islands:
            if len(chosen) >= desired_count:
                break
            if _overlaps_used(used_intervals, av.info.path, s, e, margin=min_gap * gap_scale):
                continue
            if dedup_t <= 1.0 and _is_vector_duplicate(emb, selected_embs, dedup_t):
                continue
            chosen.append((av.info.path, s, e, sc, mot, emb))
            used_intervals.setdefault(av.info.path, []).append((s, e))
            selected_embs.append(emb)
        if len(chosen) >= desired_count:
            break

    # Sort chronologically so episodes flow naturally
    video_order = {av.info.path: i for i, av in enumerate(analyzed_videos)}
    chosen.sort(key=lambda x: (video_order.get(x[0], 0), x[1]))

    return [
        ClipDecision(
            clip_id=idx + 1,
            video_path=vp,
            start=s,
            end=e,
            score=sc,
            motion=mot,
            target_energy=sc,
            phase="scene",
            embedding=emb,
        )
        for idx, (vp, s, e, sc, mot, emb) in enumerate(chosen)
    ]


def _snap_to_nearest(
    val: float,
    candidates: np.ndarray,
    max_shift: float,
    bounds: Tuple[float, float],
) -> float:
    if len(candidates) == 0:
        return float(np.clip(val, bounds[0], bounds[1]))
    diffs = np.abs(candidates - val)
    idx = int(np.argmin(diffs))
    if float(diffs[idx]) <= max_shift:
        return float(np.clip(float(candidates[idx]), bounds[0], bounds[1]))
    return float(np.clip(val, bounds[0], bounds[1]))


def _extract_candidates(
    analyzed_videos: List[AnalyzedVideo],
    window_sec: float,
    stride_sec: float,
) -> List[_CandidateSegment]:
    """Slice all selected ranges of all videos into scored candidate windows."""
    candidates: List[_CandidateSegment] = []

    for av in analyzed_videos:
        if len(av.timestamps) == 0:
            continue

        for r_start, r_end in av.ranges:
            r_len = r_end - r_start
            if r_len < 0.6:
                continue

            eff_win = min(window_sec, r_len)
            t = r_start
            while t + eff_win * 0.6 <= r_end:
                w_end = min(r_end, t + eff_win)
                mask = (av.timestamps >= t) & (av.timestamps <= w_end)
                idxs = np.where(mask)[0]
                if len(idxs) > 0:
                    scores = av.combined_scores[idxs]
                    motions = av.motion_scores[idxs]
                    peak_local = idxs[int(np.argmax(scores))]
                    emb = av.embeddings[idxs].mean(axis=0)
                    norm = float(np.linalg.norm(emb))
                    if norm > 1e-6:
                        emb = emb / norm

                    candidates.append(
                        _CandidateSegment(
                            video_path=av.info.path,
                            start=float(t),
                            end=float(w_end),
                            peak_t=float(av.timestamps[peak_local]),
                            score=float(scores.mean() * 0.6 + scores.max() * 0.4),
                            motion=float(motions.mean() * 0.5 + motions.max() * 0.5),
                            embedding=emb.astype(np.float32),
                            range_bounds=(r_start, r_end),
                            speech_pauses=av.speech_pauses,
                        )
                    )
                if w_end >= r_end:
                    break
                t += stride_sec

    return candidates


def _overlaps_used(
    used_intervals: Dict[str, List[Tuple[float, float]]],
    video_path: str,
    start: float,
    end: float,
    margin: float = 0.2,
) -> bool:
    for u_s, u_e in used_intervals.get(video_path, []):
        if start < u_e + margin and end > u_s - margin:
            return True
    return False


def _is_vector_duplicate(
    emb: np.ndarray,
    selected_embs: List[np.ndarray],
    threshold: float,
) -> bool:
    for prev in selected_embs:
        if VectorEngine.cosine_similarity(emb, prev) >= threshold:
            return True
    return False


def _match_peak_highlight(
    analyzed_videos: List[AnalyzedVideo],
    preset: FormatPreset,
    target_duration: float,
    use_speech_guard: bool,
) -> List[ClipDecision]:
    """Find the single best continuous dynamic/interesting segment across selected ranges."""
    best_clip: Optional[ClipDecision] = None
    best_score = -1.0

    for av in analyzed_videos:
        if len(av.timestamps) == 0:
            continue
        for r_start, r_end in av.ranges:
            r_len = r_end - r_start
            win = min(target_duration, r_len)
            if win < 0.8:
                continue

            step = max(0.5, win / 25.0)
            t = r_start
            while t + win <= r_end + 1e-3:
                w_end = min(r_end, t + win)
                mask = (av.timestamps >= t) & (av.timestamps <= w_end)
                idxs = np.where(mask)[0]
                if len(idxs) > 0:
                    sc = float(av.combined_scores[idxs].mean() * 0.7 + av.combined_scores[idxs].max() * 0.3)
                    if sc > best_score:
                        best_score = sc
                        s_final = t
                        e_final = w_end
                        if use_speech_guard and av.speech_pauses:
                            s_final = snap_to_speech_pause(
                                s_final, av.speech_pauses, VAD_SNAP_WINDOW_SEC, (r_start, r_end - 1.0)
                            )
                            e_final = snap_to_speech_pause(
                                e_final, av.speech_pauses, VAD_SNAP_WINDOW_SEC, (s_final + 1.0, r_end)
                            )
                        emb = av.embeddings[idxs].mean(axis=0).astype(np.float32)
                        best_clip = ClipDecision(
                            clip_id=1,
                            video_path=av.info.path,
                            start=float(s_final),
                            end=float(e_final),
                            score=sc,
                            motion=float(av.motion_scores[idxs].mean()),
                            target_energy=1.0,
                            phase="highlight",
                            embedding=emb,
                        )
                t += step

    return [best_clip] if best_clip else []


def _match_smart_digest(
    analyzed_videos: List[AnalyzedVideo],
    preset: FormatPreset,
    target_duration: float,
    use_speech_guard: bool,
    dedup_threshold: float,
) -> List[ClipDecision]:
    """Chronological highlight summary (ideal for 5-15 min videos) with dedup & VAD pause snapping."""
    avg_clip = 0.5 * (preset.min_clip_len + preset.max_clip_len)
    candidates = _extract_candidates(
        analyzed_videos,
        window_sec=avg_clip,
        stride_sec=max(1.0, avg_clip * 0.5),
    )
    if not candidates:
        return []

    # Sort by combined vector + motion + audio score descending
    candidates.sort(key=lambda c: c.score, reverse=True)

    chosen: List[_CandidateSegment] = []
    used_intervals: Dict[str, List[Tuple[float, float]]] = {}
    selected_embs: List[np.ndarray] = []
    acc_duration = 0.0

    # Two passes: strict deduplication first, then relaxed if we still need duration
    for thresh in (dedup_threshold, 0.96, 1.01):
        for cand in candidates:
            if acc_duration >= target_duration:
                break
            # Expand with pre-roll / post-roll around peak while respecting range bounds
            r_s, r_e = cand.range_bounds
            s = max(r_s, cand.peak_t - preset.pre_roll - avg_clip * 0.35)
            e = min(r_e, s + avg_clip + preset.post_roll * 0.5)
            if e - s < preset.min_clip_len * 0.6:
                s = max(r_s, e - preset.min_clip_len)

            if use_speech_guard and cand.speech_pauses:
                s = snap_to_speech_pause(s, cand.speech_pauses, VAD_SNAP_WINDOW_SEC, (r_s, e - 0.8))
                e = snap_to_speech_pause(e, cand.speech_pauses, VAD_SNAP_WINDOW_SEC, (s + 0.8, r_e))

            if _overlaps_used(used_intervals, cand.video_path, s, e, margin=0.4):
                continue
            if thresh <= 1.0 and _is_vector_duplicate(cand.embedding, selected_embs, thresh):
                continue

            # Trim last clip cleanly to target duration
            rem = target_duration - acc_duration
            if e - s > rem + 0.5 and rem >= preset.min_clip_len * 0.6:
                e = s + rem

            chosen.append(
                _CandidateSegment(
                    video_path=cand.video_path,
                    start=s,
                    end=e,
                    peak_t=cand.peak_t,
                    score=cand.score,
                    motion=cand.motion,
                    embedding=cand.embedding,
                    range_bounds=cand.range_bounds,
                    speech_pauses=cand.speech_pauses,
                )
            )
            used_intervals.setdefault(cand.video_path, []).append((s, e))
            selected_embs.append(cand.embedding)
            acc_duration += e - s

        if acc_duration >= target_duration * 0.92:
            break

    # Sort chronologically by (video order, start time)
    video_order = {av.info.path: i for i, av in enumerate(analyzed_videos)}
    chosen.sort(key=lambda c: (video_order.get(c.video_path, 0), c.start))

    return [
        ClipDecision(
            clip_id=idx + 1,
            video_path=c.video_path,
            start=c.start,
            end=c.end,
            score=c.score,
            motion=c.motion,
            target_energy=c.score,
            phase="digest",
            embedding=c.embedding,
        )
        for idx, c in enumerate(chosen)
    ]


def _match_remix(
    analyzed_videos: List[AnalyzedVideo],
    preset: FormatPreset,
    target_duration: float,
    music: Optional[MusicAnalysis],
    use_speech_guard: bool,
    dedup_threshold: float,
) -> List[ClipDecision]:
    """Beat-synced & energy-matched remix across 1..N videos."""
    if music and music.slots:
        slots = music.slots
    else:
        # Synthetic dynamic arc (calm intro -> rising buildup -> intense climax)
        slots = _make_synthetic_slots(target_duration, preset.min_clip_len, preset.max_clip_len)

    avg_slot = float(np.mean([s.duration for s in slots])) if slots else preset.min_clip_len
    candidates = _extract_candidates(
        analyzed_videos,
        window_sec=max(preset.min_clip_len, avg_slot),
        stride_sec=max(0.6, avg_slot * 0.45),
    )
    if not candidates:
        return []

    used_intervals: Dict[str, List[Tuple[float, float]]] = {}
    selected_embs: List[np.ndarray] = []
    decisions: List[ClipDecision] = []

    for slot_idx, slot in enumerate(slots):
        need_dur = slot.duration
        best_cand: Optional[_CandidateSegment] = None
        best_fit = -1e9
        best_bounds: Tuple[float, float] = (0.0, 0.0)

        for relax_pass in range(3):
            for cand in candidates:
                r_s, r_e = cand.range_bounds
                # Align clip peak near start/first third of drop slot (with pre-roll)
                pre = min(preset.pre_roll * 0.5, need_dur * 0.35)
                s = max(r_s, min(cand.peak_t - pre, r_e - need_dur))
                e = min(r_e, s + need_dur)
                if e - s < min(0.4, need_dur * 0.5):
                    continue

                if relax_pass == 0:
                    if _overlaps_used(used_intervals, cand.video_path, s, e, margin=0.25):
                        continue
                    if _is_vector_duplicate(cand.embedding, selected_embs, dedup_threshold):
                        continue
                elif relax_pass == 1:
                    if _overlaps_used(used_intervals, cand.video_path, s, e, margin=0.1):
                        continue

                # Energy matching: calm slots prefer calm-but-pretty shots; drop slots prefer peak action!
                energy_diff = abs(cand.motion - slot.energy)
                fit = (1.0 - energy_diff) * 0.55 + cand.score * 0.45
                if slot.phase == "drop":
                    fit += cand.motion * 0.20
                elif slot.phase == "calm":
                    fit += (1.0 - cand.motion) * 0.15

                if fit > best_fit:
                    best_fit = fit
                    best_cand = cand
                    best_bounds = (s, e)

            if best_cand is not None:
                break

        if best_cand is not None:
            s, e = best_bounds
            if use_speech_guard and best_cand.speech_pauses:
                r_s, r_e = best_cand.range_bounds
                s = snap_to_speech_pause(s, best_cand.speech_pauses, 0.6, (r_s, e - 0.5))
            used_intervals.setdefault(best_cand.video_path, []).append((s, e))
            selected_embs.append(best_cand.embedding)
            decisions.append(
                ClipDecision(
                    clip_id=slot_idx + 1,
                    video_path=best_cand.video_path,
                    start=float(s),
                    end=float(e),
                    score=best_cand.score,
                    motion=best_cand.motion,
                    target_energy=slot.energy,
                    phase=slot.phase,
                    embedding=best_cand.embedding,
                )
            )

    return decisions


def _make_synthetic_slots(
    target_duration: float,
    min_clip: float,
    max_clip: float,
) -> List[MusicSlot]:
    """Generate a cinematic calm -> buildup -> drop arc when no music is attached."""
    slots: List[MusicSlot] = []
    t = 0.0
    while t < target_duration - 0.2:
        progress = t / max(1.0, target_duration)
        if progress < 0.25:
            phase, energy, dur = "calm", 0.25, max_clip
        elif progress < 0.65:
            phase, energy, dur = "buildup", 0.55, 0.5 * (min_clip + max_clip)
        else:
            phase, energy, dur = "drop", 0.90, min_clip

        end = min(target_duration, t + dur)
        if target_duration - end < min_clip * 0.6:
            end = target_duration
        slots.append(MusicSlot(start=t, end=end, energy=energy, phase=phase))
        t = end
    return slots
