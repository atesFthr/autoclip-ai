"""Music analyzer: BPM, beat grid, energy curve (calm/buildup/drop), and playlist/loop builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf


@dataclass
class MusicSlot:
    start: float
    end: float
    energy: float   # 0..1 target dynamic intensity
    phase: str      # "calm" | "buildup" | "drop"

    @property
    def duration(self) -> float:
        return max(0.1, self.end - self.start)


@dataclass
class MusicAnalysis:
    audio_path: str
    duration: float
    bpm: float
    beats: np.ndarray          # timestamps of beats in seconds
    energy_times: np.ndarray   # timestamps for energy curve
    energy_curve: np.ndarray   # 0..1 smoothed energy
    slots: List[MusicSlot]


def prepare_music_track(
    music_paths: List[str],
    target_duration: float,
    out_wav_path: Path,
    crossfade_sec: float = 2.0,
    sr: int = 22050,
) -> Path:
    """Concatenate a playlist of music files or seamlessly loop a single track to target_duration."""
    if not music_paths:
        raise ValueError("Список музыкальных файлов пуст.")

    tracks: List[np.ndarray] = []
    for mp in music_paths:
        y, _ = librosa.load(mp, sr=sr, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y], axis=0)
        elif y.shape[0] > 2:
            y = y[:2]
        # Peak normalize each track so playlist volume is consistent
        peak = float(np.max(np.abs(y))) + 1e-6
        tracks.append((y / peak * 0.92).astype(np.float32))

    target_samples = int(max(1.0, target_duration) * sr)
    cf_samples = int(crossfade_sec * sr)

    combined = tracks[0]
    track_idx = 1

    while combined.shape[1] < target_samples:
        nxt = tracks[track_idx % len(tracks)]
        track_idx += 1
        actual_cf = min(cf_samples, combined.shape[1] // 4, nxt.shape[1] // 4)
        if actual_cf > 100:
            fade_out = np.linspace(1.0, 0.0, actual_cf, dtype=np.float32)[None, :]
            fade_in = np.linspace(0.0, 1.0, actual_cf, dtype=np.float32)[None, :]
            overlap = combined[:, -actual_cf:] * fade_out + nxt[:, :actual_cf] * fade_in
            combined = np.concatenate(
                [combined[:, :-actual_cf], overlap, nxt[:, actual_cf:]],
                axis=1,
            )
        else:
            combined = np.concatenate([combined, nxt], axis=1)

    combined = combined[:, :target_samples]

    # Apply smooth fade-in (1s) and fade-out (2s)
    fi = min(int(1.0 * sr), combined.shape[1] // 4)
    fo = min(int(2.0 * sr), combined.shape[1] // 3)
    if fi > 10:
        combined[:, :fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[None, :]
    if fo > 10:
        combined[:, -fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[None, :]

    sf.write(str(out_wav_path), combined.T, sr)
    return out_wav_path


def analyze_music(
    audio_path: str,
    min_slot_sec: float = 1.0,
    max_slot_sec: float = 4.0,
    target_duration: Optional[float] = None,
) -> MusicAnalysis:
    """Analyze beats, BPM, and dynamics curve, then generate beat-synced editing slots."""
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    duration = len(y) / float(sr)
    if target_duration is not None and target_duration > 0:
        duration = min(duration, target_duration)
        y = y[: int(duration * sr)]

    if len(y) < sr:
        return MusicAnalysis(
            audio_path=audio_path,
            duration=max(0.5, duration),
            bpm=120.0,
            beats=np.array([0.0, max(0.5, duration)], dtype=np.float32),
            energy_times=np.array([0.0, max(0.5, duration)], dtype=np.float32),
            energy_curve=np.array([0.5, 0.5], dtype=np.float32),
            slots=[MusicSlot(0.0, max(0.5, duration), 0.5, "buildup")],
        )

    # Separate percussive energy for cleaner drop/beat detection
    _, y_perc = librosa.effects.hpss(y)
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else 120.0
    if bpm < 50 or bpm > 220:
        bpm = 120.0

    beats = librosa.frames_to_time(beat_frames, sr=sr).astype(np.float32)
    if len(beats) < 2:
        beat_step = 60.0 / bpm
        beats = np.arange(0.0, duration, beat_step, dtype=np.float32)

    # Energy curve (RMS of full mix + percussive accent)
    hop_length = 512
    rms_full = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_perc = librosa.feature.rms(y=y_perc, hop_length=hop_length)[0]
    raw_energy = 0.65 * rms_full + 0.35 * rms_perc

    # Smooth over ~1.5 seconds so calm/drop phases are clean
    win_frames = max(3, int(1.5 * sr / hop_length))
    kernel = np.ones(win_frames, dtype=np.float32) / win_frames
    smooth_energy = np.convolve(raw_energy, kernel, mode="same")

    lo = float(np.percentile(smooth_energy, 5))
    hi = float(np.percentile(smooth_energy, 95))
    if hi - lo > 1e-6:
        energy_norm = np.clip((smooth_energy - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    else:
        energy_norm = np.full_like(smooth_energy, 0.5, dtype=np.float32)

    energy_times = librosa.frames_to_time(
        np.arange(len(energy_norm)), sr=sr, hop_length=hop_length
    ).astype(np.float32)

    slots = _build_beat_slots(
        beats=beats,
        duration=duration,
        energy_times=energy_times,
        energy_curve=energy_norm,
        min_slot_sec=min_slot_sec,
        max_slot_sec=max_slot_sec,
    )

    return MusicAnalysis(
        audio_path=audio_path,
        duration=duration,
        bpm=bpm,
        beats=beats,
        energy_times=energy_times,
        energy_curve=energy_norm,
        slots=slots,
    )


def _build_beat_slots(
    beats: np.ndarray,
    duration: float,
    energy_times: np.ndarray,
    energy_curve: np.ndarray,
    min_slot_sec: float,
    max_slot_sec: float,
) -> List[MusicSlot]:
    """Group beats into dynamic slots: calm -> longer cuts, drop -> rapid cuts on beat."""
    slots: List[MusicSlot] = []
    cur_t = 0.0
    beat_list = [float(b) for b in beats if 0.0 < b < duration] + [duration]

    idx = 0
    while cur_t < duration - 0.15:
        # Look up local energy around cur_t
        local_e = float(np.interp(cur_t, energy_times, energy_curve))
        if local_e < 0.35:
            phase = "calm"
            desired = max_slot_sec
        elif local_e < 0.70:
            phase = "buildup"
            desired = 0.5 * (min_slot_sec + max_slot_sec)
        else:
            phase = "drop"
            desired = min_slot_sec

        target_end = min(duration, cur_t + desired)

        # Snap target_end to nearest beat >= cur_t + min_slot_sec * 0.7
        min_allowed = cur_t + max(0.4, min_slot_sec * 0.7)
        while idx < len(beat_list) - 1 and beat_list[idx] < min_allowed:
            idx += 1

        # Find beat closest to target_end
        best_b = target_end
        best_diff = 1e9
        scan = idx
        while scan < len(beat_list) and beat_list[scan] <= min(duration, target_end + 1.5):
            diff = abs(beat_list[scan] - target_end)
            if diff < best_diff and beat_list[scan] >= min_allowed:
                best_diff = diff
                best_b = beat_list[scan]
            scan += 1

        if duration - best_b < max(0.5, min_slot_sec * 0.6):
            best_b = duration

        seg_mask = (energy_times >= cur_t) & (energy_times <= best_b)
        seg_e = float(energy_curve[seg_mask].mean()) if np.any(seg_mask) else local_e
        if seg_e < 0.35:
            phase = "calm"
        elif seg_e < 0.70:
            phase = "buildup"
        else:
            phase = "drop"

        slots.append(MusicSlot(start=cur_t, end=best_b, energy=seg_e, phase=phase))
        cur_t = best_b

    return slots
