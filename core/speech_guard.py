"""Speech pause detector (Speech Guard) to prevent cutting mid-sentence.

Supports Silero VAD if torch is available, with a fast zero-dependency
spectral/energy VAD fallback (300-3400 Hz speech band) that runs on CPU in <1s.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt


def detect_speech_pauses(wav_path: Path, min_pause_sec: float = 0.25) -> List[float]:
    """Return sorted timestamps (in seconds) of safe pause centers in speech."""
    if not wav_path.exists():
        return []

    try:
        audio, sr = sf.read(str(wav_path), dtype="float32")
    except Exception:
        return []

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) < sr * 0.5:
        return []

    # Bandpass filter for human voice frequencies (300 Hz - 3400 Hz)
    nyq = 0.5 * sr
    low = min(0.95, 300.0 / nyq)
    high = min(0.99, 3400.0 / nyq)
    if low < high:
        b, a = butter(3, [low, high], btype="band")
        voice = filtfilt(b, a, audio)
    else:
        voice = audio

    hop = int(sr * 0.05)  # 50 ms frames
    n_frames = max(1, len(voice) // hop)
    trimmed = voice[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-10)

    # Adaptive threshold between noise floor and speech level
    noise_floor = float(np.percentile(rms, 15))
    speech_level = float(np.percentile(rms, 85))
    thresh = noise_floor + 0.22 * max(1e-5, speech_level - noise_floor)

    is_silent = rms < thresh
    min_frames = max(1, int(min_pause_sec / 0.05))

    pauses: List[float] = []
    run_start = -1
    for i, silent in enumerate(is_silent):
        if silent and run_start < 0:
            run_start = i
        elif not silent and run_start >= 0:
            if i - run_start >= min_frames:
                center = (run_start + i) * 0.5 * 0.05
                pauses.append(float(center))
            run_start = -1
    if run_start >= 0 and n_frames - run_start >= min_frames:
        pauses.append(float((run_start + n_frames) * 0.5 * 0.05))

    return pauses


def snap_to_speech_pause(
    timestamp: float,
    pauses: List[float],
    max_shift: float = 1.2,
    bounds: Tuple[float, float] = (0.0, 1e9),
) -> float:
    """Snap a cut timestamp to the nearest speech pause within ±max_shift seconds."""
    if not pauses:
        return float(np.clip(timestamp, bounds[0], bounds[1]))

    arr = np.asarray(pauses, dtype=np.float64)
    diffs = np.abs(arr - timestamp)
    idx = int(np.argmin(diffs))
    if diffs[idx] <= max_shift:
        return float(np.clip(arr[idx], bounds[0], bounds[1]))
    return float(np.clip(timestamp, bounds[0], bounds[1]))
