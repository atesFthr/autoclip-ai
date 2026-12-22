"""Smart 9:16 subject-tracking crop and blur-background framing (0 API tokens)."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


_FACE_CASCADE = None
_FACE_CASCADE_CHECKED = False


def _get_face_cascade():
    global _FACE_CASCADE, _FACE_CASCADE_CHECKED
    if not _FACE_CASCADE_CHECKED:
        _FACE_CASCADE_CHECKED = True
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                clf = cv2.CascadeClassifier(cascade_path)
                if not clf.empty():
                    _FACE_CASCADE = clf
            except Exception:
                _FACE_CASCADE = None
    return _FACE_CASCADE


def estimate_subject_center_x(
    video_path: str,
    start_sec: float,
    end_sec: float,
    src_w: int,
    src_h: int,
) -> float:
    """Estimate normalized horizontal center (0.0..1.0) of face, motion, or visual saliency."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.5

    sample_times = np.linspace(start_sec, max(start_sec, end_sec - 0.1), num=5)
    face_cascade = _get_face_cascade()

    face_xs = []
    motion_xs = []
    saliency_xs = []
    prev_gray = None

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        small_w = 320
        scale = small_w / float(max(1, frame.shape[1]))
        small_h = max(16, int(frame.shape[0] * scale))
        small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # 1) Face detection (if available in this OpenCV build)
        if face_cascade is not None:
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(24, 24))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_xs.append((fx + fw * 0.5) / float(small_w))

        # 2) Motion center of mass
        if prev_gray is not None:
            diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
            col_energy = diff.sum(axis=0)
            total = float(col_energy.sum())
            if total > 500.0:
                xs = np.arange(small_w, dtype=np.float32)
                motion_xs.append(float((xs * col_energy).sum() / total) / float(small_w))

        # 3) Edge/saliency center of mass fallback (works for static subjects too)
        edges = cv2.Canny(gray, 60, 160).astype(np.float32)
        col_edges = edges.sum(axis=0)
        e_total = float(col_edges.sum())
        if e_total > 100.0:
            xs = np.arange(small_w, dtype=np.float32)
            saliency_xs.append(float((xs * col_edges).sum() / e_total) / float(small_w))

        prev_gray = gray

    cap.release()

    if face_xs:
        return float(np.clip(np.median(face_xs), 0.15, 0.85))
    if motion_xs:
        return float(np.clip(np.median(motion_xs), 0.15, 0.85))
    if saliency_xs:
        return float(np.clip(np.median(saliency_xs), 0.2, 0.8))
    return 0.5


def build_crop_filter(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    crop_mode: str = "smart_track",
    center_x_norm: float = 0.5,
) -> str:
    """Build FFmpeg video filter graph for 9:16 smart crop, 9:16 blur-bg, or 16:9 fit."""
    src_ar = src_w / float(max(1, src_h))
    dst_ar = dst_w / float(max(1, dst_h))

    if abs(src_ar - dst_ar) < 0.05:
        return f"scale={dst_w}:{dst_h}:flags=lanczos,setsar=1"

    if crop_mode == "blur_bg":
        # Wide video centered over a blurred full-frame background (no content lost)
        return (
            f"split[bg][fg];"
            f"[bg]scale={dst_w}:{dst_h}:force_original_aspect_ratio=increase,"
            f"crop={dst_w}:{dst_h},boxblur=25:5[bgb];"
            f"[fg]scale={dst_w}:{dst_h}:force_original_aspect_ratio=decrease[fgb];"
            f"[bgb][fgb]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )

    # Smart subject-centered crop
    if src_ar > dst_ar:
        # Source is wider (e.g. 16:9 -> 9:16): crop horizontally around center_x_norm
        crop_h = src_h
        crop_w = int(round(src_h * dst_ar))
        crop_w = min(src_w, max(16, crop_w - (crop_w % 2)))
        cx = int(round(center_x_norm * src_w))
        x = max(0, min(src_w - crop_w, cx - crop_w // 2))
        return f"crop={crop_w}:{crop_h}:{x}:0,scale={dst_w}:{dst_h}:flags=lanczos,setsar=1"
    else:
        # Source is taller (e.g. 9:16 -> 16:9): crop vertically around center
        crop_w = src_w
        crop_h = int(round(src_w / dst_ar))
        crop_h = min(src_h, max(16, crop_h - (crop_h % 2)))
        y = max(0, (src_h - crop_h) // 2)
        return f"crop={crop_w}:{crop_h}:0:{y},scale={dst_w}:{dst_h}:flags=lanczos,setsar=1"
