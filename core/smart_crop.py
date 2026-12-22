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
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
) -> str:
    """Build FFmpeg video filter graph matching the CapCut-style zoom/pan preview."""
    zoom = max(0.5, min(2.5, float(zoom)))
    pan_x = max(-1.0, min(1.0, float(pan_x)))
    pan_y = max(-1.0, min(1.0, float(pan_y)))

    src_ar = src_w / float(max(1, src_h))
    dst_ar = dst_w / float(max(1, dst_h))

    if crop_mode == "letterbox":
        # Proportional fit on clean black canvas (top/bottom black bars) controlled by scalar zoom!
        fg_w = max(16, int(round(dst_w * zoom)))
        fg_h = max(16, int(round(dst_h * zoom)))
        fg_w -= fg_w % 2
        fg_h -= fg_h % 2
        off_x = int(round(pan_x * dst_w * 0.35))
        off_y = int(round(pan_y * dst_h * 0.35))
        return (
            f"split[bg][fg];"
            f"[bg]scale={dst_w}:{dst_h},drawbox=x=0:y=0:w=iw:h=ih:color=black@1:t=fill[bgb];"
            f"[fg]scale={fg_w}:{fg_h}:force_original_aspect_ratio=decrease:flags=lanczos[fgb];"
            f"[bgb][fgb]overlay=(W-w)/2+{off_x}:(H-h)/2+{off_y}:shortest=1,setsar=1"
        )

    if crop_mode == "blur_bg":
        fg_w = max(16, int(round(dst_w * zoom)))
        fg_h = max(16, int(round(dst_h * zoom)))
        fg_w -= fg_w % 2
        fg_h -= fg_h % 2
        off_x = int(round(pan_x * dst_w * 0.35))
        off_y = int(round(pan_y * dst_h * 0.35))
        return (
            f"split[bg][fg];"
            f"[bg]scale={dst_w}:{dst_h}:force_original_aspect_ratio=increase,"
            f"crop={dst_w}:{dst_h},boxblur=25:5[bgb];"
            f"[fg]scale={fg_w}:{fg_h}:force_original_aspect_ratio=decrease[fgb];"
            f"[bgb][fgb]overlay=(W-w)/2+{off_x}:(H-h)/2+{off_y},setsar=1"
        )

    # Smart/manual subject crop with CapCut-style Zoom (>=1.0) and Pan X/Y
    eff_zoom = max(1.0, zoom)
    if src_ar > dst_ar:
        base_h = src_h
        base_w = int(round(src_h * dst_ar))
    else:
        base_w = src_w
        base_h = int(round(src_w / dst_ar))

    crop_w = int(round(base_w / eff_zoom))
    crop_h = int(round(base_h / eff_zoom))
    crop_w = min(src_w, max(16, crop_w - (crop_w % 2)))
    crop_h = min(src_h, max(16, crop_h - (crop_h % 2)))

    max_x = max(0, src_w - crop_w)
    max_y = max(0, src_h - crop_h)

    # Combine auto center_x_norm with user's manual pan_x (-1..+1)
    if abs(pan_x) > 1e-3:
        x = int(round((pan_x + 1.0) * 0.5 * max_x))
    else:
        cx = int(round(center_x_norm * src_w))
        x = max(0, min(max_x, cx - crop_w // 2))

    y = int(round((pan_y + 1.0) * 0.5 * max_y))
    x = max(0, min(max_x, x))
    y = max(0, min(max_y, y))

    if crop_w == src_w and crop_h == src_h and x == 0 and y == 0:
        return f"scale={dst_w}:{dst_h}:flags=lanczos,setsar=1"
    return f"crop={crop_w}:{crop_h}:{x}:{y},scale={dst_w}:{dst_h}:flags=lanczos,setsar=1"


def render_capcut_preview_frame(
    frame_rgb: np.ndarray,
    dst_w: int,
    dst_h: int,
    crop_mode: str = "smart_track",
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    show_guides: bool = True,
) -> np.ndarray:
    """Render a fast CapCut-style live preview image with exact crop/zoom/pan + safe-area guides."""
    if frame_rgb is None or frame_rgb.size == 0:
        return np.zeros((420, 236, 3), dtype=np.uint8)

    # Preview canvas sized cleanly for UI
    if dst_h > dst_w:
        pw, ph = 240, 426  # 9:16 phone frame
    else:
        pw, ph = 426, 240  # 16:9 widescreen frame

    src_h, src_w = frame_rgb.shape[:2]
    zoom = max(0.5, min(2.5, float(zoom)))
    pan_x = max(-1.0, min(1.0, float(pan_x)))
    pan_y = max(-1.0, min(1.0, float(pan_y)))

    if crop_mode in ("blur_bg", "letterbox"):
        if crop_mode == "letterbox":
            canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
        else:
            # Blurred cover background
            scale_bg = max(pw / float(src_w), ph / float(src_h))
            bg_w, bg_h = max(pw, int(src_w * scale_bg)), max(ph, int(src_h * scale_bg))
            bg = cv2.resize(frame_rgb, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
            bx = (bg_w - pw) // 2
            by = (bg_h - ph) // 2
            canvas = cv2.GaussianBlur(bg[by : by + ph, bx : bx + pw], (31, 31), 0)

        # Scaled foreground
        scale_fg = min(pw / float(src_w), ph / float(src_h)) * zoom
        fg_w = max(8, int(round(src_w * scale_fg)))
        fg_h = max(8, int(round(src_h * scale_fg)))
        fg = cv2.resize(frame_rgb, (fg_w, fg_h), interpolation=cv2.INTER_AREA)

        ox = (pw - fg_w) // 2 + int(round(pan_x * pw * 0.35))
        oy = (ph - fg_h) // 2 + int(round(pan_y * ph * 0.35))

        # Paste clipped region safely
        x1_dst, y1_dst = max(0, ox), max(0, oy)
        x2_dst, y2_dst = min(pw, ox + fg_w), min(ph, oy + fg_h)
        if x2_dst > x1_dst and y2_dst > y1_dst:
            x1_src, y1_src = x1_dst - ox, y1_dst - oy
            canvas[y1_dst:y2_dst, x1_dst:x2_dst] = fg[
                y1_src : y1_src + (y2_dst - y1_dst),
                x1_src : x1_src + (x2_dst - x1_dst),
            ]
    else:
        eff_zoom = max(1.0, zoom)
        src_ar = src_w / float(max(1, src_h))
        dst_ar = pw / float(max(1, ph))
        if src_ar > dst_ar:
            base_h = src_h
            base_w = int(round(src_h * dst_ar))
        else:
            base_w = src_w
            base_h = int(round(src_w / dst_ar))

        crop_w = min(src_w, max(16, int(round(base_w / eff_zoom))))
        crop_h = min(src_h, max(16, int(round(base_h / eff_zoom))))
        max_x = max(0, src_w - crop_w)
        max_y = max(0, src_h - crop_h)
        x = int(round((pan_x + 1.0) * 0.5 * max_x))
        y = int(round((pan_y + 1.0) * 0.5 * max_y))
        cropped = frame_rgb[y : y + crop_h, x : x + crop_w]
        canvas = cv2.resize(cropped, (pw, ph), interpolation=cv2.INTER_AREA)

    if show_guides:
        # Subtle CapCut-style rule-of-thirds & center crosshair + border
        overlay = canvas.copy()
        cv2.line(overlay, (pw // 3, 0), (pw // 3, ph), (255, 255, 255), 1)
        cv2.line(overlay, (2 * pw // 3, 0), (2 * pw // 3, ph), (255, 255, 255), 1)
        cv2.line(overlay, (0, ph // 3), (pw, ph // 3), (255, 255, 255), 1)
        cv2.line(overlay, (0, 2 * ph // 3), (pw, 2 * ph // 3), (255, 255, 255), 1)
        canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
        cv2.rectangle(canvas, (0, 0), (pw - 1, ph - 1), (59, 130, 246), 2)

    return canvas
