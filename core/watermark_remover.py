"""Watermark removal & masking (0 API tokens): static & jumping logos."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class WatermarkConfig:
    mode: str = "Выкл"  # "Выкл" | "FFmpeg delogo (быстро)" | "Лёгкий зум/кроп краёв" | "Мягкое размытие" | "Свой логотип поверх" | "Inpainting (Telea / прыгающий WM)"
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)  # [(x, y, w, h), ...]
    track_jumping: bool = False
    logo_path: Optional[str] = None
    zoom_percent: float = 10.0


def extract_boxes_from_editor(editor_value: object, frame_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
    """Extract (x, y, w, h) bounding boxes from Gradio ImageEditor painted mask."""
    if not isinstance(editor_value, dict):
        return []

    layers = editor_value.get("layers") or []
    bg = editor_value.get("background")
    h_target, w_target = frame_shape

    mask = np.zeros((h_target, w_target), dtype=np.uint8)
    found_any = False

    for layer in layers:
        if layer is None:
            continue
        arr = np.asarray(layer)
        if arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[:, :, 3]
            if alpha.max() > 10:
                if alpha.shape[:2] != (h_target, w_target):
                    alpha = cv2.resize(alpha, (w_target, h_target), interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(mask, (alpha > 10).astype(np.uint8) * 255)
                found_any = True
        elif arr.ndim >= 2:
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
            if gray.max() > 10:
                if gray.shape[:2] != (h_target, w_target):
                    gray = cv2.resize(gray, (w_target, h_target), interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(mask, (gray > 10).astype(np.uint8) * 255)
                found_any = True

    if not found_any:
        return []

    # Merge nearby brush strokes into clean boxes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    dilated = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= 6 and h >= 6:
            # Keep 2px safety margin inside frame for FFmpeg delogo
            x = max(1, min(w_target - 8, x))
            y = max(1, min(h_target - 8, y))
            w = max(4, min(w_target - x - 2, w))
            h = max(4, min(h_target - y - 2, h))
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def build_ffmpeg_wm_filters(
    wm: WatermarkConfig,
    src_w: int,
    src_h: int,
) -> List[str]:
    """Return FFmpeg video filter chain strings for fast watermark removal modes."""
    if not wm or wm.mode == "Выкл":
        return []

    if wm.mode == "Лёгкий зум/кроп краёв":
        pct = max(2.0, min(25.0, float(wm.zoom_percent))) / 100.0
        cw = int(src_w * (1.0 - pct))
        ch = int(src_h * (1.0 - pct))
        cw -= cw % 2
        ch -= ch % 2
        x = (src_w - cw) // 2
        y = (src_h - ch) // 2
        return [f"crop={cw}:{ch}:{x}:{y},scale={src_w}:{src_h}:flags=lanczos"]

    if not wm.boxes:
        return []

    if wm.mode == "FFmpeg delogo (быстро)":
        filters = []
        for x, y, w, h in wm.boxes:
            x_c = max(1, min(src_w - 6, x))
            y_c = max(1, min(src_h - 6, y))
            w_c = max(4, min(src_w - x_c - 2, w))
            h_c = max(4, min(src_h - y_c - 2, h))
            filters.append(f"delogo=x={x_c}:y={y_c}:w={w_c}:h={h_c}:show=0")
        return filters

    if wm.mode == "Мягкое размытие":
        # Blur each box via split/crop/boxblur/overlay
        parts = []
        for x, y, w, h in wm.boxes:
            x_c = max(0, min(src_w - 4, x))
            y_c = max(0, min(src_h - 4, y))
            w_c = max(4, min(src_w - x_c, w))
            h_c = max(4, min(src_h - y_c, h))
            parts.append(
                f"split[base][wm];"
                f"[wm]crop={w_c}:{h_c}:{x_c}:{y_c},boxblur=10:2[wmb];"
                f"[base][wmb]overlay={x_c}:{y_c}"
            )
        return parts

    return []


def inpaint_video_segment(
    input_path: Path,
    output_path: Path,
    wm: WatermarkConfig,
) -> bool:
    """Apply OpenCV Telea inpainting (+ optional jumping-logo template tracking) on a short cut clip."""
    if not wm.boxes:
        return False

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    template_gray: Optional[np.ndarray] = None
    primary_box = wm.boxes[0]

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        cap.release()
        writer.release()
        return False

    if wm.track_jumping:
        px, py, pw, ph = primary_box
        px, py = max(0, px), max(0, py)
        pw, ph = min(w - px, pw), min(h - py, ph)
        if pw > 8 and ph > 8:
            template_gray = cv2.cvtColor(first_frame[py : py + ph, px : px + pw], cv2.COLOR_BGR2GRAY)

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    active_boxes = list(wm.boxes)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        # Every 15 frames (~0.5s), check if jumping watermark moved to another corner
        if wm.track_jumping and template_gray is not None and frame_idx % 15 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(gray, template_gray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.62:
                th, tw = template_gray.shape[:2]
                active_boxes = [(int(max_loc[0]), int(max_loc[1]), int(tw), int(th))]

        mask = np.zeros((h, w), dtype=np.uint8)
        for bx, by, bw, bh in active_boxes:
            x1 = max(0, bx)
            y1 = max(0, by)
            x2 = min(w, bx + bw)
            y2 = min(h, by + bh)
            mask[y1:y2, x1:x2] = 255

        cleaned = cv2.inpaint(frame, mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
        writer.write(cleaned)
        frame_idx += 1

    cap.release()
    writer.release()
    return output_path.exists() and output_path.stat().st_size > 0
