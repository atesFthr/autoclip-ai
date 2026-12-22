"""AutoClip AI — Local Web UI (Gradio) for vector-driven beat-synced video editing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from config import DEFAULT_ORIG_AUDIO_MIX, FORMAT_PRESETS, OUTPUT_DIR
from core.matcher import EditPlan, build_edit_plan
from core.media_utils import (
    detect_best_h264_encoder,
    extract_frame_at,
    format_time,
    probe_video,
)
from core.music_analyzer import MusicAnalysis, analyze_music, prepare_music_track
from core.renderer import render_edit_plan
from core.vector_engine import VectorEngine
from core.video_analyzer import AnalyzedVideo, analyze_video
from core.watermark_remover import WatermarkConfig, extract_boxes_from_editor

matplotlib.use("Agg")

VECTOR_ENGINE = VectorEngine(use_openclip=True)


def _extract_file_paths(files_input) -> List[str]:
    if not files_input:
        return []
    if isinstance(files_input, str):
        return [files_input]
    paths = []
    for item in files_input:
        if isinstance(item, str):
            paths.append(item)
        elif hasattr(item, "name"):
            paths.append(str(item.name))
    return paths


def on_videos_uploaded(files):
    """Initialize range sliders and watermark preview frame when user uploads video(s)."""
    paths = _extract_file_paths(files)
    if not paths:
        return (
            gr.update(minimum=0, maximum=100, value=0),
            gr.update(minimum=0, maximum=100, value=100),
            [],
            "Загрузите одно или несколько видео.",
            None,
            None,
            None,
            (0, 0),
        )

    info = probe_video(paths[0])
    dur = max(1.0, round(info.duration, 1))
    f_start = extract_frame_at(paths[0], min(1.0, dur * 0.1))
    f_end = extract_frame_at(paths[0], max(0.0, dur - 1.0))

    summary = (
        f"Загружено видео: **{len(paths)}** | Основное: `{Path(paths[0]).name}` "
        f"({info.width}×{info.height}, {info.fps:.1f} fps, {format_time(dur)})"
    )
    frame_shape = (f_start.shape[0], f_start.shape[1]) if f_start is not None else (info.height, info.width)

    return (
        gr.update(minimum=0.0, maximum=dur, value=0.0, step=0.5),
        gr.update(minimum=0.0, maximum=dur, value=dur, step=0.5),
        [],
        summary,
        f_start,
        f_end,
        f_start,
        frame_shape,
    )


def on_range_slider_change(files, start_sec: float, end_sec: float):
    """Update boundary preview frames as the user moves Start/End sliders."""
    paths = _extract_file_paths(files)
    if not paths:
        return None, None, ""
    s = min(float(start_sec), float(end_sec))
    e = max(float(start_sec), float(end_sec))
    f_s = extract_frame_at(paths[0], s)
    f_e = extract_frame_at(paths[0], max(0.0, e - 0.1))
    return f_s, f_e, f"Текущий выбор ползунками: **{format_time(s)} — {format_time(e)}** ({e - s:.1f}с)"


def add_source_range(current_ranges: List[List[float]], start_sec: float, end_sec: float):
    s = round(min(float(start_sec), float(end_sec)), 1)
    e = round(max(float(start_sec), float(end_sec)), 1)
    if e - s < 1.0:
        return current_ranges, _format_ranges_md(current_ranges)
    updated = list(current_ranges or []) + [[s, e]]
    return updated, _format_ranges_md(updated)


def clear_source_ranges():
    return [], "Диапазоны не заданы — будет использован выбор ползунков (или всё видео)."


def _format_ranges_md(ranges: List[List[float]]) -> str:
    if not ranges:
        return "Диапазоны не заданы — будет использован выбор ползунков (или всё видео)."
    items = [f"{i + 1}. `{format_time(r[0])} — {format_time(r[1])}` ({r[1] - r[0]:.1f}с)" for i, r in enumerate(ranges)]
    return "**Выбранные участки для анализа и нарезки:**\n" + "\n".join(items)


def _plot_dynamics(av: AnalyzedVideo, music: Optional[MusicAnalysis], plan: EditPlan):
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=100)
    if len(av.timestamps) > 0:
        ax.plot(av.timestamps, av.combined_scores, label="Итоговый интерес (Векторы + Динамика)", color="#3b82f6", linewidth=1.8)
        ax.plot(av.timestamps, av.motion_scores, label="Движение (Motion)", color="#10b981", alpha=0.55, linewidth=1.1)
        ax.fill_between(av.timestamps, 0, av.combined_scores, color="#3b82f6", alpha=0.12)

    for c in plan.clips:
        if c.video_path == av.info.path and c.enabled:
            ax.axvspan(c.start, c.end, color="#f59e0b", alpha=0.25)

    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Время в основном видео (сек)")
    ax.set_ylabel("Оценка (0–1)")
    title = f"Карта динамики и выбранные сцены ({len(plan.clips)} шт.)"
    if music:
        title += f" | Музыка: {music.bpm:.0f} BPM"
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    return fig


def run_analysis_and_plan(
    video_files,
    music_files,
    range_start: float,
    range_end: float,
    saved_ranges: List[List[float]],
    format_key: str,
    mode: str,
    target_duration: float,
    use_speech_guard: bool,
    dedup_threshold: float,
    progress=gr.Progress(),
):
    """Step 1: Analyze selected ranges, sync with music (optional), and show scene preview gallery."""
    v_paths = _extract_file_paths(video_files)
    if not v_paths:
        raise gr.Error("Сначала загрузите хотя бы одно видео!")

    m_paths = _extract_file_paths(music_files)

    # Determine active ranges for the primary video
    primary_ranges: List[Tuple[float, float]] = []
    if saved_ranges:
        primary_ranges = [(float(r[0]), float(r[1])) for r in saved_ranges]
    elif range_end > range_start + 0.5:
        primary_ranges = [(float(range_start), float(range_end))]

    analyzed: List[AnalyzedVideo] = []
    for i, vp in enumerate(v_paths):
        r_for_vid = primary_ranges if i == 0 else None

        def _cb(frac: float, msg: str, idx=i):
            progress((idx + frac) / max(1, len(v_paths)) * 0.75, desc=msg)

        av = analyze_video(
            video_path=vp,
            ranges=r_for_vid,
            vector_engine=VECTOR_ENGINE,
            use_cache=True,
            progress_cb=_cb,
        )
        analyzed.append(av)

    music_analysis: Optional[MusicAnalysis] = None
    if m_paths:
        progress(0.80, desc="Анализ музыки (BPM, биты, динамика, плейлист)...")
        preset = FORMAT_PRESETS[format_key]
        prepared_wav = OUTPUT_DIR / f"_music_mix_{int(time.time())}.wav"
        prepare_music_track(m_paths, target_duration=float(target_duration), out_wav_path=prepared_wav)
        music_analysis = analyze_music(
            str(prepared_wav),
            min_slot_sec=preset.min_clip_len,
            max_slot_sec=preset.max_clip_len,
            target_duration=float(target_duration),
        )

    progress(0.90, desc="Подбор лучших сцен (векторный матчер)...")
    plan = build_edit_plan(
        analyzed_videos=analyzed,
        mode=mode,
        format_key=format_key,
        target_duration=float(target_duration),
        music=music_analysis,
        use_speech_guard=use_speech_guard,
        dedup_threshold=float(dedup_threshold),
    )

    # Build preview gallery & checklist so user can drop any bad clip in 1 click
    gallery_items = []
    choices = []
    for c in plan.clips:
        mid_t = 0.5 * (c.start + c.end)
        thumb = extract_frame_at(c.video_path, mid_t)
        label = (
            f"#{c.clip_id} | {format_time(c.start)}–{format_time(c.end)} "
            f"({c.duration:.1f}с) | {c.phase} | score {c.score:.2f}"
        )
        choices.append(label)
        if thumb is not None:
            gallery_items.append((thumb, label))

    fig = _plot_dynamics(analyzed[0], music_analysis, plan)
    encoder = detect_best_h264_encoder("auto")
    status = (
        f"Готов план монтажа: **{len(plan.clips)} сцен**, ~**{plan.total_duration:.1f}с** "
        f"| Векторы: `{VECTOR_ENGINE.backend}` | Энкодер: `{encoder}`"
    )
    if music_analysis:
        status += f" | Музыка: **{music_analysis.bpm:.0f} BPM**"

    progress(1.0, desc="Анализ завершён!")
    return (
        plan,
        fig,
        gallery_items,
        gr.update(choices=choices, value=choices),
        status,
    )


def run_final_render(
    plan: Optional[EditPlan],
    selected_labels: List[str],
    crop_mode_label: str,
    wm_mode: str,
    wm_editor_val,
    wm_frame_shape: Tuple[int, int],
    wm_track_jumping: bool,
    wm_logo_file,
    wm_zoom_pct: float,
    keep_orig_audio: bool,
    orig_audio_vol: float,
    progress=gr.Progress(),
):
    """Step 2: Render only approved scenes with smart crop, watermark removal & music mix."""
    if plan is None or not plan.clips:
        raise gr.Error("Сначала нажмите «1. Найти лучшие сцены»!")

    selected_set = set(selected_labels or [])
    for c in plan.clips:
        label = (
            f"#{c.clip_id} | {format_time(c.start)}–{format_time(c.end)} "
            f"({c.duration:.1f}с) | {c.phase} | score {c.score:.2f}"
        )
        c.enabled = (label in selected_set) if selected_set else True

    crop_mode = "blur_bg" if "Размытый фон" in crop_mode_label else "smart_track"

    boxes = extract_boxes_from_editor(wm_editor_val, wm_frame_shape) if wm_mode != "Выкл" else []
    logo_paths = _extract_file_paths(wm_logo_file)
    wm_cfg = WatermarkConfig(
        mode=wm_mode,
        boxes=boxes,
        track_jumping=bool(wm_track_jumping),
        logo_path=logo_paths[0] if logo_paths else None,
        zoom_percent=float(wm_zoom_pct),
    )

    out_name = f"autoclip_{int(time.time())}.mp4"
    out_path = OUTPUT_DIR / out_name

    def _cb(frac: float, msg: str):
        progress(frac, desc=msg)

    render_edit_plan(
        plan=plan,
        output_path=out_path,
        crop_mode=crop_mode,
        watermark=wm_cfg,
        keep_original_audio=bool(keep_orig_audio),
        orig_audio_volume=float(orig_audio_vol),
        progress_cb=_cb,
    )

    wm_info = f" | Водяной знак: `{wm_mode}` ({len(boxes)} обл.)" if wm_mode != "Выкл" else ""
    return str(out_path), f"Видео готово: `{out_path}`{wm_info}"


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="AutoClip AI — Векторный авто-монтаж") as demo:
        gr.Markdown(
            "# 🎬 AutoClip AI — Векторный авто-монтаж видео (0 токенов API)\n"
            "Загрузите видео и (по желанию) музыку → выберите рабочие участки ползунками → "
            "получите готовый **Shorts (9:16)** или **полноценный ролик 5–15 минут (16:9)**."
        )

        state_ranges = gr.State([])
        state_plan = gr.State(None)
        state_frame_shape = gr.State((1080, 1920))

        with gr.Row():
            with gr.Column(scale=1):
                video_input = gr.File(
                    label="1. Исходные видео (1 или несколько)",
                    file_count="multiple",
                    file_types=["video"],
                )
                video_info_md = gr.Markdown("Загрузите одно или несколько видео.")
                music_input = gr.File(
                    label="2. Музыка / Плейлист (необязательно)",
                    file_count="multiple",
                    file_types=["audio"],
                )

            with gr.Column(scale=1):
                format_dd = gr.Dropdown(
                    choices=list(FORMAT_PRESETS.keys()),
                    value="Shorts / Reels (9:16)",
                    label="Формат итогового видео",
                )
                mode_dd = gr.Dropdown(
                    choices=[
                        "Пересортица / Клип (Remix)",
                        "Один лучший отрезок (Peak Highlight)",
                        "Сюжетная выжимка (Smart Digest)",
                    ],
                    value="Пересортица / Клип (Remix)",
                    label="Режим авто-монтажа",
                )
                duration_slider = gr.Slider(
                    minimum=10,
                    maximum=900,
                    value=45,
                    step=5,
                    label="Целевая длительность итогового видео (сек: 45с = Shorts, 300–900с = 5–15 мин)",
                )
                crop_mode_dd = gr.Dropdown(
                    choices=[
                        "Авто-трекинг объекта/лица (9:16 без пустых полей)",
                        "Размытый фон (весь широкий кадр по центру)",
                    ],
                    value="Авто-трекинг объекта/лица (9:16 без пустых полей)",
                    label="Режим кадрирования для Shorts (9:16)",
                )

        with gr.Accordion("✂️ Выбор рабочих участков видео ползунками (необязательно — по умолчанию всё видео)", open=True):
            with gr.Row():
                range_start_sl = gr.Slider(0, 100, value=0, step=0.5, label="Начало участка (сек)")
                range_end_sl = gr.Slider(0, 100, value=100, step=0.5, label="Конец участка (сек)")
            range_preview_md = gr.Markdown("")
            with gr.Row():
                preview_start_img = gr.Image(label="Кадр начала", height=160, interactive=False)
                preview_end_img = gr.Image(label="Кадр конца", height=160, interactive=False)
            with gr.Row():
                add_range_btn = gr.Button("➕ Добавить участок в список", variant="secondary")
                clear_ranges_btn = gr.Button("🗑️ Сбросить список участков", variant="secondary")
            ranges_list_md = gr.Markdown("Диапазоны не заданы — будет использован выбор ползунков (или всё видео).")

        with gr.Accordion("💧 Удаление / маскировка водяного знака (необязательно)", open=False):
            gr.Markdown("Закрасьте кистью **1 или несколько областей** с водяным знаком прямо на кадре ниже:")
            with gr.Row():
                wm_mode_dd = gr.Dropdown(
                    choices=[
                        "Выкл",
                        "FFmpeg delogo (быстро)",
                        "Лёгкий зум/кроп краёв",
                        "Мягкое размытие",
                        "Свой логотип поверх",
                        "Inpainting (Telea / прыгающий WM)",
                    ],
                    value="Выкл",
                    label="Способ удаления/маскировки",
                )
                wm_jumping_cb = gr.Checkbox(value=False, label="Отслеживать «прыгающий» водяной знак (TikTok/Shorts)")
                wm_zoom_sl = gr.Slider(2, 25, value=10, step=1, label="Зум краёв (%) для режима кропа")
            wm_logo_input = gr.File(label="Свой логотип PNG (только для режима «Свой логотип поверх»)", file_types=["image"])
            wm_editor = gr.ImageEditor(label="Выделите водяной знак кистью", type="numpy", height=360)

        with gr.Accordion("⚙️ Тонкие настройки звука и векторов", open=False):
            with gr.Row():
                speech_guard_cb = gr.Checkbox(value=True, label="Speech Guard (VAD) — не обрывать слова при монтаже без музыки")
                keep_orig_audio_cb = gr.Checkbox(value=True, label="Оставлять тихий оригинальный звук под музыкой")
                orig_audio_vol_sl = gr.Slider(0.0, 0.6, value=DEFAULT_ORIG_AUDIO_MIX, step=0.05, label="Громкость оригинала под музыкой")
                dedup_sl = gr.Slider(0.75, 0.99, value=0.88, step=0.01, label="Порог векторной дедупликации (ниже = разнообразнее)")

        with gr.Row():
            analyze_btn = gr.Button("🔍 1. Найти лучшие сцены (Векторы + Динамика)", variant="primary", size="lg")
            render_btn = gr.Button("🚀 2. Собрать финальное видео", variant="primary", size="lg")

        status_md = gr.Markdown("")
        dynamics_plot = gr.Plot(label="График интересности и выбранные отрезки")

        with gr.Accordion("🎞️ Быстрый просмотр выбранных сцен (можно убрать лишнее в 1 клик)", open=True):
            scene_gallery = gr.Gallery(label="Отобранные сцены", columns=5, height=220)
            scene_checkboxes = gr.CheckboxGroup(label="Активные сцены для финального рендера", choices=[], value=[])

        output_video = gr.Video(label="Готовый ролик")

        # Event wiring
        video_input.change(
            fn=on_videos_uploaded,
            inputs=[video_input],
            outputs=[
                range_start_sl,
                range_end_sl,
                state_ranges,
                video_info_md,
                preview_start_img,
                preview_end_img,
                wm_editor,
                state_frame_shape,
            ],
        )

        range_start_sl.release(
            fn=on_range_slider_change,
            inputs=[video_input, range_start_sl, range_end_sl],
            outputs=[preview_start_img, preview_end_img, range_preview_md],
        )
        range_end_sl.release(
            fn=on_range_slider_change,
            inputs=[video_input, range_start_sl, range_end_sl],
            outputs=[preview_start_img, preview_end_img, range_preview_md],
        )

        add_range_btn.click(
            fn=add_source_range,
            inputs=[state_ranges, range_start_sl, range_end_sl],
            outputs=[state_ranges, ranges_list_md],
        )
        clear_ranges_btn.click(
            fn=clear_source_ranges,
            inputs=[],
            outputs=[state_ranges, ranges_list_md],
        )

        def _on_format_change(fmt: str):
            return FORMAT_PRESETS[fmt].default_duration

        format_dd.change(fn=_on_format_change, inputs=[format_dd], outputs=[duration_slider])

        analyze_btn.click(
            fn=run_analysis_and_plan,
            inputs=[
                video_input,
                music_input,
                range_start_sl,
                range_end_sl,
                state_ranges,
                format_dd,
                mode_dd,
                duration_slider,
                speech_guard_cb,
                dedup_sl,
            ],
            outputs=[state_plan, dynamics_plot, scene_gallery, scene_checkboxes, status_md],
        )

        render_btn.click(
            fn=run_final_render,
            inputs=[
                state_plan,
                scene_checkboxes,
                crop_mode_dd,
                wm_mode_dd,
                wm_editor,
                state_frame_shape,
                wm_jumping_cb,
                wm_logo_input,
                wm_zoom_sl,
                keep_orig_audio_cb,
                orig_audio_vol_sl,
            ],
            outputs=[output_video, status_md],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(inbrowser=True, server_name="127.0.0.1")
