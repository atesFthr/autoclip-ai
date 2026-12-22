"""AutoClip AI — Clean Local Web UI (Gradio) with Downloader & Editor workspaces, slide-out settings & ? tooltips."""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import matplotlib
import matplotlib.pyplot as plt

from config import (
    DEFAULT_ORIG_AUDIO_MIX,
    FORMAT_PRESETS,
    REFERENCE_SUBFOLDERS,
    get_output_dir,
    get_storage_root,
    set_storage_root,
)
from core.anime_enhancer import AnimeEnhanceConfig, find_realesrgan_exe
from core.browser_catcher import (
    BrowserStreamCatcher,
    download_captured_streams,
    select_unique_streams,
)
from core.downloader import (
    QUALITY_PRESETS,
    DownloadConfig,
    DownloaderError,
    download_batch,
    fetch_media_info,
    get_folder_presets,
    list_media_in_folder,
    load_saved_download_dir,
    parse_urls_from_text,
    pick_folder_dialog,
    save_download_dir,
)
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
BROWSER_CATCHER = BrowserStreamCatcher()

CUSTOM_CSS = """
.help-row {
    display: flex;
    align-items: center;
    gap: 6px;
    font-weight: 600;
    font-size: 0.95rem;
    margin: 4px 0 2px 0;
}
.help-tip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #3b82f6;
    color: #ffffff;
    font-size: 12px;
    font-weight: 700;
    cursor: help;
    position: relative;
    flex-shrink: 0;
    user-select: none;
}
.help-tip:hover::after {
    content: attr(data-tip);
    position: absolute;
    bottom: 135%;
    left: 50%;
    transform: translateX(-50%);
    width: 245px;
    padding: 8px 10px;
    border-radius: 8px;
    background: #111827;
    color: #f9fafb;
    font-size: 12px;
    font-weight: 400;
    line-height: 1.35;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
    z-index: 9999;
    white-space: normal;
    pointer-events: none;
}
.help-tip:hover::before {
    content: "";
    position: absolute;
    bottom: 118%;
    left: 50%;
    transform: translateX(-50%);
    border: 6px solid transparent;
    border-top-color: #111827;
    z-index: 9999;
    pointer-events: none;
}
"""


def _tip(title: str, explanation: str) -> str:
    safe_tip = html.escape(explanation, quote=True)
    return f'<div class="help-row"><span>{title}</span><span class="help-tip" data-tip="{safe_tip}">?</span></div>'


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


# ========================= DOWNLOADER WORKSPACE HANDLERS =========================

def on_folder_preset_change(preset_label: str):
    presets = get_folder_presets()
    target = presets.get(preset_label)
    if target is None:
        return gr.update(), gr.update(), gr.update(), gr.update()
    target.mkdir(parents=True, exist_ok=True)
    path_str = str(target.resolve())
    save_download_dir(path_str)
    videos, audios = list_media_in_folder(path_str)
    return (
        path_str,
        gr.update(choices=videos, value=videos[:1]),
        gr.update(choices=audios, value=audios[:1]),
        f"Активная папка сохранения: `{path_str}`",
    )


def on_pick_folder(current_dir: str, current_preset: str):
    chosen = pick_folder_dialog(current_dir)
    if not chosen:
        return current_dir, gr.update(), gr.update(), gr.update()
    created = set_storage_root(chosen)
    target = created.get(current_preset) or created.get(list(REFERENCE_SUBFOLDERS.keys())[0])
    target_str = str(target.resolve())
    save_download_dir(target_str)
    videos, audios = list_media_in_folder(target_str)
    msg = (
        f"✅ Базовая папка хранилища изменена на `{created['root']}`.\n"
        f"Автоматически созданы подпапки: `references/anime_ova`, `references/youtube_clips`, "
        f"`references/music`, `references/inbox`, `outputs` (готовые видео) и `.cache` (кэш векторов) — "
        f"системный диск C: больше не засоряется!"
    )
    return (
        target_str,
        gr.update(choices=videos, value=videos[:1]),
        gr.update(choices=audios, value=audios[:1]),
        msg,
    )


def on_refresh_folder(folder_path: str):
    videos, audios = list_media_in_folder(folder_path)
    return (
        gr.update(choices=videos, value=videos[:1]),
        gr.update(choices=audios, value=audios[:1]),
    )


def on_inspect_urls(urls_text: str, cookies_browser: str):
    urls = parse_urls_from_text(urls_text)
    if not urls:
        return "Вставьте хотя бы одну ссылку (YouTube, VK, Twitch, TikTok и др.)."
    try:
        info = fetch_media_info(urls[0], cookies_from_browser=cookies_browser)
        heights = ", ".join(f"{h}p" for h in info["available_heights"][:6]) or "авто"
        kind = f"Плейлист ({info['playlist_count']} видео)" if info["is_playlist"] else "Видео"
        return (
            f"**{kind}:** {info['title']}\n\n"
            f"Автор: `{info['uploader']}` | Длительность: `{format_time(info['duration_sec'])}` | "
            f"Качество: `{heights}`"
        )
    except DownloaderError as exc:
        return f"Ошибка проверки: {exc}"


def on_download_media(
    urls_text: str,
    folder_path: str,
    quality_label: str,
    playlist_mode: str,
    cookies_browser: str,
    progress=gr.Progress(),
):
    urls = parse_urls_from_text(urls_text)
    if not urls:
        raise gr.Error("Вставьте хотя бы одну ссылку для скачивания!")

    quality_key = "1080p"
    for k, v in QUALITY_PRESETS.items():
        if v["label"] == quality_label:
            quality_key = k
            break

    out_dir = Path(folder_path.strip() or load_saved_download_dir())
    cfg = DownloadConfig(
        urls=urls,
        output_dir=out_dir,
        quality=quality_key,
        playlist_mode="all" if "Весь плейлист" in playlist_mode else "single",
        cookies_from_browser=None if cookies_browser == "none" else cookies_browser,
    )

    def _cb(frac: float, msg: str):
        progress(frac, desc=msg)

    res = download_batch(cfg, progress_cb=_cb)
    videos, audios = list_media_in_folder(out_dir)

    dl_videos = [str(p) for p in res.succeeded if p.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi", ".webm"}]
    dl_audios = [str(p) for p in res.succeeded if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".flac", ".ogg"}]

    msg_lines = [f"Папка: `{out_dir.resolve()}`"]
    if res.succeeded:
        msg_lines.append(f"**Скачано файлов: {len(res.succeeded)}**")
        for p in res.succeeded:
            msg_lines.append(f"- `{p.name}`")
    if res.failed:
        msg_lines.append(f"**Ошибки ({len(res.failed)}):**")
        for u, err in res.failed:
            msg_lines.append(f"- {u}: {err}")

    return (
        "\n".join(msg_lines),
        gr.update(choices=videos, value=dl_videos or videos[:1]),
        gr.update(choices=audios, value=dl_audios or audios[:1]),
    )


def on_browser_open(urls_text: str):
    urls = parse_urls_from_text(urls_text)
    target = urls[0] if urls else "https://old.yummyani.me/"
    msg = BROWSER_CATCHER.open_url(target)
    streams = BROWSER_CATCHER.get_captured()
    labels = [s.display_label for s in streams]
    return msg, gr.update(choices=labels, value=labels)


def on_browser_refresh():
    streams = BROWSER_CATCHER.get_captured()
    labels = [s.display_label for s in streams]
    # Smart auto-selection: skip <45s ads, skip master manifests, and dedupe same-duration streams
    unique = select_unique_streams(streams)
    default_selected = [s.display_label for s in unique if not BROWSER_CATCHER.is_already_downloaded(s.url)]
    msg = BROWSER_CATCHER.status
    if streams:
        msg += (
            f"\n\nПоймано: **{len(streams)}** | Авто-выбрано уникальных серий: **{len(default_selected)}** "
            "(оглавления без времени, реклама <45с и дубли с одинаковой длительностью сняты автоматически)."
        )
    return msg, gr.update(choices=labels, value=default_selected)


def on_browser_clear():
    BROWSER_CATCHER.clear_captured()
    return "Список пойманных потоков очищен.", gr.update(choices=[], value=[])


def on_browser_close():
    msg = BROWSER_CATCHER.close()
    return msg


def on_browser_download_selected(selected_labels: List[str], folder_path: str, progress=gr.Progress()):
    streams = BROWSER_CATCHER.get_captured()
    if not streams:
        raise gr.Error("Пока не поймано ни одного видеопотока. Включите серию в открытом окне браузера и нажмите «Обновить».")
    chosen = [s for s in streams if s.display_label in set(selected_labels or [])]
    if not chosen:
        chosen = streams

    out_dir = Path(folder_path.strip() or load_saved_download_dir())

    def _cb(frac: float, msg: str):
        progress(frac, desc=msg)

    succeeded, failed, skipped = download_captured_streams(
        chosen, out_dir, progress_cb=_cb, catcher=BROWSER_CATCHER
    )
    videos, audios = list_media_in_folder(out_dir)

    lines = [f"Папка: `{out_dir.resolve()}`"]
    if succeeded:
        lines.append(f"**Скачано серий: {len(succeeded)}**")
        for p in succeeded:
            lines.append(f"- `{p.name}`")
    if skipped:
        lines.append(f"**Пропущено дублей ({len(skipped)}):**")
        for s_msg in skipped:
            lines.append(f"- ⏭️ {s_msg}")
    if failed:
        lines.append(f"**Ошибки ({len(failed)}):**")
        for lbl, err in failed:
            lines.append(f"- {lbl}: {err}")

    return (
        "\n".join(lines),
        gr.update(choices=videos, value=[str(p) for p in succeeded] or videos[:1]),
        gr.update(choices=audios, value=audios[:1]),
    )


def send_videos_to_editor(selected_videos: List[str]):
    if not selected_videos:
        raise gr.Error("Выберите хотя бы одно скачанное видео в списке ниже!")
    info_pack = on_videos_uploaded(selected_videos)
    return (
        selected_videos,
        *info_pack,
        gr.Tabs(selected="tab_editor"),
    )


def send_audios_to_editor(selected_audios: List[str]):
    if not selected_audios:
        raise gr.Error("Выберите хотя бы один аудиофайл в списке ниже!")
    return selected_audios, gr.Tabs(selected="tab_editor")


# ========================= EDITOR WORKSPACE HANDLERS =========================

def on_videos_uploaded(files):
    paths = _extract_file_paths(files)
    if not paths:
        return (
            gr.update(minimum=0, maximum=100, value=0),
            gr.update(minimum=0, maximum=100, value=100),
            [],
            "Загрузите видео или передайте их из вкладки «📥 Скачать референсы».",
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
        f"Загружено: **{len(paths)}** | `{Path(paths[0]).name}` "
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
    paths = _extract_file_paths(files)
    if not paths:
        return None, None, ""
    s = min(float(start_sec), float(end_sec))
    e = max(float(start_sec), float(end_sec))
    f_s = extract_frame_at(paths[0], s)
    f_e = extract_frame_at(paths[0], max(0.0, e - 0.1))
    return f_s, f_e, f"Выбрано ползунками: **{format_time(s)} — {format_time(e)}** ({e - s:.1f}с)"


def add_source_range(current_ranges: List[List[float]], start_sec: float, end_sec: float):
    s = round(min(float(start_sec), float(end_sec)), 1)
    e = round(max(float(start_sec), float(end_sec)), 1)
    if e - s < 1.0:
        return current_ranges, _format_ranges_md(current_ranges)
    updated = list(current_ranges or []) + [[s, e]]
    return updated, _format_ranges_md(updated)


def clear_source_ranges():
    return [], "По умолчанию берётся выбор ползунков (или всё видео)."


def _format_ranges_md(ranges: List[List[float]]) -> str:
    if not ranges:
        return "По умолчанию берётся выбор ползунков (или всё видео)."
    items = [f"{i + 1}. `{format_time(r[0])} — {format_time(r[1])}` ({r[1] - r[0]:.1f}с)" for i, r in enumerate(ranges)]
    return "**Выбранные участки:**\n" + "\n".join(items)


def _plot_dynamics(av: AnalyzedVideo, music: Optional[MusicAnalysis], plan: EditPlan):
    fig, ax = plt.subplots(figsize=(9, 2.5), dpi=100)
    if len(av.timestamps) > 0:
        ax.plot(av.timestamps, av.combined_scores, label="Интерес (Векторы + Динамика)", color="#3b82f6", linewidth=1.8)
        ax.plot(av.timestamps, av.motion_scores, label="Движение", color="#10b981", alpha=0.55, linewidth=1.1)
        ax.fill_between(av.timestamps, 0, av.combined_scores, color="#3b82f6", alpha=0.12)

    for c in plan.clips:
        if c.video_path == av.info.path and c.enabled:
            ax.axvspan(c.start, c.end, color="#f59e0b", alpha=0.25)

    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Время в видео (сек)")
    ax.set_ylabel("Оценка")
    title = f"Карта динамики — выбрано {len(plan.clips)} сцен"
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
    v_paths = _extract_file_paths(video_files)
    if not v_paths:
        raise gr.Error("Сначала загрузите видео или передайте его из вкладки скачивания!")

    m_paths = _extract_file_paths(music_files)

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
        progress(0.80, desc="Анализ музыки (BPM, биты, динамика)...")
        preset = FORMAT_PRESETS[format_key]
        prepared_wav = get_output_dir() / f"_music_mix_{int(time.time())}.wav"
        prepare_music_track(m_paths, target_duration=float(target_duration), out_wav_path=prepared_wav)
        music_analysis = analyze_music(
            str(prepared_wav),
            min_slot_sec=preset.min_clip_len,
            max_slot_sec=preset.max_clip_len,
            target_duration=float(target_duration),
        )

    progress(0.90, desc="Подбор лучших сцен...")
    plan = build_edit_plan(
        analyzed_videos=analyzed,
        mode=mode,
        format_key=format_key,
        target_duration=float(target_duration),
        music=music_analysis,
        use_speech_guard=use_speech_guard,
        dedup_threshold=float(dedup_threshold),
    )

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
        f"Готов план: **{len(plan.clips)} сцен**, ~**{plan.total_duration:.1f}с** "
        f"| Энкодер: `{encoder}`"
    )
    if music_analysis:
        status += f" | Музыка: **{music_analysis.bpm:.0f} BPM**"

    progress(1.0, desc="Готово!")
    return plan, fig, gallery_items, gr.update(choices=choices, value=choices), status


def run_final_render(
    plan: Optional[EditPlan],
    selected_labels: List[str],
    crop_mode_label: str,
    anime_mode: str,
    anime_crop_4_3: bool,
    anime_native_fps: bool,
    anime_strength: float,
    anime_scale: int,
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

    anime_cfg = AnimeEnhanceConfig(
        mode=anime_mode,
        auto_crop_4_3=bool(anime_crop_4_3),
        preserve_native_fps=bool(anime_native_fps),
        strength=float(anime_strength),
        upscale_factor=int(anime_scale),
    )

    out_name = f"autoclip_{int(time.time())}.mp4"
    out_path = get_output_dir() / out_name

    def _cb(frac: float, msg: str):
        progress(frac, desc=msg)

    render_edit_plan(
        plan=plan,
        output_path=out_path,
        crop_mode=crop_mode,
        watermark=wm_cfg,
        anime_enhance=anime_cfg,
        keep_original_audio=bool(keep_orig_audio),
        orig_audio_volume=float(orig_audio_vol),
        progress_cb=_cb,
    )

    extras = []
    if anime_mode != "Выкл":
        extras.append(f"Аниме: `{anime_mode}`")
    if wm_mode != "Выкл":
        extras.append(f"Водяной знак: `{wm_mode}` ({len(boxes)} обл.)")
    suffix = (" | " + " | ".join(extras)) if extras else ""
    return str(out_path), f"Видео готово: `{out_path}`{suffix}"


def build_ui() -> gr.Blocks:
    realesrgan_ready = find_realesrgan_exe() is not None
    realesrgan_badge = (
        "✅ Real-ESRGAN Vulkan готов (RX 570)"
        if realesrgan_ready
        else "ℹ️ Real-ESRGAN не найден (будет FFmpeg-реставрация)"
    )
    initial_dl_dir = load_saved_download_dir()
    init_videos, init_audios = list_media_in_folder(initial_dl_dir)

    with gr.Blocks(title="AutoClip AI — Загрузка и Авто-монтаж") as demo:
        gr.HTML(f"<style>{CUSTOM_CSS}</style>")

        state_ranges = gr.State([])
        state_plan = gr.State(None)
        state_frame_shape = gr.State((1080, 1920))
        state_sidebar_open = gr.State(False)

        # === SLIDE-OUT SETTINGS DRAWER (RIGHT SIDEBAR) ===
        with gr.Sidebar(open=False, position="right", width=440) as settings_sidebar:
            with gr.Row():
                gr.Markdown("## ⚙️ Настройки монтажа")
                close_settings_btn = gr.Button("✖️ Закрыть", variant="secondary", size="sm")
            gr.Markdown("Все тонкие галочки собраны здесь, чтобы не перегружать рабочие экраны.")

            gr.HTML(_tip("✨ Улучшение старого аниме (OVA 80–90х)", "Убирает мыло 360p, дымку VHS и делает контуры чёткими без добавления лишних кадров."))
            anime_mode_dd = gr.Dropdown(
                choices=[
                    "Выкл",
                    "Быстрая аниме-реставрация (FFmpeg)",
                    "AI Апскейл (Real-ESRGAN Vulkan)",
                ],
                value="Быстрая аниме-реставрация (FFmpeg)",
                label="Режим улучшения картинки",
            )
            gr.Markdown(f"<small>{realesrgan_badge}</small>")
            anime_crop_4_3_cb = gr.Checkbox(value=True, label="Убирать чёрные полосы 4:3 по бокам")
            gr.HTML(_tip("Родной FPS и резкость", "Сохраняет оригинальные 24 кадра/сек (без «мыльной» интерполяции 60fps)."))
            anime_native_fps_cb = gr.Checkbox(value=True, label="Сохранять родной FPS (не увеличивать кадры)")
            with gr.Row():
                anime_strength_sl = gr.Slider(0.5, 1.5, value=1.0, step=0.1, label="Сила резкости")
                anime_scale_dd = gr.Dropdown(choices=[2, 4], value=2, label="AI масштаб (x2 / x4)")

            gr.Markdown("---")

            gr.HTML(_tip("📐 Кадрирование Shorts (9:16)", "«Авто-трекинг» держит героев и экшен в центре. «Размытый фон» сохраняет весь широкий кадр целиком."))
            crop_mode_dd = gr.Dropdown(
                choices=[
                    "Авто-трекинг объекта/лица (9:16 без пустых полей)",
                    "Размытый фон (весь широкий кадр по центру)",
                ],
                value="Авто-трекинг объекта/лица (9:16 без пустых полей)",
                label="Как обрезать под вертикальный экран",
            )

            gr.Markdown("---")

            gr.HTML(_tip("💧 Водяной знак", "Закрасьте кистью логотип на кадре ниже и выберите способ: быстрый delogo, зум краёв, свой логотип или дорисовка."))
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
                label="Способ удаления водяного знака",
            )
            wm_jumping_cb = gr.Checkbox(value=False, label="Отслеживать «прыгающий» знак (TikTok/Shorts)")
            wm_zoom_sl = gr.Slider(2, 25, value=10, step=1, label="Зум краёв (%)")
            wm_logo_input = gr.File(label="Свой логотип PNG (опционально)", file_types=["image"])
            wm_editor = gr.ImageEditor(label="Выделите водяной знак кистью", type="numpy", height=240)

            gr.Markdown("---")

            gr.HTML(_tip("🔊 Звук и разнообразие кадров", "Speech Guard не режет слова на полуслове (без музыки). Дедупликация не даёт повторять похожие сцены."))
            speech_guard_cb = gr.Checkbox(value=True, label="Speech Guard (не обрывать фразы)")
            keep_orig_audio_cb = gr.Checkbox(value=True, label="Оставлять тихий оригинал звука под музыкой")
            orig_audio_vol_sl = gr.Slider(0.0, 0.6, value=DEFAULT_ORIG_AUDIO_MIX, step=0.05, label="Громкость оригинала под музыкой")
            dedup_sl = gr.Slider(0.75, 0.99, value=0.88, step=0.01, label="Порог повторов (ниже = разнообразнее)")

        # === TOP HEADER ===
        with gr.Row():
            with gr.Column(scale=4):
                gr.Markdown("# 🎬 AutoClip AI — Загрузка референсов и Авто-монтаж (0 токенов)")
            with gr.Column(scale=1, min_width=190):
                toggle_settings_btn = gr.Button("⚙️ Настройки", variant="secondary", size="lg")
                gr.HTML(_tip("Боковая панель настроек", "Открывает выезжающий список: реставрация старого аниме 80–90х, водяные знаки, кроп 9:16 и звук."))

        # === WORKSPACE TABS (DOWNLOADER <-> EDITOR) ===
        with gr.Tabs(selected="tab_download") as main_tabs:

            # ---------------- WORKSPACE 1: DOWNLOADER ----------------
            with gr.Tab("📥 1. Скачать референсы (YouTube / Ссылки)", id="tab_download"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.HTML(_tip("Ссылки на видео, аниме или музыку", "Поддерживаются YouTube, VK, Rutube, Twitch, аниме-сайты (авто-поиск плеера/потока), а также прямые ссылки на .m3u8 и .mp4. Если сайт с защитой Cloudflare/выбором серии — вставьте прямую ссылку на поток (.m3u8) или плеер."))
                        dl_urls_tb = gr.Textbox(
                            lines=3,
                            placeholder="https://www.youtube.com/watch?v=... или ссылка на аниме-сайт / .m3u8 / .mp4",
                            show_label=False,
                        )
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Качество и режим", "Для нарезки берите 1080p или 720p. Чтобы скачать музыку для клипа — выберите «Только музыка MP3»."))
                        dl_quality_dd = gr.Dropdown(
                            choices=[v["label"] for v in QUALITY_PRESETS.values()],
                            value=QUALITY_PRESETS["1080p"]["label"],
                            show_label=False,
                        )
                        dl_playlist_dd = gr.Dropdown(
                            choices=["Только одно видео", "Весь плейлист целиком"],
                            value="Только одно видео",
                            label="Плейлисты",
                        )
                        dl_cookies_dd = gr.Dropdown(
                            choices=["none", "chrome", "edge", "firefox"],
                            value="none",
                            label="Cookies браузера (если видео 18+)",
                        )

                gr.HTML(_tip("Куда сохранять референсы и готовые видео", "Нажмите «Выбрать папку на ПК» (например, F:/монтаж) — программа сама создаст внутри все подпапки (references/*, outputs, .cache), чтобы не забивать диск C:."))
                with gr.Row():
                    dl_preset_dd = gr.Dropdown(
                        choices=list(REFERENCE_SUBFOLDERS.keys()),
                        value=list(REFERENCE_SUBFOLDERS.keys())[0],
                        label="Подпапка (внутри выбранного хранилища)",
                        scale=2,
                    )
                    dl_folder_tb = gr.Textbox(
                        value=initial_dl_dir,
                        label="Текущий путь сохранения",
                        scale=3,
                    )
                    dl_pick_btn = gr.Button("📂 Выбрать папку на ПК", variant="secondary", scale=1)

                with gr.Row():
                    dl_inspect_btn = gr.Button("🔎 Проверить ссылку", variant="secondary")
                    dl_start_btn = gr.Button("⬇️ Скачать в выбранную папку", variant="primary", size="lg")
                    go_to_editor_btn = gr.Button("Перейти в Монтажёр →", variant="secondary")

                dl_status_md = gr.Markdown("")

                with gr.Accordion("🌐 Интерактивный ловец серий в браузере (для аниме-сайтов с плеерами)", open=True):
                    gr.HTML(_tip("Как работает ловец браузера", "Открывает обычное окно Chrome/Edge. Вы сами заходите на сайт, при необходимости проходите капчу, выбираете озвучку/серию и жмёте Play — программа сама ловит ссылки .m3u8/.mp4 и скачивает все отмеченные серии."))
                    with gr.Row():
                        br_open_btn = gr.Button("🌐 Открыть сайт в окне браузера", variant="primary")
                        br_refresh_btn = gr.Button("🔄 Показать пойманные серии", variant="secondary")
                        br_clear_btn = gr.Button("🧹 Очистить список", variant="secondary")
                        br_close_btn = gr.Button("✖️ Закрыть браузер", variant="secondary")
                    br_status_md = gr.Markdown("Нажмите «Открыть сайт в окне браузера», включите нужную серию (или по очереди несколько серий) и нажмите «Показать пойманные серии».")
                    br_streams_cb = gr.CheckboxGroup(label="Пойманные видеопотоки (можно отметить все серии)", choices=[], value=[])
                    br_download_btn = gr.Button("⬇️ Скачать отмеченные серии в выбранную папку", variant="primary")

                gr.Markdown("### 📁 Скачанные файлы в выбранной папке")
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Скачанные видео", "Отметьте нужные ролики и нажмите кнопку ниже — они сразу откроются в окне Авто-монтажа."))
                        dl_videos_cb = gr.CheckboxGroup(choices=init_videos, value=init_videos[:1], show_label=False)
                        send_vid_btn = gr.Button("✂️ Передать выбранные видео в Монтажёр →", variant="primary")
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Скачанная музыка (MP3)", "Отметьте треки и передайте их в звуковую дорожку Авто-монтажа для синхронизации по битам."))
                        dl_audios_cb = gr.CheckboxGroup(choices=init_audios, value=init_audios[:1], show_label=False)
                        send_aud_btn = gr.Button("🎵 Передать выбранную музыку в Монтажёр →", variant="secondary")
                dl_refresh_btn = gr.Button("🔄 Обновить список файлов в папке", variant="secondary", size="sm")

            # ---------------- WORKSPACE 2: AUTO EDITOR ----------------
            with gr.Tab("🎬 2. Авто-монтаж (Shorts / 5–15 мин)", id="tab_editor"):
                with gr.Row():
                    back_to_dl_btn = gr.Button("← 📥 Скачать ещё видео / музыку", variant="secondary", size="sm")

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML(_tip("1. Исходные видео", "Перетащите файлы с ПК или передайте их в 1 клик из вкладки «📥 Скачать референсы»."))
                        video_input = gr.File(
                            label="Видеофайлы",
                            file_count="multiple",
                            file_types=["video"],
                        )
                        video_info_md = gr.Markdown("Загрузите видео или передайте их из вкладки «📥 Скачать референсы».")

                    with gr.Column(scale=1):
                        gr.HTML(_tip("2. Музыка / Плейлист (необязательно)", "Если добавить трек — нарезка подстроится под биты и дропы музыки. Без музыки останется звук видео."))
                        music_input = gr.File(
                            label="Аудиофайлы (можно несколько для роликов 5–15 мин)",
                            file_count="multiple",
                            file_types=["audio"],
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Формат ролика", "Shorts (9:16) — вертикальный клип 15–60с. Полноценное (16:9) — горизонтальное видео 5–15 минут."))
                        format_dd = gr.Dropdown(
                            choices=list(FORMAT_PRESETS.keys()),
                            value="Shorts / Reels (9:16)",
                            show_label=False,
                        )
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Режим монтажа", "Пересортица — клип под ритм. Лучший отрезок — один цельный кусок экшена. Выжимка — краткий пересказ по порядку."))
                        mode_dd = gr.Dropdown(
                            choices=[
                                "Пересортица / Клип (Remix)",
                                "Один лучший отрезок (Peak Highlight)",
                                "Сюжетная выжимка (Smart Digest)",
                            ],
                            value="Пересортица / Клип (Remix)",
                            show_label=False,
                        )
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Длительность (сек)", "Сколько секунд должно идти готовое видео: 30–60 сек для Shorts, 300–900 сек (5–15 мин) для YouTube."))
                        duration_slider = gr.Slider(minimum=10, maximum=900, value=45, step=5, show_label=False)

                with gr.Accordion("✂️ Выбрать рабочие участки видео ползунками (по умолчанию — весь ролик)", open=False):
                    gr.HTML(_tip("Ограничение диапазона", "Сдвиньте ползунки От и До, чтобы нарезать только нужную часть фильма (например, без титров)."))
                    with gr.Row():
                        range_start_sl = gr.Slider(0, 100, value=0, step=0.5, label="От (сек)")
                        range_end_sl = gr.Slider(0, 100, value=100, step=0.5, label="До (сек)")
                    range_preview_md = gr.Markdown("")
                    with gr.Row():
                        preview_start_img = gr.Image(label="Кадр начала", height=140, interactive=False)
                        preview_end_img = gr.Image(label="Кадр конца", height=140, interactive=False)
                    with gr.Row():
                        add_range_btn = gr.Button("➕ Добавить участок", variant="secondary")
                        clear_ranges_btn = gr.Button("🗑️ Сбросить", variant="secondary")
                    ranges_list_md = gr.Markdown("По умолчанию берётся выбор ползунков (или всё видео).")

                with gr.Row():
                    with gr.Column(scale=1):
                        analyze_btn = gr.Button("🔍 1. Найти лучшие сцены", variant="primary", size="lg")
                        gr.HTML(_tip("Что делает кнопка 1", "Прогоняет видео через локальные векторы и анализ движения (0 токенов), строит график и превью сцен."))
                    with gr.Column(scale=1):
                        render_btn = gr.Button("🚀 2. Собрать финальное видео", variant="primary", size="lg")
                        gr.HTML(_tip("Что делает кнопка 2", "Склеивает выбранные сцены в MP4, применяет реставрацию аниме, кроп, удаление водяного знака и сводит музыку."))

                status_md = gr.Markdown("")
                dynamics_plot = gr.Plot(label="График динамики и выбранные моменты")

                with gr.Accordion("🎞️ Выбранные сцены (можно убрать лишнюю в 1 клик перед рендером)", open=True):
                    scene_gallery = gr.Gallery(
                        label="Превью сцен",
                        columns=4,
                        height=260,
                        object_fit="contain",
                        allow_preview=False,
                        preview=False,
                    )
                    scene_checkboxes = gr.CheckboxGroup(label="Активные сцены", choices=[], value=[])

                output_video = gr.Video(label="Готовый ролик")

        # === EVENTS ===
        def _toggle_sidebar(is_open: bool):
            new_state = not bool(is_open)
            return new_state, gr.Sidebar(open=new_state)

        toggle_settings_btn.click(
            fn=_toggle_sidebar,
            inputs=[state_sidebar_open],
            outputs=[state_sidebar_open, settings_sidebar],
        )
        close_settings_btn.click(
            fn=lambda: (False, gr.Sidebar(open=False)),
            outputs=[state_sidebar_open, settings_sidebar],
        )
        settings_sidebar.collapse(fn=lambda: False, outputs=[state_sidebar_open])
        settings_sidebar.expand(fn=lambda: True, outputs=[state_sidebar_open])

        # Workspace navigation
        go_to_editor_btn.click(fn=lambda: gr.Tabs(selected="tab_editor"), outputs=[main_tabs])
        back_to_dl_btn.click(fn=lambda: gr.Tabs(selected="tab_download"), outputs=[main_tabs])

        # Downloader events
        dl_preset_dd.change(
            fn=on_folder_preset_change,
            inputs=[dl_preset_dd],
            outputs=[dl_folder_tb, dl_videos_cb, dl_audios_cb, dl_status_md],
        )
        dl_pick_btn.click(
            fn=on_pick_folder,
            inputs=[dl_folder_tb, dl_preset_dd],
            outputs=[dl_folder_tb, dl_videos_cb, dl_audios_cb, dl_status_md],
        )
        dl_refresh_btn.click(
            fn=on_refresh_folder,
            inputs=[dl_folder_tb],
            outputs=[dl_videos_cb, dl_audios_cb],
        )
        dl_inspect_btn.click(
            fn=on_inspect_urls,
            inputs=[dl_urls_tb, dl_cookies_dd],
            outputs=[dl_status_md],
        )
        dl_start_btn.click(
            fn=on_download_media,
            inputs=[dl_urls_tb, dl_folder_tb, dl_quality_dd, dl_playlist_dd, dl_cookies_dd],
            outputs=[dl_status_md, dl_videos_cb, dl_audios_cb],
        )
        br_open_btn.click(
            fn=on_browser_open,
            inputs=[dl_urls_tb],
            outputs=[br_status_md, br_streams_cb],
        )
        br_refresh_btn.click(
            fn=on_browser_refresh,
            inputs=[],
            outputs=[br_status_md, br_streams_cb],
        )
        br_clear_btn.click(
            fn=on_browser_clear,
            inputs=[],
            outputs=[br_status_md, br_streams_cb],
        )
        br_close_btn.click(
            fn=on_browser_close,
            inputs=[],
            outputs=[br_status_md],
        )
        br_download_btn.click(
            fn=on_browser_download_selected,
            inputs=[br_streams_cb, dl_folder_tb],
            outputs=[br_status_md, dl_videos_cb, dl_audios_cb],
        )
        send_vid_btn.click(
            fn=send_videos_to_editor,
            inputs=[dl_videos_cb],
            outputs=[
                video_input,
                range_start_sl,
                range_end_sl,
                state_ranges,
                video_info_md,
                preview_start_img,
                preview_end_img,
                wm_editor,
                state_frame_shape,
                main_tabs,
            ],
        )
        send_aud_btn.click(
            fn=send_audios_to_editor,
            inputs=[dl_audios_cb],
            outputs=[music_input, main_tabs],
        )

        # Editor events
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

        format_dd.change(fn=lambda fmt: FORMAT_PRESETS[fmt].default_duration, inputs=[format_dd], outputs=[duration_slider])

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
                anime_mode_dd,
                anime_crop_4_3_cb,
                anime_native_fps_cb,
                anime_strength_sl,
                anime_scale_dd,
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
