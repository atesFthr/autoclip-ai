"""AutoClip AI — Clean Local Web UI (Gradio) with Downloader & Editor workspaces, slide-out settings & ? tooltips."""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from config import (
    BASE_DIR,
    DEFAULT_ORIG_AUDIO_MIX,
    FORMAT_PRESETS,
    REFERENCE_SUBFOLDERS,
    get_output_dir,
    get_storage_root,
    load_editor_settings,
    save_editor_settings,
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
from core.matcher import EditPlan, build_edit_plan, split_plan_into_batches
from core.media_utils import (
    detect_best_h264_encoder,
    extract_frame_at,
    format_time,
    make_clip_preview,
    make_fast_buffer_mp4,
    probe_video,
)
from core.music_analyzer import MusicAnalysis, analyze_music, prepare_music_track
from core.renderer import render_edit_plan
from core.smart_crop import render_capcut_preview_frame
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
/* Bright outline on selected scene card in the timeline gallery */
#scene-gallery button.thumbnail-item.selected,
#scene-gallery .thumbnail-item.selected,
#scene-gallery button[aria-selected="true"] {
    outline: 3px solid #3b82f6 !important;
    outline-offset: 2px !important;
    box-shadow: 0 0 0 4px rgba(59, 130, 246, 0.35) !important;
    border-radius: 8px !important;
}
.dur-badge {
    text-align: center;
    font-size: 1.02rem;
    font-weight: 700;
    color: #93c5fd;
    padding: 4px 10px;
    border-radius: 8px;
    background: rgba(59, 130, 246, 0.14);
    margin-bottom: 4px;
}
.mmss-pill {
    text-align: center;
    font-size: 0.92rem;
    font-weight: 600;
    color: #cbd5e1;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(148, 163, 184, 0.14);
    margin-bottom: 2px;
}
#output-video-box {
    max-width: 440px !important;
    margin: 0 auto !important;
}
"""

HOTKEYS_JS = """
() => {
    if (window.__autoclipHotkeysBound) return;
    window.__autoclipHotkeysBound = true;

    const clickBtn = (sel) => {
        const el = document.querySelector(sel + " button, " + sel);
        if (el) el.click();
    };

    document.addEventListener("keydown", (e) => {
        const tag = (document.activeElement && document.activeElement.tagName || "").toLowerCase();
        if (tag === "input" || tag === "textarea" || (document.activeElement && document.activeElement.isContentEditable)) {
            return;
        }
        // Delete key -> delete currently selected scene
        if (e.key === "Delete") {
            e.preventDefault();
            clickBtn("#btn-delete-clip");
            return;
        }
        // Ctrl+Z or Ctrl+Я (Russian layout) -> Undo
        if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.code === "KeyZ" || e.key.toLowerCase() === "z" || e.key.toLowerCase() === "я")) {
            e.preventDefault();
            clickBtn("#btn-undo-clip");
            return;
        }
        // ArrowLeft or Shift+Tab -> move selected scene left
        if (e.key === "ArrowLeft" || (e.key === "Tab" && e.shiftKey)) {
            const hasSelected = document.querySelector("#scene-gallery .selected, #scene-gallery [aria-selected='true']");
            if (hasSelected) {
                e.preventDefault();
                clickBtn("#btn-move-left");
            }
            return;
        }
        // ArrowRight or Tab -> move selected scene right
        if (e.key === "ArrowRight" || (e.key === "Tab" && !e.shiftKey)) {
            const hasSelected = document.querySelector("#scene-gallery .selected, #scene-gallery [aria-selected='true']");
            if (hasSelected) {
                e.preventDefault();
                clickBtn("#btn-move-right");
            }
        }
    });

    // Left-click horizontal drag on a gallery card -> move scene left/right
    let dragStartX = null;
    document.addEventListener("mousedown", (e) => {
        if (e.button === 0 && e.target && e.target.closest("#scene-gallery")) {
            dragStartX = e.clientX;
        } else {
            dragStartX = null;
        }
    });
    document.addEventListener("mouseup", (e) => {
        if (dragStartX === null) return;
        const dx = e.clientX - dragStartX;
        dragStartX = null;
        if (Math.abs(dx) >= 55 && e.target && e.target.closest("#scene-gallery")) {
            clickBtn(dx < 0 ? "#btn-move-left" : "#btn-move-right");
        }
    });

    // === Instant Mini-Player Controller: auto-loop, smart seek (start vs end-5s) & saved volume ===
    window.__autoclipWin = { start: 0, end: 0, offset: 0, active: false, lastNonce: "" };

    const getPreviewVideo = () => document.querySelector("#clip-preview-video video");

    const restoreSavedVolume = (vid) => {
        if (!vid) return;
        try {
            const savedVol = localStorage.getItem("autoclip_player_vol");
            const savedMuted = localStorage.getItem("autoclip_player_muted");
            if (savedVol !== null) vid.volume = Math.max(0, Math.min(1, parseFloat(savedVol)));
            if (savedMuted !== null) vid.muted = savedMuted === "true";
        } catch (err) {}
    };

    const bindVideoEvents = (vid) => {
        if (!vid || vid.__autoclipBound) return;
        vid.__autoclipBound = true;
        restoreSavedVolume(vid);

        vid.addEventListener("loadedmetadata", () => {
            restoreSavedVolume(vid);
            const w = window.__autoclipWin;
            if (w.active && w.end > w.start) {
                const target = Math.max(0, w.start - w.offset);
                if (Math.abs(vid.currentTime - target) > 0.3) {
                    vid.currentTime = target;
                }
                vid.play().catch(() => {});
            }
        });

        vid.addEventListener("volumechange", () => {
            try {
                localStorage.setItem("autoclip_player_vol", String(vid.volume));
                localStorage.setItem("autoclip_player_muted", String(vid.muted));
            } catch (err) {}
        });

        vid.addEventListener("seeking", () => {
            // User manually scrubbed the player -> do not yank them back to relStart!
            window.__autoclipWin.freeScrub = true;
        });

        vid.addEventListener("timeupdate", () => {
            const w = window.__autoclipWin;
            if (!w.active || w.end <= w.start || vid.seeking) return;
            const relStart = Math.max(0, w.start - w.offset);
            const relEnd = Math.max(relStart + 0.3, w.end - w.offset);
            // If user manually scrubbed outside the clip window, let them browse freely!
            if (w.freeScrub) {
                if (vid.currentTime >= relStart && vid.currentTime <= relEnd) {
                    w.freeScrub = false;
                } else {
                    return;
                }
            }
            if (vid.currentTime >= relEnd - 0.05) {
                vid.currentTime = relStart;
                if (vid.paused) vid.play().catch(() => {});
            }
        });

        vid.addEventListener("ended", () => {
            const w = window.__autoclipWin;
            if (!w.active || w.end <= w.start) return;
            w.freeScrub = false;
            vid.currentTime = Math.max(0, w.start - w.offset);
            vid.play().catch(() => {});
        });
    };

    const syncClipWindowFromDom = () => {
        const meta = document.querySelector("#clip-window-meta [data-clip-nonce]");
        const vid = getPreviewVideo();
        if (vid) bindVideoEvents(vid);
        if (!meta) return;

        const nonce = meta.getAttribute("data-clip-nonce") || "";
        if (nonce === window.__autoclipWin.lastNonce) return;

        const s = parseFloat(meta.getAttribute("data-start") || "0");
        const e = parseFloat(meta.getAttribute("data-end") || "0");
        const off = parseFloat(meta.getAttribute("data-offset") || "0");
        const seekMode = meta.getAttribute("data-seek") || "start";

        window.__autoclipWin = { start: s, end: e, offset: off, active: e > s, lastNonce: nonce, freeScrub: false };
        if (vid && e > s) {
            const relStart = Math.max(0, s - off);
            const relEnd = Math.max(relStart + 0.3, e - off);
            const seekTarget = seekMode === "end" ? Math.max(relStart, relEnd - 5.0) : relStart;
            if (vid.readyState >= 1) {
                vid.currentTime = seekTarget;
                vid.play().catch(() => {});
            }
        }
    };

    const observer = new MutationObserver(() => syncClipWindowFromDom());
    observer.observe(document.body, { childList: true, subtree: true, attributes: true });
    setInterval(syncClipWindowFromDom, 400);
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
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: format_time(x)))
    ax.set_xlabel("Время в видео (мин:сек)")
    ax.set_ylabel("Оценка")
    title = f"Карта динамики — выбрано {len(plan.clips)} сцен"
    if music:
        title += f" | Музыка: {music.bpm:.0f} BPM"
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    return fig


def _clip_label(c) -> str:
    return (
        f"#{c.clip_id} | {format_time(c.start)}–{format_time(c.end)} "
        f"({c.duration:.1f}с) | {c.phase} | score {c.score:.2f}"
    )


def _snapshot_plan(plan: EditPlan) -> List[Tuple[int, float, float, bool]]:
    return [(c.clip_id, float(c.start), float(c.end), bool(c.enabled)) for c in plan.clips]


def _restore_snapshot(plan: EditPlan, snap: List[Tuple[int, float, float, bool]]) -> None:
    clip_map = {c.clip_id: c for c in plan.clips}
    restored = []
    for cid, s, e, en in snap:
        if cid in clip_map:
            c = clip_map[cid]
            c.start, c.end, c.enabled = s, e, en
            restored.append(c)
    if restored:
        plan.clips = restored


def _build_gallery_and_choices(plan: EditPlan):
    gallery_items = []
    choices = []
    enabled_clips = [c for c in plan.clips if c.enabled]
    for c in enabled_clips:
        mid_t = 0.5 * (c.start + c.end)
        thumb = extract_frame_at(c.video_path, mid_t)
        lbl = _clip_label(c)
        choices.append(lbl)
        if thumb is not None:
            gallery_items.append((thumb, lbl))
    return gallery_items, choices


def _resolve_crop_mode(label: str) -> str:
    txt = label or ""
    if "Чёрные полосы" in txt:
        return "letterbox"
    if "Размытый фон" in txt:
        return "blur_bg"
    return "smart_track"


def _format_duration_badge(seconds: float) -> str:
    return f'<div class="dur-badge">⏱️ 00:00 — {format_time(seconds)}</div>'


def _format_mmss_pill(prefix: str, seconds: float, total: Optional[float] = None) -> str:
    if total is not None and total > 0:
        return f'<div class="mmss-pill">{prefix}: <b>{format_time(seconds)}</b> / {format_time(total)}</div>'
    return f'<div class="mmss-pill">{prefix}: <b>{format_time(seconds)}</b></div>'


def _format_plan_summary_md(plan: Optional[EditPlan], split_multi: bool, max_short_sec: float) -> str:
    if plan is None or not plan.clips:
        return ""
    enabled = [c for c in plan.clips if c.enabled]
    total_dur = sum(c.duration for c in enabled)
    base = f"📊 **Активных сцен:** {len(enabled)} | **Суммарное время:** `{format_time(total_dur)}` ({total_dur:.1f}с)"
    if split_multi and total_dur > max_short_sec:
        batches = split_plan_into_batches(plan, max_batch_sec=max_short_sec)
        parts_txt = ", ".join(
            f"Ролик #{i + 1}: `{format_time(b.total_duration)}` ({len(b.clips)} сц.)"
            for i, b in enumerate(batches)
        )
        return f"{base}\n\n📦 **Пакетная разбивка (до {format_time(max_short_sec)} каждый):** соберётся **{len(batches)} роликов** → {parts_txt}"
    return base


def _clip_window_meta_html(start: float, end: float, offset: float = 0.0, seek_mode: str = "start") -> str:
    dur = max(0.0, float(end) - float(start))
    nonce = f"{time.time_ns()}"
    mode_txt = "начало" if seek_mode == "start" else "последние 5с до конца"
    return (
        f'<div data-clip-nonce="{nonce}" data-start="{start:.2f}" data-end="{end:.2f}" '
        f'data-offset="{offset:.2f}" data-seek="{seek_mode}" '
        f'style="font-size:0.88rem;color:#93c5fd;margin:2px 0;">'
        f'🔁 Авто-повтор: <b>{format_time(start)} — {format_time(end)}</b> ({dur:.1f}с) | переход: {mode_txt}'
        f"</div>"
    )


def _prepare_instant_preview_source(video_path: str, start: float, end: float) -> Tuple[Optional[str], float]:
    """Build a fast ±2 min stream-copied MP4 buffer with +faststart so Gradio player always shows real duration (no NaN:NaN)."""
    vinfo = probe_video(video_path)
    buf_start = max(0.0, float(start) - 120.0)
    buf_end = min(vinfo.duration, float(end) + 120.0)
    prev_dir = BASE_DIR / ".cache" / "previews"
    p = Path(video_path)
    out_p = prev_dir / f"buf_{abs(hash((p.name, p.stat().st_size))) % 100000}_{int(buf_start)}_{int(buf_end)}.mp4"
    if out_p.exists() and out_p.stat().st_size > 2000:
        return str(out_p), buf_start
    built = make_fast_buffer_mp4(video_path, buf_start, buf_end, out_p)
    return (str(built), buf_start) if built else (str(p), 0.0)


def on_scene_selected(
    plan: Optional[EditPlan],
    format_key: str,
    crop_mode_label: str,
    zoom_pct: float,
    pan_x_pct: float,
    pan_y_pct: float,
    evt: gr.SelectData,
):
    """When user clicks a scene card: outline it, load instant zero-reencode player, sync CapCut preview & trim sliders."""
    if plan is None or not plan.clips:
        return -1, 0.0, None, gr.update(), gr.update(), "", "", "Сначала нажмите «1. Найти лучшие сцены».", "", gr.update(), gr.update()
    enabled = [c for c in plan.clips if c.enabled]
    idx = int(evt.index) if evt and evt.index is not None else -1
    if idx < 0 or idx >= len(enabled):
        return -1, 0.0, None, gr.update(), gr.update(), "", "", "Выберите сцену кликом по картинке.", "", gr.update(), gr.update()

    clip = enabled[idx]
    vinfo = probe_video(clip.video_path)
    max_dur = max(clip.end + 1.0, round(vinfo.duration, 1))
    preview_path, buf_offset = _prepare_instant_preview_source(clip.video_path, clip.start, clip.end)

    scene_frame = extract_frame_at(clip.video_path, 0.5 * (clip.start + clip.end))
    cc_prev = on_update_capcut_preview(scene_frame, format_key, crop_mode_label, zoom_pct, pan_x_pct, pan_y_pct)

    info_md = (
        f"**Выбрана сцена #{clip.clip_id}** (позиция **{idx + 1}/{len(enabled)}**, `{Path(clip.video_path).name}`) | "
        f"`{format_time(clip.start)} — {format_time(clip.end)}` (**{format_time(clip.duration)}**) | "
        "Кнопки `±1с` и ползунки перематывают **мгновенно без перезаписи**!"
    )
    meta_html = _clip_window_meta_html(clip.start, clip.end, offset=buf_offset, seek_mode="start")
    return (
        clip.clip_id,
        buf_offset,
        preview_path,
        gr.update(minimum=0.0, maximum=max_dur, value=round(clip.start, 2), step=0.1),
        gr.update(minimum=0.0, maximum=max_dur, value=round(clip.end, 2), step=0.1),
        _format_mmss_pill("Начало", clip.start, max_dur),
        _format_mmss_pill("Конец", clip.end, max_dur),
        info_md,
        meta_html,
        scene_frame,
        cc_prev,
    )


def on_move_selected_clip(
    plan: Optional[EditPlan],
    selected_clip_id: int,
    direction: int,
    undo_stack: List,
    analyzed_first: Optional[AnalyzedVideo],
    music_cached: Optional[MusicAnalysis],
):
    """Move selected scene left (-1) or right (+1) among enabled clips with full undo support."""
    if plan is None or selected_clip_id < 0:
        return plan, undo_stack, gr.update(), gr.update(), gr.update(), "Кликните по сцене в галерее, чтобы её переставить."

    enabled_indices = [i for i, c in enumerate(plan.clips) if c.enabled]
    pos = next((k for k, idx in enumerate(enabled_indices) if plan.clips[idx].clip_id == selected_clip_id), -1)
    if pos < 0:
        return plan, undo_stack, gr.update(), gr.update(), gr.update(), "Выбранная сцена не найдена."

    new_pos = pos + int(direction)
    if new_pos < 0 or new_pos >= len(enabled_indices):
        edge = "в самом начале" if direction < 0 else "в самом конце"
        return plan, undo_stack, gr.update(), gr.update(), gr.update(), f"Сцена #{selected_clip_id} уже {edge} списка."

    new_stack = list(undo_stack or []) + [_snapshot_plan(plan)]
    i_a, i_b = enabled_indices[pos], enabled_indices[new_pos]
    plan.clips[i_a], plan.clips[i_b] = plan.clips[i_b], plan.clips[i_a]

    gallery_items, choices = _build_gallery_and_choices(plan)
    fig = _plot_dynamics(analyzed_first, music_cached, plan) if analyzed_first is not None else gr.update()
    msg = (
        f"🔀 Сцена **#{selected_clip_id}** перемещена на позицию **{new_pos + 1}/{len(enabled_indices)}** "
        "(можно отменить через `Ctrl+Z / Я`)."
    )
    return (
        plan,
        new_stack,
        gallery_items,
        gr.update(choices=choices, value=choices),
        fig,
        msg,
    )


def on_apply_clip_trim(
    plan: Optional[EditPlan],
    selected_clip_id: int,
    new_start: float,
    new_end: float,
    undo_stack: List,
    analyzed_first: Optional[AnalyzedVideo],
    music_cached: Optional[MusicAnalysis],
    split_multi: bool,
    max_batch_sec: float,
):
    if plan is None or not plan.clips:
        gr.Warning("Сначала нажмите «1. Найти лучшие сцены».")
        return (
            plan,
            undo_stack,
            gr.update(),
            gr.update(),
            gr.update(),
            "⚠️ Сначала нажмите **«🔍 1. Найти лучшие сцены»**, затем выберите нужную карточку слева.",
            gr.update(),
        )
    if selected_clip_id is None or int(selected_clip_id) < 0:
        gr.Warning("Сначала кликните ЛКМ по нужной сцене в галерее слева.")
        return (
            plan,
            undo_stack,
            gr.update(),
            gr.update(),
            gr.update(),
            "⚠️ Сначала **кликните ЛКМ по нужной сцене** в галерее слева, чтобы сохранить её границы.",
            gr.update(),
        )
    clip = next((c for c in plan.clips if c.clip_id == int(selected_clip_id) and c.enabled), None)
    if clip is None:
        gr.Warning("Выбранная сцена уже удалена или не найдена. Кликните по другой сцене слева.")
        return (
            plan,
            undo_stack,
            gr.update(),
            gr.update(),
            gr.update(),
            "⚠️ Выбранная сцена уже удалена или не найдена. **Кликните ЛКМ по любой сцене слева.**",
            gr.update(),
        )

    raw_s = clip.start if new_start is None else float(new_start)
    raw_e = clip.end if new_end is None else float(new_end)
    s = max(0.0, raw_s)
    e = max(s + 0.4, raw_e)
    try:
        vinfo = probe_video(clip.video_path)
        if vinfo.duration > 0:
            e = min(e, max(s + 0.4, vinfo.duration))
    except Exception:
        pass

    new_stack = list(undo_stack or []) + [_snapshot_plan(plan)]
    clip.start = s
    clip.end = e

    gallery_items, choices = _build_gallery_and_choices(plan)
    fig = _plot_dynamics(analyzed_first, music_cached, plan) if analyzed_first is not None else gr.update()
    summary_md = _format_plan_summary_md(plan, split_multi, max_batch_sec)
    info_md = (
        f"✅ Границы сцены **#{clip.clip_id}** сохранены: `{format_time(s)} — {format_time(e)}` (**{clip.duration:.1f}с**) | "
        f"Итого клип: ~**{format_time(plan.total_duration)}**"
    )
    return (
        plan,
        new_stack,
        gallery_items,
        gr.update(choices=choices, value=choices),
        fig,
        info_md,
        summary_md,
    )


def on_nudge_trim(start_val: float, end_val: float, delta_start: float, delta_end: float, buf_offset: float):
    ns = max(0.0, round(float(start_val) + delta_start, 2))
    ne = max(ns + 0.4, round(float(end_val) + delta_end, 2))
    seek_mode = "end" if abs(delta_end) > 0 else "start"
    return (
        ns,
        ne,
        _format_mmss_pill("Начало", ns),
        _format_mmss_pill("Конец", ne),
        _clip_window_meta_html(ns, ne, offset=float(buf_offset or 0.0), seek_mode=seek_mode),
    )


def on_delete_selected_clip(
    plan: Optional[EditPlan],
    selected_clip_id: int,
    undo_stack: List,
    analyzed_first: Optional[AnalyzedVideo],
    music_cached: Optional[MusicAnalysis],
):
    if plan is None or selected_clip_id < 0:
        return plan, undo_stack, -1, None, gr.update(), gr.update(), gr.update(), "Кликните по сцене в галерее, чтобы её удалить."

    clip = next((c for c in plan.clips if c.clip_id == selected_clip_id and c.enabled), None)
    if clip is None:
        return plan, undo_stack, -1, None, gr.update(), gr.update(), gr.update(), "Сцена уже удалена."

    new_stack = list(undo_stack or []) + [_snapshot_plan(plan)]
    clip.enabled = False

    gallery_items, choices = _build_gallery_and_choices(plan)
    fig = _plot_dynamics(analyzed_first, music_cached, plan) if analyzed_first is not None else gr.update()
    msg = (
        f"🗑️ Сцена **#{clip.clip_id}** удалена (осталось **{len(choices)}** сцен, ~**{plan.total_duration:.1f}с**). "
        "Нажмите **`Ctrl+Z` / `Ctrl+Я`** или кнопку «↩️ Отменить», чтобы вернуть её."
    )
    return (
        plan,
        new_stack,
        -1,
        None,
        gallery_items,
        gr.update(choices=choices, value=choices),
        fig,
        msg,
    )


def on_undo_clip_edit(
    plan: Optional[EditPlan],
    undo_stack: List,
    analyzed_first: Optional[AnalyzedVideo],
    music_cached: Optional[MusicAnalysis],
):
    if plan is None or not undo_stack:
        return plan, undo_stack, gr.update(), gr.update(), gr.update(), "Нечего отменять."

    new_stack = list(undo_stack)
    last_snap = new_stack.pop()
    _restore_snapshot(plan, last_snap)

    gallery_items, choices = _build_gallery_and_choices(plan)
    fig = _plot_dynamics(analyzed_first, music_cached, plan) if analyzed_first is not None else gr.update()
    msg = f"↩️ Действие отменено! Активных сцен: **{len(choices)}** (~**{plan.total_duration:.1f}с**)."
    return (
        plan,
        new_stack,
        gallery_items,
        gr.update(choices=choices, value=choices),
        fig,
        msg,
    )


def run_analysis_and_plan(
    video_files,
    music_files,
    use_custom_ranges: bool,
    range_start: float,
    range_end: float,
    saved_ranges: List[List[float]],
    format_key: str,
    mode: str,
    target_duration: float,
    use_speech_guard: bool,
    dedup_threshold: float,
    scene_min_sec: float = 40.0,
    scene_max_sec: float = 90.0,
    progress=gr.Progress(),
):
    v_paths = _extract_file_paths(video_files)
    if not v_paths:
        raise gr.Error("Сначала загрузите видео или передайте его из вкладки скачивания!")

    m_paths = _extract_file_paths(music_files)

    primary_ranges: Optional[List[Tuple[float, float]]] = None
    if saved_ranges:
        primary_ranges = [(float(r[0]), float(r[1])) for r in saved_ranges]
    elif use_custom_ranges and range_end > range_start + 0.5:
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
        scene_min_sec=float(scene_min_sec),
        scene_max_sec=float(scene_max_sec),
    )

    gallery_items, choices = _build_gallery_and_choices(plan)

    fig = _plot_dynamics(analyzed[0], music_analysis, plan)
    encoder = detect_best_h264_encoder("auto")
    status = (
        f"Готов план: **{len(plan.clips)} сцен**, ~**{plan.total_duration:.1f}с** "
        f"| Энкодер: `{encoder}`"
    )
    if music_analysis:
        status += f" | Музыка: **{music_analysis.bpm:.0f} BPM**"

    progress(1.0, desc="Готово!")
    return (
        plan,
        analyzed[0],
        music_analysis,
        [],
        -1,
        None,
        fig,
        gallery_items,
        gr.update(choices=choices, value=choices),
        status,
    )


def on_update_capcut_preview(
    frame_rgb,
    format_key: str,
    crop_mode_label: str,
    zoom_pct: float,
    pan_x_pct: float,
    pan_y_pct: float,
):
    if frame_rgb is None:
        return None
    preset = FORMAT_PRESETS.get(format_key, FORMAT_PRESETS["Shorts / Reels (9:16)"])
    crop_mode = _resolve_crop_mode(crop_mode_label)
    return render_capcut_preview_frame(
        frame_rgb=frame_rgb,
        dst_w=preset.width,
        dst_h=preset.height,
        crop_mode=crop_mode,
        zoom=float(zoom_pct) / 100.0,
        pan_x=float(pan_x_pct) / 100.0,
        pan_y=float(pan_y_pct) / 100.0,
        show_guides=True,
    )


def run_final_render(
    plan: Optional[EditPlan],
    selected_labels: List[str],
    split_multi: bool,
    max_batch_sec: float,
    crop_mode_label: str,
    crop_zoom_pct: float,
    crop_pan_x_pct: float,
    crop_pan_y_pct: float,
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
        if not c.enabled:
            continue
        label = _clip_label(c)
        c.enabled = (label in selected_set) if selected_set else True

    crop_mode = _resolve_crop_mode(crop_mode_label)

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

    if split_multi and plan.total_duration > float(max_batch_sec):
        batches = split_plan_into_batches(plan, max_batch_sec=float(max_batch_sec))
    else:
        batches = [plan]

    ts = int(time.time())
    rendered_paths: List[str] = []
    out_dir = get_output_dir()

    for b_idx, batch_plan in enumerate(batches, start=1):
        suffix_part = f"_part{b_idx:02d}" if len(batches) > 1 else ""
        out_path = out_dir / f"autoclip_{ts}{suffix_part}.mp4"

        def _cb(frac: float, msg: str, bi=b_idx, bt=len(batches)):
            overall = ((bi - 1) + frac) / max(1, bt)
            prefix = f"[Ролик {bi}/{bt}] " if bt > 1 else ""
            progress(overall, desc=f"{prefix}{msg}")

        render_edit_plan(
            plan=batch_plan,
            output_path=out_path,
            crop_mode=crop_mode,
            crop_zoom=float(crop_zoom_pct) / 100.0,
            crop_pan_x=float(crop_pan_x_pct) / 100.0,
            crop_pan_y=float(crop_pan_y_pct) / 100.0,
            watermark=wm_cfg,
            anime_enhance=anime_cfg,
            keep_original_audio=bool(keep_orig_audio),
            orig_audio_volume=float(orig_audio_vol),
            progress_cb=_cb,
        )
        rendered_paths.append(str(out_path))

    extras = []
    if anime_mode != "Выкл":
        extras.append(f"Аниме: `{anime_mode}`")
    if wm_mode != "Выкл":
        extras.append(f"Водяной знак: `{wm_mode}` ({len(boxes)} обл.)")
    suffix = (" | " + " | ".join(extras)) if extras else ""

    if len(rendered_paths) > 1:
        files_md = "\n".join(f"- Ролик #{i + 1}: `{p}`" for i, p in enumerate(rendered_paths))
        status_txt = f"✅ **Собрано {len(rendered_paths)} роликов**{suffix}:\n{files_md}"
    else:
        status_txt = f"✅ Видео готово: `{rendered_paths[0]}`{suffix}"

    return (
        rendered_paths[0],
        gr.update(choices=rendered_paths, value=rendered_paths[0], visible=len(rendered_paths) > 1),
        status_txt,
    )


def build_ui() -> gr.Blocks:
    realesrgan_ready = find_realesrgan_exe() is not None
    realesrgan_badge = (
        "✅ Real-ESRGAN Vulkan готов (RX 570)"
        if realesrgan_ready
        else "ℹ️ Real-ESRGAN не найден (будет FFmpeg-реставрация)"
    )
    initial_dl_dir = load_saved_download_dir()
    init_videos, init_audios = list_media_in_folder(initial_dl_dir)
    saved_cfg = load_editor_settings()

    with gr.Blocks(title="AutoClip AI — Загрузка и Авто-монтаж") as demo:
        gr.HTML(f"<style>{CUSTOM_CSS}</style>")

        state_ranges = gr.State([])
        state_plan = gr.State(None)
        state_analyzed_first = gr.State(None)
        state_music_analysis = gr.State(None)
        state_undo_stack = gr.State([])
        state_selected_clip_id = gr.State(-1)
        state_buf_offset = gr.State(0.0)
        state_preview_frame = gr.State(None)
        state_frame_shape = gr.State((1080, 1920))
        state_sidebar_open = gr.State(False)

        # === SLIDE-OUT SETTINGS DRAWER (RIGHT SIDEBAR) ===
        with gr.Sidebar(open=False, position="right", width=440) as settings_sidebar:
            with gr.Row():
                gr.Markdown("## ⚙️ Настройки монтажа")
                close_settings_btn = gr.Button("✖️ Закрыть", variant="secondary", size="sm")
            gr.Markdown("Все тонкие галочки собраны здесь, чтобы не перегружать рабочие экраны.")

            gr.HTML(_tip("✨ Улучшение старого аниме (OVA 80–90х)", "Убирает мыло 360p, дымку VHS и делает контуры чёткими без добавления лишних кадров. Настройки сохраняются автоматически."))
            anime_mode_dd = gr.Dropdown(
                choices=[
                    "Выкл",
                    "Быстрая аниме-реставрация (FFmpeg)",
                    "AI Апскейл (Real-ESRGAN Vulkan)",
                ],
                value=str(saved_cfg["anime_mode"]),
                label="Режим улучшения картинки",
            )
            gr.Markdown(f"<small>{realesrgan_badge}</small>")
            anime_crop_4_3_cb = gr.Checkbox(value=bool(saved_cfg["anime_crop_4_3"]), label="Убирать чёрные полосы 4:3 по бокам")
            gr.HTML(_tip("Родной FPS и резкость", "Сохраняет оригинальные 24 кадра/сек (без «мыльной» интерполяции 60fps)."))
            anime_native_fps_cb = gr.Checkbox(value=bool(saved_cfg["anime_native_fps"]), label="Сохранять родной FPS (не увеличивать кадры)")
            with gr.Row():
                anime_strength_sl = gr.Slider(0.5, 1.5, value=float(saved_cfg["anime_strength"]), step=0.1, label="Сила резкости")
                anime_scale_dd = gr.Dropdown(choices=[2, 4], value=int(saved_cfg["anime_scale"]), label="AI масштаб (x2 / x4)")

            gr.Markdown("---")

            gr.HTML(_tip("📐 Кадрирование и скалярность (как в CapCut)", "«Чёрные полосы сверху и снизу» сохраняют больше ширины кадра и чёткость. Ползунок скалярности плавно меняет размер видео между полосами. Все значения сохраняются для следующих видео!"))
            crop_mode_dd = gr.Dropdown(
                choices=[
                    "Чёрные полосы сверху и снизу (кино-формат, чётче)",
                    "Авто-трекинг объекта/лица (9:16 без пустых полей)",
                    "Размытый фон (весь широкий кадр по центру)",
                ],
                value=str(saved_cfg["crop_mode"]),
                label="Режим рамки",
            )
            capcut_preview_img = gr.Image(
                label="📱 Живое превью кадра (как в CapCut)",
                height=300,
                interactive=False,
            )
            crop_zoom_sl = gr.Slider(50, 250, value=float(saved_cfg["crop_zoom"]), step=5, label="🔍 Скалярность / Масштаб (%)")
            with gr.Row():
                crop_pan_x_sl = gr.Slider(-100, 100, value=float(saved_cfg["crop_pan_x"]), step=5, label="↔️ Сдвиг X (%)")
                crop_pan_y_sl = gr.Slider(-100, 100, value=float(saved_cfg["crop_pan_y"]), step=5, label="↕️ Сдвиг Y (%)")
            reset_crop_btn = gr.Button("↺ Сбросить масштаб и позицию", variant="secondary", size="sm")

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

            gr.HTML(_tip("🔊 Звук и разнообразие кадров", "Настройки звука сохраняются автоматически — не нужно выставлять их заново при каждом запуске."))
            speech_guard_cb = gr.Checkbox(value=bool(saved_cfg["speech_guard"]), label="Speech Guard (не обрывать фразы)")
            keep_orig_audio_cb = gr.Checkbox(value=bool(saved_cfg["keep_orig_audio"]), label="Оставлять тихий оригинал звука под музыкой")
            orig_audio_vol_sl = gr.Slider(0.0, 0.6, value=float(saved_cfg["orig_audio_vol"]), step=0.05, label="Громкость оригинала под музыкой")
            dedup_sl = gr.Slider(0.75, 0.99, value=float(saved_cfg["dedup_threshold"]), step=0.01, label="Порог повторов (ниже = разнообразнее)")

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
                        gr.HTML(_tip("Режим монтажа", "«Цельные сцены» — без 1-секундных обрывков! Автоматически подбирает естественную длину каждой сцены от 00:40 до 01:30 (12 мин → 3–4 сцены, 24 мин → 7–8 сцен, 2 часа → ~34 сцены)."))
                        mode_dd = gr.Dropdown(
                            choices=[
                                "🎬 Цельные сцены (без дробления, авто-кол-во)",
                                "Пересортица / Клип (Remix)",
                                "Один лучший отрезок (Peak Highlight)",
                                "Сюжетная выжимка (Smart Digest)",
                            ],
                            value=str(saved_cfg.get("montage_mode", "🎬 Цельные сцены (без дробления, авто-кол-во)")),
                            show_label=False,
                        )
                    with gr.Column(scale=1):
                        gr.HTML(_tip("Общая длительность подборки", "Двигайте ползунок влево/вправо — по центру сразу видно время в формате мин:сек (00:00 — 02:45). Если включить пакетную разбивку ниже, программа сама нарежет несколько Shorts подряд!"))
                        duration_badge_html = gr.HTML(_format_duration_badge(45))
                        duration_slider = gr.Slider(minimum=10, maximum=900, value=45, step=5, show_label=False)

                with gr.Row():
                    with gr.Column(scale=1):
                        split_multi_cb = gr.Checkbox(
                            value=bool(saved_cfg["split_multi"]),
                            label="📦 Авто-разбивка на несколько Shorts/роликов (если суммарное время больше лимита)",
                        )
                    with gr.Column(scale=1):
                        max_batch_badge_html = gr.HTML(_format_mmss_pill("Макс. длина одного ролика", float(saved_cfg["max_batch_sec"]), 180.0))
                        max_batch_sl = gr.Slider(
                            minimum=15,
                            maximum=180,
                            value=float(saved_cfg["max_batch_sec"]),
                            step=1,
                            show_label=False,
                        )
                with gr.Row():
                    with gr.Column(scale=1):
                        scene_min_pill = gr.HTML(_format_mmss_pill("Мин. длина цельной сцены", float(saved_cfg.get("scene_min_sec", 40))))
                        scene_min_sl = gr.Slider(10, 90, value=float(saved_cfg.get("scene_min_sec", 40)), step=1, show_label=False)
                    with gr.Column(scale=1):
                        scene_max_pill = gr.HTML(_format_mmss_pill("Макс. длина цельной сцены", float(saved_cfg.get("scene_max_sec", 90))))
                        scene_max_sl = gr.Slider(20, 180, value=float(saved_cfg.get("scene_max_sec", 90)), step=1, show_label=False)

                with gr.Accordion("✂️ Выбрать рабочие участки видео ползунками (по умолчанию — весь ролик)", open=False):
                    gr.HTML(_tip("Ограничение диапазона", "Включите галочку ниже, если хотите нарезать только часть фильма (например, без титров). Когда галочка выключена — программа гарантированно анализирует ВСЁ видео целиком."))
                    use_custom_ranges_cb = gr.Checkbox(
                        value=False,
                        label="✂️ Ограничить анализ выбранными ползунками (выкл = ВСЁ видео целиком)",
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            range_start_pill = gr.HTML(_format_mmss_pill("От", 0.0))
                            range_start_sl = gr.Slider(0, 100, value=0, step=0.5, show_label=False)
                        with gr.Column(scale=1):
                            range_end_pill = gr.HTML(_format_mmss_pill("До", 100.0))
                            range_end_sl = gr.Slider(0, 100, value=100, step=0.5, show_label=False)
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
                plan_summary_md = gr.Markdown("")
                dynamics_plot = gr.Plot(label="График динамики и выбранные моменты")

                with gr.Accordion("🎞️ Выбранные сцены — кликните по кадру для просмотра, подрезки, перестановки (←/→/Tab/ЛКМ), Delete / Ctrl+Z", open=True):
                    gr.HTML(_tip("Интерактивный редактор сцен", "ЛКМ по кадру выделяет его синей рамкой, открывает мини-видео и обновляет превью CapCut. Перестановка: потяните ЛКМ влево/вправо, нажмите ← / → или Tab. Удалить: Delete. Отмена: Ctrl+Z / Ctrl+Я."))
                    with gr.Row():
                        with gr.Column(scale=3):
                            scene_gallery = gr.Gallery(
                                label="Лента сцен (кликните для просмотра, потяните ЛКМ или ←/→/Tab для перестановки)",
                                elem_id="scene-gallery",
                                columns=4,
                                height=280,
                                object_fit="contain",
                                allow_preview=False,
                                preview=False,
                            )
                            with gr.Row():
                                move_left_btn = gr.Button(
                                    "⬅️ Влево (← / Shift+Tab)",
                                    variant="secondary",
                                    size="sm",
                                    elem_id="btn-move-left",
                                )
                                move_right_btn = gr.Button(
                                    "➡️ Вправо (→ / Tab)",
                                    variant="secondary",
                                    size="sm",
                                    elem_id="btn-move-right",
                                )
                                delete_clip_btn = gr.Button(
                                    "🗑️ Удалить (Del)",
                                    variant="stop",
                                    size="sm",
                                    elem_id="btn-delete-clip",
                                )
                                undo_clip_btn = gr.Button(
                                    "↩️ Отменить (Ctrl+Z/Я)",
                                    variant="secondary",
                                    size="sm",
                                    elem_id="btn-undo-clip",
                                )
                        with gr.Column(scale=2):
                            clip_inspector_md = gr.Markdown("👆 Просто **кликните ЛКМ** по любой картинке слева — фрагмент сразу откроется здесь с авто-повтором и мгновенной подрезкой.")
                            clip_window_meta_html = gr.HTML("", elem_id="clip-window-meta")
                            clip_preview_video = gr.Video(
                                label="🎬 Мини-просмотр выбранного момента (авто-повтор + сохранение громкости)",
                                elem_id="clip-preview-video",
                                height=220,
                                autoplay=True,
                            )
                            with gr.Row():
                                with gr.Column(scale=1):
                                    clip_start_pill = gr.HTML(_format_mmss_pill("Начало", 0.0))
                                    clip_start_sl = gr.Slider(0.0, 100.0, value=0.0, step=0.1, show_label=False)
                                with gr.Column(scale=1):
                                    clip_end_pill = gr.HTML(_format_mmss_pill("Конец", 5.0))
                                    clip_end_sl = gr.Slider(0.0, 100.0, value=5.0, step=0.1, show_label=False)
                            with gr.Row():
                                nudge_s_minus = gr.Button("⏪ Начало -1с", size="sm")
                                nudge_s_plus = gr.Button("⏩ Начало +1с", size="sm")
                            with gr.Row():
                                nudge_e_minus = gr.Button("⏪ Конец -1с", size="sm")
                                nudge_e_plus = gr.Button("⏩ Конец +1с", size="sm")
                            apply_trim_btn = gr.Button("✅ Сохранить границы сцены в монтаж", variant="primary", size="sm")

                    with gr.Accordion("☑️ Список галочек всех сцен", open=False):
                        scene_checkboxes = gr.CheckboxGroup(label="Активные сцены", choices=[], value=[])

                rendered_batch_dd = gr.Dropdown(
                    label="🎞️ Готовые ролики (выберите любой для просмотра)",
                    choices=[],
                    value=None,
                    visible=False,
                )
                output_video = gr.Video(
                    label="Готовый ролик",
                    height=440,
                    elem_id="output-video-box",
                )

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
        def _handle_video_change(files, fmt, cmode, zm, px, py):
            r_s, r_e, s_r, info_m, f_s, f_e, wm_f, f_sh = on_videos_uploaded(files)
            cc_prev = on_update_capcut_preview(f_s, fmt, cmode, zm, px, py)
            return r_s, r_e, s_r, info_m, f_s, f_e, wm_f, f_sh, f_s, cc_prev

        send_vid_btn.click(
            fn=lambda vids, fmt, cmode, zm, px, py: (
                vids,
                *_handle_video_change(vids, fmt, cmode, zm, px, py),
                gr.Tabs(selected="tab_editor"),
            ),
            inputs=[dl_videos_cb, format_dd, crop_mode_dd, crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl],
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
                state_preview_frame,
                capcut_preview_img,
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
            fn=_handle_video_change,
            inputs=[video_input, format_dd, crop_mode_dd, crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl],
            outputs=[
                range_start_sl,
                range_end_sl,
                state_ranges,
                video_info_md,
                preview_start_img,
                preview_end_img,
                wm_editor,
                state_frame_shape,
                state_preview_frame,
                capcut_preview_img,
            ],
        )

        # Live CapCut-style preview updates when moving zoom/pan/format/crop_mode
        for ctrl in (crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl, crop_mode_dd, format_dd):
            ctrl.change(
                fn=on_update_capcut_preview,
                inputs=[state_preview_frame, format_dd, crop_mode_dd, crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl],
                outputs=[capcut_preview_img],
            )
        reset_crop_btn.click(
            fn=lambda fr, fmt, cmode: (
                100,
                0,
                0,
                on_update_capcut_preview(fr, fmt, cmode, 100, 0, 0),
            ),
            inputs=[state_preview_frame, format_dd, crop_mode_dd],
            outputs=[crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl, capcut_preview_img],
        )

        range_start_sl.input(fn=lambda s: _format_mmss_pill("От", s), inputs=[range_start_sl], outputs=[range_start_pill])
        range_end_sl.input(fn=lambda e: _format_mmss_pill("До", e), inputs=[range_end_sl], outputs=[range_end_pill])
        range_start_sl.change(fn=lambda s: _format_mmss_pill("От", s), inputs=[range_start_sl], outputs=[range_start_pill])
        range_end_sl.change(fn=lambda e: _format_mmss_pill("До", e), inputs=[range_end_sl], outputs=[range_end_pill])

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
            d = FORMAT_PRESETS[fmt].default_duration
            return d, _format_duration_badge(d)

        format_dd.change(fn=_on_format_change, inputs=[format_dd], outputs=[duration_slider, duration_badge_html])
        duration_slider.input(fn=_format_duration_badge, inputs=[duration_slider], outputs=[duration_badge_html])
        duration_slider.change(fn=_format_duration_badge, inputs=[duration_slider], outputs=[duration_badge_html])
        max_batch_sl.input(fn=lambda v: _format_mmss_pill("Макс. длина одного ролика", v, 180.0), inputs=[max_batch_sl], outputs=[max_batch_badge_html])
        max_batch_sl.change(fn=lambda v: _format_mmss_pill("Макс. длина одного ролика", v, 180.0), inputs=[max_batch_sl], outputs=[max_batch_badge_html])
        scene_min_sl.input(fn=lambda v: _format_mmss_pill("Мин. длина цельной сцены", v), inputs=[scene_min_sl], outputs=[scene_min_pill])
        scene_min_sl.change(fn=lambda v: _format_mmss_pill("Мин. длина цельной сцены", v), inputs=[scene_min_sl], outputs=[scene_min_pill])
        scene_max_sl.input(fn=lambda v: _format_mmss_pill("Макс. длина цельной сцены", v), inputs=[scene_max_sl], outputs=[scene_max_pill])
        scene_max_sl.change(fn=lambda v: _format_mmss_pill("Макс. длина цельной сцены", v), inputs=[scene_max_sl], outputs=[scene_max_pill])

        for b_ctrl in (split_multi_cb, max_batch_sl):
            b_ctrl.change(
                fn=_format_plan_summary_md,
                inputs=[state_plan, split_multi_cb, max_batch_sl],
                outputs=[plan_summary_md],
            )

        def _analyze_with_summary(*args):
            split_m, max_b = args[-2], args[-1]
            res = run_analysis_and_plan(*args[:-2])
            return (*res, _format_plan_summary_md(res[0], split_m, max_b))

        analyze_btn.click(
            fn=_analyze_with_summary,
            inputs=[
                video_input,
                music_input,
                use_custom_ranges_cb,
                range_start_sl,
                range_end_sl,
                state_ranges,
                format_dd,
                mode_dd,
                duration_slider,
                speech_guard_cb,
                dedup_sl,
                scene_min_sl,
                scene_max_sl,
                split_multi_cb,
                max_batch_sl,
            ],
            outputs=[
                state_plan,
                state_analyzed_first,
                state_music_analysis,
                state_undo_stack,
                state_selected_clip_id,
                clip_preview_video,
                dynamics_plot,
                scene_gallery,
                scene_checkboxes,
                status_md,
                plan_summary_md,
            ],
        )

        # Persist ALL editor sliders (audio, framing/scale, anime, batch, scene length) automatically!
        def _save_all_sliders(
            sg, koa, oav, dd, cm, cz, cpx, cpy, am, ac43, anfps, astr, asc, sm, mb, mm, smin, smax
        ):
            save_editor_settings(
                {
                    "speech_guard": sg,
                    "keep_orig_audio": koa,
                    "orig_audio_vol": oav,
                    "dedup_threshold": dd,
                    "crop_mode": cm,
                    "crop_zoom": cz,
                    "crop_pan_x": cpx,
                    "crop_pan_y": cpy,
                    "anime_mode": am,
                    "anime_crop_4_3": ac43,
                    "anime_native_fps": anfps,
                    "anime_strength": astr,
                    "anime_scale": asc,
                    "split_multi": sm,
                    "max_batch_sec": mb,
                    "montage_mode": mm,
                    "scene_min_sec": smin,
                    "scene_max_sec": smax,
                }
            )

        all_persisted_inputs = [
            speech_guard_cb,
            keep_orig_audio_cb,
            orig_audio_vol_sl,
            dedup_sl,
            crop_mode_dd,
            crop_zoom_sl,
            crop_pan_x_sl,
            crop_pan_y_sl,
            anime_mode_dd,
            anime_crop_4_3_cb,
            anime_native_fps_cb,
            anime_strength_sl,
            anime_scale_dd,
            split_multi_cb,
            max_batch_sl,
            mode_dd,
            scene_min_sl,
            scene_max_sl,
        ]
        for p_ctrl in all_persisted_inputs:
            p_ctrl.change(fn=_save_all_sliders, inputs=all_persisted_inputs, outputs=[])

        # Interactive scene selection, instant trimming, reordering (←/→/Tab/drag), Delete & Ctrl+Z / Ctrl+Я undo
        scene_gallery.select(
            fn=on_scene_selected,
            inputs=[state_plan, format_dd, crop_mode_dd, crop_zoom_sl, crop_pan_x_sl, crop_pan_y_sl],
            outputs=[
                state_selected_clip_id,
                state_buf_offset,
                clip_preview_video,
                clip_start_sl,
                clip_end_sl,
                clip_start_pill,
                clip_end_pill,
                clip_inspector_md,
                clip_window_meta_html,
                state_preview_frame,
                capcut_preview_img,
            ],
        )
        move_left_btn.click(
            fn=lambda p, cid, st, av, ma: on_move_selected_clip(p, cid, -1, st, av, ma),
            inputs=[state_plan, state_selected_clip_id, state_undo_stack, state_analyzed_first, state_music_analysis],
            outputs=[state_plan, state_undo_stack, scene_gallery, scene_checkboxes, dynamics_plot, clip_inspector_md],
        )
        move_right_btn.click(
            fn=lambda p, cid, st, av, ma: on_move_selected_clip(p, cid, 1, st, av, ma),
            inputs=[state_plan, state_selected_clip_id, state_undo_stack, state_analyzed_first, state_music_analysis],
            outputs=[state_plan, state_undo_stack, scene_gallery, scene_checkboxes, dynamics_plot, clip_inspector_md],
        )
        # Instant zero-reencode seek + live MM:SS pill updates
        clip_start_sl.input(fn=lambda s: _format_mmss_pill("Начало", s), inputs=[clip_start_sl], outputs=[clip_start_pill])
        clip_end_sl.input(fn=lambda e: _format_mmss_pill("Конец", e), inputs=[clip_end_sl], outputs=[clip_end_pill])
        clip_start_sl.release(
            fn=lambda s, e, off: (_format_mmss_pill("Начало", s), _clip_window_meta_html(s, max(s + 0.4, e), off, "start")),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_start_pill, clip_window_meta_html],
        )
        clip_end_sl.release(
            fn=lambda s, e, off: (_format_mmss_pill("Конец", e), _clip_window_meta_html(s, max(s + 0.4, e), off, "end")),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_end_pill, clip_window_meta_html],
        )
        nudge_s_minus.click(
            fn=lambda s, e, off: on_nudge_trim(s, e, -1.0, 0.0, off),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_start_sl, clip_end_sl, clip_start_pill, clip_end_pill, clip_window_meta_html],
        )
        nudge_s_plus.click(
            fn=lambda s, e, off: on_nudge_trim(s, e, 1.0, 0.0, off),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_start_sl, clip_end_sl, clip_start_pill, clip_end_pill, clip_window_meta_html],
        )
        nudge_e_minus.click(
            fn=lambda s, e, off: on_nudge_trim(s, e, 0.0, -1.0, off),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_start_sl, clip_end_sl, clip_start_pill, clip_end_pill, clip_window_meta_html],
        )
        nudge_e_plus.click(
            fn=lambda s, e, off: on_nudge_trim(s, e, 0.0, 1.0, off),
            inputs=[clip_start_sl, clip_end_sl, state_buf_offset],
            outputs=[clip_start_sl, clip_end_sl, clip_start_pill, clip_end_pill, clip_window_meta_html],
        )
        apply_trim_btn.click(
            fn=on_apply_clip_trim,
            inputs=[
                state_plan,
                state_selected_clip_id,
                clip_start_sl,
                clip_end_sl,
                state_undo_stack,
                state_analyzed_first,
                state_music_analysis,
                split_multi_cb,
                max_batch_sl,
            ],
            outputs=[
                state_plan,
                state_undo_stack,
                scene_gallery,
                scene_checkboxes,
                dynamics_plot,
                clip_inspector_md,
                plan_summary_md,
            ],
        )
        delete_clip_btn.click(
            fn=on_delete_selected_clip,
            inputs=[
                state_plan,
                state_selected_clip_id,
                state_undo_stack,
                state_analyzed_first,
                state_music_analysis,
            ],
            outputs=[
                state_plan,
                state_undo_stack,
                state_selected_clip_id,
                clip_preview_video,
                scene_gallery,
                scene_checkboxes,
                dynamics_plot,
                clip_inspector_md,
            ],
        )
        undo_clip_btn.click(
            fn=on_undo_clip_edit,
            inputs=[
                state_plan,
                state_undo_stack,
                state_analyzed_first,
                state_music_analysis,
            ],
            outputs=[
                state_plan,
                state_undo_stack,
                scene_gallery,
                scene_checkboxes,
                dynamics_plot,
                clip_inspector_md,
            ],
        )

        demo.load(fn=None, js=HOTKEYS_JS)

        rendered_batch_dd.change(fn=lambda p: p, inputs=[rendered_batch_dd], outputs=[output_video])

        render_btn.click(
            fn=run_final_render,
            inputs=[
                state_plan,
                scene_checkboxes,
                split_multi_cb,
                max_batch_sl,
                crop_mode_dd,
                crop_zoom_sl,
                crop_pan_x_sl,
                crop_pan_y_sl,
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
            outputs=[output_video, rendered_batch_dd, status_md],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    allowed = [str(BASE_DIR), str(get_storage_root()), str(get_output_dir())]
    ui.launch(inbrowser=True, server_name="127.0.0.1", allowed_paths=allowed)
