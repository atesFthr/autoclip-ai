"""Video & audio reference downloader built on top of yt-dlp with default folder presets."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import yt_dlp

from config import (
    BASE_DIR,
    REFERENCE_SUBFOLDERS,
    SETTINGS_PATH,
    ensure_storage_structure,
    get_storage_root,
    set_storage_root,
)
from core.media_utils import get_ffmpeg_exe
from core.stream_sniffer import DESKTOP_UA, sniff_video_streams


def get_folder_presets(root: Optional[Path] = None) -> Dict[str, Path]:
    """Build default reference subfolder paths inside the active storage root (e.g. F:/монтаж)."""
    base = Path(root) if root is not None else get_storage_root()
    return {label: base / rel for label, rel in REFERENCE_SUBFOLDERS.items()}


DEFAULT_FOLDER_PRESETS: Dict[str, Path] = get_folder_presets()

QUALITY_PRESETS: Dict[str, Dict[str, str]] = {
    "1080p": {
        "label": "Full HD (до 1080p)",
        "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
    },
    "720p": {
        "label": "HD (до 720p)",
        "format": "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
    },
    "480p": {
        "label": "SD (до 480p)",
        "format": "bestvideo[height<=480]+bestaudio/best[height<=480]/best",
    },
    "best": {
        "label": "Максимальное доступное (4K+)",
        "format": "bestvideo+bestaudio/best",
    },
    "audio": {
        "label": "Только музыка / аудио (MP3, 192 kbps)",
        "format": "bestaudio/best",
    },
}

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}


class DownloaderError(Exception):
    """User-friendly download error."""


@dataclass
class DownloadConfig:
    urls: List[str]
    output_dir: Path = field(default_factory=lambda: get_storage_root() / "references" / "anime_ova")
    quality: str = "1080p"
    playlist_mode: str = "single"  # "single" | "all"
    cookies_from_browser: Optional[str] = None
    container: str = "mp4"


@dataclass
class BatchDownloadResult:
    succeeded: List[Path] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)


def load_saved_download_dir() -> str:
    """Return last user-selected download folder or default anime_ova subfolder inside storage root."""
    root = get_storage_root()
    ensure_storage_structure(root)
    default_dir = str((root / "references" / "anime_ova").resolve())
    if not SETTINGS_PATH.exists():
        return default_dir
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        val = str(data.get("download_dir", "")).strip()
        if val:
            p = Path(val)
            if p.anchor and Path(p.anchor).exists():
                p.mkdir(parents=True, exist_ok=True)
                return str(p.resolve())
        return default_dir
    except Exception:
        return default_dir


def save_download_dir(folder: str) -> None:
    """Persist user's preferred download directory."""
    data: Dict[str, Any] = {}
    if SETTINGS_PATH.exists():
        try:
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data["download_dir"] = str(folder)
    SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pick_folder_dialog(initial_dir: Optional[str] = None) -> Optional[str]:
    """Open native Windows folder picker dialog via tkinter."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(
            title="Выберите базовую папку хранилища (например, F:/монтаж)",
            initialdir=initial_dir or str(get_storage_root()),
        )
        root.destroy()
        return chosen if chosen else None
    except Exception:
        return None


def parse_urls_from_text(text: str) -> List[str]:
    """Extract unique non-empty URLs from multiline text."""
    seen: set[str] = set()
    urls: List[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip().strip("\"'")
        if not line or line.startswith("#"):
            continue
        for token in line.split():
            cleaned = token.strip().strip(",\"'")
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                urls.append(cleaned)
    return urls


def list_media_in_folder(folder: str | Path) -> Tuple[List[str], List[str]]:
    """Return (video_paths, audio_paths) sorted newest-first from a directory."""
    p = Path(folder)
    if not p.exists() or not p.is_dir():
        return [], []
    files = sorted(
        [f for f in p.iterdir() if f.is_file()],
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    videos = [str(f) for f in files if f.suffix.lower() in VIDEO_EXTS]
    audios = [str(f) for f in files if f.suffix.lower() in AUDIO_EXTS]
    return videos, audios


def fetch_media_info(
    url: str,
    cookies_from_browser: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect URL metadata without downloading (with automatic anime/video site sniffer fallback)."""
    resolved_url, referer = _resolve_url_if_needed(url, cookies_from_browser=cookies_from_browser)
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "http_headers": {"User-Agent": DESKTOP_UA, **({"Referer": referer} if referer else {})},
    }
    if cookies_from_browser and cookies_from_browser != "none":
        opts["cookiesfrombrowser"] = (cookies_from_browser,)

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(resolved_url, download=False)
    except Exception as exc:
        raise DownloaderError(f"Не удалось прочитать ссылку: {exc}") from exc

    if not info:
        raise DownloaderError("Сервис не вернул данные о видео.")

    heights = sorted(
        {
            int(fmt["height"])
            for fmt in (info.get("formats") or [])
            if isinstance(fmt.get("height"), int) and fmt["height"] > 0
        },
        reverse=True,
    )
    return {
        "title": info.get("title") or "Без названия",
        "uploader": info.get("uploader") or info.get("channel") or "Неизвестный автор",
        "duration_sec": info.get("duration") or 0,
        "is_playlist": info.get("_type") == "playlist" or "entries" in info,
        "playlist_count": info.get("playlist_count") or len(info.get("entries") or []),
        "available_heights": heights,
        "resolved_url": resolved_url,
    }


def _resolve_url_if_needed(
    url: str,
    cookies_from_browser: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Test if yt-dlp natively supports url; otherwise sniff streams/embeds from the page."""
    test_opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
        "http_headers": {"User-Agent": DESKTOP_UA},
    }
    if cookies_from_browser and cookies_from_browser != "none":
        test_opts["cookiesfrombrowser"] = (cookies_from_browser,)

    try:
        with yt_dlp.YoutubeDL(test_opts) as ydl:
            ydl.extract_info(url, download=False)
        return url, None
    except Exception as exc:
        err_str = str(exc).lower()
        if "unsupported url" not in err_str and "unable to extract" not in err_str:
            # Let yt-dlp try normally or surface the real error
            pass

    sniff = sniff_video_streams(url)
    if sniff.streams:
        return sniff.streams[0], sniff.referer or url
    if sniff.embeds:
        return sniff.embeds[0], sniff.referer or url
    if sniff.blocked_reason:
        raise DownloaderError(sniff.blocked_reason)
    return url, None


def download_batch(
    config: DownloadConfig,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> BatchDownloadResult:
    """Download one or more URLs into config.output_dir."""
    if not config.urls:
        raise DownloaderError("Не указана ни одна ссылка для скачивания.")

    out_dir = config.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_download_dir(str(out_dir))

    is_audio_only = config.quality == "audio"
    is_playlist = config.playlist_mode == "all"
    preset = QUALITY_PRESETS.get(config.quality, QUALITY_PRESETS["1080p"])

    result = BatchDownloadResult()
    total = len(config.urls)
    ffmpeg_path = get_ffmpeg_exe()

    for idx, url in enumerate(config.urls, start=1):
        downloaded_for_item: List[Path] = []

        def _prog_hook(d: Dict[str, Any]):
            if d.get("status") == "downloading" and progress_cb:
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                dl = d.get("downloaded_bytes") or 0
                frac = (dl / tot) if tot > 0 else 0.0
                overall = ((idx - 1) + frac) / max(1, total)
                progress_cb(overall, f"Скачивание {idx}/{total}: {frac * 100:.0f}%")
            elif d.get("status") == "finished":
                fn = d.get("filename")
                if fn:
                    p = Path(fn)
                    if p.exists() and p not in downloaded_for_item:
                        downloaded_for_item.append(p)

        def _post_hook(d: Dict[str, Any]):
            if d.get("status") == "finished":
                fp = (d.get("info_dict") or {}).get("filepath")
                if fp:
                    p = Path(fp)
                    if p.exists() and p not in downloaded_for_item:
                        downloaded_for_item.append(p)

        outtmpl = (
            str(out_dir / "%(playlist_title,title)s" / "%(playlist_index&{} - |)s%(title)s.%(ext)s")
            if is_playlist
            else str(out_dir / "%(title)s.%(ext)s")
        )

        opts: Dict[str, Any] = {
            "format": preset["format"],
            "outtmpl": outtmpl,
            "noplaylist": not is_playlist,
            "windowsfilenames": True,
            "retries": 5,
            "fragment_retries": 5,
            "quiet": True,
            "no_warnings": True,
            "noprogress": True,
            "ffmpeg_location": ffmpeg_path,
            "progress_hooks": [_prog_hook],
            "postprocessor_hooks": [_post_hook],
        }
        if is_audio_only:
            opts["postprocessors"] = [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ]
        elif config.container:
            opts["merge_output_format"] = config.container

        if config.cookies_from_browser and config.cookies_from_browser != "none":
            opts["cookiesfrombrowser"] = (config.cookies_from_browser,)

        try:
            resolved_url, referer = _resolve_url_if_needed(
                url, cookies_from_browser=config.cookies_from_browser
            )
            opts["http_headers"] = {
                "User-Agent": DESKTOP_UA,
                **({"Referer": referer} if referer else {}),
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([resolved_url])
            # Prefer final merged/converted file (last recorded existing path)
            valid = [p for p in downloaded_for_item if p.exists()]
            if valid:
                final_p = valid[-1]
                if final_p not in result.succeeded:
                    result.succeeded.append(final_p)
        except Exception as exc:
            result.failed.append((url, str(exc)))

    if progress_cb:
        progress_cb(1.0, f"Завершено: скачано {len(result.succeeded)}, ошибок {len(result.failed)}")
    return result
