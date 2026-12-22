"""Human-in-the-loop visible browser stream catcher (Playwright, headless=False).

The user opens a normal visible browser window, handles any login/CAPTCHA or
episode/dub selection themselves, and clicks Play. This module passively listens
to network requests in that browser and captures .m3u8 / .mpd / .mp4 stream URLs
along with their exact iframe Referer and User-Agent so yt-dlp/FFmpeg can download
them cleanly into the user's reference folder (e.g. F:/монтаж/references/anime_ova).
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import yt_dlp

from config import get_storage_root
from core.media_utils import get_ffmpeg_exe

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_AD_HOST_FRAGMENTS = (
    "doubleclick",
    "googlesyndication",
    "googleadservices",
    "yandex.ru/ads",
    "adfox",
    "mgid",
    "exoclick",
    "trafficjunky",
    "propellerads",
    "mc.yandex",
)

_SAFE_FILENAME_RE = re.compile(r"[^\w\s\-().]+", re.UNICODE)


@dataclass
class CapturedStream:
    index: int
    url: str
    referer: str
    user_agent: str
    page_title: str
    stream_type: str  # "HLS (.m3u8)" | "DASH (.mpd)" | "MP4"
    captured_at: float
    origin: str = ""
    cookie: str = ""

    @property
    def display_label(self) -> str:
        host = urlparse(self.url).hostname or "stream"
        clean_title = sanitize_filename(self.page_title)[:45] or "video"
        return f"#{self.index} [{self.stream_type}] {clean_title} ({host})"


def sanitize_filename(name: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub(" ", name or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:80] or "anime_video"


def is_valid_media_stream_url(url: str) -> Optional[str]:
    """Return stream type if url looks like a real video manifest/file, else None."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    low = url.lower()
    host = (urlparse(url).hostname or "").lower()
    if any(ad in host or ad in low for ad in _AD_HOST_FRAGMENTS):
        return None

    path_only = urlparse(url).path.lower()
    # Skip individual HLS segment chunks (.ts / .m4s / .vtt / .jpg)
    if path_only.endswith((".ts", ".m4s", ".vtt", ".srt", ".jpg", ".jpeg", ".png", ".webp", ".css", ".js")):
        return None

    if ".m3u8" in low:
        return "HLS (.m3u8)"
    if ".mpd" in low:
        return "DASH (.mpd)"
    if path_only.endswith(".mp4") or ".mp4?" in low:
        return "MP4"
    return None


class BrowserStreamCatcher:
    """Manages a single visible browser session in a background thread and passively captures streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._nav_queue: List[str] = []
        self._captured: List[CapturedStream] = []
        self._seen_urls: set[str] = set()
        self._status: str = "Браузер не запущен."
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    def get_captured(self) -> List[CapturedStream]:
        with self._lock:
            return list(self._captured)

    def clear_captured(self) -> None:
        with self._lock:
            self._captured.clear()
            self._seen_urls.clear()

    def open_url(self, url: str) -> str:
        """Launch visible browser (if not running) and navigate to url."""
        url = (url or "").strip()
        if not url:
            return "Введите ссылку на сайт перед открытием браузера."
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        if self._running and self._thread and self._thread.is_alive():
            with self._lock:
                self._nav_queue.append(url)
                self._status = f"Открываю в текущем окне браузера: {url}"
            return self._status

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_browser_loop,
            args=(url,),
            daemon=True,
            name="AutoClipBrowserCatcher",
        )
        self._thread.start()
        # Give browser a moment to start
        time.sleep(1.0)
        return self.status

    def close(self) -> str:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._running = False
        with self._lock:
            self._status = "Окно браузера закрыто."
        return self._status

    def _run_browser_loop(self, initial_url: str) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except Exception:
            with self._lock:
                self._status = "Playwright не установлен. Установите: pip install playwright"
                self._running = False
            return

        profile_dir = get_storage_root() / ".browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        self._running = True
        with self._lock:
            self._status = "Запускаю видимое окно браузера..."

        try:
            with sync_playwright() as p:
                context = None
                last_err = None
                # Prefer user's already-installed Chrome or Edge (zero extra browser download!)
                for channel in ("chrome", "msedge", None):
                    try:
                        kwargs = {
                            "user_data_dir": str(profile_dir),
                            "headless": False,
                            "viewport": None,
                        }
                        if channel:
                            kwargs["channel"] = channel
                        context = p.chromium.launch_persistent_context(**kwargs)
                        break
                    except Exception as exc:
                        last_err = exc
                        continue

                if context is None:
                    with self._lock:
                        self._status = (
                            f"Не удалось запустить браузер ({last_err}). "
                            "Убедитесь, что установлен Chrome/Edge или выполните: playwright install chromium"
                        )
                        self._running = False
                    return

                def _attach_page(pg) -> None:
                    def _on_request(req) -> None:
                        stream_type = is_valid_media_stream_url(req.url)
                        if not stream_type:
                            return
                        headers = req.headers or {}
                        referer = headers.get("referer") or pg.url or ""
                        origin = headers.get("origin") or ""
                        cookie = headers.get("cookie") or ""
                        ua = headers.get("user-agent") or ""
                        try:
                            title = pg.title() or "anime_video"
                        except Exception:
                            title = "anime_video"

                        with self._lock:
                            if req.url in self._seen_urls:
                                return
                            self._seen_urls.add(req.url)
                            idx = len(self._captured) + 1
                            self._captured.append(
                                CapturedStream(
                                    index=idx,
                                    url=req.url,
                                    referer=referer,
                                    user_agent=ua,
                                    page_title=title,
                                    stream_type=stream_type,
                                    captured_at=time.time(),
                                    origin=origin,
                                    cookie=cookie,
                                )
                            )
                            self._status = f"Поймано потоков: {len(self._captured)} (последний: #{idx} {stream_type})"

                    pg.on("request", _on_request)

                context.on("page", _attach_page)
                page = context.pages[0] if context.pages else context.new_page()
                _attach_page(page)

                with self._lock:
                    self._status = (
                        "Браузер открыт! Выберите серию, при необходимости пройдите проверку и нажмите Play — "
                        "видеопотоки появятся в списке автоматически."
                    )

                try:
                    page.goto(initial_url, wait_until="domcontentloaded", timeout=30000)
                except Exception:
                    pass

                # Keep browser alive while user interacts and plays episodes
                while not self._stop_event.is_set():
                    if not context.pages:
                        break
                    nav_target = None
                    with self._lock:
                        if self._nav_queue:
                            nav_target = self._nav_queue.pop(0)
                    if nav_target:
                        try:
                            active = context.pages[-1]
                            active.goto(nav_target, wait_until="domcontentloaded", timeout=30000)
                        except Exception:
                            pass
                    try:
                        context.pages[0].wait_for_timeout(300)
                    except Exception:
                        break

                try:
                    context.close()
                except Exception:
                    pass
        except Exception as exc:
            with self._lock:
                self._status = f"Ошибка браузера: {exc}"
        finally:
            self._running = False


def download_captured_streams(
    streams: List[CapturedStream],
    output_dir: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[List[Path], List[Tuple[str, str]]]:
    """Download captured .m3u8/.mp4 streams sequentially (1 by 1 to avoid CDN rate limits)."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = get_ffmpeg_exe()

    succeeded: List[Path] = []
    failed: List[Tuple[str, str]] = []
    total = len(streams)

    for i, st in enumerate(streams, start=1):
        base_name = sanitize_filename(st.page_title)
        out_file = output_dir / f"{base_name}_ep{st.index:02d}.mp4"
        # Ensure unique filename so episodes never overwrite each other
        suffix_n = 1
        while out_file.exists():
            out_file = output_dir / f"{base_name}_ep{st.index:02d}_{suffix_n}.mp4"
            suffix_n += 1

        def _hook(d: Dict):
            if d.get("status") == "downloading" and progress_cb:
                tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                dl = d.get("downloaded_bytes") or 0
                frac = (dl / tot) if tot > 0 else 0.0
                progress_cb(((i - 1) + frac) / max(1, total), f"Скачивание серии {i}/{total} ({frac * 100:.0f}%)...")

        headers: Dict[str, str] = {"Accept": "*/*"}
        if st.referer:
            headers["Referer"] = st.referer
        if st.origin:
            headers["Origin"] = st.origin
        elif st.referer:
            parsed_ref = urlparse(st.referer)
            if parsed_ref.scheme and parsed_ref.netloc:
                headers["Origin"] = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
        if st.user_agent:
            headers["User-Agent"] = st.user_agent
        if st.cookie:
            headers["Cookie"] = st.cookie

        # 1) For HLS (.m3u8), try direct FFmpeg stream copy first (avoids yt-dlp generic timeout on anime CDNs!)
        downloaded_ok = False
        last_error = ""
        if st.stream_type == "HLS (.m3u8)":
            if progress_cb:
                progress_cb((i - 1) / max(1, total), f"Скачивание HLS через FFmpeg ({i}/{total})...")
            ok_ff, err_ff = _download_hls_with_ffmpeg(ffmpeg_path, st.url, out_file, headers)
            if ok_ff:
                succeeded.append(out_file)
                downloaded_ok = True
            else:
                last_error = err_ff

        # 2) Fallback (or primary for MP4/DASH): yt-dlp with IPv4, 60s timeout & full headers
        if not downloaded_ok:
            opts = {
                "format": "bestvideo+bestaudio/best",
                "outtmpl": str(out_file),
                "merge_output_format": "mp4",
                "ffmpeg_location": ffmpeg_path,
                "http_headers": headers,
                "socket_timeout": 60,
                "source_address": "0.0.0.0",
                "retries": 5,
                "fragment_retries": 5,
                "concurrent_fragment_downloads": 4,
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "progress_hooks": [_hook],
            }

            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([st.url])
                if out_file.exists() and out_file.stat().st_size > 0:
                    succeeded.append(out_file)
                else:
                    candidates = list(output_dir.glob(f"{out_file.stem}.*"))
                    if candidates:
                        succeeded.append(candidates[0])
                    else:
                        failed.append((st.display_label, "Файл не был создан (возможно, истёк токен ссылки — перезапустите серию в браузере)."))
            except Exception as exc:
                clean_err = _ANSI_RE.sub("", str(exc)).strip()
                if last_error:
                    clean_err = f"{clean_err} | FFmpeg: {last_error}"
                failed.append((st.display_label, clean_err))

        # Gentle pause between episodes to avoid CDN 429 rate limiting
        if i < total:
            time.sleep(1.0)

    if progress_cb:
        progress_cb(1.0, f"Готово: скачано {len(succeeded)}/{total}")
    return succeeded, failed


def _download_hls_with_ffmpeg(
    ffmpeg_path: str,
    m3u8_url: str,
    out_file: Path,
    headers: Dict[str, str],
) -> Tuple[bool, str]:
    """Download an HLS .m3u8 stream directly with FFmpeg (fast remux, handles custom anime CDNs)."""
    header_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-rw_timeout",
        "30000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
        "-headers",
        header_lines,
        "-i",
        m3u8_url,
        "-c",
        "copy",
        "-bsf:a",
        "aac_adtstoasc",
        "-movflags",
        "+faststart",
        str(out_file),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, check=False)
        if res.returncode == 0 and out_file.exists() and out_file.stat().st_size > 10000:
            return True, ""
        err = (res.stderr or "").strip()[-300:]
        return False, err or f"exit code {res.returncode}"
    except Exception as exc:
        return False, str(exc)
