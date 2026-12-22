"""Human-in-the-loop visible browser stream catcher (Playwright, headless=False).

The user opens a normal visible browser window, handles any login/CAPTCHA or
episode/dub selection themselves, and clicks Play. This module passively listens
to network requests in that browser and captures .m3u8 / .mpd / .mp4 stream URLs
along with their exact iframe Referer and User-Agent so yt-dlp/FFmpeg can download
them cleanly into the user's reference folder (e.g. F:/монтаж/references/anime_ova).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
import yt_dlp

from config import get_storage_root
from core.media_utils import format_time, get_ffmpeg_exe, probe_video

CDP_PORT = 9222
CDP_URL = f"http://127.0.0.1:{CDP_PORT}"


def find_real_browser_exe() -> Optional[Tuple[str, Path]]:
    """Locate real installed Google Chrome or Microsoft Edge binary."""
    candidates = [
        ("chrome", Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google/Chrome/Application/chrome.exe"),
        ("chrome", Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google/Chrome/Application/chrome.exe"),
        ("chrome", Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe"),
        ("msedge", Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe"),
        ("msedge", Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe"),
    ]
    for name, path in candidates:
        if path.is_file():
            return name, path
    for name in ("chrome", "google-chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return name, Path(found)
    return None


def _is_cdp_ready(timeout: float = 0.5) -> bool:
    try:
        r = requests.get(f"{CDP_URL}/json/version", timeout=timeout)
        return r.ok
    except Exception:
        return False

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_EXTINF_RE = re.compile(r"#EXTINF:([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RES_RE = re.compile(r"RESOLUTION=(\d+x\d+)", re.IGNORECASE)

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
    est_duration_sec: Optional[float] = None
    resolutions: str = ""
    has_discontinuity: bool = False

    @property
    def is_likely_ad(self) -> bool:
        return self.est_duration_sec is not None and 0 < self.est_duration_sec < 45.0

    @property
    def is_master_without_duration(self) -> bool:
        return self.stream_type == "HLS (.m3u8)" and (self.est_duration_sec is None or self.est_duration_sec <= 0)


def select_unique_streams(streams: List[CapturedStream]) -> List[CapturedStream]:
    """Pick smart default streams: skip <45s ads, skip master manifests if media streams exist, and dedupe same-duration streams (keeping latest)."""
    if not streams:
        return []

    non_ads = [s for s in streams if not s.is_likely_ad]
    if not non_ads:
        return list(streams)

    # If we have actual media playlists with duration, skip duplicate master manifests by default
    with_dur = [s for s in non_ads if not s.is_master_without_duration]
    pool = with_dur if with_dur else non_ads

    # Deduplicate streams with nearly identical (page_title, duration ±3s), keeping the LATEST (usually higher quality)
    selected: List[CapturedStream] = []
    for st in pool:
        replaced = False
        if st.est_duration_sec is not None and st.est_duration_sec > 0:
            for i, prev in enumerate(selected):
                if (
                    prev.est_duration_sec is not None
                    and sanitize_filename(prev.page_title) == sanitize_filename(st.page_title)
                    and abs(prev.est_duration_sec - st.est_duration_sec) <= 3.0
                ):
                    selected[i] = st  # keep latest quality switch
                    replaced = True
                    break
        if not replaced:
            selected.append(st)
    return selected

    @property
    def display_label(self) -> str:
        host = urlparse(self.url).hostname or "stream"
        clean_title = sanitize_filename(self.page_title)[:40] or "video"
        meta_parts = [self.stream_type]
        if self.est_duration_sec is not None and self.est_duration_sec > 0:
            dur_txt = format_time(self.est_duration_sec)
            if self.is_likely_ad:
                meta_parts.append(f"{dur_txt} ⚠️ реклама/превью")
            else:
                meta_parts.append(f"{dur_txt} ✅")
        elif self.resolutions:
            meta_parts.append(f"master {self.resolutions}")
        meta = " | ".join(meta_parts)
        return f"#{self.index} [{meta}] {clean_title} ({host})"


def inspect_m3u8_text(text: str) -> Tuple[Optional[float], str, bool]:
    """Parse HLS playlist text for total duration (seconds), master resolutions, and discontinuity."""
    if not text or "#EXTM3U" not in text.upper():
        return None, "", False
    durations = [float(m.group(1)) for m in _EXTINF_RE.finditer(text)]
    total_sec = sum(durations) if durations else None
    res_list = sorted(set(_RES_RE.findall(text)), key=lambda r: int(r.split("x")[1]), reverse=True)
    res_str = "/".join(r.split("x")[1] + "p" for r in res_list[:3]) if res_list else ""
    has_disc = "#EXT-X-DISCONTINUITY" in text.upper()
    return total_sec, res_str, has_disc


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
        self._browser_proc: Optional[subprocess.Popen] = None
        self._stop_event = threading.Event()
        self._nav_queue: List[str] = []
        self._captured: List[CapturedStream] = []
        self._seen_urls: set[str] = set()
        self._downloaded_urls: set[str] = set()
        self._downloading: bool = False
        self._status: str = "Браузер не запущен."
        self._running: bool = False

    @property
    def is_downloading(self) -> bool:
        return self._downloading

    def mark_downloaded(self, url: str) -> None:
        with self._lock:
            self._downloaded_urls.add(url)

    def is_already_downloaded(self, url: str) -> bool:
        with self._lock:
            return url in self._downloaded_urls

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
        if self._browser_proc and self._browser_proc.poll() is None:
            try:
                self._browser_proc.terminate()
            except Exception:
                pass
        self._browser_proc = None
        self._running = False
        with self._lock:
            self._status = "Окно браузера закрыто (сессия и Google-аккаунт сохранены в профиле)."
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
            self._status = "Запускаю настоящий Chrome с постоянным профилем..."

        browser_info = find_real_browser_exe()
        used_channel = browser_info[0] if browser_info else "chromium"

        # Launch REAL Chrome/Edge directly (no --enable-automation flag -> Google Login & full codecs work!)
        if not _is_cdp_ready() and browser_info is not None:
            _, exe_path = browser_info
            cmd = [
                str(exe_path),
                f"--remote-debugging-port={CDP_PORT}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                initial_url,
            ]
            try:
                self._browser_proc = subprocess.Popen(cmd)
            except Exception as exc:
                with self._lock:
                    self._status = f"Не удалось запустить {exe_path.name}: {exc}"
                    self._running = False
                return

            # Wait up to 12s for Chrome CDP port to come online
            deadline = time.time() + 12.0
            while time.time() < deadline and not self._stop_event.is_set():
                if _is_cdp_ready(timeout=0.5):
                    break
                time.sleep(0.4)

        try:
            with sync_playwright() as p:
                browser = None
                context = None
                via_cdp = False

                if _is_cdp_ready(timeout=1.0):
                    browser = p.chromium.connect_over_cdp(CDP_URL)
                    context = browser.contexts[0] if browser.contexts else browser.new_context()
                    via_cdp = True
                else:
                    # Fallback if no system Chrome/Edge found
                    context = p.chromium.launch_persistent_context(
                        user_data_dir=str(profile_dir),
                        headless=False,
                        viewport=None,
                    )
                    used_channel = "chromium"

                attached_pages: set[int] = set()

                def _attach_page(pg) -> None:
                    pid = id(pg)
                    if pid in attached_pages:
                        return
                    attached_pages.add(pid)

                    def _on_response(resp) -> None:
                        req = resp.request
                        stream_type = is_valid_media_stream_url(req.url)
                        if not stream_type:
                            return
                        if resp.status >= 400:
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

                        est_dur: Optional[float] = None
                        res_str = ""
                        has_disc = False
                        if stream_type == "HLS (.m3u8)":
                            try:
                                body = resp.text()
                                est_dur, res_str, has_disc = inspect_m3u8_text(body)
                            except Exception:
                                pass

                        with self._lock:
                            if req.url in self._seen_urls:
                                return
                            self._seen_urls.add(req.url)
                            idx = len(self._captured) + 1
                            st_obj = CapturedStream(
                                index=idx,
                                url=req.url,
                                referer=referer,
                                user_agent=ua,
                                page_title=title,
                                stream_type=stream_type,
                                captured_at=time.time(),
                                origin=origin,
                                cookie=cookie,
                                est_duration_sec=est_dur,
                                resolutions=res_str,
                                has_discontinuity=has_disc,
                            )
                            self._captured.append(st_obj)
                            self._status = (
                                f"Настоящий {used_channel} (профиль сохранён) | "
                                f"Поймано потоков: {len(self._captured)} (последний: {st_obj.display_label})"
                            )

                    pg.on("response", _on_response)

                context.on("page", _attach_page)
                for existing_pg in list(context.pages):
                    _attach_page(existing_pg)

                if not context.pages:
                    pg = context.new_page()
                    _attach_page(pg)
                    try:
                        pg.goto(initial_url, wait_until="domcontentloaded", timeout=30000)
                    except Exception:
                        pass

                with self._lock:
                    self._status = (
                        f"Открыт настоящий **{used_channel}** (профиль в `{profile_dir}`). "
                        "Вы можете войти в Google-аккаунт (сессия сохранится!), выбрать серию и нажать Play — "
                        "видеопотоки поймаются автоматически."
                    )

                while not self._stop_event.is_set():
                    if not context.pages:
                        break
                    for existing_pg in list(context.pages):
                        _attach_page(existing_pg)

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

                if not via_cdp:
                    try:
                        context.close()
                    except Exception:
                        pass
                elif browser is not None:
                    try:
                        browser.close()
                    except Exception:
                        pass
        except Exception as exc:
            with self._lock:
                self._status = f"Ошибка браузера: {exc}"
        finally:
            self._running = False


def _find_existing_duplicate_file(
    output_dir: Path,
    base_name: str,
    est_duration_sec: Optional[float],
) -> Optional[Path]:
    """Check if a playable video with the same title prefix and duration (±3s) already exists."""
    if not output_dir.exists() or not est_duration_sec or est_duration_sec <= 0:
        return None
    for existing in output_dir.glob(f"{base_name}_ep*.mp4"):
        if ".f" in existing.name:
            continue
        try:
            info = probe_video(str(existing))
            if info.duration > 0 and abs(info.duration - est_duration_sec) <= 3.0:
                return existing
        except Exception:
            continue
    return None


def download_captured_streams(
    streams: List[CapturedStream],
    output_dir: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    catcher: Optional[BrowserStreamCatcher] = None,
) -> Tuple[List[Path], List[Tuple[str, str]], List[str]]:
    """Download captured .m3u8/.mp4 streams sequentially with duplicate protection & live progress."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = get_ffmpeg_exe()

    succeeded: List[Path] = []
    failed: List[Tuple[str, str]] = []
    skipped: List[str] = []

    if catcher is not None:
        if catcher.is_downloading:
            return [], [], ["Загрузка уже выполняется — дождитесь окончания текущей очереди."]
        catcher._downloading = True

    try:
        # Deduplicate URLs within this batch
        unique_batch: List[CapturedStream] = []
        batch_urls: set[str] = set()
        for st in streams:
            if st.url in batch_urls:
                skipped.append(f"{st.display_label} (дубль в очереди)")
                continue
            if catcher is not None and catcher.is_already_downloaded(st.url):
                skipped.append(f"{st.display_label} (уже скачано в этой сессии)")
                continue
            batch_urls.add(st.url)
            unique_batch.append(st)

        total = len(unique_batch)

        for i, st in enumerate(unique_batch, start=1):
            base_name = sanitize_filename(st.page_title)

            # Check if a matching playable episode already exists on disk
            dup_file = _find_existing_duplicate_file(output_dir, base_name, st.est_duration_sec)
            if dup_file is not None:
                skipped.append(f"{st.display_label} (уже есть файл `{dup_file.name}`)")
                if catcher is not None:
                    catcher.mark_downloaded(st.url)
                continue

            out_file = output_dir / f"{base_name}_ep{st.index:02d}.mp4"
            suffix_n = 1
            while out_file.exists():
                out_file = output_dir / f"{base_name}_ep{st.index:02d}_{suffix_n}.mp4"
                suffix_n += 1

            def _hook(d: Dict):
                if d.get("status") == "downloading" and progress_cb:
                    tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                    dl = d.get("downloaded_bytes") or 0
                    frac = (dl / tot) if tot > 0 else 0.0
                    mb = dl / (1024 * 1024)
                    progress_cb(
                        ((i - 1) + frac) / max(1, total),
                        f"Скачивание серии {i}/{total}: {mb:.1f} МБ ({frac * 100:.0f}%)...",
                    )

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

            # 1) For HLS (.m3u8) without discontinuity, try direct FFmpeg stream copy first with live MB progress
            downloaded_ok = False
            last_error = ""
            if st.stream_type == "HLS (.m3u8)" and not st.has_discontinuity:
                def _ff_prog(mb_written: float) -> None:
                    if progress_cb:
                        progress_cb(
                            (i - 0.5) / max(1, total),
                            f"Скачивание серии {i}/{total} (FFmpeg): {mb_written:.1f} МБ...",
                        )

                ok_ff, err_ff = _download_hls_with_ffmpeg(
                    ffmpeg_path, st.url, out_file, headers, on_mb_progress=_ff_prog
                )
                if ok_ff:
                    try:
                        actual_dur = probe_video(str(out_file)).duration
                    except Exception:
                        actual_dur = 0.0
                    if st.est_duration_sec and st.est_duration_sec > 60 and actual_dur < st.est_duration_sec * 0.5:
                        last_error = f"FFmpeg оборвался на {actual_dur:.0f}с из {st.est_duration_sec:.0f}с"
                    else:
                        succeeded.append(out_file)
                        if catcher is not None:
                            catcher.mark_downloaded(st.url)
                        downloaded_ok = True
                else:
                    last_error = err_ff

            # 2) Fallback (or primary for MP4/DASH): yt-dlp with IPv4, 60s timeout & full headers
            if not downloaded_ok:
                stem_tmpl = str(out_file.with_suffix("")) + ".%(ext)s"
                opts = {
                    "format": "bestvideo+bestaudio/best",
                    "outtmpl": stem_tmpl,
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
                    final_candidate = out_file if out_file.exists() else None
                    if final_candidate is None:
                        cands = [p for p in output_dir.glob(f"{out_file.stem}.*") if ".f" not in p.name]
                        final_candidate = cands[0] if cands else None

                    if final_candidate and _is_playable_video(final_candidate):
                        succeeded.append(final_candidate)
                        if catcher is not None:
                            catcher.mark_downloaded(st.url)
                    else:
                        for leftover in output_dir.glob(f"{out_file.stem}*"):
                            try:
                                leftover.unlink()
                            except Exception:
                                pass
                        failed.append(
                            (
                                st.display_label,
                                "Поток зашифрован (DRM/нестандартное шифрование плеера) или повреждён. "
                                "Попробуйте переключить плеер на сайте на другой источник (например, Sibnet, VK, Kodik, AniLibria).",
                            )
                        )
                except Exception as exc:
                    clean_err = _ANSI_RE.sub("", str(exc)).strip()
                    if last_error:
                        clean_err = f"{clean_err} | FFmpeg: {last_error}"
                    failed.append((st.display_label, clean_err))

            if i < total:
                time.sleep(1.0)

        if progress_cb:
            progress_cb(1.0, f"Готово: скачано {len(succeeded)}, пропущено дублей {len(skipped)}")
        return succeeded, failed, skipped
    finally:
        if catcher is not None:
            catcher._downloading = False


def _is_playable_video(path: Path) -> bool:
    """Verify that a downloaded file is a real playable video (not raw encrypted bytes)."""
    try:
        if not path.exists() or path.stat().st_size < 10000:
            return False
        info = probe_video(str(path))
        return info.width > 0 and info.height > 0 and info.duration > 0.5
    except Exception:
        return False


def _download_hls_with_ffmpeg(
    ffmpeg_path: str,
    m3u8_url: str,
    out_file: Path,
    headers: Dict[str, str],
    on_mb_progress: Optional[Callable[[float], None]] = None,
) -> Tuple[bool, str]:
    """Download an HLS .m3u8 stream directly with FFmpeg (fast remux, live MB progress)."""
    header_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items())
    cmd = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file,http,https,tcp,tls,crypto",
        "-rw_timeout",
        "30000000",
        "-allowed_extensions",
        "ALL",
        "-fflags",
        "+discardcorrupt+genpts",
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
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        start_t = time.time()
        while proc.poll() is None:
            if time.time() - start_t > 1800:
                proc.kill()
                return False, "таймаут скачивания (30 мин)"
            if on_mb_progress and out_file.exists():
                try:
                    on_mb_progress(out_file.stat().st_size / (1024 * 1024))
                except Exception:
                    pass
            time.sleep(1.2)
        stderr_out = proc.stderr.read() if proc.stderr else ""
        if proc.returncode == 0 and _is_playable_video(out_file):
            return True, ""
        err = stderr_out.strip()[-300:]
        return False, err or f"exit code {proc.returncode}"
    except Exception as exc:
        return False, str(exc)
