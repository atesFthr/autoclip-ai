"""Universal stream & embed sniffer for non-YouTube video/anime pages.

Strategy:
1. Fast HTML scan (requests + regex): finds direct .m3u8/.mp4 streams or embedded
   player iframes (VK, Rutube, Sibnet, Vimeo, YouTube, OK, Kodik, etc.).
2. Optional Playwright network sniffer (if playwright is installed): listens for
   JS-loaded .m3u8/.mpd/.mp4 network requests inside the page & its iframes.

Respects anti-bot/CAPTCHA gates: if a site returns a Cloudflare/CAPTCHA challenge,
reports it clearly instead of trying to bypass it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import requests

DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

_MEDIA_URL_RE = re.compile(
    r"""(?P<url>https?://[^\s"'<>\\]+?\.(?:m3u8|mpd|mp4)(?:\?[^\s"'<>\\]*)?)""",
    re.IGNORECASE,
)

_IFRAME_SRC_RE = re.compile(
    r"""<iframe[^>]+src=["'](?P<src>[^"']+)["']""",
    re.IGNORECASE,
)

_KNOWN_EMBED_HOSTS = (
    "vk.com",
    "vkvideo.ru",
    "rutube.ru",
    "ok.ru",
    "video.sibnet.ru",
    "sibnet.ru",
    "kodik",
    "aniqit",
    "aniboom",
    "alloha",
    "sovetromantica",
    "anilibria",
    "youtube.com",
    "youtu.be",
    "vimeo.com",
    "dailymotion.com",
    "streamtape",
    "dood",
    "mp4upload",
    "myvi.",
    "mail.ru",
)

_CHALLENGE_MARKERS = (
    "cf-browser-verification",
    "cf-turnstile",
    "challenge-platform",
    "just a moment...",
    "attention required! | cloudflare",
    "g-recaptcha",
    "hcaptcha",
)


@dataclass
class SniffResult:
    streams: List[str] = field(default_factory=list)
    embeds: List[str] = field(default_factory=list)
    referer: str = ""
    blocked_reason: Optional[str] = None


def extract_streams_and_embeds_from_html(html_text: str, base_url: str) -> SniffResult:
    """Pure HTML parser for direct .m3u8/.mp4 URLs and known video player iframes."""
    lower = html_text.lower()
    for marker in _CHALLENGE_MARKERS:
        if marker in lower:
            return SniffResult(
                referer=base_url,
                blocked_reason=(
                    "Сайт защищён проверкой браузера (Cloudflare / CAPTCHA). "
                    "Откройте нужную серию в обычном браузере и вставьте прямую ссылку на плеер или поток (.m3u8 / .mp4)."
                ),
            )

    streams: List[str] = []
    for m in _MEDIA_URL_RE.finditer(html_text):
        u = m.group("url").replace("\\/", "/")
        if u not in streams:
            streams.append(u)

    embeds: List[str] = []
    for m in _IFRAME_SRC_RE.finditer(html_text):
        raw_src = m.group("src").strip()
        if not raw_src or raw_src.startswith("javascript:") or raw_src == "about:blank":
            continue
        full_src = urljoin(base_url, raw_src)
        host = (urlparse(full_src).hostname or "").lower()
        if any(h in host for h in _KNOWN_EMBED_HOSTS):
            if full_src not in embeds:
                embeds.append(full_src)

    return SniffResult(streams=streams, embeds=embeds, referer=base_url)


def sniff_video_streams(url: str, timeout_sec: int = 12) -> SniffResult:
    """Discover direct video streams (.m3u8/.mp4) or embed URLs from an arbitrary webpage."""
    headers = {
        "User-Agent": DESKTOP_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
    }

    # 1) Fast HTTP HTML scan
    try:
        resp = requests.get(url, headers=headers, timeout=timeout_sec, allow_redirects=True)
        if resp.status_code in (403, 503) and (
            "cloudflare" in resp.headers.get("server", "").lower()
            or "cf-mitigated" in resp.headers
        ):
            return SniffResult(
                referer=url,
                blocked_reason=(
                    "Сайт вернул защиту Cloudflare (403/503). "
                    "Откройте серию в браузере и скопируйте прямую ссылку на видеопоток (.m3u8 / .mp4) или плеер."
                ),
            )
        if resp.ok and resp.text:
            res = extract_streams_and_embeds_from_html(resp.text, resp.url)
            if res.blocked_reason or res.streams or res.embeds:
                return res
    except Exception:
        pass

    # 2) Optional Playwright headless network sniffer (for JS-rendered players)
    pw_res = _sniff_with_playwright(url, timeout_sec=timeout_sec)
    if pw_res is not None:
        return pw_res

    return SniffResult(
        referer=url,
        blocked_reason=(
            "На странице не найдено открытого видеопотока (возможно, плеер загружается после выбора серии/озвучки "
            "или сайт закрыт от автоматических запросов). Вставьте прямую ссылку на поток (.m3u8 / .mp4) "
            "или ссылку на встроенный плеер (VK, Rutube, Sibnet, YouTube)."
        ),
    )


def _sniff_with_playwright(url: str, timeout_sec: int = 12) -> Optional[SniffResult]:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None

    streams: List[str] = []
    embeds: List[str] = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(user_agent=DESKTOP_UA)
            page = context.new_page()

            def _on_request(req):
                r_url = req.url
                low = r_url.lower()
                if any(ext in low for ext in (".m3u8", ".mpd", ".mp4")):
                    if r_url not in streams:
                        streams.append(r_url)

            page.on("request", _on_request)
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_sec * 1000)
            page.wait_for_timeout(4000)

            html_res = extract_streams_and_embeds_from_html(page.content(), page.url)
            if html_res.blocked_reason:
                browser.close()
                return html_res

            for s in html_res.streams:
                if s not in streams:
                    streams.append(s)
            for e in html_res.embeds:
                if e not in embeds:
                    embeds.append(e)

            browser.close()
    except Exception:
        return None

    if streams or embeds:
        return SniffResult(streams=streams, embeds=embeds, referer=url)
    return None
