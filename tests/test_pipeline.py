"""End-to-end tests for AutoClip AI pipeline (0 API tokens, synthetic media)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
import soundfile as sf

from core.matcher import build_edit_plan
from core.media_utils import get_ffmpeg_exe, probe_video
from core.music_analyzer import analyze_music, prepare_music_track
from core.renderer import render_edit_plan
from core.vector_engine import VectorEngine
from core.video_analyzer import analyze_video, normalize_ranges
from core.watermark_remover import WatermarkConfig


@pytest.fixture(scope="module")
def synthetic_media(tmp_path_factory):
    """Create a 12-second synthetic video (calm -> high motion + watermark) and 8-second rhythmic music."""
    root = tmp_path_factory.mktemp("media")
    raw_video = root / "raw.mp4"
    video_with_audio = root / "test_video.mp4"
    speech_wav = root / "speech.wav"
    music_wav = root / "music.wav"

    fps = 15
    w, h = 320, 180
    total_sec = 12
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video), fourcc, fps, (w, h))

    for i in range(fps * total_sec):
        t = i / float(fps)
        frame = np.full((h, w, 3), 35, dtype=np.uint8)
        if 4.0 <= t <= 8.5:
            # High dynamic action section: fast moving bright shapes
            cx = int((t * 170) % (w - 40)) + 20
            cy = int((np.sin(t * 7.0) * 0.4 + 0.5) * (h - 40)) + 20
            cv2.circle(frame, (cx, cy), 26, (40, 220, 255), -1)
            cv2.rectangle(frame, (w - cx - 20, 20), (w - cx + 20, 80), (255, 80, 120), -1)
        else:
            # Calm section: slow subtle background
            cv2.rectangle(frame, (120, 60), (200, 120), (90, 110, 100), -1)

        # Simulated static watermark in top-right corner
        cv2.putText(frame, "WM", (w - 48, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()

    # Synthetic speech audio with clear pauses at 3.5s, 6.0s, 9.0s
    sr = 16000
    t_arr = np.linspace(0, total_sec, sr * total_sec, endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * 600 * t_arr)
    for pause_t in (3.5, 6.0, 9.0):
        mask = (t_arr >= pause_t - 0.3) & (t_arr <= pause_t + 0.3)
        sig[mask] = 0.0
    sf.write(str(speech_wav), sig.astype(np.float32), sr)

    ffmpeg = get_ffmpeg_exe()
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_video), "-i", str(speech_wav),
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
            str(video_with_audio),
        ],
        check=True,
    )

    # Synthetic music: calm 0-4s, beat drop 4-8s (120 BPM)
    msr = 22050
    mdur = 8
    mt = np.linspace(0, mdur, msr * mdur, endpoint=False)
    music = 0.08 * np.sin(2 * np.pi * 220 * mt)
    for beat_t in np.arange(0.0, mdur, 0.5):
        amp = 0.15 if beat_t < 4.0 else 0.75
        env = np.exp(-35.0 * np.maximum(0.0, mt - beat_t)) * (mt >= beat_t)
        music += amp * env * np.sin(2 * np.pi * 75 * mt)
    sf.write(str(music_wav), np.clip(music, -0.95, 0.95).astype(np.float32), msr)

    return {"video": video_with_audio, "music": music_wav, "root": root}


def test_normalize_ranges():
    assert normalize_ranges(60.0, None) == [(0.0, 60.0)]
    assert normalize_ranges(60.0, [(10, 20), (19.9, 30), (45, 70)]) == [(10.0, 30.0), (45.0, 60.0)]


def test_analyze_video_respects_source_ranges(synthetic_media):
    ve = VectorEngine(use_openclip=False)
    av = analyze_video(
        str(synthetic_media["video"]),
        ranges=[(3.0, 9.5)],
        vector_engine=ve,
        use_cache=False,
        sample_fps=2.0,
    )
    assert len(av.timestamps) > 5
    assert float(av.timestamps.min()) >= 2.9
    assert float(av.timestamps.max()) <= 9.6
    assert av.embeddings.shape[0] == len(av.timestamps)
    assert len(av.speech_pauses) >= 1


def test_music_analyzer_and_playlist_loop(synthetic_media, tmp_path):
    looped = tmp_path / "looped.wav"
    prepare_music_track([str(synthetic_media["music"])], target_duration=14.0, out_wav_path=looped)
    ma = analyze_music(str(looped), min_slot_sec=1.0, max_slot_sec=3.0, target_duration=14.0)
    assert ma.duration >= 13.5
    assert len(ma.slots) >= 4
    assert 60.0 <= ma.bpm <= 200.0


def test_all_modes_and_render_with_watermark(synthetic_media, tmp_path):
    ve = VectorEngine(use_openclip=False)
    av = analyze_video(
        str(synthetic_media["video"]),
        ranges=[(2.0, 10.0)],
        vector_engine=ve,
        use_cache=False,
        sample_fps=2.0,
    )
    ma = analyze_music(str(synthetic_media["music"]), min_slot_sec=1.0, max_slot_sec=2.5, target_duration=5.0)

    # 1) Remix with music + 9:16 smart crop + delogo watermark removal
    plan_remix = build_edit_plan(
        [av],
        mode="Пересортица / Клип (Remix)",
        format_key="Shorts / Reels (9:16)",
        target_duration=5.0,
        music=ma,
    )
    assert len(plan_remix.clips) >= 2
    out_shorts = tmp_path / "out_shorts.mp4"
    wm = WatermarkConfig(mode="FFmpeg delogo (быстро)", boxes=[(270, 4, 42, 24)])
    render_edit_plan(plan_remix, out_shorts, crop_mode="smart_track", watermark=wm, encoder_pref="libx264")
    info_s = probe_video(str(out_shorts))
    assert info_s.width == 1080 and info_s.height == 1920 and info_s.duration >= 3.5

    # 2) Peak Highlight without music + Speech Guard + 16:9
    plan_peak = build_edit_plan(
        [av],
        mode="Один лучший отрезок (Peak Highlight)",
        format_key="Полноценное видео (16:9)",
        target_duration=3.5,
        music=None,
        use_speech_guard=True,
    )
    assert len(plan_peak.clips) == 1
    out_peak = tmp_path / "out_peak.mp4"
    render_edit_plan(plan_peak, out_peak, watermark=WatermarkConfig(mode="Выкл"), encoder_pref="libx264")
    info_p = probe_video(str(out_peak))
    assert info_p.width == 1920 and info_p.height == 1080 and info_p.duration >= 2.0

    # 3) Smart Digest
    plan_digest = build_edit_plan(
        [av],
        mode="Сюжетная выжимка (Smart Digest)",
        format_key="Полноценное видео (16:9)",
        target_duration=5.0,
        music=None,
    )
    assert len(plan_digest.clips) >= 1


def test_mcp_server_tools(synthetic_media, tmp_path):
    from mcp_server import (
        autoclip_analyze_video,
        autoclip_create_clip,
        autoclip_list_presets,
        autoclip_probe_video,
    )

    presets = autoclip_list_presets()
    assert "Shorts / Reels (9:16)" in presets["formats"]
    assert len(presets["montage_modes"]) == 3

    info = autoclip_probe_video(str(synthetic_media["video"]))
    assert info["width"] == 320 and info["height"] == 180

    analysis = autoclip_analyze_video(
        video_path=str(synthetic_media["video"]),
        ranges=[[2.0, 10.0]],
        top_k_peaks=3,
        use_cache=False,
    )
    assert len(analysis["top_peaks"]) >= 1

    out_mcp = tmp_path / "mcp_out.mp4"
    res = autoclip_create_clip(
        video_paths=[str(synthetic_media["video"])],
        output_path=str(out_mcp),
        music_paths=[str(synthetic_media["music"])],
        ranges=[[2.0, 10.0]],
        format_name="Shorts / Reels (9:16)",
        mode="Пересортица / Клип (Remix)",
        target_duration=4.5,
    )
    assert res["status"] == "ok"
    assert Path(res["output_path"]).exists()
    assert res["resolution"] == "1080x1920"


def test_anime_enhancer_and_4_3_bar_detection(tmp_path):
    from core.anime_enhancer import AnimeEnhanceConfig, build_anime_restore_filters, detect_black_bars

    # Create a 4:3 pillarboxed clip (black bars on left & right inside 320x180)
    bar_vid = tmp_path / "pillarbox.mp4"
    writer = cv2.VideoWriter(str(bar_vid), cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 180))
    for _ in range(24):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, 40:280] = (90, 130, 180)  # 240x180 = 4:3 content
        writer.write(frame)
    writer.release()

    crop = detect_black_bars(str(bar_vid), 0.0, 1.0)
    assert crop is not None
    cw, ch, cx, cy = crop
    assert 230 <= cw <= 244 and cx >= 38

    filters = build_anime_restore_filters(1.0)
    assert any("cas=" in f for f in filters)
    assert any("hqdn3d=" in f for f in filters)

    # Verify full render with AnimeEnhanceConfig preserving native 24fps
    ve = VectorEngine(use_openclip=False)
    av = analyze_video(str(bar_vid), vector_engine=ve, use_cache=False, sample_fps=4.0)
    plan = build_edit_plan([av], mode="Один лучший отрезок (Peak Highlight)", format_key="Shorts / Reels (9:16)", target_duration=1.0)
    out_anime = tmp_path / "anime_out.mp4"
    render_edit_plan(
        plan,
        out_anime,
        anime_enhance=AnimeEnhanceConfig(mode="Быстрая аниме-реставрация (FFmpeg)", auto_crop_4_3=True, preserve_native_fps=True),
        encoder_pref="libx264",
    )
    info = probe_video(str(out_anime))
    assert info.width == 1080 and info.height == 1920
    assert abs(info.fps - 24.0) < 0.5


def test_downloader_helpers(tmp_path):
    from core.downloader import (
        DEFAULT_FOLDER_PRESETS,
        list_media_in_folder,
        parse_urls_from_text,
    )

    urls = parse_urls_from_text("https://youtu.be/abc\n# comment\nhttps://youtu.be/abc https://youtu.be/xyz")
    assert urls == ["https://youtu.be/abc", "https://youtu.be/xyz"]
    assert len(DEFAULT_FOLDER_PRESETS) >= 3

    (tmp_path / "clip1.mp4").write_bytes(b"123")
    (tmp_path / "track1.mp3").write_bytes(b"456")
    vids, auds = list_media_in_folder(tmp_path)
    assert len(vids) == 1 and len(auds) == 1


def test_stream_sniffer_html_extraction():
    from core.stream_sniffer import extract_streams_and_embeds_from_html

    sample_html = """
    <html><body>
      <iframe src="https://vk.com/video_ext.php?oid=-123&id=456"></iframe>
      <script>var src = "https://cdn.example.com/anime/ep1/master.m3u8?token=abc";</script>
    </body></html>
    """
    res = extract_streams_and_embeds_from_html(sample_html, "https://anime-site.example/item/1")
    assert res.blocked_reason is None
    assert "https://cdn.example.com/anime/ep1/master.m3u8?token=abc" in res.streams
    assert "https://vk.com/video_ext.php?oid=-123&id=456" in res.embeds

    cf_html = "<html><title>Just a moment...</title><div class='cf-turnstile'></div></html>"
    res_cf = extract_streams_and_embeds_from_html(cf_html, "https://protected.example/")
    assert res_cf.blocked_reason is not None


def test_browser_catcher_stream_filtering():
    from core.browser_catcher import inspect_m3u8_text, is_valid_media_stream_url, sanitize_filename

    assert is_valid_media_stream_url("https://cdn.example.com/hls/master.m3u8?k=1") == "HLS (.m3u8)"
    assert is_valid_media_stream_url("https://cdn.example.com/vid/ep1.mp4") == "MP4"
    assert is_valid_media_stream_url("https://cdn.example.com/hls/seg_001.ts") is None
    assert is_valid_media_stream_url("https://doubleclick.net/ad.mp4") is None
    assert sanitize_filename("Инуясики: Серия 1 / 1990*?") == "Инуясики Серия 1 1990"

    m3u8_ad = "#EXTM3U\n#EXTINF:5.0,\nseg1.ts\n#EXTINF:10.0,\nseg2.ts\n#EXT-X-ENDLIST"
    dur, res, disc = inspect_m3u8_text(m3u8_ad)
    assert dur == 15.0 and res == "" and not disc

    m3u8_master = "#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=2000000,RESOLUTION=1280x720\n720.m3u8"
    dur2, res2, _ = inspect_m3u8_text(m3u8_master)
    assert dur2 is None and "720p" in res2

    # Verify smart duplicate selection (skips master manifests, ads, and duplicate same-duration streams)
    from core.browser_catcher import CapturedStream, select_unique_streams

    streams = [
        CapturedStream(1, "https://a/1.m3u8", "", "", "Geo", "HLS (.m3u8)", 1.0, est_duration_sec=None),
        CapturedStream(2, "https://a/2.m3u8", "", "", "Geo", "HLS (.m3u8)", 2.0, est_duration_sec=1620.0),
        CapturedStream(3, "https://a/3.m3u8", "", "", "Geo", "HLS (.m3u8)", 3.0, est_duration_sec=None),
        CapturedStream(4, "https://a/4.m3u8", "", "", "Geo", "HLS (.m3u8)", 4.0, est_duration_sec=1620.5),
        CapturedStream(5, "https://a/5.m3u8", "", "", "Geo", "HLS (.m3u8)", 5.0, est_duration_sec=1658.0),
        CapturedStream(6, "https://a/ad.m3u8", "", "", "Geo", "HLS (.m3u8)", 6.0, est_duration_sec=15.0),
    ]
    picked = select_unique_streams(streams)
    assert [s.index for s in picked] == [4, 5]


def test_clip_preview_and_undo_snapshot(synthetic_media, tmp_path):
    from app import _restore_snapshot, _snapshot_plan
    from core.media_utils import make_clip_preview

    prev_out = tmp_path / "mini_preview.mp4"
    built = make_clip_preview(str(synthetic_media["video"]), 4.0, 6.5, prev_out)
    assert built is not None and built.exists()
    info = probe_video(str(built))
    assert info.duration >= 2.0 and info.width <= 640

    ve = VectorEngine(use_openclip=False)
    av = analyze_video(str(synthetic_media["video"]), vector_engine=ve, use_cache=False, sample_fps=2.0)
    plan = build_edit_plan([av], mode="Пересортица / Клип (Remix)", format_key="Shorts / Reels (9:16)", target_duration=5.0)
    snap = _snapshot_plan(plan)
    orig_start = plan.clips[0].start
    plan.clips[0].enabled = False
    plan.clips[0].start = orig_start + 1.0
    _restore_snapshot(plan, snap)
    assert plan.clips[0].enabled is True and plan.clips[0].start == orig_start

    # Test scene reordering + undo order restoration
    if len(plan.clips) >= 2:
        from app import on_move_selected_clip

        orig_order = [c.clip_id for c in plan.clips]
        plan2, stack, _, _, _, _ = on_move_selected_clip(plan, orig_order[0], 1, [], av, None)
        assert [c.clip_id for c in plan2.clips[:2]] == [orig_order[1], orig_order[0]]
        _restore_snapshot(plan2, stack[-1])
        assert [c.clip_id for c in plan2.clips] == orig_order


def test_capcut_preview_and_zoom_pan_filter():
    from core.smart_crop import build_crop_filter, render_capcut_preview_frame

    dummy = np.full((180, 320, 3), 120, dtype=np.uint8)
    prev_9_16 = render_capcut_preview_frame(dummy, 1080, 1920, crop_mode="smart_track", zoom=1.4, pan_x=-0.3, pan_y=0.2)
    assert prev_9_16.shape == (426, 240, 3)

    prev_blur = render_capcut_preview_frame(dummy, 1080, 1920, crop_mode="blur_bg", zoom=0.9, pan_x=0.1, pan_y=-0.1)
    assert prev_blur.shape == (426, 240, 3)

    flt = build_crop_filter(1920, 1080, 1080, 1920, crop_mode="smart_track", zoom=1.5, pan_x=0.5, pan_y=-0.2)
    assert "crop=" in flt and "scale=1080:1920" in flt


def test_batch_split_into_multiple_shorts():
    from core.matcher import ClipDecision, EditPlan, split_plan_into_batches

    clips = [
        ClipDecision(i + 1, "v.mp4", i * 20.0, i * 20.0 + 20.0, 0.8, 0.7, 0.8, "drop", np.zeros(4, dtype=np.float32))
        for i in range(6)  # 6 clips x 20s = 120s total
    ]
    plan = EditPlan(mode="Пересортица / Клип (Remix)", format_name="Shorts / Reels (9:16)", clips=clips)
    batches = split_plan_into_batches(plan, max_batch_sec=58.0)
    assert len(batches) == 3  # 40s + 40s + 40s
    assert all(b.total_duration <= 58.0 for b in batches)


def test_instant_preview_and_smart_seek_meta(synthetic_media):
    from app import _prepare_instant_preview_source, on_nudge_trim
    from core.smart_crop import build_crop_filter, render_capcut_preview_frame

    # Fast ±2 min faststart buffer MP4 returns valid playable file with real duration
    src, off = _prepare_instant_preview_source(str(synthetic_media["video"]), 4.0, 8.0)
    assert src is not None and Path(src).exists() and off == 0.0

    # Start nudge -> seek_mode="start"; End nudge -> seek_mode="end" (jumps to last 5s)
    ns1, ne1, p_s1, p_e1, html_s = on_nudge_trim(10.0, 20.0, -1.0, 0.0, 0.0)
    assert ns1 == 9.0 and ne1 == 20.0 and "00:09" in p_s1 and 'data-seek="start"' in html_s

    ns2, ne2, p_s2, p_e2, html_e = on_nudge_trim(10.0, 20.0, 0.0, 1.0, 0.0)
    assert ns2 == 10.0 and ne2 == 21.0 and "00:21" in p_e2 and 'data-seek="end"' in html_e

    # Letterbox (black bars top/bottom with scalar zoom) works in both preview & full FFmpeg render with Anime Restore!
    dummy = np.full((180, 320, 3), 140, dtype=np.uint8)
    lb_prev = render_capcut_preview_frame(dummy, 1080, 1920, crop_mode="letterbox", zoom=1.15)
    assert lb_prev.shape == (426, 240, 3)
    lb_flt = build_crop_filter(1920, 1080, 1080, 1920, crop_mode="letterbox", zoom=1.15)
    assert "color=black@1" in lb_flt and "overlay=" in lb_flt

    from core.anime_enhancer import AnimeEnhanceConfig
    ve = VectorEngine(use_openclip=False)
    av = analyze_video(str(synthetic_media["video"]), ranges=[(3.0, 7.0)], vector_engine=ve, use_cache=False, sample_fps=2.0)
    plan = build_edit_plan([av], mode="Один лучший отрезок (Peak Highlight)", format_key="Shorts / Reels (9:16)", target_duration=2.0)
    out_lb = synthetic_media["root"] / "test_letterbox_anime.mp4"
    render_edit_plan(
        plan,
        out_lb,
        crop_mode="letterbox",
        crop_zoom=1.15,
        anime_enhance=AnimeEnhanceConfig(mode="Быстрая аниме-реставрация (FFmpeg)", auto_crop_4_3=True, preserve_native_fps=True),
        encoder_pref="libx264",
    )
    assert out_lb.exists() and probe_video(str(out_lb)).height == 1920


def test_whole_scenes_proportional_count():
    from core.matcher import build_edit_plan, compute_proportional_scene_count
    from core.media_utils import VideoInfo
    from core.video_analyzer import AnalyzedVideo

    assert compute_proportional_scene_count(12 * 60) in (3, 4)   # 12 min -> 3-4 scenes
    assert compute_proportional_scene_count(24 * 60) in (6, 7, 8)  # 24 min -> ~7 scenes
    assert compute_proportional_scene_count(120 * 60) >= 30    # 2 hours -> 30+ scenes

    # Build a synthetic 24-minute analyzed timeline with 7 distinct dynamic humps
    n = 24 * 60  # 1 sample/sec
    ts = np.arange(n, dtype=np.float32)
    scores = np.full(n, 0.2, dtype=np.float32)
    for center in (120, 310, 500, 690, 880, 1070, 1260):
        scores[center - 20 : center + 25] = 0.92
    embs = np.eye(4, dtype=np.float32)[np.arange(n) % 4]
    av = AnalyzedVideo(
        info=VideoInfo("ep.mp4", 1280, 720, 24.0, float(n), n * 24, True),
        ranges=[(0.0, float(n))],
        timestamps=ts,
        motion_scores=scores,
        audio_scores=scores,
        semantic_scores=scores,
        novelty_scores=scores,
        quality_mask=np.ones(n, dtype=bool),
        combined_scores=scores,
        scene_cuts=np.array([0.0, float(n)], dtype=np.float32),
        embeddings=embs,
        speech_pauses=[],
    )
    plan = build_edit_plan(
        [av],
        mode="🎬 Цельные сцены (без дробления, авто-кол-во)",
        format_key="Shorts / Reels (9:16)",
        target_duration=180.0,
        scene_min_sec=20.0,
        scene_max_sec=52.0,
    )
    assert len(plan.clips) in (6, 7, 8)
    assert all(18.0 <= c.duration <= 54.0 for c in plan.clips)
