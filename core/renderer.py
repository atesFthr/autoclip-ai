"""FFmpeg renderer: hardware-accelerated (h264_amf / libx264) clip assembly, crop, WM & audio mix."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional

from config import DEFAULT_ORIG_AUDIO_MIX, FORMAT_PRESETS, get_output_dir
from core.anime_enhancer import (
    AnimeEnhanceConfig,
    build_anime_restore_filters,
    detect_black_bars,
    upscale_segment_realesrgan,
)
from core.matcher import ClipDecision, EditPlan
from core.media_utils import detect_best_h264_encoder, get_ffmpeg_exe, probe_video
from core.smart_crop import build_crop_filter, estimate_subject_center_x
from core.watermark_remover import WatermarkConfig, build_ffmpeg_wm_filters, inpaint_video_segment


def render_edit_plan(
    plan: EditPlan,
    output_path: Path,
    crop_mode: str = "smart_track",
    crop_zoom: float = 1.0,
    crop_pan_x: float = 0.0,
    crop_pan_y: float = 0.0,
    watermark: Optional[WatermarkConfig] = None,
    anime_enhance: Optional[AnimeEnhanceConfig] = None,
    keep_original_audio: bool = True,
    orig_audio_volume: float = DEFAULT_ORIG_AUDIO_MIX,
    encoder_pref: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Render all enabled clips in EditPlan into a single polished MP4 video."""
    active_clips = [c for c in plan.clips if c.enabled]
    if not active_clips:
        raise ValueError("Нет активных сцен для рендера.")

    ffmpeg = get_ffmpeg_exe()
    encoder = detect_best_h264_encoder(encoder_pref)
    preset = FORMAT_PRESETS.get(plan.format_name, FORMAT_PRESETS["Shorts / Reels (9:16)"])
    dst_w, dst_h, dst_fps = preset.width, preset.height, float(preset.fps)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_info_cache: Dict[str, tuple[int, int, float, bool]] = {}
    black_bar_cache: Dict[str, Optional[tuple[int, int, int, int]]] = {}

    # If preserve_native_fps is enabled, keep the primary source video's native FPS (e.g. 23.976 for anime)
    if anime_enhance and anime_enhance.preserve_native_fps:
        first_info = probe_video(active_clips[0].video_path)
        dst_fps = first_info.fps
        video_info_cache[active_clips[0].video_path] = (
            first_info.width,
            first_info.height,
            first_info.fps,
            first_info.has_audio,
        )

    with tempfile.TemporaryDirectory(dir=str(get_output_dir())) as tmpdir:
        tmp = Path(tmpdir)
        part_files: List[Path] = []

        for idx, clip in enumerate(active_clips):
            if progress_cb:
                progress_cb(
                    0.05 + 0.75 * (idx / max(1, len(active_clips))),
                    f"Рендер сцены {idx + 1}/{len(active_clips)} ({encoder})...",
                )

            if clip.video_path not in video_info_cache:
                vinfo = probe_video(clip.video_path)
                video_info_cache[clip.video_path] = (vinfo.width, vinfo.height, vinfo.fps, vinfo.has_audio)
            src_w, src_h, src_fps, has_audio = video_info_cache[clip.video_path]

            # Build filter chain: watermark (on source coords) -> 4:3 black-bar crop -> anime restore -> smart crop
            vf_parts: List[str] = []
            if watermark and watermark.mode not in ("Выкл", "Inpainting (Telea / прыгающий WM)", "Свой логотип поверх"):
                vf_parts.extend(build_ffmpeg_wm_filters(watermark, src_w, src_h))

            eff_w, eff_h = src_w, src_h
            if anime_enhance and anime_enhance.auto_crop_4_3:
                if clip.video_path not in black_bar_cache:
                    black_bar_cache[clip.video_path] = detect_black_bars(
                        clip.video_path, clip.start, clip.end
                    )
                bar_crop = black_bar_cache[clip.video_path]
                if bar_crop is not None:
                    bw, bh, bx, by = bar_crop
                    vf_parts.append(f"crop={bw}:{bh}:{bx}:{by}")
                    eff_w, eff_h = bw, bh

            center_x = 0.5
            if dst_h > dst_w and crop_mode == "smart_track":
                center_x = estimate_subject_center_x(
                    clip.video_path, clip.start, clip.end, eff_w, eff_h
                )

            seg_source = Path(clip.video_path)
            seg_start = clip.start
            seg_dur = clip.duration

            # Optional Inpainting mode runs ONLY on this short cut segment (fast on CPU!)
            if watermark and watermark.mode == "Inpainting (Telea / прыгающий WM)" and watermark.boxes:
                raw_cut = tmp / f"raw_{idx:04d}.mp4"
                inpainted = tmp / f"inp_{idx:04d}.mp4"
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", f"{seg_start:.3f}", "-i", str(seg_source),
                        "-t", f"{seg_dur:.3f}", "-an",
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                        str(raw_cut),
                    ]
                )
                if inpaint_video_segment(raw_cut, inpainted, watermark):
                    seg_source = inpainted
                    seg_start = 0.0

            # Optional Real-ESRGAN Vulkan AI Upscaling (realesr-animevideov3 on AMD RX 570, native FPS!)
            if anime_enhance and anime_enhance.mode == "AI Апскейл (Real-ESRGAN Vulkan)":
                ai_in = tmp / f"ai_in_{idx:04d}.mp4"
                ai_out = tmp / f"ai_out_{idx:04d}.mp4"
                pre_vf = ",".join(vf_parts) if vf_parts else "null"
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-ss", f"{seg_start:.3f}", "-i", str(seg_source),
                        "-t", f"{seg_dur:.3f}", "-an",
                        "-vf", pre_vf,
                        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "17",
                        str(ai_in),
                    ]
                )
                if upscale_segment_realesrgan(
                    ai_in,
                    ai_out,
                    fps=src_fps,
                    scale=anime_enhance.upscale_factor,
                    model_name=anime_enhance.model_name,
                ):
                    seg_source = ai_out
                    seg_start = 0.0
                    vf_parts = []  # already applied before upscale
                    up_info = probe_video(str(ai_out))
                    eff_w, eff_h = up_info.width, up_info.height
                else:
                    # Fallback to FFmpeg anime restoration if Real-ESRGAN binary is missing
                    vf_parts.extend(build_anime_restore_filters(anime_enhance.strength))
            elif anime_enhance and anime_enhance.mode == "Быстрая аниме-реставрация (FFmpeg)":
                vf_parts.extend(build_anime_restore_filters(anime_enhance.strength))

            crop_vf = build_crop_filter(
                eff_w,
                eff_h,
                dst_w,
                dst_h,
                crop_mode,
                center_x,
                zoom=crop_zoom,
                pan_x=crop_pan_x,
                pan_y=crop_pan_y,
            )

            part_out = tmp / f"part_{idx:04d}.mp4"
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
            cmd += ["-ss", f"{seg_start:.3f}", "-i", str(seg_source)]

            # If we replaced seg_source with video-only inpainted clip, still pull audio from original
            orig_audio_input_idx = 0
            if seg_source != Path(clip.video_path) and has_audio:
                cmd += ["-ss", f"{clip.start:.3f}", "-i", str(clip.video_path)]
                orig_audio_input_idx = 1

            # Optional custom logo overlay input
            logo_input_idx = None
            if (
                watermark
                and watermark.mode == "Свой логотип поверх"
                and watermark.logo_path
                and Path(watermark.logo_path).exists()
                and watermark.boxes
            ):
                cmd += ["-i", str(watermark.logo_path)]
                logo_input_idx = 1 if orig_audio_input_idx == 0 else 2

            # Decide audio strategy BEFORE adding output filter options (-vf / -filter_complex)
            need_orig_audio = (plan.music_path is None) or (keep_original_audio and orig_audio_volume > 0.01)
            null_audio_idx: Optional[int] = None
            if not (need_orig_audio and has_audio):
                cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100"]
                null_audio_idx = len([x for x in cmd if x == "-i"]) - 1

            # Assemble video filtergraph safely (chain each stage via explicit [v0],[v1]... pads)
            if logo_input_idx is not None and watermark and watermark.boxes:
                bx, by, bw, bh = watermark.boxes[0]
                stages = list(vf_parts)
                fc_parts, cur_pad = _chain_filter_stages(stages, "[0:v]")
                fc_parts.append(f"[{logo_input_idx}:v]scale={bw}:{bh}[lg]")
                fc_parts.append(f"{cur_pad}[lg]overlay={bx}:{by}[vwm]")
                fc_parts.append(f"[vwm]{crop_vf},fps={dst_fps:.4f},format=yuv420p[vout]")
                cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[vout]"]
            elif ";" in crop_vf or any(";" in p for p in vf_parts):
                fc_parts, cur_pad = _chain_filter_stages(vf_parts, "[0:v]")
                fc_parts.append(f"{cur_pad}{crop_vf},fps={dst_fps:.4f},format=yuv420p[vout]")
                cmd += ["-filter_complex", ";".join(fc_parts), "-map", "[vout]"]
            else:
                vf_all = ",".join(vf_parts + [crop_vf, f"fps={dst_fps:.4f}", "format=yuv420p"])
                cmd += ["-vf", vf_all, "-map", "0:v:0"]

            cmd += ["-t", f"{seg_dur:.3f}"]

            # Audio mapping per part
            if null_audio_idx is None:
                vol = 1.0 if plan.music_path is None else float(orig_audio_volume)
                af = f"volume={vol:.2f},afade=t=in:st=0:d=0.08,afade=t=out:st={max(0.0, seg_dur - 0.08):.3f}:d=0.08"
                cmd += ["-map", f"{orig_audio_input_idx}:a:0", "-af", af, "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k"]
            else:
                cmd += ["-map", f"{null_audio_idx}:a:0", "-shortest", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k"]

            cmd += _video_encoder_args(encoder)
            cmd += [str(part_out)]

            _run_ffmpeg(cmd)
            part_files.append(part_out)

        if progress_cb:
            progress_cb(0.85, "Склейка сцен и сведение звука...")

        concat_list = tmp / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in part_files),
            encoding="utf-8",
        )

        merged_video = tmp / "merged.mp4"
        _run_ffmpeg(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "concat", "-safe", "0", "-i", str(concat_list),
                "-c", "copy", str(merged_video),
            ]
        )

        if plan.music_path and Path(plan.music_path).exists():
            if keep_original_audio and orig_audio_volume > 0.01:
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(merged_video),
                        "-i", str(plan.music_path),
                        "-filter_complex",
                        "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                        "-map", "0:v:0", "-map", "[aout]",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        str(output_path),
                    ]
                )
            else:
                _run_ffmpeg(
                    [
                        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(merged_video),
                        "-i", str(plan.music_path),
                        "-map", "0:v:0", "-map", "1:a:0",
                        "-shortest",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart",
                        str(output_path),
                    ]
                )
        else:
            _run_ffmpeg(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(merged_video),
                    "-c", "copy", "-movflags", "+faststart",
                    str(output_path),
                ]
            )

    if progress_cb:
        progress_cb(1.0, f"Готово! Сохранено в {output_path.name}")
    return output_path


def _chain_filter_stages(vf_parts: List[str], in_pad: str = "[0:v]") -> tuple[List[str], str]:
    """Chain linear and multi-branch filter strings cleanly via [vst0], [vst1], ... pads."""
    if not vf_parts:
        return [], in_pad

    fc_parts: List[str] = []
    cur = in_pad
    linear_buf: List[str] = []
    stage_idx = 0

    def _flush_linear() -> None:
        nonlocal cur, stage_idx, linear_buf
        if not linear_buf:
            return
        nxt = f"[vst{stage_idx}]"
        stage_idx += 1
        fc_parts.append(f"{cur}{','.join(linear_buf)}{nxt}")
        cur = nxt
        linear_buf = []

    for part in vf_parts:
        if ";" in part:
            _flush_linear()
            nxt = f"[vst{stage_idx}]"
            stage_idx += 1
            fc_parts.append(f"{cur}{part}{nxt}")
            cur = nxt
        else:
            linear_buf.append(part)

    _flush_linear()
    return fc_parts, cur


def _video_encoder_args(encoder: str) -> List[str]:
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22"]
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "22"]
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", "22"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "21"]


def _run_ffmpeg(cmd: List[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Ошибка FFmpeg:\n{res.stderr[-1000:]}")
