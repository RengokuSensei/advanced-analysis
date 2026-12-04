"""Observable media probing and bounded contact-sheet extraction (ffmpeg/ffprobe)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import secrets
import shutil
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.tools.base import ToolResult
from advanced_analysis.tools.fs_tools import resolve_in_workspace


async def _run_media_exec(argv: Sequence[str], cwd: Path, timeout_s: float) -> Tuple[int, str, str, bool]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )

    async def _kill_pgroup() -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except Exception:
            pass

    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        return int(proc.returncode or 0), out_b.decode("utf-8", errors="replace"), err_b.decode("utf-8", errors="replace"), False
    except asyncio.TimeoutError:
        await _kill_pgroup()
        return 124, "", f"Media tool timed out after {timeout_s}s", True
    except asyncio.CancelledError:
        await _kill_pgroup()
        raise


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s)
        return round(float(num_s) / den, 3) if den else 0.0
    return round(float(rate_str), 3)


def _parse_audio_metrics(stderr_text: str) -> Dict[str, Any]:
    silences: List[Dict[str, float]] = []
    cur_start: Optional[float] = None
    for line in stderr_text.splitlines():
        ms = re.search(r"silence_start:\s*([0-9.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        me = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if me:
            silences.append({
                "start": float(me.group(1)) - float(me.group(2)),
                "end": float(me.group(1)),
                "duration": float(me.group(2)),
            })
            cur_start = None
    if cur_start is not None:
        silences.append({"start": cur_start, "end": cur_start, "duration": 0.0})

    lufs = None
    peak_db = None
    m_i = re.search(r"\bI:\s*([-0-9.]+)\s*LUFS", stderr_text)
    if m_i:
        lufs = float(m_i.group(1))
    m_pk = re.search(r"\bPeak:\s*([-0-9.]+)\s*dBFS", stderr_text)
    if m_pk:
        peak_db = float(m_pk.group(1))

    return {
        "silence_count": len(silences),
        "silences": silences[:15],
        "integrated_lufs": lufs,
        "true_peak_dbfs": peak_db,
    }


async def media_probe(
    root: Path,
    path: str,
    *,
    audio_metrics: bool = True,
    scan_seconds: float = 120.0,
    timeout_s: float = 15.0,
) -> ToolResult:
    """Inspect media streams via ffprobe and optional bounded ffmpeg silencedetect + ebur128."""
    t0 = time.perf_counter()
    try:
        target = resolve_in_workspace(root, path)
    except PermissionError as exc:
        return ToolResult(ok=False, error=str(exc), exit_code=1, retry_safe=True)
    if not target.is_file():
        return ToolResult(ok=False, error=f"Media file not found: {path}", exit_code=1, retry_safe=True)
    if not shutil.which("ffprobe"):
        return ToolResult(ok=False, error="ffprobe binary not found.", exit_code=1, retry_safe=True)

    rc, out, err, timed_out = await _run_media_exec(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", "--", str(target)],
        root.resolve(),
        timeout_s,
    )
    if rc != 0:
        return ToolResult(
            ok=False, error=err or "ffprobe failed", exit_code=124 if timed_out else rc,
            retry_safe=True, cancel_policy="kill_pgroup",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    info = json.loads(out or "{}")
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_s = float(fmt.get("duration") or (v_stream or a_stream or {}).get("duration") or 0.0)
    data: Dict[str, Any] = {
        "path": str(target.relative_to(root.resolve())),
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
        "width": int(v_stream.get("width", 0)) if v_stream else 0,
        "height": int(v_stream.get("height", 0)) if v_stream else 0,
        "fps": _parse_fps(str(v_stream.get("r_frame_rate", "0/1"))) if v_stream else 0.0,
        "duration_s": round(duration_s, 3),
        "codec": str((v_stream or a_stream or {}).get("codec_name", "")),
        "size_bytes": int(fmt.get("size") or target.stat().st_size),
    }

    if audio_metrics and a_stream is not None and shutil.which("ffmpeg"):
        arc, _, aerr, _ = await _run_media_exec(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-ss", "0", "-t", str(scan_seconds),
                "-i", str(target), "-af", "silencedetect=noise=-35dB:d=0.5,ebur128=peak=true",
                "-f", "null", "-",
            ],
            root.resolve(),
            max(timeout_s, 20.0),
        )
        data["audio_metrics"] = _parse_audio_metrics(aerr) if arc == 0 else {"error": aerr[-500:]}
        data["scan_coverage"] = "full" if duration_s <= scan_seconds else "partial"

    return ToolResult(
        ok=True, data=data, retry_safe=True, cancel_policy="kill_pgroup",
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


def _sheet_layout(profile: str, requested_frames: int, free_vram_mb: Optional[int]) -> Dict[str, int]:
    """Deterministic profile-based layout (safe when free_vram_mb is None on CPU/Android)."""
    _ = free_vram_mb  # Kept explicit in signature; policy avoids speculative VRAM timing math.
    if profile == "edge_android":
        n = min(max(1, requested_frames), 2)
        cols = n
        rows = 1
        max_edge_px = 512
        tile_w = max(256, max_edge_px // cols)
    else:
        n = min(max(1, requested_frames), 4)
        cols = 1 if n == 1 else 2
        rows = math.ceil(n / cols)
        max_edge_px = 768
        tile_w = max(256, max_edge_px // cols)
    return {"n": n, "cols": cols, "rows": rows, "tile_w": tile_w, "max_edge_px": max_edge_px}


async def extract_contact_sheet(
    root: Path,
    path: str,
    *,
    mode: str = "uniform",
    num_frames: int = 4,
    profile: str = "flagship",
    free_vram_mb: Optional[int] = None,
    timeout_s: float = 20.0,
) -> ToolResult:
    """Extract a bounded JPEG contact sheet under .aa_state/tmp/ using -frames:v capping."""
    t0 = time.perf_counter()
    probe_res = await media_probe(root, path, audio_metrics=False, timeout_s=timeout_s)
    if not probe_res.ok:
        return probe_res
    if not probe_res.data.get("has_video"):
        return ToolResult(ok=False, error=f"NO_VIDEO_STREAM: {path} has no video stream.", exit_code=1, retry_safe=True)
    if not shutil.which("ffmpeg"):
        return ToolResult(ok=False, error="ffmpeg binary not found.", exit_code=1, retry_safe=True)

    root_res = root.resolve()
    target = resolve_in_workspace(root_res, path)
    layout = _sheet_layout(profile, num_frames, free_vram_mb)
    n, cols, rows, tile_w = layout["n"], layout["cols"], layout["rows"], layout["tile_w"]

    tmp_dir = root_res / ".aa_state" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(4)
    out_sheet = tmp_dir / f"{target.stem}_sheet_{token}.jpg"
    frame_pat = tmp_dir / f"{target.stem}_f_{token}_%02d.png"

    duration = max(float(probe_res.data.get("duration_s") or 0.0), 0.1)
    if mode == "scene":
        vf_extract = f"select='gt(scene,0.3)',scale={tile_w}:-2"
        extract_argv = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(target),
            "-vf", vf_extract, "-vsync", "vfr", "-frames:v", str(n), str(frame_pat),
        ]
    else:
        fps_expr = f"{n}/{duration:.4f}"
        vf_extract = f"fps={fps_expr},scale={tile_w}:-2"
        extract_argv = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(target),
            "-vf", vf_extract, "-frames:v", str(n), str(frame_pat),
        ]

    try:
        rc, _, err, timed_out = await _run_media_exec(extract_argv, root_res, timeout_s)
        if rc != 0:
            return ToolResult(
                ok=False, error=err or "ffmpeg frame extraction failed",
                exit_code=124 if timed_out else rc, retry_safe=True, cancel_policy="kill_pgroup",
            )
        extracted = sorted(tmp_dir.glob(f"{target.stem}_f_{token}_*.png"))
        if not extracted:
            return ToolResult(ok=False, error="No frames extracted for contact sheet.", exit_code=1, retry_safe=True)

        actual_cols = min(cols, len(extracted))
        actual_rows = math.ceil(len(extracted) / actual_cols)
        tile_argv = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(frame_pat), "-vf", f"tile={actual_cols}x{actual_rows}", "-q:v", "4", str(out_sheet),
        ]
        trc, _, terr, t_timed_out = await _run_media_exec(tile_argv, root_res, timeout_s)
        if trc != 0:
            return ToolResult(
                ok=False, error=terr or "ffmpeg tiling failed",
                exit_code=124 if t_timed_out else trc, retry_safe=True, cancel_policy="kill_pgroup",
            )
    finally:
        for f in tmp_dir.glob(f"{target.stem}_f_{token}_*.png"):
            f.unlink(missing_ok=True)

    return ToolResult(
        ok=True,
        data={
            "sheet_path": str(out_sheet.relative_to(root_res)),
            "frames_tiled": len(extracted),
            "grid": f"{actual_cols}x{actual_rows}",
            "tile_width_px": tile_w,
            "max_edge_px": layout["max_edge_px"],
            "mode": mode,
        },
        retry_safe=True,
        cancel_policy="kill_pgroup",
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
