"""Passive environment probing split into session-cached static() and 60s-TTL dynamic()."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
import urllib.request
import json
from pathlib import Path
from typing import Any, Dict, Optional

from advanced_analysis.config import safe_path_exists


class EnvProbe:
    """Strictly passive host capability & telemetry prober (never invokes su or sudo)."""

    STATIC_BINS = (
        "bwrap", "firejail", "ffmpeg", "ffprobe", "git", "node",
        "rg", "python3", "su", "sudo", "magisk", "ksud",
    )

    def __init__(
        self,
        workspace_root: Optional[Path] = None,
        *,
        parallel_slots: int = 1,
        vision_enabled: bool = False,
        llm_base_url: Optional[str] = None,
        dynamic_ttl_s: float = 60.0,
    ) -> None:
        self.root = (workspace_root or Path.cwd()).resolve()
        self.parallel_slots = max(1, int(parallel_slots))
        self.vision_enabled = bool(vision_enabled)
        self.llm_base_url = llm_base_url
        self.dynamic_ttl_s = dynamic_ttl_s
        self._static_cache: Optional[Dict[str, Any]] = None
        self._dynamic_cache: Optional[Dict[str, Any]] = None
        self._dynamic_ts: float = 0.0

    def _probe_llm_server(self) -> Dict[str, Any]:
        slots = self.parallel_slots
        vision = self.vision_enabled
        online = False
        models: list[str] = []
        if self.llm_base_url:
            try:
                url = self.llm_base_url.rstrip("/") + "/models"
                from advanced_analysis.llm.adapter import open_url_loopback_safe
                with open_url_loopback_safe(url, timeout=1.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    models = [m.get("id", "") for m in body.get("data", []) if isinstance(m, dict)]
                    online = True
                    if any("qwen3.5" in m.lower() or "vl" in m.lower() for m in models):
                        vision = True
            except Exception:
                online = False
        return {
            "online": online,
            "models": models,
            "parallel_slots": slots,
            "vision_enabled": vision,
            "vision_text_overlap": slots >= 2,
        }

    def static(self, *, force_refresh: bool = False, refresh: bool = False) -> Dict[str, Any]:
        if self._static_cache is not None and not (force_refresh or refresh):
            return dict(self._static_cache)

        bins = {name: (shutil.which(name) is not None) for name in self.STATIC_BINS}
        python_cmd = "python3" if bins.get("python3") else ("python" if shutil.which("python") else "")
        # Passive existence checks for rooted Android binaries without executing su/sudo
        bins["magisk"] = bins["magisk"] or safe_path_exists("/data/adb/magisk")
        bins["ksud"] = (
            bins["ksud"]
            or safe_path_exists("/data/adb/ksu/bin/ksud")
            or safe_path_exists("/data/adb/ksud")
        )
        bins["su"] = (
            bins["su"]
            or safe_path_exists("/system/bin/su")
            or safe_path_exists("/system/xbin/su")
        )

        is_termux = bool(os.environ.get("TERMUX_VERSION")) or safe_path_exists("/data/data/com.termux")
        self._static_cache = {
            "os_name": platform.system(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
            "python_cmd": python_cmd,
            "is_termux_android": is_termux,
            "cwd": str(self.root),
            "binaries": bins,
            "llm_server": self._probe_llm_server(),
        }
        return dict(self._static_cache)

    @staticmethod
    def _read_free_ram_mb() -> Optional[int]:
        meminfo = Path("/proc/meminfo")
        try:
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            return int(parts[1]) // 1024
        except OSError:
            return None
        return None

    @staticmethod
    def _read_free_vram_mb() -> Optional[int]:
        if shutil.which("nvidia-smi") is None:
            return None
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0].strip()
                return int(float(first))
        except Exception:
            return None
        return None

    def dynamic(self, *, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if (
            self._dynamic_cache is not None
            and not force_refresh
            and (now - self._dynamic_ts) < self.dynamic_ttl_s
        ):
            return dict(self._dynamic_cache)

        disk_free_mb = shutil.disk_usage(self.root).free // (1024 * 1024)
        self._dynamic_cache = {
            "free_ram_mb": self._read_free_ram_mb(),
            "free_vram_mb": self._read_free_vram_mb(),
            "free_disk_mb": disk_free_mb,
            "sampled_at": round(time.time(), 3),
        }
        self._dynamic_ts = now
        return dict(self._dynamic_cache)
