"""Runtime configuration, host environment detection, and profile presets."""

from __future__ import annotations

import json
import os
import platform
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Literal, Optional

ProfileName = Literal["flagship", "edge_android"]
BackendPreset = Literal["jan", "llama_server", "ollama", "openai_compat"]

DEFAULT_STAGE_A_BUDGETS: Dict[str, int] = {
    "metacognitive_gate": 128,
    "scout_llm_search": 256,
    "frame_auditor_flip": 512,
    "frame_auditor_phi": 1024,
    "axiom_breaker": 512,
    "builder": 768,
    "blind_inspector_tier1_fast": 0,
    "blind_inspector_tier2": 768,
    "refiner": 512,
}

DEFAULT_TIER_BUDGETS: Dict[int, Dict[str, float]] = {
    0: {"max_llm_calls": 1, "max_wall_s": 90.0},
    1: {"max_llm_calls": 10, "max_wall_s": 420.0},
    2: {"max_llm_calls": 15, "max_wall_s": 900.0},
}

SMALL_LOCAL_MODEL_HINTS = ("jan-v3.5-4b", "4b")


def is_small_local_model(model_name: Optional[str]) -> bool:
    """Return True when a configured model name is a <=4B small local tier-1 default."""
    low = (model_name or "").strip().lower()
    if not low:
        return True
    return any(tok in low for tok in SMALL_LOCAL_MODEL_HINTS)


def load_tier_budgets() -> Dict[int, Dict[str, float]]:
    budgets = {k: dict(v) for k, v in DEFAULT_TIER_BUDGETS.items()}
    raw = os.environ.get("AA_TIER_BUDGET", "").strip()
    if raw:
        try:
            overrides = json.loads(raw)
            if isinstance(overrides, dict):
                for tk, tv in overrides.items():
                    t_int = int(tk)
                    if isinstance(tv, dict):
                        budgets.setdefault(t_int, {}).update({k: float(v) for k, v in tv.items()})
        except (ValueError, TypeError):
            pass
    return budgets


BACKEND_DEFAULT_URLS: Dict[str, str] = {
    "jan": "http://127.0.0.1:1337/v1",
    "llama_server": "http://127.0.0.1:8080/v1",
    "ollama": "http://127.0.0.1:11434/v1",
    "openai_compat": "https://api.openai.com/v1",
}


def safe_path_exists(path: str | Path) -> bool:
    """Return True if *path* exists, treating PermissionError/OSError (e.g. Android SELinux) as False."""
    try:
        return Path(path).exists()
    except OSError:
        return False


def safe_path_is_dir(path: str | Path) -> bool:
    """Return True if *path* is an existing directory, treating OSError as False."""
    try:
        return Path(path).is_dir()
    except OSError:
        return False


def resolve_temp_dir() -> str:
    """Resolve temp directory cleanly across Linux, Windows, and Android Termux ($PREFIX/tmp)."""
    tmpdir = os.environ.get("TMPDIR", "").strip()
    if tmpdir:
        return tmpdir
    prefix = os.environ.get("PREFIX", "").strip()
    if prefix:
        p = Path(prefix) / "tmp"
        if safe_path_is_dir(p):
            return str(p)
    return tempfile.gettempdir()


@dataclass(frozen=True)
class PlatformInfo:
    """Snapshot of the local host OS, architecture, and key available tools."""

    os_name: str
    arch: str
    python_version: str
    is_termux_android: bool
    is_windows: bool
    is_linux: bool
    is_macos: bool
    cwd: str
    tmp_dir: str = ""
    tools_available: Dict[str, bool] = field(default_factory=dict)

    @classmethod
    def detect(cls) -> "PlatformInfo":
        sys_name = platform.system()
        is_termux = bool(os.environ.get("TERMUX_VERSION")) or safe_path_exists("/data/data/com.termux")
        probe_bins = ("git", "ffmpeg", "node", "uv", "su", "sudo", "llama-server", "ollama")
        tools = {name: shutil.which(name) is not None for name in probe_bins}
        return cls(
            os_name=sys_name,
            arch=platform.machine(),
            python_version=platform.python_version(),
            is_termux_android=is_termux,
            is_windows=(sys_name == "Windows"),
            is_linux=(sys_name == "Linux"),
            is_macos=(sys_name == "Darwin"),
            cwd=str(Path.cwd()),
            tmp_dir=resolve_temp_dir(),
            tools_available=tools,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "python_version": self.python_version,
            "is_termux_android": self.is_termux_android,
            "is_windows": self.is_windows,
            "is_linux": self.is_linux,
            "is_macos": self.is_macos,
            "cwd": self.cwd,
            "tmp_dir": self.tmp_dir,
            "tools_available": dict(self.tools_available),
        }


@dataclass
class BackendConfig:
    """Connection settings for any OpenAI-compatible inference server."""

    preset: BackendPreset = "jan"
    base_url: str = BACKEND_DEFAULT_URLS["jan"]
    model: str = "Jan-v3.5-4B"
    heavy_model: Optional[str] = "Qwen3.5-9B"
    fast_base_url: Optional[str] = None
    fast_model: Optional[str] = None
    tier2_base_url: Optional[str] = None
    tier2_model: Optional[str] = None
    tier2_api_key: Optional[str] = None
    api_key: str = "local"
    timeout_seconds: int = 180
    idle_timeout_seconds: float = 120.0
    supports_vision: bool = True
    supports_tools: bool = True

    @classmethod
    def from_env(cls) -> "BackendConfig":
        preset_raw = os.environ.get("AA_BACKEND", "jan").lower()
        preset: BackendPreset = preset_raw if preset_raw in BACKEND_DEFAULT_URLS else "jan"  # type: ignore[assignment]
        default_url = BACKEND_DEFAULT_URLS[preset]
        fast_base = os.environ.get("AA_FAST_BASE_URL", "").strip() or None
        fast_mdl = os.environ.get("AA_FAST_MODEL", "").strip() or None
        heavy_mdl = os.environ.get("AA_HEAVY_MODEL", "Qwen3.5-9B").strip() or None
        tier2_base = (
            os.environ.get("AA_TIER2_BASE_URL", "").strip()
            or os.environ.get("AA_TIER2_URL", "").strip()
            or None
        )
        tier2_mdl = os.environ.get("AA_TIER2_MODEL", "").strip() or None
        tier2_key = os.environ.get("AA_TIER2_API_KEY", "").strip() or None
        return cls(
            preset=preset,
            base_url=os.environ.get("AA_BASE_URL", default_url),
            model=os.environ.get("AA_MODEL", "Jan-v3.5-4B"),
            heavy_model=heavy_mdl,
            fast_base_url=fast_base,
            fast_model=fast_mdl,
            tier2_base_url=tier2_base,
            tier2_model=tier2_mdl,
            tier2_api_key=tier2_key,
            api_key=os.environ.get("AA_API_KEY", "local"),
            timeout_seconds=int(os.environ.get("AA_TIMEOUT", "180")),
            idle_timeout_seconds=float(os.environ.get("AA_IDLE_TIMEOUT", "120")),
        )


@dataclass
class EngineConfig:
    """Top-level configuration controlling reasoning power, limits, and safety."""

    profile: ProfileName = "flagship"
    heavy: bool = False
    builder_enable_thinking: bool = False
    max_council_steps: int = 12
    max_tool_turns: int = 10
    max_frontier_hypotheses: int = 2
    candidate_branches_k: int = 3
    max_concurrent_llm: int = 1
    parallel_slots: int = 1
    enable_vision_checks: bool = True
    enable_two_stage_json: bool = True
    enable_axiom_breaker: bool = False
    allow_pairwise_llm: bool = False
    enable_memory: bool = field(
        default_factory=lambda: os.environ.get("AA_MEMORY", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    stage_a_budgets: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_STAGE_A_BUDGETS))
    tier_budgets: Dict[int, Dict[str, float]] = field(default_factory=load_tier_budgets)
    skill_path: Path = Path(".agents/skills/advanced-analysis/SKILL.md")
    backend: BackendConfig = field(default_factory=BackendConfig.from_env)

    def __post_init__(self) -> None:
        self.apply_heavy_defaults()

    def apply_heavy_defaults(self) -> None:
        """Apply model-aware Tier 1 wall budget (900s) and socket TTFT (420s) when --heavy is active."""
        if not self.heavy:
            return
        if not os.environ.get("AA_TIMEOUT", "").strip() and int(self.backend.timeout_seconds) == 180:
            self.backend = replace(self.backend, timeout_seconds=420)
        raw_tb = os.environ.get("AA_TIER_BUDGET", "").strip()
        tier1_wall_overridden = False
        if raw_tb:
            try:
                parsed = json.loads(raw_tb)
                if isinstance(parsed, dict):
                    t1 = parsed.get("1") or parsed.get(1)
                    if isinstance(t1, dict) and "max_wall_s" in t1:
                        tier1_wall_overridden = True
            except (ValueError, TypeError):
                pass
        if not tier1_wall_overridden:
            budgets = {k: dict(v) for k, v in self.tier_budgets.items()}
            if 1 in budgets and float(budgets[1].get("max_wall_s", 0.0)) <= 420.0:
                budgets[1]["max_wall_s"] = 900.0
            self.tier_budgets = budgets

    def is_tier2_configured(self) -> bool:
        """Tier 2 requires --heavy, a dedicated Tier 2 backend, or a non-4B primary model."""
        if self.heavy:
            return True
        if (self.backend.tier2_base_url or "").strip() or (self.backend.tier2_model or "").strip():
            return True
        return not is_small_local_model(self.backend.model)

    def tier2_model_name(self) -> Optional[str]:
        if not self.is_tier2_configured():
            return None
        return (self.backend.tier2_model or "").strip() or (
            self.backend.model if (self.heavy or not is_small_local_model(self.backend.model)) else self.backend.heavy_model
        )

    def tier2_reason(self) -> Optional[str]:
        if self.is_tier2_configured():
            return None
        return (
            "Tier 2 disabled on default <=4B config; start with --heavy or configure a dedicated "
            "Tier 2 backend (never hot-swaps models mid-request on a single-slot 4 GB server)."
        )

    @classmethod
    def for_profile(cls, profile: ProfileName = "flagship") -> "EngineConfig":
        if profile == "edge_android":
            return cls(
                profile="edge_android",
                max_council_steps=6,
                max_tool_turns=6,
                max_frontier_hypotheses=1,
                candidate_branches_k=1,
                max_concurrent_llm=1,
                parallel_slots=1,
                enable_vision_checks=False,
                enable_two_stage_json=True,
                enable_axiom_breaker=False,
                allow_pairwise_llm=False,
                backend=BackendConfig(
                    preset="llama_server",
                    base_url=BACKEND_DEFAULT_URLS["llama_server"],
                    model="Jan-v3.5-4B",
                    fast_base_url=None,
                    fast_model=None,
                    supports_vision=False,
                ),
            )
        return cls(profile="flagship")
