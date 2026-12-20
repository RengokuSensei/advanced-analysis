"""Safe substrate tools for ADVANCED ANALYSIS."""

from advanced_analysis.tools.base import NonRetryableToolError, ToolResult
from advanced_analysis.tools.diagnostics import Diagnostic, capture_baseline, diagnostics, diff_diagnostics
from advanced_analysis.tools.env_probe import EnvProbe
from advanced_analysis.tools.fs_tools import ReadTracker, line_edit, read_file, resolve_in_workspace, search_files, write_file
from advanced_analysis.tools.repo_map import (
    HEAVY_MODEL_MAX_CHARS,
    SMALL_MODEL_MAX_CHARS,
    FileSummary,
    RepoMapResult,
    SymbolDef,
    build_repo_map,
    render_repo_map,
)
from advanced_analysis.tools.shell_tool import cap_head_tail, run_shell, scrub_env
from advanced_analysis.tools.vision_tool import extract_contact_sheet, media_probe

__all__ = [
    "Diagnostic",
    "EnvProbe",
    "FileSummary",
    "HEAVY_MODEL_MAX_CHARS",
    "NonRetryableToolError",
    "ReadTracker",
    "RepoMapResult",
    "SMALL_MODEL_MAX_CHARS",
    "SymbolDef",
    "ToolResult",
    "build_repo_map",
    "cap_head_tail",
    "capture_baseline",
    "diagnostics",
    "diff_diagnostics",
    "extract_contact_sheet",
    "line_edit",
    "media_probe",
    "read_file",
    "render_repo_map",
    "resolve_in_workspace",
    "run_shell",
    "scrub_env",
    "search_files",
    "write_file",
]
