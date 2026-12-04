"""Dumb, observable multi-language syntax/lint diagnostics with Counter-based baseline diffing."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import tempfile
import time
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.tools.base import ToolResult
from advanced_analysis.tools.fs_tools import is_binary_file, resolve_in_workspace

JS_SCRIPT_TYPES = frozenset({
    "", "text/javascript", "application/javascript",
    "module", "text/ecmascript", "application/ecmascript",
})
MAX_DIFF_ITEMS = 15


@dataclass(frozen=True)
class Diagnostic:
    file: str
    line: int
    col: int
    code: str
    tool: str
    severity: str
    message: str

    def normalized_message(self) -> str:
        msg = re.sub(r"\b(?:line|col(?:umn)?)\s*\d+\b", "<n>", self.message, flags=re.IGNORECASE)
        msg = re.sub(r":\d+(?::\d+)?\b", ":<n>", msg)
        msg = re.sub(r"\(\s*\d+\s*,\s*\d+\s*\)", "(<n>,<n>)", msg)
        return re.sub(r"\s+", " ", msg).strip()

    def identity_key(self) -> str:
        raw = f"{self.file}\x00{self.code}\x00{self.tool}\x00{self.normalized_message()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Diagnostic":
        return cls(
            file=str(d["file"]), line=int(d.get("line", 0)), col=int(d.get("col", 0)),
            code=str(d.get("code", "")), tool=str(d.get("tool", "")),
            severity=str(d.get("severity", "error")), message=str(d.get("message", "")),
        )


def diff_diagnostics(
    baseline: Sequence[Diagnostic],
    current: Sequence[Diagnostic],
) -> Dict[str, Any]:
    """Diff diagnostics by normalized identity key using Counter for duplicate-safe accounting."""
    base_map: Dict[str, List[Diagnostic]] = defaultdict(list)
    curr_map: Dict[str, List[Diagnostic]] = defaultdict(list)
    for d in sorted(baseline, key=lambda x: (x.file, x.line, x.col, x.code)):
        base_map[d.identity_key()].append(d)
    for d in sorted(current, key=lambda x: (x.file, x.line, x.col, x.code)):
        curr_map[d.identity_key()].append(d)

    base_counts = Counter({k: len(v) for k, v in base_map.items()})
    curr_counts = Counter({k: len(v) for k, v in curr_map.items()})

    new_errors: List[Dict[str, Any]] = []
    resolved_errors: List[Dict[str, Any]] = []
    persisting: List[Dict[str, Any]] = []

    for key in sorted(set(base_map) | set(curr_map)):
        b_list = base_map.get(key, [])
        c_list = curr_map.get(key, [])
        n_match = min(base_counts[key], curr_counts[key])
        for i in range(n_match):
            b_item, c_item = b_list[i], c_list[i]
            moved = (b_item.file, b_item.line, b_item.col) != (c_item.file, c_item.line, c_item.col)
            persisting.append({"diagnostic": c_item.to_dict(), "moved": moved})
        for d in c_list[n_match:]:
            new_errors.append(d.to_dict())
        for d in b_list[n_match:]:
            resolved_errors.append(d.to_dict())

    return {
        "new_errors": new_errors[:MAX_DIFF_ITEMS],
        "resolved_errors": resolved_errors[:MAX_DIFF_ITEMS],
        "persisting": persisting[:MAX_DIFF_ITEMS],
        "counts": {
            "new": len(new_errors),
            "resolved": len(resolved_errors),
            "persisting": len(persisting),
        },
    }


async def _run_subproc(argv: Sequence[str], cwd: Path, timeout_s: float) -> Tuple[int, str, str, bool]:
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
        return 124, "", f"Diagnostic checker timed out after {timeout_s}s", True
    except asyncio.CancelledError:
        await _kill_pgroup()
        raise


class _ScriptExtractor(HTMLParser):
    """Extracts inline JS <script> blocks with exact starting HTML line numbers."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.blocks: List[Dict[str, Any]] = []
        self._in_script = False
        self._skip = False
        self._is_module = False
        self._start_line = 1
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() != "script":
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        stype = attr_map.get("type", "").strip().lower()
        self._in_script = True
        self._skip = ("src" in attr_map) or (stype not in JS_SCRIPT_TYPES)
        self._is_module = (stype == "module")
        tag_line, _ = self.getpos()
        raw_tag = self.get_starttag_text() or ""
        self._start_line = tag_line + raw_tag.count("\n")
        self._chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_script and not self._skip:
            self._chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            if not self._skip:
                body = "".join(self._chunks)
                if body.strip():
                    self.blocks.append({
                        "start_line": self._start_line,
                        "is_module": self._is_module,
                        "code": body,
                    })
            self._in_script = False
            self._skip = False
            self._chunks = []


def _parse_node_check_error(stderr: str, rel_file: str, *, line_offset: int = 0) -> List[Diagnostic]:
    lines = stderr.splitlines()
    node_line = 1
    col = 0
    for ln in lines:
        m = re.search(r":(\d+)(?::(\d+))?\s*$", ln)
        if m:
            node_line = int(m.group(1))
            col = int(m.group(2)) if m.group(2) else 0
            break
    if col == 0:
        for ln in lines:
            if ln.strip() == "^":
                col = ln.index("^") + 1
                break
    msg_line = next((ln.strip() for ln in lines if re.match(r"^[A-Za-z]*Error:", ln.strip())), "")
    if not msg_line:
        msg_line = stderr.strip().splitlines()[-1] if stderr.strip() else "JS syntax error"
    code = msg_line.split(":", 1)[0].strip() if ":" in msg_line else "SyntaxError"
    return [Diagnostic(
        file=rel_file,
        line=line_offset + node_line,
        col=col,
        code=code,
        tool="node",
        severity="error",
        message=msg_line,
    )]


async def _check_python(target: Path, rel: str, root: Path, timeout_s: float) -> List[Diagnostic]:
    diags: List[Diagnostic] = []
    source = target.read_text(encoding="utf-8", errors="replace")
    try:
        ast.parse(source, filename=rel)
    except SyntaxError as exc:
        diags.append(Diagnostic(
            file=rel, line=int(exc.lineno or 1), col=int(exc.offset or 0),
            code="SyntaxError", tool="ast", severity="error", message=str(exc.msg or exc),
        ))
        return diags

    if shutil.which("ruff"):
        rc, out, _, _ = await _run_subproc(["ruff", "check", "--output-format", "json", "--", str(target)], root, timeout_s)
        if rc != 0 and out.strip():
            try:
                for item in json.loads(out):
                    loc = item.get("location", {})
                    diags.append(Diagnostic(
                        file=rel, line=int(loc.get("row", 0)), col=int(loc.get("column", 0)),
                        code=str(item.get("code", "RUFF")), tool="ruff",
                        severity="error", message=str(item.get("message", "")),
                    ))
            except json.JSONDecodeError:
                pass
    if shutil.which("pyright"):
        rc, out, _, _ = await _run_subproc(["pyright", "--outputjson", "--", str(target)], root, timeout_s)
        if rc != 0 and out.strip():
            try:
                for item in json.loads(out).get("generalDiagnostics", []):
                    rng = item.get("range", {}).get("start", {})
                    diags.append(Diagnostic(
                        file=rel, line=int(rng.get("line", 0)) + 1, col=int(rng.get("character", 0)) + 1,
                        code=str(item.get("rule", "PYRIGHT")), tool="pyright",
                        severity=str(item.get("severity", "error")), message=str(item.get("message", "")),
                    ))
            except json.JSONDecodeError:
                pass
    return diags


async def _check_html_scripts(target: Path, rel: str, root: Path, timeout_s: float) -> List[Diagnostic]:
    if not shutil.which("node"):
        return []
    parser = _ScriptExtractor()
    parser.feed(target.read_text(encoding="utf-8", errors="replace"))
    parser.close()
    diags: List[Diagnostic] = []
    for blk in parser.blocks:
        suffix = ".mjs" if blk["is_module"] else ".js"
        tmp_path: Optional[Path] = None
        try:
            fd, raw_tmp = tempfile.mkstemp(prefix="aa_html_js_", suffix=suffix)
            os.close(fd)
            tmp_path = Path(raw_tmp)
            tmp_path.write_text(blk["code"], encoding="utf-8")
            rc, _, err, _ = await _run_subproc(["node", "--check", "--", str(tmp_path)], root, timeout_s)
            if rc != 0:
                diags.extend(_parse_node_check_error(err, rel, line_offset=blk["start_line"] - 1))
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return diags


async def _collect_file_diagnostics(root: Path, target: Path, timeout_s: float) -> List[Diagnostic]:
    if not target.is_file() or is_binary_file(target):
        return []
    rel = str(target.relative_to(root.resolve()))
    suf = target.suffix.lower()

    if suf == ".py":
        return await _check_python(target, rel, root, timeout_s)
    if suf in (".js", ".mjs", ".cjs") and shutil.which("node"):
        rc, _, err, _ = await _run_subproc(["node", "--check", "--", str(target)], root, timeout_s)
        return _parse_node_check_error(err, rel) if rc != 0 else []
    if suf == ".json":
        try:
            json.loads(target.read_text(encoding="utf-8"))
            return []
        except json.JSONDecodeError as exc:
            return [Diagnostic(file=rel, line=exc.lineno, col=exc.colno, code="JSONDecodeError", tool="json", severity="error", message=exc.msg)]
    if suf == ".toml":
        try:
            tomllib.loads(target.read_text(encoding="utf-8"))
            return []
        except tomllib.TOMLDecodeError as exc:
            return [Diagnostic(file=rel, line=1, col=0, code="TOMLDecodeError", tool="tomllib", severity="error", message=str(exc))]
    if suf in (".sh", ".bash"):
        sh_bin = "bash" if (suf == ".bash" and shutil.which("bash")) else "sh"
        if shutil.which(sh_bin):
            rc, _, err, _ = await _run_subproc([sh_bin, "-n", "--", str(target)], root, timeout_s)
            if rc != 0:
                m = re.search(r"line\s+(\d+)", err)
                ln = int(m.group(1)) if m else 1
                return [Diagnostic(file=rel, line=ln, col=0, code="ShellSyntaxError", tool=sh_bin, severity="error", message=err.strip())]
        return []
    if suf in (".html", ".htm"):
        return await _check_html_scripts(target, rel, root, timeout_s)
    return []


def _baseline_path(root: Path, baseline_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", baseline_id)
    return root.resolve() / ".aa_state" / "baselines" / f"{safe_id}.json"


async def capture_baseline(
    root: Path,
    paths: Sequence[str | Path],
    *,
    baseline_id: str,
    timeout_s: float = 8.0,
) -> ToolResult:
    """Collect diagnostics for paths and persist baseline under .aa_state/baselines/<baseline_id>.json."""
    t0 = time.perf_counter()
    root_res = root.resolve()
    all_diags: List[Diagnostic] = []
    checked: List[str] = []
    for p in paths:
        try:
            target = resolve_in_workspace(root_res, str(p))
        except PermissionError as exc:
            return ToolResult(ok=False, error=str(exc), exit_code=1, retry_safe=True)
        checked.append(str(target.relative_to(root_res)))
        if target.is_file():
            all_diags.extend(await _collect_file_diagnostics(root_res, target, timeout_s))

    bpath = _baseline_path(root_res, baseline_id)
    bpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = bpath.parent / f".{bpath.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    payload = json.dumps({"baseline_id": baseline_id, "paths": checked, "diagnostics": [d.to_dict() for d in all_diags]}, indent=2)
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, bpath)
    finally:
        tmp.unlink(missing_ok=True)

    return ToolResult(
        ok=True,
        data={"baseline_id": baseline_id, "count": len(all_diags), "path": str(bpath.relative_to(root_res))},
        retry_safe=True,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


async def diagnostics(
    root: Path,
    path: str | Sequence[str],
    *,
    baseline_id: Optional[str] = None,
    timeout_s: float = 8.0,
) -> ToolResult:
    """Run diagnostics on one or more workspace files, optionally diffing against a stored baseline."""
    t0 = time.perf_counter()
    root_res = root.resolve()
    raw_paths = [path] if isinstance(path, str) else list(path)
    current: List[Diagnostic] = []
    checked: List[str] = []
    for p in raw_paths:
        try:
            target = resolve_in_workspace(root_res, str(p))
        except PermissionError as exc:
            return ToolResult(ok=False, error=str(exc), exit_code=1, retry_safe=True)
        checked.append(str(target.relative_to(root_res)))
        current.extend(await _collect_file_diagnostics(root_res, target, timeout_s))

    data: Dict[str, Any] = {
        "paths": checked,
        "diagnostics": [d.to_dict() for d in current[:MAX_DIFF_ITEMS]],
        "total_diagnostics": len(current),
    }

    if baseline_id is not None:
        bpath = _baseline_path(root_res, baseline_id)
        if not bpath.is_file():
            return ToolResult(ok=False, error=f"Baseline '{baseline_id}' not found.", exit_code=1, retry_safe=True)
        raw_base = json.loads(bpath.read_text(encoding="utf-8"))
        base_diags = [Diagnostic.from_dict(x) for x in raw_base.get("diagnostics", [])]
        data["baseline_id"] = baseline_id
        data["diff"] = diff_diagnostics(base_diags, current)

    return ToolResult(
        ok=(len(current) == 0),
        data=data,
        exit_code=0 if len(current) == 0 else 1,
        retry_safe=True,
        cancel_policy="kill_pgroup",
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
