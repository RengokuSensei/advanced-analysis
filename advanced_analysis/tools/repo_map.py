"""Pure-stdlib AST + Personalized PageRank repository map for multi-file tasks."""

from __future__ import annotations

import ast
import math
import os
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from advanced_analysis.safety.audit import IGNORED_DIRS

PYTHON_EXTS = frozenset({".py", ".pyi"})
GENERIC_EXTS = frozenset({".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".rs"})
SUPPORTED_EXTS = PYTHON_EXTS | GENERIC_EXTS

MAX_DEFAULT_FILES = 250
MAX_FILE_BYTES = 256 * 1024
SMALL_MODEL_MAX_CHARS = 900
HEAVY_MODEL_MAX_CHARS = 1800
DEFAULT_MAX_CHARS = 1200
MAX_PARSE_CACHE_ENTRIES = 1024

# Thread-safe in-process mtime+size parse cache (inspired by freebuff's ParseCache) keyed by resolved path.
_PARSE_CACHE_LOCK = threading.Lock()
_PARSE_CACHE: Dict[str, Tuple[int, int, str, Optional[FileSummary]]] = {}


def clear_parse_cache() -> None:
    """Clear the in-process AST/symbol parse cache."""
    with _PARSE_CACHE_LOCK:
        _PARSE_CACHE.clear()

_STOP_TOKENS = frozenset({
    "self", "cls", "init", "main", "get", "set", "run", "add", "pop", "keys",
    "values", "items", "copy", "update", "clear", "read", "write", "close",
    "open", "load", "dump", "loads", "dumps", "str", "int", "float", "bool",
    "list", "dict", "tuple", "len", "any", "all", "min", "max", "sum", "range",
    "type", "repr", "format", "append", "extend", "strip", "split", "join",
    "replace", "lower", "upper", "start", "stop", "name", "path", "data",
    "text", "args", "kwargs", "result", "error", "value", "key", "item",
    "index", "count", "size", "status", "true", "false", "none",
    # Common prompt stopwords
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "then",
    "fix", "edit", "patch", "file", "files", "code", "test", "tests", "make",
    "add", "keep", "only", "also", "must", "should", "using", "via", "after",
    "before", "without", "all", "not", "are", "was", "have", "has", "will",
    "can", "return", "returns", "function", "class", "method", "module",
})

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_FILE_HINT_RE = re.compile(r"(?<![0-9.])([A-Za-z0-9_./-]*[A-Za-z][A-Za-z0-9_/-]*\.[A-Za-z][A-Za-z0-9]{0,7})\b")

# Simple, bounded regexes for non-Python fallback
_JS_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    re.MULTILINE,
)
_JS_EXPORT_CONST_RE = re.compile(
    r"^\s*export\s+(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=",
    re.MULTILINE,
)
_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+[^"'\n;]*?\bfrom\s+|require\s*\(\s*)["']([^"'\n]+)["']""",
)
_GO_DEF_RE = re.compile(
    r"^(?:func\s+(?:\([^)]*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(|type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b)",
    re.MULTILINE,
)
_RS_DEF_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_RS_MOD_RE = re.compile(r"^\s*(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.MULTILINE)
_RS_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+crate::([A-Za-z0-9_:]+)", re.MULTILINE)


@dataclass(frozen=True)
class SymbolDef:
    """Compact representation of a top-level class or function."""

    name: str
    kind: str  # "def" | "class"
    signature: str
    line: int
    methods: Tuple[str, ...] = ()


@dataclass(frozen=True)
class FileSummary:
    """Parsed structural summary of a single source file."""

    rel_path: str
    language: str
    defs: Tuple[SymbolDef, ...]
    def_names: FrozenSet[str]
    raw_imports: Tuple[Tuple[Optional[str], int, Tuple[str, ...]], ...]
    ref_counts: Dict[str, int]
    is_test: bool
    text_tokens: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class RepoMapResult:
    """Ranked repository dependency graph and token-bounded text rendering."""

    text: str
    ranked_files: Tuple[Tuple[str, float], ...]
    edges: Dict[str, Tuple[str, ...]]
    total_files_scanned: int
    truncated: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "repo_map": self.text,
            "repo_map_files": [p for p, _ in self.ranked_files],
            "total_files_scanned": self.total_files_scanned,
            "truncated": self.truncated,
        }


def _is_test_path(rel_path: str) -> bool:
    p = Path(rel_path)
    name = p.name.lower()
    parts = {part.lower() for part in p.parts[:-1]}
    if name.startswith("test_") or name.endswith(("_test.py", "_test.go")):
        return True
    if ".test." in name or ".spec." in name:
        return True
    if "tests" in parts or "__tests__" in parts:
        return True
    return False


def _short_default(node: Optional[ast.expr]) -> str:
    if node is None:
        return ""
    if isinstance(node, ast.Constant):
        rep = repr(node.value)
        return rep if len(rep) <= 8 else "..."
    return "..."


def _format_py_args(args: ast.arguments, *, strip_self: bool = False) -> str:
    pos = list(args.posonlyargs) + list(args.args)
    if strip_self and pos and pos[0].arg in ("self", "cls"):
        pos = pos[1:]
    defaults: List[Optional[ast.expr]] = [None] * (len(list(args.posonlyargs) + list(args.args)) - len(args.defaults)) + list(args.defaults)
    if strip_self and len(defaults) > len(pos):
        defaults = defaults[1:]

    items: List[str] = []
    for a, dflt in zip(pos, defaults):
        if dflt is not None:
            items.append(f"{a.arg}={_short_default(dflt)}")
        else:
            items.append(a.arg)
    if args.vararg is not None:
        items.append(f"*{args.vararg.arg}")
    for kw, kdflt in zip(args.kwonlyargs, args.kw_defaults):
        if kdflt is not None:
            items.append(f"{kw.arg}={_short_default(kdflt)}")
        else:
            items.append(kw.arg)
    if args.kwarg is not None:
        items.append(f"**{args.kwarg.arg}")

    out = ", ".join(items)
    if len(out) > 42:
        out = out[:39].rstrip(", ") + "..."
    return out


def _short_return_ann(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    return _short_type_ann(node.returns, prefix=" -> ")


def _short_type_ann(ann: Optional[ast.expr], *, prefix: str = "") -> str:
    if ann is None:
        return ""
    if isinstance(ann, ast.Name) and len(ann.id) <= 10:
        return f"{prefix}{ann.id}"
    if isinstance(ann, ast.Constant) and ann.value is None:
        return f"{prefix}None"
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name) and len(ann.value.id) <= 8:
        return f"{prefix}{ann.value.id}[...]"
    return ""


def _is_dataclass_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id == "dataclass"
    if isinstance(target, ast.Attribute):
        return target.attr == "dataclass"
    return False


def _shortest_unique_dep_labels(paths: Iterable[str]) -> Dict[str, str]:
    """Map each rel_path to its shortest unambiguous trailing path suffix."""
    all_p = sorted(set(paths))
    labels: Dict[str, str] = {}
    parts_map = {p: Path(p).parts for p in all_p}
    max_depth = max((len(v) for v in parts_map.values()), default=1)
    unresolved = list(all_p)
    depth = 1
    while unresolved and depth <= max_depth:
        buckets: Dict[str, List[str]] = defaultdict(list)
        for p in unresolved:
            parts = parts_map[p]
            suffix = "/".join(parts[-depth:]) if len(parts) >= depth else p
            buckets[suffix].append(p)
        next_unresolved: List[str] = []
        for suffix, group in buckets.items():
            if len(group) == 1:
                labels[group[0]] = suffix
            else:
                next_unresolved.extend(group)
        unresolved = next_unresolved
        depth += 1
    for p in unresolved:
        labels[p] = p
    return labels


def _parse_python_file(rel_path: str, source: str) -> Optional[FileSummary]:
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError, RecursionError):
        return None

    defs: List[SymbolDef] = []
    def_names: Set[str] = set()
    raw_imports: List[Tuple[Optional[str], int, Tuple[str, ...]]] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            prefix = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
            sig = f"{prefix} {stmt.name}({_format_py_args(stmt.args)}){_short_return_ann(stmt)}"
            defs.append(SymbolDef(name=stmt.name, kind="def", signature=sig, line=stmt.lineno))
            def_names.add(stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            bases: List[str] = []
            for base in stmt.bases[:2]:
                if isinstance(base, ast.Name):
                    bases.append(base.id)
                elif isinstance(base, ast.Attribute):
                    bases.append(base.attr)
            base_s = f"({', '.join(bases)})" if bases else ""
            is_dc = any(_is_dataclass_decorator(d) for d in stmt.decorator_list)
            fields: List[str] = []
            methods: List[str] = []
            for item in stmt.body:
                if is_dc and isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    fname = item.target.id
                    if fname.startswith("_"):
                        continue
                    if len(fields) < 6:
                        fann = _short_type_ann(item.annotation, prefix=": ")
                        if item.value is not None:
                            fdef = _short_default(item.value)
                            fields.append(f"{fname}{fann}={fdef}")
                        else:
                            fields.append(f"{fname}{fann}")
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("_") and item.name != "__init__":
                        continue
                    def_names.add(item.name)
                    if len(methods) < 6:
                        msig = f"{item.name}({_format_py_args(item.args, strip_self=True)})"
                        methods.append(msig)
            sig = f"class {stmt.name}{base_s}"
            parts: List[str] = []
            if fields:
                parts.append(", ".join(fields))
            if methods:
                parts.append(", ".join(methods))
            if parts:
                sig = f"{sig}: {'; '.join(parts)}"
            defs.append(
                SymbolDef(
                    name=stmt.name,
                    kind="class",
                    signature=sig,
                    line=stmt.lineno,
                    methods=tuple(methods),
                )
            )
            def_names.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                raw_imports.append((alias.name, 0, ()))
        elif isinstance(stmt, ast.ImportFrom):
            names = tuple(a.name for a in stmt.names if a.name and a.name != "*")
            raw_imports.append((stmt.module, int(stmt.level or 0), names))

    ref_counts: Counter[str] = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            continue
        if isinstance(node, ast.ImportFrom) and node is not tree:
            # Capture function-scoped imports for dependency edges too
            names = tuple(a.name for a in node.names if a.name and a.name != "*")
            entry = (node.module, int(node.level or 0), names)
            if entry not in raw_imports:
                raw_imports.append(entry)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            tok = node.id
            if len(tok) > 2 and tok.lower() not in _STOP_TOKENS:
                ref_counts[tok] += 1
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            tok = node.attr
            if len(tok) > 2 and tok.lower() not in _STOP_TOKENS:
                ref_counts[tok] += 1

    text_tokens = frozenset(
        m.group(0).lower()
        for m in _TOKEN_RE.finditer(source)
        if m.group(0).lower() not in _STOP_TOKENS
    )

    return FileSummary(
        rel_path=rel_path,
        language="python",
        defs=tuple(defs),
        def_names=frozenset(def_names),
        raw_imports=tuple(raw_imports),
        ref_counts=dict(ref_counts),
        is_test=_is_test_path(rel_path),
        text_tokens=text_tokens,
    )


def _parse_generic_file(rel_path: str, source: str, ext: str) -> FileSummary:
    defs: List[SymbolDef] = []
    def_names: Set[str] = set()
    raw_imports: List[Tuple[Optional[str], int, Tuple[str, ...]]] = []

    if ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
        lang = "ts" if ext in (".ts", ".tsx") else "js"
        for m in _JS_DEF_RE.finditer(source):
            kind, name = m.group(1), m.group(2)
            line = source.count("\n", 0, m.start()) + 1
            defs.append(SymbolDef(name=name, kind="class" if kind in ("class", "interface") else "def", signature=f"{kind} {name}", line=line))
            def_names.add(name)
        for m in _JS_EXPORT_CONST_RE.finditer(source):
            name = m.group(1)
            if name not in def_names:
                line = source.count("\n", 0, m.start()) + 1
                defs.append(SymbolDef(name=name, kind="def", signature=f"const {name}", line=line))
                def_names.add(name)
        for m in _JS_IMPORT_RE.finditer(source):
            raw_imports.append((m.group(1), -1, ()))
    elif ext == ".go":
        lang = "go"
        for m in _GO_DEF_RE.finditer(source):
            name = m.group(1) or m.group(2)
            kind = "def" if m.group(1) else "class"
            line = source.count("\n", 0, m.start()) + 1
            defs.append(SymbolDef(name=name, kind=kind, signature=f"{'func' if kind == 'def' else 'type'} {name}", line=line))
            def_names.add(name)
    else:
        lang = "rust"
        for m in _RS_DEF_RE.finditer(source):
            kind, name = m.group(1), m.group(2)
            line = source.count("\n", 0, m.start()) + 1
            defs.append(SymbolDef(name=name, kind="class" if kind in ("struct", "enum", "trait") else "def", signature=f"{kind} {name}", line=line))
            def_names.add(name)
        for m in _RS_MOD_RE.finditer(source):
            raw_imports.append((m.group(1), -2, ()))
        for m in _RS_USE_RE.finditer(source):
            raw_imports.append((m.group(1), -3, ()))

    ref_counts: Counter[str] = Counter()
    for m in _TOKEN_RE.finditer(source):
        tok = m.group(0)
        if tok.lower() not in _STOP_TOKENS:
            ref_counts[tok] += 1

    return FileSummary(
        rel_path=rel_path,
        language=lang,
        defs=tuple(defs),
        def_names=frozenset(def_names),
        raw_imports=tuple(raw_imports),
        ref_counts=dict(ref_counts),
        is_test=_is_test_path(rel_path),
        text_tokens=frozenset(k.lower() for k in ref_counts.keys()),
    )


def _walk_source_files(root: Path, *, max_files: int = MAX_DEFAULT_FILES) -> Tuple[List[str], bool]:
    root_res = root.resolve()
    files: List[str] = []
    truncated = False
    for cur_dir, dirnames, filenames in os.walk(root_res, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        cur_path = Path(cur_dir)
        for fname in sorted(filenames):
            p = cur_path / fname
            if p.suffix.lower() not in SUPPORTED_EXTS:
                continue
            try:
                if p.is_symlink() or not p.is_file():
                    continue
                resolved = p.resolve()
                rel = resolved.relative_to(root_res).as_posix()
            except (OSError, ValueError):
                continue
            files.append(rel)
            if len(files) >= max_files:
                return files, True
    return files, truncated


def _build_python_module_index(summaries: Sequence[FileSummary]) -> Dict[str, str]:
    """Map dotted Python module names (and src/-stripped names) to workspace rel_paths."""
    idx: Dict[str, str] = {}
    for s in summaries:
        if s.language != "python":
            continue
        p = Path(s.rel_path)
        parts = list(p.with_suffix("").parts)
        if not parts:
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        dotted = ".".join(parts)
        idx.setdefault(dotted, s.rel_path)
        if parts[0] == "src" and len(parts) > 1:
            idx.setdefault(".".join(parts[1:]), s.rel_path)
    return idx


def _resolve_import_targets(
    summary: FileSummary,
    py_mod_index: Dict[str, str],
    all_paths: Set[str],
) -> List[Tuple[str, Tuple[str, ...]]]:
    """Resolve raw imports from *summary* to (target_rel_path, imported_symbols)."""
    out: List[Tuple[str, Tuple[str, ...]]] = []
    if summary.language == "python":
        parent_parts = list(Path(summary.rel_path).parent.parts)
        for mod, level, names in summary.raw_imports:
            if level > 0:
                ascend = level - 1
                if ascend > len(parent_parts):
                    continue
                base_parts = parent_parts[: len(parent_parts) - ascend] if ascend else list(parent_parts)
                mod_parts = mod.split(".") if mod else []
                cand_base = ".".join(base_parts + mod_parts)
                if cand_base and cand_base in py_mod_index:
                    out.append((py_mod_index[cand_base], names))
                for sym in names:
                    sub = ".".join(base_parts + mod_parts + [sym])
                    if sub in py_mod_index:
                        out.append((py_mod_index[sub], ()))
            elif level == 0 and mod:
                if mod in py_mod_index:
                    out.append((py_mod_index[mod], names))
                for sym in names:
                    sub = f"{mod}.{sym}"
                    if sub in py_mod_index:
                        out.append((py_mod_index[sub], ()))
        return out

    parent = Path(summary.rel_path).parent
    for spec, level, _ in summary.raw_imports:
        if not spec:
            continue
        if level == -1 and spec.startswith("."):
            base = os.path.normpath((parent / spec).as_posix())
            candidates = [
                base,
                *(f"{base}{ext}" for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")),
                *(f"{base}/index{ext}" for ext in (".ts", ".tsx", ".js", ".jsx", ".mjs")),
            ]
            for c in candidates:
                if c in all_paths:
                    out.append((c, ()))
                    break
        elif level == -2:
            for c in (
                os.path.normpath((parent / f"{spec}.rs").as_posix()),
                os.path.normpath((parent / spec / "mod.rs").as_posix()),
            ):
                if c in all_paths:
                    out.append((c, ()))
                    break
        elif level == -3:
            parts = spec.split("::")
            for end in (len(parts), len(parts) - 1):
                if end <= 0:
                    continue
                sub = "/".join(parts[:end])
                for c in (f"src/{sub}.rs", f"src/{sub}/mod.rs", f"{sub}.rs", f"{sub}/mod.rs"):
                    if c in all_paths:
                        out.append((c, ()))
                        break
    return out


def _build_weighted_graph(
    summaries: Sequence[FileSummary],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Tuple[str, ...]]]:
    by_path = {s.rel_path: s for s in summaries}
    all_paths = set(by_path.keys())
    py_mod_index = _build_python_module_index(summaries)

    sym_to_files: Dict[str, Set[str]] = defaultdict(set)
    for s in summaries:
        for sym in s.def_names:
            if len(sym) > 2 and sym.lower() not in _STOP_TOKENS and not sym.startswith("test_"):
                sym_to_files[sym].add(s.rel_path)

    weights: Dict[str, Dict[str, float]] = {s.rel_path: {} for s in summaries}
    import_edges: Dict[str, List[str]] = {s.rel_path: [] for s in summaries}

    for s in summaries:
        u = s.rel_path
        row = weights[u]
        seen_imp: Set[str] = set()
        for target, names in _resolve_import_targets(s, py_mod_index, all_paths):
            if target == u:
                continue
            target_defs = by_path[target].def_names
            sym_hits = sum(1 for n in names if n in target_defs)
            fwd_w = 2.0 + min(float(sym_hits), 4.0)
            row[target] = row.get(target, 0.0) + fwd_w
            # Asymmetric reverse edge lets probed/matched callees surface their direct callers
            weights[target][u] = weights[target].get(u, 0.0) + (0.5 * fwd_w)
            if target not in seen_imp:
                seen_imp.add(target)
                import_edges[u].append(target)

        for sym, count in s.ref_counts.items():
            definers = sym_to_files.get(sym)
            if not definers or len(definers) > 5:
                continue
            w = math.sqrt(min(count, 16)) / len(definers)
            for v in definers:
                if v == u:
                    continue
                row[v] = row.get(v, 0.0) + w

    edges_frozen = {k: tuple(sorted(v)) for k, v in import_edges.items()}
    return weights, edges_frozen


def _extract_task_tokens(task_text: str) -> Set[str]:
    tokens: Set[str] = set()
    for m in _TOKEN_RE.finditer(task_text):
        low = m.group(0).lower()
        if low not in _STOP_TOKENS:
            tokens.add(low)
    return tokens


def _personalization_vector(
    summaries: Sequence[FileSummary],
    *,
    task_text: str,
    focus_files: Set[str],
    search_hit_files: Set[str],
) -> Tuple[Dict[str, float], bool]:
    task_tokens = _extract_task_tokens(task_text)
    n_files = max(1, len(summaries))
    token_df: Counter[str] = Counter()
    if task_tokens:
        for s in summaries:
            for tok in task_tokens:
                if tok in s.text_tokens:
                    token_df[tok] += 1

    raw: Dict[str, float] = {}
    has_strong_signal = bool(focus_files or search_hit_files)
    for s in summaries:
        w = 0.08 if s.is_test else 0.2
        norm = s.rel_path
        if norm in focus_files:
            w += 10.0
        if norm in search_hit_files:
            w += 3.0
        stem = Path(norm).stem.lower()
        if stem in task_tokens:
            w += 6.0
            has_strong_signal = True
        def_match = sum(1 for d in s.def_names if d.lower() in task_tokens)
        if def_match:
            w += min(12.0, 5.0 * def_match)
            has_strong_signal = True
        if task_tokens:
            idf_score = 0.0
            for tok in task_tokens:
                df = token_df.get(tok, 0)
                if 0 < df <= max(2, int(n_files * 0.4)) and tok in s.text_tokens:
                    idf_score += math.log(1.0 + n_files / df)
            if idf_score > 0.0:
                # Test files get dampened text boost unless explicitly focused
                test_scale = 0.25 if (s.is_test and norm not in focus_files) else 1.0
                w += min(9.0, 1.5 * idf_score) * test_scale
                if not s.is_test:
                    has_strong_signal = True
        raw[norm] = w
    total = sum(raw.values()) or 1.0
    return {k: v / total for k, v in raw.items()}, has_strong_signal


def _personalized_pagerank(
    nodes: Sequence[str],
    weights: Dict[str, Dict[str, float]],
    personalization: Dict[str, float],
    *,
    damping: float = 0.85,
    iterations: int = 25,
) -> Dict[str, float]:
    if not nodes:
        return {}
    rank = dict(personalization)
    out_totals = {u: sum(weights.get(u, {}).values()) for u in nodes}
    for _ in range(iterations):
        new_rank = {u: (1.0 - damping) * personalization[u] for u in nodes}
        dangling_mass = 0.0
        for u in nodes:
            tot = out_totals[u]
            if tot <= 0.0:
                dangling_mass += rank[u]
                continue
            share = damping * rank[u] / tot
            for v, w in weights[u].items():
                new_rank[v] += share * w
        if dangling_mass > 0.0:
            for u in nodes:
                new_rank[u] += damping * dangling_mass * personalization[u]
        delta = sum(abs(new_rank[u] - rank[u]) for u in nodes)
        rank = new_rank
        if delta < 1e-6:
            break
    return rank


def render_repo_map(
    summaries_by_path: Dict[str, FileSummary],
    ranked_files: Sequence[Tuple[str, float]],
    edges: Dict[str, Tuple[str, ...]],
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    probed_files: Iterable[str] = (),
    task_text: str = "",
    max_symbols_per_file: int = 6,
) -> str:
    """Render ranked file dependencies and key symbol signatures within *max_chars*."""
    if len(summaries_by_path) < 2 or max_chars <= 0:
        return ""
    probed_set = {Path(p).as_posix() for p in probed_files}
    task_tokens = _extract_task_tokens(task_text)
    dep_limit = 4 if max_chars <= 1000 else 5
    sym_limit = min(max_symbols_per_file, 5) if max_chars <= 1000 else max_symbols_per_file
    dep_labels = _shortest_unique_dep_labels(summaries_by_path.keys())
    blocks: List[str] = []
    used = 0
    total = len(ranked_files)

    for idx, (rel, _score) in enumerate(ranked_files):
        summary = summaries_by_path[rel]
        deps = edges.get(rel, ())
        header = rel + (" [read]" if rel in probed_set else "")
        if deps:
            shown_deps = ", ".join(dep_labels.get(d, d) for d in deps[:dep_limit])
            if len(deps) > dep_limit:
                shown_deps += f", +{len(deps) - dep_limit}"
            header = f"{header} -> {shown_deps}"

        lines = [header]
        if rel not in probed_set and summary.defs:
            prioritized = sorted(
                summary.defs,
                key=lambda d: (
                    0 if d.name.lower() in task_tokens else 1,
                    1 if d.name.startswith("_") else 0,
                    d.line,
                ),
            )
            for sym in prioritized[:sym_limit]:
                sig = sym.signature
                if len(sig) > 96:
                    sig = sig[:93].rstrip(", ") + "..."
                lines.append(f"  {sig}")
            if len(summary.defs) > sym_limit:
                lines.append(f"  ... (+{len(summary.defs) - sym_limit} symbols)")

        block = "\n".join(lines)
        sep = 1 if blocks else 0
        remaining_files = total - idx - 1
        reserve = len(f"\n... (+{remaining_files} more files)") if remaining_files > 0 else 0

        if used + sep + len(block) + reserve <= max_chars:
            blocks.append(block)
            used += sep + len(block)
            continue

        # Try fitting just the header line before stopping
        if used + sep + len(header) + reserve <= max_chars:
            blocks.append(header)
            used += sep + len(header)
            continue

        omitted = total - idx
        if omitted > 0:
            trailer = f"... (+{omitted} more files)"
            if blocks and used + 1 + len(trailer) <= max_chars:
                blocks.append(trailer)
            elif not blocks and len(header) <= max_chars:
                blocks.append(header)
        break

    text = "\n".join(blocks)
    if len(text) > max_chars:
        text = text[: max(0, max_chars - 3)].rstrip() + "..." if max_chars >= 3 else text[:max_chars]
    return text


def build_repo_map(
    root: Path,
    *,
    task_text: str = "",
    probed_files: Iterable[str] = (),
    search_hit_files: Iterable[str] = (),
    max_chars: int = DEFAULT_MAX_CHARS,
    max_files: int = MAX_DEFAULT_FILES,
    max_file_bytes: int = MAX_FILE_BYTES,
) -> RepoMapResult:
    """Scan workspace source files and return a Personalized-PageRank repo map."""
    root_res = root.resolve()
    rel_paths, truncated = _walk_source_files(root_res, max_files=max_files)
    summaries: List[FileSummary] = []

    for rel in rel_paths:
        p = root_res / rel
        ext = p.suffix.lower()
        cache_key = str(p)
        try:
            st = p.stat()
            if st.st_size > max_file_bytes:
                continue
            with _PARSE_CACHE_LOCK:
                cached = _PARSE_CACHE.get(cache_key)
            if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size and cached[2] == rel:
                if cached[3] is not None:
                    summaries.append(cached[3])
                continue
            raw = p.read_bytes()
            if b"\x00" in raw[:1024]:
                continue
            source = raw.decode("utf-8", errors="strict" if ext in PYTHON_EXTS else "ignore")
        except (OSError, UnicodeDecodeError):
            continue

        if ext in PYTHON_EXTS:
            parsed: Optional[FileSummary] = _parse_python_file(rel, source)
        else:
            parsed = _parse_generic_file(rel, source, ext)
        with _PARSE_CACHE_LOCK:
            if len(_PARSE_CACHE) >= MAX_PARSE_CACHE_ENTRIES:
                _PARSE_CACHE.clear()
            _PARSE_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, rel, parsed)
        if parsed is not None:
            summaries.append(parsed)

    if len(summaries) < 2:
        ranked = tuple((s.rel_path, 1.0) for s in summaries)
        return RepoMapResult(
            text="",
            ranked_files=ranked,
            edges={s.rel_path: () for s in summaries},
            total_files_scanned=len(summaries),
            truncated=truncated,
        )

    all_paths = {s.rel_path for s in summaries}
    focus_set: Set[str] = set()
    for p in probed_files:
        norm = Path(str(p)).as_posix()
        if norm in all_paths:
            focus_set.add(norm)
    for m in _FILE_HINT_RE.finditer(task_text):
        hint = m.group(1).strip("./").replace("\\", "/")
        if hint in all_paths:
            focus_set.add(hint)
        else:
            base = Path(hint).name
            matches = [r for r in all_paths if Path(r).name == base]
            if len(matches) == 1:
                focus_set.add(matches[0])

    hit_set = {Path(str(p)).as_posix() for p in search_hit_files if Path(str(p)).as_posix() in all_paths}

    weights, edges = _build_weighted_graph(summaries)
    pers, has_strong_signal = _personalization_vector(
        summaries,
        task_text=task_text,
        focus_files=focus_set,
        search_hit_files=hit_set,
    )
    nodes = [s.rel_path for s in summaries]
    damping = 0.65 if has_strong_signal else 0.85
    scores = _personalized_pagerank(nodes, weights, pers, damping=damping)
    ranked_list = sorted(((p, round(scores[p], 6)) for p in nodes), key=lambda kv: (-kv[1], kv[0]))

    by_path = {s.rel_path: s for s in summaries}
    rendered = render_repo_map(
        by_path,
        ranked_list,
        edges,
        max_chars=max_chars,
        probed_files=probed_files,
        task_text=task_text,
    )
    return RepoMapResult(
        text=rendered,
        ranked_files=tuple(ranked_list),
        edges=edges,
        total_files_scanned=len(summaries),
        truncated=truncated,
    )
