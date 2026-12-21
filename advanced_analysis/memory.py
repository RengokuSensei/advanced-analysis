"""Pure-stdlib persistent memory, hybrid search, and ReasoningBank loop (ruflo-inspired).

Stores namespaced memories and trajectory outcomes in `<workspace>/.aa_state/memory.db`
using SQLite + FTS5 (BM25) combined with subword/char-ngram TF-IDF cosine similarity.
Provides the 4-step self-learning loop: RETRIEVE -> JUDGE -> DISTILL -> CONSOLIDATE,
plus outcome-backed advisory routing and read-only cross-project pattern transfer.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import secrets
import sqlite3
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote

DEFAULT_NAMESPACE = "patterns"
VALID_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
SMALL_MEMORY_MAX_CHARS = 500
HEAVY_MEMORY_MAX_CHARS = 1000
ERROR_MEMORY_TTL_SECONDS = 30 * 86400.0
CONSOLIDATE_EVERY_TRAJECTORIES = 25

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")

_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "then",
    "your", "you", "are", "was", "were", "have", "has", "had", "will", "would",
    "can", "could", "should", "must", "not", "all", "any", "only", "also", "but",
    "use", "using", "via", "after", "before", "without", "over", "under", "about",
    "file", "files", "code", "fix", "edit", "run", "make", "task", "please",
})

# Trust-boundary secret redaction patterns applied before any DB write or transfer import.
_SECRET_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{16,}\b"), "[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b"), "[REDACTED]"),
    (re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._~+/=-]{16,}"), r"\1 [REDACTED]"),
    (
        re.compile(r"""(?i)\b(api[_-]?key|password|passwd|secret|access[_-]?token|auth[_-]?token)\s*([:=])\s*(['"]?)([^\s'"`,;]{6,})\3"""),
        r"\1\2\3[REDACTED]\3",
    ),
)

_EVIDENCE_WEIGHTS: Dict[str, float] = {
    "verified": 1.0,
    "manual": 0.95,
    "self_tests_passed": 0.82,
    "reviewed_only": 0.72,
    "unverified": 0.55,
}

_TASK_CATEGORIES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("media", re.compile(r"\b(?:ffmpeg|ffprobe|video|audio|mp4|mkv|wav|mp3|subtitle|render|thumbnail|image|png|jpg)\b", re.I)),
    ("bugfix", re.compile(r"\b(?:fix|bug|error|traceback|exception|crash|broken|regression|failing|fail)\b", re.I)),
    ("test", re.compile(r"\b(?:pytest|unittest|unit\s+test|integration\s+test|test\s+suite|coverage)\b", re.I)),
    ("refactor", re.compile(r"\b(?:refactor|cleanup|clean\s+up|rename|split|dedup|simplify|restructure)\b", re.I)),
    ("research", re.compile(r"\b(?:research|compare|benchmark|evaluate|survey|analyze|investigate|audit)\b", re.I)),
    ("advisory", re.compile(r"\b(?:explain|outline|plan|strategy|recommend|describe|how\s+does|what\s+is|why\s+does)\b", re.I)),
    ("feature", re.compile(r"\b(?:add|implement|create|build|support|introduce|wire|integrate)\b", re.I)),
)


def redact_secrets(text: str) -> str:
    """Scrub likely API keys, tokens, private keys, and credentials before persisting."""
    out = str(text or "")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def normalize_namespace(namespace: str) -> str:
    ns = (namespace or DEFAULT_NAMESPACE).strip().lower()
    if not VALID_NAMESPACE_RE.match(ns):
        raise ValueError(f"Invalid memory namespace {namespace!r}: use lowercase kebab/snake_case (1-48 chars).")
    return ns


def classify_task(task_text: str) -> str:
    """Deterministic task-category classifier for outcome-aware routing stats."""
    txt = str(task_text or "")
    for label, pat in _TASK_CATEGORIES:
        if pat.search(txt):
            return label
    return "general"


def _tokenize_features(text: str) -> Counter[str]:
    """Build mixed subword + char 3-gram features for zero-dep lexical/fuzzy matching."""
    expanded = _CAMEL_RE.sub(r"\1 \2", str(text or "")).replace("_", " ").replace("-", " ").replace("/", " ")
    low = expanded.lower()
    feats: Counter[str] = Counter()
    words = [w for w in _WORD_RE.findall(low) if w not in _STOP_WORDS]
    for w in words:
        feats[f"w:{w}"] += 2.0
        if len(w) >= 3:
            for i in range(len(w) - 2):
                feats[f"c:{w[i:i+3]}"] += 0.5
    return feats


def _word_set(text: str) -> set[str]:
    expanded = _CAMEL_RE.sub(r"\1 \2", str(text or "")).replace("_", " ").replace("-", " ").replace("/", " ")
    return {w for w in _WORD_RE.findall(expanded.lower()) if w not in _STOP_WORDS}


def _safe_fts_query(query: str) -> str:
    expanded = _CAMEL_RE.sub(r"\1 \2", str(query or "")).replace("_", " ").replace("-", " ").replace("/", " ")
    toks = list(dict.fromkeys(w for w in _WORD_RE.findall(expanded.lower()) if w not in _STOP_WORDS))[:16]
    if not toks:
        return ""
    return " OR ".join(f'"{t}"' for t in toks)


def _cosine_tfidf(q_vec: Dict[str, float], d_vec: Dict[str, float]) -> float:
    if not q_vec or not d_vec:
        return 0.0
    dot = 0.0
    for k, qv in q_vec.items():
        dv = d_vec.get(k)
        if dv is not None:
            dot += qv * dv
    if dot <= 0.0:
        return 0.0
    qn = math.sqrt(sum(v * v for v in q_vec.values()))
    dn = math.sqrt(sum(v * v for v in d_vec.values()))
    if qn <= 0.0 or dn <= 0.0:
        return 0.0
    return min(1.0, dot / (qn * dn))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def _sanitize_untrusted_text(text: str) -> str:
    """Strip control chars and escape XML/HTML delimiters before prompt fencing."""
    cleaned = _CTRL_RE.sub(" ", str(text or ""))
    return html.escape(cleaned, quote=True)


def _extract_runner_name(cmd: str) -> str:
    low = str(cmd or "").lower()
    for token, label in (
        ("pytest", "pytest"),
        ("py.test", "pytest"),
        ("unittest", "unittest"),
        ("npm test", "npm_test"),
        ("pnpm test", "pnpm_test"),
        ("yarn test", "yarn_test"),
        ("cargo test", "cargo_test"),
        ("go test", "go_test"),
    ):
        if token in low:
            return label
    return "shell_other"


def _extract_defect_codes(defects: Sequence[str]) -> List[str]:
    """Map free-text defects to deterministic enum codes (never persist raw defect prose)."""
    codes: List[str] = []
    for d in defects:
        low = str(d or "").lower()
        if "diagnostic regression" in low or "diagnostics failed" in low or "syntax" in low:
            code = "syntax_regression"
        elif "test suite was not executed" in low:
            code = "missing_tests"
        elif "target file(s) unchanged" in low:
            code = "unchanged_target"
        elif "tool-call json leaked" in low:
            code = "tool_json_leak"
        elif "cutoff stub" in low:
            code = "cutoff_stub"
        else:
            code = "inspector_defect"
        if code not in codes:
            codes.append(code)
    return codes[:6]


def _make_structured_key(category: str, touched_files: Sequence[str], *, prefix: str = "pat", defect_codes: Sequence[str] = ()) -> str:
    norm_files = sorted(Path(str(p)).name.lower() for p in touched_files if str(p).strip())[:3]
    norm_codes = sorted(str(c).lower() for c in defect_codes if str(c).strip())[:3]
    seed = "|".join([prefix, category, ",".join(norm_files), ",".join(norm_codes)])
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
    slug_parts = [re.sub(r"[^a-z0-9_]+", "_", p.lower()).strip("_") for p in ([category] + norm_files[:1] + norm_codes[:1])]
    slug = "-".join(p for p in slug_parts if p)[:36] or "run"
    return f"{prefix}-{slug}-{digest}"


@dataclass(frozen=True)
class MemoryEntry:
    id: str
    namespace: str
    key: str
    value: str
    tags: Tuple[str, ...]
    confidence: float
    evidence_level: str
    uses: int
    successes: int
    failures: int
    source_repo: str
    created_at: float
    updated_at: float
    expires_at: Optional[float] = None
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _row_to_entry(row: sqlite3.Row, *, score: float = 0.0) -> MemoryEntry:
    try:
        tags_raw = json.loads(row["tags_json"] or "[]")
        tags = tuple(str(t) for t in tags_raw) if isinstance(tags_raw, list) else ()
    except (ValueError, TypeError):
        tags = ()
    return MemoryEntry(
        id=str(row["id"]),
        namespace=str(row["namespace"]),
        key=str(row["key"]),
        value=str(row["value"]),
        tags=tags,
        confidence=round(float(row["confidence"]), 4),
        evidence_level=str(row["evidence_level"]),
        uses=int(row["uses"]),
        successes=int(row["successes"]),
        failures=int(row["failures"]),
        source_repo=str(row["source_repo"] or ""),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        expires_at=float(row["expires_at"]) if row["expires_at"] is not None else None,
        score=round(float(score), 4),
    )


class MemoryStore:
    """Workspace-scoped SQLite + FTS5 persistent memory & self-learning ReasoningBank."""

    def __init__(self, workspace_root: Path, *, now_fn: Any = time.time) -> None:
        self.root = workspace_root.resolve()
        self.state_dir = self.root / ".aa_state"
        self.db_path = self.state_dir / "memory.db"
        self._now = now_fn

    def _connect(self, *, readonly: bool = False, target: Optional[Path] = None) -> sqlite3.Connection:
        path = (target or self.db_path).resolve()
        if readonly:
            uri = f"file:{quote(str(path))}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        if not readonly:
            conn.execute("PRAGMA journal_mode=WAL")
            self._ensure_schema(conn)
        return conn

    def _has_fts5(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memories_fts'"
        ).fetchone()
        return row is not None

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL NOT NULL DEFAULT 0.6,
                evidence_level TEXT NOT NULL DEFAULT 'manual',
                uses INTEGER NOT NULL DEFAULT 0,
                successes INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0,
                source_repo TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                UNIQUE(namespace, key)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_ns_conf ON memories(namespace, confidence)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trajectories (
                id TEXT PRIMARY KEY,
                task_hash TEXT NOT NULL,
                task_text TEXT NOT NULL,
                task_category TEXT NOT NULL,
                tier INTEGER NOT NULL,
                model TEXT NOT NULL,
                route_label TEXT NOT NULL,
                run_status TEXT NOT NULL,
                verification_status TEXT NOT NULL,
                passed INTEGER NOT NULL,
                defect_count INTEGER NOT NULL,
                touched_files_json TEXT NOT NULL DEFAULT '[]',
                retrieved_ids_json TEXT NOT NULL DEFAULT '[]',
                tokens_in INTEGER NOT NULL DEFAULT 0,
                tokens_out INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_traj_cat ON trajectories(task_category, created_at)")
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    namespace UNINDEXED,
                    key,
                    value,
                    tags_text,
                    tokenize='porter unicode61'
                )
                """
            )
        except sqlite3.OperationalError:
            # Graceful degradation when Python sqlite3 build lacks FTS5.
            pass
        conn.commit()

    def _sync_fts(
        self,
        conn: sqlite3.Connection,
        *,
        entry_id: str,
        namespace: str,
        key: str,
        value: str,
        tags: Sequence[str],
    ) -> None:
        if not self._has_fts5(conn):
            return
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (entry_id,))
        conn.execute(
            "INSERT INTO memories_fts(id, namespace, key, value, tags_text) VALUES (?, ?, ?, ?, ?)",
            (entry_id, namespace, key, value, " ".join(tags)),
        )

    def store(
        self,
        key: str,
        value: str,
        *,
        namespace: str = DEFAULT_NAMESPACE,
        tags: Sequence[str] = (),
        confidence: float = 0.7,
        evidence_level: str = "manual",
        ttl_seconds: Optional[float] = None,
        source_repo: str = "",
    ) -> MemoryEntry:
        """Upsert a secret-redacted memory entry inside *namespace*."""
        ns = normalize_namespace(namespace)
        clean_key = redact_secrets(str(key).strip())[:160]
        clean_val = redact_secrets(str(value).strip())[:4000]
        if not clean_key or not clean_val:
            raise ValueError("Memory key and value must be non-empty.")
        clean_tags = list(dict.fromkeys(redact_secrets(str(t).strip().lower())[:40] for t in tags if str(t).strip()))[:16]
        conf = max(0.0, min(1.0, float(confidence)))
        ev = evidence_level if evidence_level in _EVIDENCE_WEIGHTS else "manual"
        now = float(self._now())
        expires_at = (now + float(ttl_seconds)) if (ttl_seconds is not None and float(ttl_seconds) > 0) else None
        src_repo = str(source_repo or "")[:120]

        conn = self._connect()
        try:
            existing = conn.execute(
                "SELECT id, created_at, uses, successes, failures FROM memories WHERE namespace = ? AND key = ?",
                (ns, clean_key),
            ).fetchone()
            if existing is not None:
                entry_id = str(existing["id"])
                conn.execute(
                    """
                    UPDATE memories
                    SET value = ?, tags_json = ?, confidence = ?, evidence_level = ?,
                        source_repo = ?, updated_at = ?, expires_at = ?
                    WHERE id = ?
                    """,
                    (clean_val, json.dumps(clean_tags), conf, ev, src_repo, now, expires_at, entry_id),
                )
            else:
                entry_id = f"mem_{int(now * 1000)}_{secrets.token_hex(4)}"
                conn.execute(
                    """
                    INSERT INTO memories(
                        id, namespace, key, value, tags_json, confidence, evidence_level,
                        uses, successes, failures, source_repo, created_at, updated_at, expires_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?)
                    """,
                    (entry_id, ns, clean_key, clean_val, json.dumps(clean_tags), conf, ev, src_repo, now, now, expires_at),
                )
            self._sync_fts(conn, entry_id=entry_id, namespace=ns, key=clean_key, value=clean_val, tags=clean_tags)
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (entry_id,)).fetchone()
            assert row is not None
            return _row_to_entry(row)
        finally:
            conn.close()

    def get(self, key: str, *, namespace: str = DEFAULT_NAMESPACE) -> Optional[MemoryEntry]:
        if not self.db_path.is_file():
            return None
        ns = normalize_namespace(namespace)
        now = float(self._now())
        conn = self._connect(readonly=True)
        try:
            row = conn.execute(
                "SELECT * FROM memories WHERE namespace = ? AND key = ? AND (expires_at IS NULL OR expires_at > ?)",
                (ns, key.strip(), now),
            ).fetchone()
            return _row_to_entry(row) if row is not None else None
        finally:
            conn.close()

    def delete(self, key: str, *, namespace: str = DEFAULT_NAMESPACE) -> bool:
        if not self.db_path.is_file():
            return False
        ns = normalize_namespace(namespace)
        conn = self._connect()
        try:
            row = conn.execute("SELECT id FROM memories WHERE namespace = ? AND key = ?", (ns, key.strip())).fetchone()
            if row is None:
                return False
            entry_id = str(row["id"])
            conn.execute("DELETE FROM memories WHERE id = ?", (entry_id,))
            if self._has_fts5(conn):
                conn.execute("DELETE FROM memories_fts WHERE id = ?", (entry_id,))
            conn.commit()
            return True
        finally:
            conn.close()

    def list_entries(
        self,
        *,
        namespace: Optional[str] = None,
        limit: int = 25,
        min_confidence: float = 0.0,
    ) -> List[MemoryEntry]:
        if not self.db_path.is_file():
            return []
        now = float(self._now())
        lim = max(1, min(500, int(limit)))
        params: List[Any] = [now, float(min_confidence)]
        where = ["(expires_at IS NULL OR expires_at > ?)", "confidence >= ?"]
        if namespace:
            where.append("namespace = ?")
            params.append(normalize_namespace(namespace))
        params.append(lim)
        conn = self._connect(readonly=True)
        try:
            rows = conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(where)} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [_row_to_entry(r) for r in rows]
        finally:
            conn.close()

    def search(
        self,
        query: str,
        *,
        namespaces: Optional[Sequence[str]] = None,
        tags: Sequence[str] = (),
        top_k: int = 5,
        min_confidence: float = 0.0,
        record_use: bool = False,
    ) -> List[MemoryEntry]:
        """Hybrid search combining FTS5 BM25 + subword/char-3gram TF-IDF cosine + trust/freshness."""
        if not self.db_path.is_file():
            return []
        q_text = str(query or "").strip()
        if not q_text:
            return []
        ns_list = [normalize_namespace(n) for n in namespaces] if namespaces else []
        tag_filter = {str(t).strip().lower() for t in tags if str(t).strip()}
        now = float(self._now())
        lim = max(1, min(50, int(top_k)))

        conn = self._connect(readonly=not record_use)
        try:
            bm25_scores: Dict[str, float] = {}
            fts_available = self._has_fts5(conn)
            fts_q = _safe_fts_query(q_text)
            if fts_q and fts_available:
                try:
                    fts_params: List[Any] = [fts_q]
                    fts_where = "memories_fts MATCH ?"
                    if ns_list:
                        ph = ",".join("?" for _ in ns_list)
                        fts_where += f" AND namespace IN ({ph})"
                        fts_params.extend(ns_list)
                    fts_params.append(100)
                    fts_rows = conn.execute(
                        f"SELECT id, bm25(memories_fts) AS rank FROM memories_fts WHERE {fts_where} ORDER BY rank LIMIT ?",
                        fts_params,
                    ).fetchall()
                    for idx, fr in enumerate(fts_rows):
                        # Lower (more negative) bm25 is better; reciprocal rank gives clean [0,1] scaling.
                        bm25_scores[str(fr["id"])] = 1.0 / (1.0 + idx * 0.25)
                except sqlite3.OperationalError:
                    pass

            sql_where = ["(expires_at IS NULL OR expires_at > ?)", "confidence >= ?"]
            sql_params: List[Any] = [now, float(min_confidence)]
            if ns_list:
                ph = ",".join("?" for _ in ns_list)
                sql_where.append(f"namespace IN ({ph})")
                sql_params.extend(ns_list)
            sql_params.append(400)
            rows = conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(sql_where)} ORDER BY confidence DESC, updated_at DESC LIMIT ?",
                sql_params,
            ).fetchall()

            # Ensure FTS winners outside the top-400 confidence window are included too.
            seen_ids = {str(r["id"]) for r in rows}
            missing_ids = [mid for mid in bm25_scores if mid not in seen_ids]
            if missing_ids:
                ph = ",".join("?" for _ in missing_ids)
                extra = conn.execute(
                    f"SELECT * FROM memories WHERE id IN ({ph}) AND (expires_at IS NULL OR expires_at > ?) AND confidence >= ?",
                    [*missing_ids, now, float(min_confidence)],
                ).fetchall()
                rows = list(rows) + list(extra)

            if not rows:
                return []

            candidates: List[Tuple[sqlite3.Row, Tuple[str, ...], Counter[str]]] = []
            df: Counter[str] = Counter()
            for r in rows:
                try:
                    rt = tuple(str(t).lower() for t in json.loads(r["tags_json"] or "[]"))
                except (ValueError, TypeError):
                    rt = ()
                if tag_filter and not tag_filter.issubset(set(rt)):
                    continue
                doc_text = f"{r['key']} {r['value']} {' '.join(rt)}"
                feats = _tokenize_features(doc_text)
                for feat in feats:
                    df[feat] += 1
                candidates.append((r, rt, feats))

            if not candidates:
                return []

            n_docs = len(candidates)
            q_raw = _tokenize_features(q_text)
            q_vec = {k: v * (1.0 + math.log((1.0 + n_docs) / (1.0 + df.get(k, 0)))) for k, v in q_raw.items()}

            scored: List[MemoryEntry] = []
            for r, _rt, d_raw in candidates:
                rid = str(r["id"])
                d_vec = {k: v * (1.0 + math.log((1.0 + n_docs) / (1.0 + df.get(k, 0)))) for k, v in d_raw.items()}
                sem = _cosine_tfidf(q_vec, d_vec)
                lex = bm25_scores.get(rid, 0.0)
                if lex <= 0.0 and sem < 0.08:
                    continue
                age_days = max(0.0, (now - float(r["updated_at"])) / 86400.0)
                freshness = max(0.4, 0.5 ** (age_days / 180.0))
                ev_w = _EVIDENCE_WEIGHTS.get(str(r["evidence_level"]), 0.7)
                trust = float(r["confidence"]) * ev_w * freshness
                # Renormalize weights cleanly when SQLite FTS5 is unavailable (e.g. stripped Android builds).
                if fts_available:
                    score = 0.40 * lex + 0.40 * sem + 0.20 * trust
                else:
                    score = 0.80 * sem + 0.20 * trust
                scored.append(_row_to_entry(r, score=score))

            scored.sort(key=lambda e: (-e.score, -e.confidence, -e.updated_at))
            winners = scored[:lim]
            if record_use and winners:
                conn.executemany(
                    "UPDATE memories SET uses = uses + 1 WHERE id = ?",
                    [(w.id,) for w in winners],
                )
                conn.commit()
                winners = [replace(w, uses=w.uses + 1) for w in winners]
            return winners
        finally:
            conn.close()

    def retrieve_context(
        self,
        task_text: str,
        *,
        max_chars: int = SMALL_MEMORY_MAX_CHARS,
        top_k: int = 3,
        namespaces: Sequence[str] = ("patterns", "errors"),
        min_confidence: float = 0.45,
        evidence_levels: Sequence[str] = ("verified",),
    ) -> Tuple[str, List[MemoryEntry]]:
        """RETRIEVE step: pull top trusted entries strictly bounded by *max_chars* and XML-escaped."""
        if max_chars <= 0 or not self.db_path.is_file():
            return "", []
        allowed_ev = {str(e) for e in evidence_levels}
        hits = [
            h
            for h in self.search(
                task_text,
                namespaces=namespaces,
                top_k=max(top_k * 3, 9),
                min_confidence=min_confidence,
                record_use=False,
            )
            if h.evidence_level in allowed_ev
        ][:top_k]
        if not hits:
            return "", []
        lines: List[str] = []
        used = 0
        kept: List[MemoryEntry] = []
        for entry in hits:
            snippet = _sanitize_untrusted_text(" ".join(entry.value.split()))
            if len(snippet) > 180:
                snippet = snippet[:177].rstrip() + "..."
            safe_key = _sanitize_untrusted_text(entry.key)
            tag = "WARN" if entry.namespace == "errors" else entry.evidence_level.upper()
            line = f"- [{entry.namespace}/{tag} c={entry.confidence:.2f}] {safe_key}: {snippet}"
            sep = 1 if lines else 0
            if used + sep + len(line) > max_chars:
                if not lines and max_chars >= 40:
                    line = line[: max_chars - 3].rstrip() + "..."
                    lines.append(line)
                    kept.append(entry)
                break
            lines.append(line)
            kept.append(entry)
            used += sep + len(line)
        if kept:
            conn = self._connect()
            try:
                conn.executemany("UPDATE memories SET uses = uses + 1 WHERE id = ?", [(k.id,) for k in kept])
                conn.commit()
            finally:
                conn.close()
            kept = [replace(k, uses=k.uses + 1) for k in kept]
        return "\n".join(lines), kept

    def judge_and_distill(
        self,
        *,
        task_text: str,
        tier: int,
        model: str,
        run_status: str,
        verification_status: str,
        defects: Sequence[str] = (),
        touched_files: Sequence[str] = (),
        behavioral_commands: Sequence[str] = (),
        retrieved_ids: Sequence[str] = (),
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float = 0.0,
        refiner_ran: bool = False,
    ) -> Dict[str, Any]:
        """JUDGE + DISTILL (+ periodic CONSOLIDATE) after a terminal council run."""
        if run_status not in ("completed", "failed"):
            return {"recorded": False, "reason": f"skipped_status:{run_status}"}

        category = classify_task(task_text)
        # Strict checks_passed-only trust gating: self_tests_passed never counts as a verified pass.
        passed = 1 if verification_status == "checks_passed" else 0
        clean_task_seed = redact_secrets(" ".join(str(task_text).split()))[:600]
        task_hash = hashlib.sha256(clean_task_seed.lower().encode("utf-8")).hexdigest()[:16]
        safe_model = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", str(model or "unknown"))[:64]
        route_label = f"tier{int(tier)}:{safe_model}"
        clean_files = [
            re.sub(r"[\x00-\x1f<>\"']", "", str(f).replace("\\", "/"))[:120]
            for f in dict.fromkeys(touched_files)
            if str(f).strip()
        ][:12]
        defect_codes = _extract_defect_codes(defects)
        runners = sorted({_extract_runner_name(c) for c in behavioral_commands if str(c).strip()})[:3]
        ret_ids = [str(rid) for rid in dict.fromkeys(retrieved_ids) if str(rid).strip()][:12]
        now = float(self._now())
        traj_id = f"traj_{int(now * 1000)}_{secrets.token_hex(4)}"

        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO trajectories(
                    id, task_hash, task_text, task_category, tier, model, route_label,
                    run_status, verification_status, passed, defect_count,
                    touched_files_json, retrieved_ids_json, tokens_in, tokens_out,
                    latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    traj_id, task_hash, f"cat={category}", category, int(tier), safe_model,
                    route_label, str(run_status), str(verification_status), passed, len(defects),
                    json.dumps(clean_files), json.dumps(ret_ids), int(tokens_in), int(tokens_out),
                    round(float(latency_ms), 2), now,
                ),
            )
            # JUDGE: credit/blame retrieved memories based strictly on verified outcomes.
            judged = 0
            if ret_ids and verification_status in ("checks_passed", "unverified"):
                for mid in ret_ids:
                    row = conn.execute("SELECT confidence, successes, failures FROM memories WHERE id = ?", (mid,)).fetchone()
                    if row is None:
                        continue
                    c = float(row["confidence"])
                    succ = int(row["successes"])
                    fail = int(row["failures"])
                    if verification_status == "checks_passed":
                        c_new = min(0.98, c + 0.08 * (1.0 - c))
                        succ += 1
                    else:
                        c_new = max(0.05, c * 0.80)
                        fail += 1
                    conn.execute(
                        "UPDATE memories SET confidence = ?, successes = ?, failures = ?, updated_at = ? WHERE id = ?",
                        (round(c_new, 4), succ, fail, now, mid),
                    )
                    judged += 1
            traj_count = int(conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0])
            conn.commit()
        finally:
            conn.close()

        # DISTILL: store STRUCTURED metadata only (no raw task_text or raw defects[0] free text).
        distilled_key = ""
        if verification_status == "checks_passed" and (clean_files or runners or refiner_ran):
            key = _make_structured_key(category, clean_files, prefix="pat")
            parts = [
                f"cat={category}",
                f"tier={int(tier)}",
                f"model={safe_model}",
                "status=checks_passed",
            ]
            if clean_files:
                parts.append(f"files={','.join(clean_files[:5])}")
            if runners:
                parts.append(f"runner={','.join(runners)}")
            if refiner_ran:
                parts.append("refiner=true")
            entry = self.store(
                key,
                " | ".join(parts),
                namespace="patterns",
                tags=[category, f"tier{int(tier)}", "checks_passed", *runners],
                confidence=0.78,
                evidence_level="verified",
                source_repo=self.root.name,
            )
            distilled_key = entry.key
        elif verification_status == "unverified" and defect_codes and run_status == "completed":
            key = _make_structured_key(category, clean_files, prefix="err", defect_codes=defect_codes)
            parts = [
                f"cat={category}",
                f"tier={int(tier)}",
                f"model={safe_model}",
                "status=unverified",
                f"defect_codes={','.join(defect_codes)}",
                f"defect_count={len(defects)}",
            ]
            if clean_files:
                parts.append(f"files={','.join(clean_files[:4])}")
            entry = self.store(
                key,
                " | ".join(parts),
                namespace="errors",
                tags=[category, "failure", f"tier{int(tier)}", *defect_codes],
                confidence=0.55,
                evidence_level="unverified",
                ttl_seconds=ERROR_MEMORY_TTL_SECONDS,
                source_repo=self.root.name,
            )
            distilled_key = entry.key

        consolidated = None
        if traj_count > 0 and (traj_count % CONSOLIDATE_EVERY_TRAJECTORIES == 0):
            consolidated = self.consolidate()

        return {
            "recorded": True,
            "trajectory_id": traj_id,
            "category": category,
            "judged_memories": judged,
            "distilled_key": distilled_key,
            "consolidated": consolidated,
        }

    def consolidate(
        self,
        *,
        max_memories: int = 500,
        max_trajectories: int = 1000,
        stale_days: float = 90.0,
    ) -> Dict[str, int]:
        """CONSOLIDATE step: expire TTLs, decay stale untouched entries, dedup, and enforce caps."""
        if not self.db_path.is_file():
            return {"expired": 0, "decayed": 0, "pruned_low": 0, "deduped": 0, "capped_memories": 0, "capped_trajectories": 0}
        now = float(self._now())
        stale_cutoff = now - float(stale_days) * 86400.0
        conn = self._connect()
        try:
            # 1. Remove expired entries
            exp_ids = [
                str(r["id"])
                for r in conn.execute("SELECT id FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,)).fetchall()
            ]
            for eid in exp_ids:
                conn.execute("DELETE FROM memories WHERE id = ?", (eid,))
                if self._has_fts5(conn):
                    conn.execute("DELETE FROM memories_fts WHERE id = ?", (eid,))

            # 2. Gentle decay on stale untouched patterns with zero verified successes
            cur_dec = conn.execute(
                "UPDATE memories SET confidence = MAX(0.1, ROUND(confidence * 0.90, 4)) WHERE updated_at < ? AND successes = 0 AND confidence > 0.1",
                (stale_cutoff,),
            )
            decayed = max(0, int(cur_dec.rowcount))

            # 3. Prune repeatedly failing low-confidence entries
            low_ids = [
                str(r["id"])
                for r in conn.execute("SELECT id FROM memories WHERE confidence < 0.20 AND failures >= 2").fetchall()
            ]
            for lid in low_ids:
                conn.execute("DELETE FROM memories WHERE id = ?", (lid,))
                if self._has_fts5(conn):
                    conn.execute("DELETE FROM memories_fts WHERE id = ?", (lid,))

            # 4. Near-duplicate merge within each namespace (Jaccard >= 0.85)
            rows = conn.execute("SELECT * FROM memories ORDER BY confidence DESC, updated_at DESC").fetchall()
            kept_by_ns: Dict[str, List[Tuple[sqlite3.Row, set[str]]]] = {}
            deduped = 0
            for r in rows:
                ns = str(r["namespace"])
                tokens = _word_set(f"{r['key']} {r['value']}")
                bucket = kept_by_ns.setdefault(ns, [])
                merged = False
                for keeper, k_tokens in bucket:
                    if len(tokens) >= 4 and len(k_tokens) >= 4 and _jaccard(tokens, k_tokens) >= 0.85:
                        conn.execute(
                            "UPDATE memories SET uses = uses + ?, successes = successes + ?, failures = failures + ? WHERE id = ?",
                            (int(r["uses"]), int(r["successes"]), int(r["failures"]), str(keeper["id"])),
                        )
                        conn.execute("DELETE FROM memories WHERE id = ?", (str(r["id"]),))
                        if self._has_fts5(conn):
                            conn.execute("DELETE FROM memories_fts WHERE id = ?", (str(r["id"]),))
                        deduped += 1
                        merged = True
                        break
                if not merged:
                    bucket.append((r, tokens))

            # 5. Enforce row caps
            cap_mem = 0
            total_mem = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            if total_mem > max_memories:
                drop_ids = [
                    str(r["id"])
                    for r in conn.execute(
                        "SELECT id FROM memories ORDER BY confidence ASC, updated_at ASC LIMIT ?",
                        (total_mem - max_memories,),
                    ).fetchall()
                ]
                for did in drop_ids:
                    conn.execute("DELETE FROM memories WHERE id = ?", (did,))
                    if self._has_fts5(conn):
                        conn.execute("DELETE FROM memories_fts WHERE id = ?", (did,))
                cap_mem = len(drop_ids)

            cap_traj = 0
            total_traj = int(conn.execute("SELECT COUNT(*) FROM trajectories").fetchone()[0])
            if total_traj > max_trajectories:
                drop_t = [
                    str(r["id"])
                    for r in conn.execute(
                        "SELECT id FROM trajectories ORDER BY created_at ASC LIMIT ?",
                        (total_traj - max_trajectories,),
                    ).fetchall()
                ]
                conn.executemany("DELETE FROM trajectories WHERE id = ?", [(d,) for d in drop_t])
                cap_traj = len(drop_t)

            conn.commit()
            return {
                "expired": len(exp_ids),
                "decayed": decayed,
                "pruned_low": len(low_ids),
                "deduped": deduped,
                "capped_memories": cap_mem,
                "capped_trajectories": cap_traj,
            }
        finally:
            conn.close()

    def recommend_route(self, task_text: str, *, min_samples: int = 3) -> Dict[str, Any]:
        """Advisory route recommendation backed strictly by recorded trajectory outcomes."""
        category = classify_task(task_text)
        if not self.db_path.is_file():
            return {
                "category": category,
                "recommendation": None,
                "confidence": "insufficient_data",
                "samples": 0,
                "routes": [],
            }
        conn = self._connect(readonly=True)
        try:
            rows = conn.execute(
                """
                SELECT route_label, tier, model,
                       COUNT(*) AS n,
                       SUM(passed) AS wins,
                       AVG(latency_ms) AS avg_lat_ms,
                       AVG(tokens_in + tokens_out) AS avg_tokens
                FROM trajectories
                WHERE task_category = ?
                GROUP BY route_label, tier, model
                ORDER BY (CAST(SUM(passed) AS REAL) / COUNT(*)) DESC, AVG(latency_ms) ASC
                """,
                (category,),
            ).fetchall()
            total = sum(int(r["n"]) for r in rows)
            routes = [
                {
                    "route": str(r["route_label"]),
                    "tier": int(r["tier"]),
                    "model": str(r["model"]),
                    "samples": int(r["n"]),
                    "verified_passes": int(r["wins"] or 0),
                    "pass_rate": round(int(r["wins"] or 0) / max(1, int(r["n"])), 3),
                    "avg_latency_ms": round(float(r["avg_lat_ms"] or 0.0), 1),
                    "avg_tokens": round(float(r["avg_tokens"] or 0.0), 1),
                }
                for r in rows
            ]
            # Recommend strictly routes with >= min_samples verified checks_passed wins.
            eligible = [rt for rt in routes if rt["verified_passes"] >= min_samples and rt["pass_rate"] > 0.0]
            if not eligible:
                return {
                    "category": category,
                    "recommendation": None,
                    "confidence": "insufficient_data",
                    "samples": total,
                    "routes": routes,
                }
            best = eligible[0]
            return {
                "category": category,
                "recommendation": best["route"],
                "recommended_tier": best["tier"],
                "recommended_model": best["model"],
                "confidence": "empirical" if best["verified_passes"] >= 5 else "preliminary",
                "samples": total,
                "routes": routes,
            }
        finally:
            conn.close()

    def stats(self) -> Dict[str, Any]:
        if not self.db_path.is_file():
            return {
                "db_path": str(self.db_path),
                "exists": False,
                "total_memories": 0,
                "namespaces": {},
                "total_trajectories": 0,
                "pass_rate": None,
                "fts5_enabled": False,
            }
        now = float(self._now())
        conn = self._connect(readonly=True)
        try:
            ns_rows = conn.execute(
                """
                SELECT namespace, COUNT(*) AS n, AVG(confidence) AS avg_c
                FROM memories
                WHERE expires_at IS NULL OR expires_at > ?
                GROUP BY namespace
                ORDER BY n DESC
                """,
                (now,),
            ).fetchall()
            namespaces = {
                str(r["namespace"]): {"count": int(r["n"]), "avg_confidence": round(float(r["avg_c"] or 0.0), 3)}
                for r in ns_rows
            }
            traj = conn.execute(
                "SELECT COUNT(*) AS n, SUM(passed) AS wins FROM trajectories"
            ).fetchone()
            t_n = int(traj["n"] or 0) if traj else 0
            t_w = int(traj["wins"] or 0) if traj else 0
            return {
                "db_path": str(self.db_path),
                "exists": True,
                "total_memories": sum(v["count"] for v in namespaces.values()),
                "namespaces": namespaces,
                "total_trajectories": t_n,
                "pass_rate": round(t_w / t_n, 3) if t_n > 0 else None,
                "fts5_enabled": self._has_fts5(conn),
            }
        finally:
            conn.close()

    def transfer_from(
        self,
        source_root: Path,
        *,
        namespaces: Sequence[str] = ("patterns",),
        min_confidence: float = 0.7,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Read-only import of high-confidence entries from a sibling project's memory.db."""
        src_root = source_root.resolve()
        src_db = src_root / ".aa_state" / "memory.db"
        if src_db.is_symlink():
            raise ValueError(f"Refusing to import from symlinked memory database: {src_db}")
        if not src_db.is_file():
            raise FileNotFoundError(f"No memory database found at {src_db}")
        ns_list = [normalize_namespace(n) for n in namespaces]
        now = float(self._now())
        ph = ",".join("?" for _ in ns_list)
        conn = self._connect(readonly=True, target=src_db)
        try:
            rows = conn.execute(
                f"""
                SELECT * FROM memories
                WHERE namespace IN ({ph})
                  AND evidence_level = 'verified'
                  AND confidence >= ?
                  AND (expires_at IS NULL OR expires_at > ?)
                ORDER BY confidence DESC, updated_at DESC
                LIMIT ?
                """,
                [*ns_list, float(min_confidence), now, max(1, min(1000, int(limit)))],
            ).fetchall()
        finally:
            conn.close()

        imported = 0
        skipped = 0
        for r in rows:
            existing = self.get(str(r["key"]), namespace=str(r["namespace"]))
            if existing is not None and existing.confidence >= float(r["confidence"]):
                skipped += 1
                continue
            try:
                tags = json.loads(r["tags_json"] or "[]")
            except (ValueError, TypeError):
                tags = []
            self.store(
                str(r["key"]),
                str(r["value"]),
                namespace=str(r["namespace"]),
                tags=[str(t) for t in tags if isinstance(t, str)],
                confidence=float(r["confidence"]),
                evidence_level=str(r["evidence_level"]),
                source_repo=str(r["source_repo"] or src_root.name),
            )
            imported += 1
        return {"source": str(src_db), "imported": imported, "skipped": skipped, "scanned": len(rows)}
