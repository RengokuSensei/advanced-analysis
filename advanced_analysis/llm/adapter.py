"""Universal LLM adapter layer (stdlib-only) with vision, tools, and two-stage structured extraction."""

from __future__ import annotations

import asyncio
import base64
import http.client
import io
import json
import mimetypes
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from advanced_analysis.config import BackendConfig


THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def extract_thinking_and_body(text: str) -> Tuple[str, str]:
    """Separate <think>...</think> reasoning traces from the visible body."""
    if not text:
        return "", ""
    thoughts = [m.group(1).strip() for m in THINK_BLOCK_RE.finditer(text)]
    body = THINK_BLOCK_RE.sub("", text).strip()
    # Handle truncated unclosed <think> tag cleanly
    if "<think>" in body.lower():
        idx = body.lower().find("<think>")
        trailing = body[idx + len("<think>") :].strip()
        if trailing:
            thoughts.append(trailing)
        body = body[:idx].strip()
    return "\n\n".join(t for t in thoughts if t), body


def _find_balanced_json_candidates(text: str) -> List[str]:
    """Extract balanced {...} or [...] substrings without breaking on nested braces."""
    candidates: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ("{", "["):
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            depth = 0
            in_str = False
            escape = False
            for j in range(i, n):
                c = text[j]
                if in_str:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_str = False
                    continue
                if c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[i : j + 1])
                        i = j
                        break
        i += 1
    return candidates


def _repair_json_text(raw: str) -> str:
    """Apply safe syntactic repairs (trailing commas) for small-model JSON quirks."""
    cleaned = raw.strip()
    # Remove trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return cleaned


def extract_json_resilient(text: str) -> Optional[Any]:
    """Parse JSON from fenced blocks or raw text, ignoring <think> blocks and nested-brace pitfalls."""
    _, body = extract_thinking_and_body(text)
    if not body:
        body = text.strip()

    # 1. Try direct parse first
    for attempt in (body, _repair_json_text(body)):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            pass

    # 2. Try fenced code blocks (preferring longest valid block)
    fence_matches = re.findall(r"```(?:json)?\s*(.*?)```", body, re.DOTALL | re.IGNORECASE)
    for block in sorted(fence_matches, key=len, reverse=True):
        for attempt in (block.strip(), _repair_json_text(block)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                pass

    # 3. Try balanced brace extraction (longest valid JSON object/array)
    for cand in sorted(_find_balanced_json_candidates(body), key=len, reverse=True):
        for attempt in (cand, _repair_json_text(cand)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                pass

    return None


def _encode_image_to_url(image_ref: str) -> str:
    """Convert a local image path into a base64 data URL, or pass through existing URLs."""
    if image_ref.startswith(("http://", "https://", "data:")):
        return image_ref
    path = Path(image_ref)
    if not path.is_file():
        raise FileNotFoundError(f"Vision image path not found: {image_ref}")
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class ChatMessage:
    """Unified message object supporting text, multimodal images, and tool metadata."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    images: List[str] = field(default_factory=list)
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def to_openai_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"role": self.role}
        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            payload["tool_calls"] = self.tool_calls

        if self.images and self.role == "user":
            parts: List[Dict[str, Any]] = [{"type": "text", "text": self.content}]
            for img in self.images:
                parts.append({"type": "image_url", "image_url": {"url": _encode_image_to_url(img)}})
            payload["content"] = parts
        else:
            payload["content"] = self.content
        return payload


@dataclass
class ModelResponse:
    """Normalized LLM completion response."""

    content: str
    thinking: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict)
    finish_reason: str = ""

    @property
    def reasoning(self) -> str:
        """Alias for adapter-extracted reasoning trace."""
        return self.thinking


class ModelAdapter(ABC):
    """Abstract adapter implemented by live HTTP clients and offline mock adapters."""

    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        enable_thinking: Optional[bool] = None,
        timeout_s: Optional[float] = None,
    ) -> ModelResponse:
        """Execute one chat completion turn."""

    async def acomplete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        enable_thinking: Optional[bool] = None,
        timeout_s: Optional[float] = None,
    ) -> ModelResponse:
        """Non-blocking async wrapper executing complete() in a worker thread."""
        return await asyncio.to_thread(
            self.complete,
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            response_format=response_format,
            enable_thinking=enable_thinking,
            timeout_s=timeout_s,
        )

    def two_stage_structured_call(
        self,
        messages: Sequence[ChatMessage],
        schema_description: str,
        *,
        model: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.3,
        stage_a_max_tokens: Optional[int] = None,
        stage_b_max_tokens: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> Tuple[Optional[Any], str, ModelResponse]:
        """Decouple free-form reasoning (Stage A) from strict JSON emission (Stage B)."""
        from advanced_analysis.core.flow import get_active_cancel_token

        tok = get_active_cancel_token()
        if tok is not None:
            tok.raise_if_cancelled()
        stage_a_resp = self.complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=stage_a_max_tokens,
            timeout_s=timeout_s,
        )
        tok = get_active_cancel_token()
        if tok is not None:
            tok.raise_if_cancelled()
        reasoning_text = "\n\n".join(
            part for part in (stage_a_resp.thinking, stage_a_resp.content) if part
        ).strip()

        parsed_direct = extract_json_resilient(stage_a_resp.content)
        if parsed_direct is not None and json_schema is None:
            return parsed_direct, reasoning_text, stage_a_resp

        extractor_messages = [
            ChatMessage(
                role="system",
                content=(
                    "Extract and format the prior reasoning strictly into valid JSON matching the schema. "
                    "Return ONLY the JSON object, with no prose."
                ),
            ),
            ChatMessage(
                role="user",
                content=f"SCHEMA:\n{schema_description}\n\nPRIOR REASONING:\n{reasoning_text}",
            ),
        ]
        resp_fmt = (
            {"type": "json_schema", "json_schema": {"name": "output", "schema": json_schema}}
            if json_schema
            else {"type": "json_object"}
        )
        stage_b_resp = self.complete(
            extractor_messages,
            model=model,
            temperature=0.0,
            max_tokens=stage_b_max_tokens,
            response_format=resp_fmt,
            enable_thinking=False,
            timeout_s=timeout_s,
        )
        # Sum Stage A + Stage B token usage so BudgetTracker & traces never undercount.
        summed_usage: Dict[str, Any] = {}
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = int(stage_a_resp.usage.get(k, 0)) + int(stage_b_resp.usage.get(k, 0))
            if val or k in stage_a_resp.usage or k in stage_b_resp.usage:
                summed_usage[k] = val
        summed_usage["stage_a_completion_tokens"] = int(stage_a_resp.usage.get("completion_tokens", 0))
        summed_usage["stage_b_completion_tokens"] = int(stage_b_resp.usage.get("completion_tokens", 0))
        combined_resp = ModelResponse(
            content=stage_b_resp.content,
            thinking=stage_a_resp.thinking,
            tool_calls=stage_b_resp.tool_calls,
            model=stage_b_resp.model or stage_a_resp.model,
            usage=summed_usage,
            raw=stage_b_resp.raw,
            finish_reason=stage_b_resp.finish_reason or stage_a_resp.finish_reason,
        )
        parsed = extract_json_resilient(stage_b_resp.content)
        return parsed, reasoning_text, combined_resp

    async def atwo_stage_structured_call(
        self,
        messages: Sequence[ChatMessage],
        schema_description: str,
        *,
        model: Optional[str] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        temperature: float = 0.3,
        stage_a_max_tokens: Optional[int] = None,
        stage_b_max_tokens: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> Tuple[Optional[Any], str, ModelResponse]:
        """Async wrapper for two-stage free-reasoning -> structured-extraction."""
        return await asyncio.to_thread(
            self.two_stage_structured_call,
            messages,
            schema_description,
            model=model,
            json_schema=json_schema,
            temperature=temperature,
            stage_a_max_tokens=stage_a_max_tokens,
            stage_b_max_tokens=stage_b_max_tokens,
            timeout_s=timeout_s,
        )


class LLMTimeoutError(TimeoutError):
    """Socket TTFT or stream idle timeout that fails closed without retrying a wedged slot."""

    retry_safe: bool = False


def _is_timeout_error(exc: BaseException) -> bool:
    """Return True when *exc* (or its causal chain) represents a socket/read timeout."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (TimeoutError, socket.timeout)):
            return True
        if isinstance(cur, urllib.error.URLError):
            reason = getattr(cur, "reason", None)
            if isinstance(reason, BaseException) and _is_timeout_error(reason):
                return True
            if "timed out" in str(cur).lower() or "timeout" in str(cur).lower():
                return True
        cur = cur.__cause__ or cur.__context__
    return False


class OpenAICompatAdapter(ModelAdapter):
    """Stdlib HTTP adapter for Jan, llama.cpp server, Ollama, and OpenAI-compatible APIs."""

    def __init__(self, config: BackendConfig):
        self.config = config
        self.endpoint = config.base_url.rstrip("/") + "/chat/completions"

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        enable_thinking: Optional[bool] = None,
        timeout_s: Optional[float] = None,
        idle_timeout_s: Optional[float] = None,
    ) -> ModelResponse:
        payload: Dict[str, Any] = {
            "model": model or self.config.model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools and self.config.supports_tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = response_format
        if enable_thinking is not None and self.config.preset in ("jan", "llama_server", "ollama"):
            payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key}",
        }
        effective_timeout = float(timeout_s if timeout_s is not None else self.config.timeout_seconds)
        idle_val = float(
            idle_timeout_s
            if idle_timeout_s is not None
            else getattr(self.config, "idle_timeout_seconds", 120.0)
        )
        chunk_idle_timeout = min(effective_timeout, max(0.05, idle_val))
        from advanced_analysis.core.flow import CancelledError, get_active_cancel_token

        cancel_token = get_active_cancel_token()
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()

        parsed_url = urllib.parse.urlparse(self.endpoint)
        host_lower = (parsed_url.hostname or "").lower()
        is_loopback = host_lower in ("127.0.0.1", "localhost", "::1")
        has_proxy = any(os.environ.get(k) for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"))
        is_mocked = getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"

        try:
            if is_mocked or parsed_url.scheme not in ("http", "https") or (has_proxy and not is_loopback):
                data = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
                with open_url_loopback_safe(req, timeout=effective_timeout) as resp:
                    raw_body = json.loads(resp.read().decode("utf-8"))
            else:
                stream_payload = dict(payload)
                stream_payload["stream"] = True
                stream_payload["stream_options"] = {"include_usage": True}
                stream_data = json.dumps(stream_payload).encode("utf-8")
                try:
                    raw_body = _post_chat_completion_abortable(
                        self.endpoint,
                        parsed_url,
                        data=stream_data,
                        headers=headers,
                        timeout=effective_timeout,
                        idle_timeout=chunk_idle_timeout,
                        cancel_token=cancel_token,
                    )
                except urllib.error.HTTPError as exc:
                    err_txt = exc.read().decode("utf-8", errors="replace")
                    if exc.code == 400 and "stream_options" in err_txt.lower():
                        stream_payload.pop("stream_options", None)
                        raw_body = _post_chat_completion_abortable(
                            self.endpoint,
                            parsed_url,
                            data=json.dumps(stream_payload).encode("utf-8"),
                            headers=headers,
                            timeout=effective_timeout,
                            idle_timeout=chunk_idle_timeout,
                            cancel_token=cancel_token,
                        )
                    else:
                        raise RuntimeError(f"HTTP {exc.code} from {self.endpoint}: {err_txt[:1000]}") from exc
        except CancelledError:
            raise
        except TimeoutError as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise CancelledError(cancel_token.reason) from exc
            if isinstance(exc, LLMTimeoutError):
                raise
            raise LLMTimeoutError(f"LLM request timed out at {self.endpoint}: {exc}") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code} from {self.endpoint}: {detail}") from exc
        except urllib.error.URLError as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise CancelledError(cancel_token.reason) from exc
            if _is_timeout_error(exc):
                raise LLMTimeoutError(f"LLM request timed out at {self.endpoint}: {exc}") from exc
            raise RuntimeError(
                f"Cannot connect to {self.endpoint}. Verify Jan Local API Server / llama-server is running. Error: {exc}"
            ) from exc

        choice = (raw_body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        reasoning_field = msg.get("reasoning_content") or ""
        inline_thought, clean_body = extract_thinking_and_body(raw_content)
        combined_thought = "\n\n".join(t for t in (reasoning_field, inline_thought) if t).strip()

        return ModelResponse(
            content=clean_body,
            thinking=combined_thought,
            tool_calls=list(msg.get("tool_calls") or []),
            model=str(raw_body.get("model") or payload["model"]),
            usage=dict(raw_body.get("usage") or {}),
            raw=raw_body,
            finish_reason=str(choice.get("finish_reason") or ""),
        )


class MockModelAdapter(ModelAdapter):
    """Deterministic scriptable adapter for offline unit tests and CI."""

    def __init__(self, responder: Callable[[Sequence[ChatMessage], Dict[str, Any]], ModelResponse]):
        self._responder = responder
        self.calls: List[Dict[str, Any]] = []

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        enable_thinking: Optional[bool] = None,
        timeout_s: Optional[float] = None,
    ) -> ModelResponse:
        kwargs = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "tools": tools,
            "response_format": response_format,
            "enable_thinking": enable_thinking,
            "timeout_s": timeout_s,
        }
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        return self._responder(messages, kwargs)


def _open_abortable_connection(
    parsed_url: urllib.parse.ParseResult,
    *,
    timeout: float,
    cancel_token: Optional[Any],
) -> Tuple[http.client.HTTPConnection, Optional[int]]:
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
    if parsed_url.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    def _abort_conn() -> None:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        try:
            conn.close()
        except Exception:
            pass

    hook_id: Optional[int] = None
    if cancel_token is not None:
        hook_id = cancel_token.register_abort_hook(_abort_conn)
    return conn, hook_id


def _post_chat_completion_abortable(
    endpoint: str,
    parsed_url: urllib.parse.ParseResult,
    *,
    data: bytes,
    headers: Dict[str, str],
    timeout: float,
    idle_timeout: float,
    cancel_token: Optional[Any],
) -> Dict[str, Any]:
    """Stream SSE chat completions with generous TTFT timeout, post-token idle timeout, and CancelToken abort."""
    from advanced_analysis.core.flow import CancelledError

    req_path = parsed_url.path or "/"
    if parsed_url.query:
        req_path = f"{req_path}?{parsed_url.query}"
    ttft_timeout = max(0.05, float(timeout))
    chunk_idle = max(0.05, float(idle_timeout))
    conn, hook_id = _open_abortable_connection(parsed_url, timeout=ttft_timeout, cancel_token=cancel_token)
    phase = "connect"
    active_limit = ttft_timeout

    try:
        conn.connect()
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        phase = "ttft"
        conn.request("POST", req_path, body=data, headers=headers)
        resp = conn.getresponse()
        if resp.status >= 400:
            body_bytes = resp.read()
            raise urllib.error.HTTPError(
                endpoint,
                resp.status,
                resp.reason,
                resp.msg,
                io.BytesIO(body_bytes),
            )

        ctype = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in ctype:
            raw_bytes = resp.read()
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            return json.loads(raw_bytes.decode("utf-8"))

        is_sse = "text/event-stream" in ctype
        saw_first_token = False
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        finish_reason = ""
        model_name = ""
        usage: Dict[str, Any] = {}
        timings: Dict[str, Any] = {}
        raw_lines: List[bytes] = []

        while True:
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            phase = "stream_idle" if saw_first_token else "ttft"
            active_limit = chunk_idle if saw_first_token else ttft_timeout
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.settimeout(active_limit)
                except OSError:
                    pass
            raw_line = resp.readline()
            if not raw_line:
                break
            if cancel_token is not None:
                cancel_token.raise_if_cancelled()
            line_s = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not is_sse and not raw_lines:
                first_s = line_s.lstrip()
                if first_s.startswith("data:") or first_s.startswith(":"):
                    is_sse = True
            if not is_sse:
                raw_lines.append(raw_line)
                continue
            if not line_s or line_s.startswith(":") or not line_s.startswith("data:"):
                continue
            payload_str = line_s[5:].strip()
            if not payload_str:
                continue
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            if chunk.get("model"):
                model_name = str(chunk["model"])
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = dict(chunk["usage"])
            if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
                timings = dict(chunk["timings"])
            choices = chunk.get("choices") or []
            if choices and isinstance(choices[0], dict):
                c0 = choices[0]
                if isinstance(c0.get("usage"), dict) and c0["usage"]:
                    usage = dict(c0["usage"])
                fr = c0.get("finish_reason")
                if fr:
                    finish_reason = str(fr)
                    saw_first_token = True
                delta = c0.get("delta")
                if isinstance(delta, dict):
                    c_txt = delta.get("content")
                    if c_txt:
                        content_parts.append(str(c_txt))
                        saw_first_token = True
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning")
                    if r_txt:
                        reasoning_parts.append(str(r_txt))
                        saw_first_token = True
                    d_tcs = delta.get("tool_calls") or []
                    if d_tcs:
                        saw_first_token = True
                    for tc in d_tcs:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        slot = tool_calls_by_idx.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            slot["id"] = str(tc["id"])
                        if tc.get("type"):
                            slot["type"] = str(tc["type"])
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                slot["function"]["name"] += str(fn["name"])
                            if fn.get("arguments") is not None:
                                slot["function"]["arguments"] += str(fn["arguments"])
                elif isinstance(c0.get("message"), dict):
                    m0 = c0["message"]
                    saw_first_token = True
                    if m0.get("content"):
                        content_parts.append(str(m0["content"]))
                    if m0.get("reasoning_content"):
                        reasoning_parts.append(str(m0["reasoning_content"]))
                    for i_tc, tc in enumerate(m0.get("tool_calls") or []):
                        if isinstance(tc, dict):
                            tool_calls_by_idx[i_tc] = tc

        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if not is_sse:
            return json.loads(b"".join(raw_lines).decode("utf-8"))
        if not usage and timings:
            p_n = int(timings.get("prompt_n", 0) or 0)
            c_n = int(timings.get("predicted_n", 0) or 0)
            if p_n or c_n:
                usage = {"prompt_tokens": p_n, "completion_tokens": c_n, "total_tokens": p_n + c_n}
        return {
            "model": model_name,
            "choices": [{
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                    "tool_calls": [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)],
                },
            }],
            "usage": usage,
            "streamed": True,
        }
    except CancelledError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CancelledError(cancel_token.reason) from exc
        raise LLMTimeoutError(f"LLM request timed out during {phase} ({active_limit:.1f}s): {exc}") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CancelledError(cancel_token.reason) from exc
        if _is_timeout_error(exc):
            raise LLMTimeoutError(f"LLM request timed out during {phase} ({active_limit:.1f}s): {exc}") from exc
        raise urllib.error.URLError(exc) from exc
    finally:
        if cancel_token is not None and hook_id is not None:
            cancel_token.unregister_abort_hook(hook_id)
        try:
            conn.close()
        except Exception:
            pass


def _direct_post_abortable(
    endpoint: str,
    parsed_url: urllib.parse.ParseResult,
    *,
    data: bytes,
    headers: Dict[str, str],
    timeout: float,
    cancel_token: Optional[Any],
) -> bytes:
    """Direct http.client POST that closes & shuts down its socket immediately when CancelToken triggers."""
    from advanced_analysis.core.flow import CancelledError

    req_path = parsed_url.path or "/"
    if parsed_url.query:
        req_path = f"{req_path}?{parsed_url.query}"
    conn, hook_id = _open_abortable_connection(parsed_url, timeout=timeout, cancel_token=cancel_token)

    try:
        conn.connect()
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        conn.request("POST", req_path, body=data, headers=headers)
        resp = conn.getresponse()
        body_bytes = resp.read()
        if cancel_token is not None:
            cancel_token.raise_if_cancelled()
        if resp.status >= 400:
            raise urllib.error.HTTPError(
                endpoint,
                resp.status,
                resp.reason,
                resp.msg,
                io.BytesIO(body_bytes),
            )
        return body_bytes
    except CancelledError:
        raise
    except (TimeoutError, socket.timeout) as exc:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CancelledError(cancel_token.reason) from exc
        raise LLMTimeoutError(f"LLM request timed out after {timeout:.1f}s: {exc}") from exc
    except (OSError, http.client.HTTPException, ValueError) as exc:
        if cancel_token is not None and cancel_token.is_cancelled:
            raise CancelledError(cancel_token.reason) from exc
        if _is_timeout_error(exc):
            raise LLMTimeoutError(f"LLM request timed out after {timeout:.1f}s: {exc}") from exc
        raise urllib.error.URLError(exc) from exc
    finally:
        if cancel_token is not None and hook_id is not None:
            cancel_token.unregister_abort_hook(hook_id)
        try:
            conn.close()
        except Exception:
            pass


def open_url_loopback_safe(req_or_url: Any, *, timeout: float) -> Any:
    """Bypass HTTP(S)_PROXY on loopback URLs while preserving mocked urllib.request.urlopen in tests."""
    raw_url = req_or_url.full_url if hasattr(req_or_url, "full_url") else str(req_or_url)
    host = (urllib.parse.urlparse(raw_url).hostname or "").lower()
    has_proxy = any(os.environ.get(k) for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"))
    is_mocked = getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"
    if has_proxy and host in ("127.0.0.1", "localhost", "::1") and not is_mocked:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)


def probe_endpoint(base_url: str, api_key: str = "local", timeout: int = 4) -> Dict[str, Any]:
    """Query GET /models on an OpenAI-compatible server (e.g., Jan at 127.0.0.1:1337/v1)."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        method="GET",
    )
    try:
        with open_url_loopback_safe(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
            return {"ok": True, "url": url, "models": models, "error": ""}
    except Exception as exc:
        return {"ok": False, "url": url, "models": [], "error": str(exc)}
