"""Append-only raw request/response log, keyed by SHA-256 prompt hash.

Enables replay mode (FR-30) — a reviewer can reproduce every table
from the shipped cache with no API key.  NFR-6 scrubbing applies here:
API keys must be removed before the log is included in an artifact
release.

Each line is a JSON object with the record schema defined in
DATABASE.md §"Raw log"::

    {prompt_sha, run_id, agent_id, purpose, model, temperature,
     messages, tool_schema, response, tokens_in, tokens_out,
     cost_usd, latency_ms, ts}

``prompt_sha`` is the join key into the ``agent_output`` table in
Vidish's ``db/`` schema — the field name must stay exactly
``prompt_sha`` for that join to work.

The hash is computed by :func:`oasis.gateway._hash.hash_request`
(single-sourced with :class:`~oasis.gateway.fake_llm.FakeLLM`).
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# ------------------------------------------------------------------
# Default NFR-6 scrubbing patterns
# ------------------------------------------------------------------

# Matches common API-key and token shaped strings (NFR-6, Step 48).
_DEFAULT_SCRUB_PATTERNS: list[str] = [
    r"sk-[A-Za-z0-9_-]{20,}",                       # OpenAI / Anthropic / project keys
    r"(?i)Bearer\s+[A-Za-z0-9_.\-/+=]{16,}",        # Bearer Authorization headers
    r"(?i)Basic\s+[A-Za-z0-9+/=]{16,}",             # Basic Authorization headers
    r"key-[A-Za-z0-9_-]{20,}",                      # Generic key- prefix
    r"AIza[A-Za-z0-9_-]{30,}",                      # Google API keys
    r"hf_[A-Za-z0-9]{20,}",                         # Hugging Face tokens
    r"gh[pousr]_[A-Za-z0-9]{20,}",                  # GitHub classic tokens
    r"github_pat_[A-Za-z0-9_]{20,}",                # GitHub fine-grained tokens
    r"AKIA[0-9A-Z]{16}",                            # AWS access key IDs
    r"xox[bpars]-[A-Za-z0-9-]{10,}",                # Slack tokens
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",  # JWT tokens
]

_SENSITIVE_KEY_NAMES: frozenset[str] = frozenset({
    "api_key",
    "apikey",
    "authorization",
    "proxy_authorization",
    "access_token",
    "refresh_token",
    "id_token",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "x_api_key",
    "cookie",
    "set_cookie",
    "private_key",
    "hf_token",
    "github_token",
    "openai_api_key",
    "anthropic_api_key",
    "google_api_key",
    "aws_secret_access_key",
    "aws_session_token",
    "credential",
    "credentials",
})


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return normalized in _SENSITIVE_KEY_NAMES


def _compile_patterns(patterns: Sequence[str] | None) -> list[re.Pattern[str]]:
    raw = _DEFAULT_SCRUB_PATTERNS if patterns is None else patterns
    return [re.compile(p) for p in raw]


def _redact_string(text: str, compiled: Sequence[re.Pattern[str]]) -> str:
    result = text
    for rx in compiled:
        result = rx.sub("[REDACTED]", result)
    return result


def redact_value(value: Any, patterns: Sequence[str] | None = None) -> Any:
    """Recursively redact sensitive dict keys and token patterns without mutating *value*."""
    compiled = _compile_patterns(patterns)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _redact_string(node, compiled)
        if isinstance(node, dict):
            cleaned: dict[Any, Any] = {}
            for k, v in node.items():
                if isinstance(k, str) and _is_sensitive_key(k):
                    cleaned[k] = "[REDACTED]"
                else:
                    cleaned[k] = _walk(v)
            return cleaned
        if isinstance(node, list):
            return [_walk(item) for item in node]
        if isinstance(node, tuple):
            return [_walk(item) for item in node]
        return node

    return _walk(value)


_INLINE_KV_SECRET_RE: re.Pattern[str] = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)\s*[=:]\s*)([^\s,;'\"]+)"
)


def sanitize_exception(
    exc: BaseException,
    patterns: Sequence[str] | None = None,
    *,
    max_length: int = 300,
) -> str:
    """Return a redacted, bounded exception summary safe for logs and SQLite."""
    compiled = _compile_patterns(patterns)
    msg = _redact_string(str(exc), compiled)
    msg = _INLINE_KV_SECRET_RE.sub(r"\1[REDACTED]", msg)
    msg = " ".join(msg.split())
    if len(msg) > max_length:
        msg = msg[: max_length - 3] + "..."
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


def scan_secrets(
    path: Path | str,
    patterns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Scan a file or directory export for unredacted secrets or sensitive keys."""
    target = Path(path)
    compiled = _compile_patterns(patterns)
    files = sorted(p for p in target.rglob("*") if p.is_file()) if target.is_dir() else [target]
    findings: list[dict[str, Any]] = []

    def _scan_node(node: Any, file_path: Path, line_no: int) -> None:
        if isinstance(node, str):
            for rx in compiled:
                if rx.search(node):
                    findings.append({"path": str(file_path), "line": line_no, "reason": f"pattern:{rx.pattern}"})
                    break
        elif isinstance(node, dict):
            for k, v in node.items():
                if isinstance(k, str) and _is_sensitive_key(k) and v not in ("[REDACTED]", "", None):
                    findings.append({"path": str(file_path), "line": line_no, "reason": f"key:{k}"})
                else:
                    _scan_node(v, file_path, line_no)
        elif isinstance(node, list):
            for item in node:
                _scan_node(item, file_path, line_no)

    for file_path in files:
        if not file_path.exists():
            continue
        text = file_path.read_text(encoding="utf-8", errors="replace")
        if file_path.suffix == ".jsonl":
            for line_no, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    _scan_node(json.loads(stripped), file_path, line_no)
                except json.JSONDecodeError:
                    _scan_node(stripped, file_path, line_no)
        elif file_path.suffix == ".json":
            try:
                _scan_node(json.loads(text), file_path, 1)
            except json.JSONDecodeError:
                _scan_node(text, file_path, 1)
        else:
            for line_no, line in enumerate(text.splitlines(), start=1):
                _scan_node(line, file_path, line_no)
    return findings


def _restrict_permissions(path: Path) -> None:
    """Best-effort owner-only permissions for raw recordings on POSIX systems."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class JSONLSink:
    """Append-only JSONL writer and reader for raw LLM request/response pairs.

    Writer: appends one JSON line per call.
    Reader: builds an in-memory index ``{prompt_sha → response}`` from
    the file on first lookup, then serves from the index.  This is the
    replay-mode read path (FR-30, ADR-015).

    Parameters
    ----------
    path:
        File path for the JSONL log.  Created on first write.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        # Lazy indexes: built on first lookup, invalidated on write/scrub.
        self._index: dict[str, dict[str, Any]] | None = None
        self._sequences: dict[str, list[dict[str, Any]]] | None = None

    @property
    def metadata_path(self) -> Path:
        return self._path.with_suffix(".meta.json")

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def write(
        self,
        *,
        prompt_sha: str,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        tool_schema: list[dict[str, Any]] | None,
        response: dict[str, Any],
        tokens_in: int,
        tokens_out: int,
        cost_usd: float,
        latency_ms: float,
        call_id: str | None = None,
        operation: str | None = None,
        trigger_id: str | None = None,
        retry_of_call_id: str | None = None,
        run_id: str = "",
        agent_id: str = "",
        purpose: str = "productive",
        seed_control: dict[str, Any] | None = None,
    ) -> None:
        """Append a single request/response record.

        The field names and types match DATABASE.md §"Raw log" so that
        ``prompt_sha`` can join directly to ``agent_output.prompt_sha``
        in Vidish's db/ code.

        Parameters
        ----------
        prompt_sha:
            SHA-256 hex digest produced by
            :func:`oasis.gateway._hash.hash_request`.
        model:
            Exact pinned model identifier (NFR-5).
        messages:
            Full message list sent to the provider.
        temperature:
            Temperature used for the call.
        tool_schema:
            Tool/function schemas, or ``None``.
        response:
            Full provider response dict.
        tokens_in:
            Prompt token count.
        tokens_out:
            Completion token count.
        cost_usd:
            Dollar cost of the call.
        latency_ms:
            End-to-end latency in milliseconds.
        run_id:
            OASIS run identifier (empty string if not yet assigned).
        agent_id:
            Agent instance identifier.
        purpose:
            ``"productive"`` or ``"supervision"`` (FR-9, ADR-006).
        """
        record: dict[str, Any] = {
            "prompt_sha": prompt_sha,
            "call_id": call_id,
            "operation": operation,
            "trigger_id": trigger_id,
            "retry_of_call_id": retry_of_call_id,
            "run_id": run_id,
            "agent_id": agent_id,
            "purpose": purpose,
            "model": model,
            "temperature": temperature,
            "messages": redact_value(messages),
            "tool_schema": redact_value(tool_schema or []),
            "response": redact_value(response),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
            "ts": datetime.now(UTC).isoformat(),
        }
        if seed_control is not None:
            record["seed_control"] = redact_value(seed_control)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, sort_keys=False, ensure_ascii=True))
            f.write("\n")
        _restrict_permissions(self._path)

        # Invalidate indexes so the next lookup sees the new record.
        self._index = None
        self._sequences = None

    def write_metadata(
        self,
        *,
        verifiers: dict[str, Any] | None = None,
        model_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically persist redacted verifier and model metadata for offline replay."""
        existing = self.read_metadata()
        merged_verifiers = dict(existing.get("verifiers", {}))
        merged_models = dict(existing.get("model_metadata", {}))
        if verifiers:
            merged_verifiers.update(redact_value(verifiers))
        if model_metadata:
            merged_models.update(redact_value(model_metadata))
        payload = {
            "schema_version": 1,
            "verifiers": merged_verifiers,
            "model_metadata": merged_models,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        meta_path = self.metadata_path
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_path = tempfile.mkstemp(dir=str(meta_path.parent), suffix=".meta.tmp")
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, meta_path)
            _restrict_permissions(meta_path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        return meta_path

    def read_metadata(self) -> dict[str, Any]:
        """Read cached verifier and model metadata without any network calls."""
        meta_path = self.metadata_path
        if not meta_path.exists():
            return {"schema_version": 1, "verifiers": {}, "model_metadata": {}}
        return dict(json.loads(meta_path.read_text(encoding="utf-8")))

    def write_raw(
        self,
        prompt_sha: str,
        request: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        """Convenience wrapper — extracts structured fields from *request*.

        Parameters
        ----------
        prompt_sha:
            SHA-256 hex digest.
        request:
            Full call kwargs dict — must contain ``model`` and
            ``messages``; ``temperature`` and ``tool_schema`` are
            optional.
        response:
            Provider response dict — ``usage``, ``cost_usd``,
            ``latency_ms`` are read if present.
        """
        usage = response.get("usage", {})
        self.write(
            prompt_sha=prompt_sha,
            model=request.get("model", ""),
            messages=request.get("messages", []),
            temperature=request.get("temperature", 0.0),
            tool_schema=request.get("tool_schema"),
            response=response,
            tokens_in=usage.get("prompt_tokens", 0),
            tokens_out=usage.get("completion_tokens", 0),
            cost_usd=response.get("cost_usd", 0.0),
            latency_ms=response.get("latency_ms", 0.0),
            call_id=request.get("call_id"),
            run_id=request.get("run_id", ""),
            agent_id=request.get("agent_id", ""),
            purpose=request.get("purpose", "productive"),
        )

    # ------------------------------------------------------------------
    # Reading / replay index
    # ------------------------------------------------------------------

    def _build_index(self) -> dict[str, dict[str, Any]]:
        """Scan the JSONL file and build latest and ordered sequence indexes."""
        index: dict[str, dict[str, Any]] = {}
        sequences: dict[str, list[dict[str, Any]]] = {}
        if not self._path.exists():
            self._sequences = sequences
            return index
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                sha = record.get("prompt_sha", "")
                if sha:
                    index[sha] = record
                    sequences.setdefault(sha, []).append(record)
        self._sequences = sequences
        return index

    def lookup_sequence(
        self,
        prompt_sha: str,
        *,
        run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return matching cached records in exact recorded write order.

        When *run_id* is provided and matches recorded rows, only that run's
        sequence is returned. If no row carries *run_id*, a single unambiguous
        source run sequence is returned; multiple distinct source runs fail
        closed with ``LookupError``.
        """
        if self._sequences is None:
            self._index = self._build_index()
        assert self._sequences is not None
        matches = self._sequences.get(prompt_sha, [])
        if not matches:
            return []
        if run_id is not None:
            exact = [copy.deepcopy(rec) for rec in matches if rec.get("run_id") == run_id]
            if exact:
                return exact
            by_source: dict[str, list[dict[str, Any]]] = {}
            for rec in matches:
                by_source.setdefault(str(rec.get("run_id", "")), []).append(rec)
            if len(by_source) > 1:
                canonical_sequences = {
                    json.dumps(
                        [
                            {
                                "response": r.get("response"),
                                "tokens_in": r.get("tokens_in"),
                                "tokens_out": r.get("tokens_out"),
                                "cost_usd": r.get("cost_usd"),
                            }
                            for r in seq
                        ],
                        sort_keys=True,
                    )
                    for seq in by_source.values()
                }
                if len(canonical_sequences) == 1:
                    first_seq = next(iter(by_source.values()))
                    return [copy.deepcopy(rec) for rec in first_seq]
                raise LookupError(
                    f"Ambiguous replay cache for prompt hash {prompt_sha}: "
                    f"found {len(by_source)} distinct source runs with different responses"
                )
        return [copy.deepcopy(rec) for rec in matches]

    def lookup(self, prompt_sha: str) -> dict[str, Any] | None:
        """Return the cached **response** dict for *prompt_sha*, or ``None``.

        This is the replay-mode read path (FR-30).  On first call the
        full JSONL file is scanned into an in-memory index; subsequent
        lookups are O(1) until the index is invalidated by a
        :meth:`write`.

        Parameters
        ----------
        prompt_sha:
            The SHA-256 hex digest to look up.

        Returns
        -------
        The ``response`` sub-dict from the stored record, or ``None``
        if no record matches.
        """
        if self._index is None:
            self._index = self._build_index()
        record = self._index.get(prompt_sha)
        if record is None:
            return None
        return record.get("response")

    def lookup_full(self, prompt_sha: str) -> dict[str, Any] | None:
        """Return the **full record** (not just the response) for *prompt_sha*.

        Useful when the caller needs metadata like ``tokens_in``,
        ``cost_usd``, etc.
        """
        if self._index is None:
            self._index = self._build_index()
        return self._index.get(prompt_sha)

    def all_hashes(self) -> list[str]:
        """Return all ``prompt_sha`` values in the log, in write order.

        Scans the file each time (does not use the index) to preserve
        order and duplicates.
        """
        hashes: list[str] = []
        if not self._path.exists():
            return hashes
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                sha = record.get("prompt_sha", "")
                if sha:
                    hashes.append(sha)
        return hashes

    # ------------------------------------------------------------------
    # NFR-6 scrubbing
    # ------------------------------------------------------------------

    def scrub_keys(self, patterns: list[str] | None = None) -> int:
        """Remove API-key–like values from every record in the log.

        Reads the entire file, applies regex substitutions to every
        line, and atomically rewrites the file only if modifications
        were made.

        Parameters
        ----------
        patterns:
            Regex patterns to match sensitive values.  Defaults to
            :data:`_DEFAULT_SCRUB_PATTERNS` covering ``sk-…``,
            ``Bearer …``, ``key-…`` and Google ``AIza…`` prefixes.

        Returns
        -------
        Number of lines that were modified.

        Notes
        -----
        This is a minimal first-pass implementation.  It needs
        revisiting once real provider responses (with actual API
        keys embedded in request headers or error payloads) are
        flowing through.  In FakeLLM-based tests no real keys ever
        appear, so the patterns are only exercised against
        deliberately-planted test fixtures.
        """
        if patterns is None:
            patterns = _DEFAULT_SCRUB_PATTERNS

        compiled = _compile_patterns(patterns)

        if not self._path.exists():
            return 0

        lines = self._path.read_text(encoding="utf-8").splitlines(keepends=True)
        modified_count = 0
        new_lines: list[str] = []

        for line in lines:
            original = line
            stripped = line.strip()
            newline = "\n" if line.endswith("\n") else ""
            if stripped:
                try:
                    parsed = json.loads(stripped)
                    cleaned = redact_value(parsed, patterns)
                    if cleaned != parsed:
                        line = json.dumps(cleaned, sort_keys=False, ensure_ascii=True) + newline
                except json.JSONDecodeError:
                    line = _redact_string(line, compiled)
            if line != original:
                modified_count += 1
            new_lines.append(line)

        if modified_count > 0:
            tmp_fd, tmp_path = tempfile.mkstemp(
                dir=str(self._path.parent),
                suffix=".jsonl.tmp",
            )
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8", newline="\n") as f:
                    f.writelines(new_lines)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self._path)
                _restrict_permissions(self._path)
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

            # Invalidate indexes since file contents changed.
            self._index = None
            self._sequences = None

        return modified_count


# ------------------------------------------------------------------
# Module-level convenience (thin wrappers)
# ------------------------------------------------------------------

def scrub(path: Path | str, patterns: list[str] | None = None) -> int:
    """Scrub API keys from a JSONL log file (NFR-6).

    Module-level convenience that creates a temporary :class:`JSONLSink`
    and delegates to :meth:`JSONLSink.scrub_keys`.

    Parameters
    ----------
    path:
        Path to the JSONL file.
    patterns:
        Optional override for scrub patterns.

    Returns
    -------
    Number of lines modified.
    """
    return JSONLSink(path).scrub_keys(patterns)
