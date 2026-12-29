"""L3 code-generation checks for MBPP and HumanEval (FR-13)."""

from __future__ import annotations

import ast
import hashlib
import json
import keyword
import re
import textwrap

import ulid

from oasis.bench.models import CONTEXT_MARKER
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers import docker_sandbox
from oasis.rtpm.scores import ScoreRecord

VERSION = "pytest-verifier-v1"
FENCE = re.compile(r"(?ms)^[ \t]*\x60\x60\x60(?:python|py)?[ \t]*\r?\n(.*?)^[ \t]*\x60\x60\x60[ \t]*\r?$", re.IGNORECASE)


def _submission(text: str) -> str:
    if len(text) > 32768 or not text.strip() or "\x00" in text:
        raise ValueError("Expected nonempty Python source within the submission limit")
    if "\x60\x60\x60" not in text:
        return text
    blocks = [match.group(1) for match in FENCE.finditer(text)]
    if len(blocks) != 1 or text.count("\x60\x60\x60") != 2 or not blocks[0].strip():
        raise ValueError("Expected a single Python code block")
    return blocks[0]


def _payload(task: TaskRecord, text: str) -> bytes:
    if task.domain != "code_generation" or task.verifier_type != "pytest":
        raise ValueError("This verifier requires a code-generation task")
    spec = task.verifier_spec
    if isinstance(spec, str):
        if len(spec) > 32768:
            raise ValueError("Test specification is too large")
        spec = json.loads(spec)
    if not isinstance(spec, dict):
        raise TypeError("Missing test specification")
    candidate = _submission(text)
    tests = spec.get("test_code")
    setup = spec.get("test_setup_code", "")
    entry = spec.get("entry_point")
    if not isinstance(tests, str) or not tests.strip() or not isinstance(setup, str):
        raise ValueError("Missing test code or invalid setup")
    if len(tests) + len(setup) > 32768:
        raise ValueError("Test specification is too large")
    # Only the task's test specification is parsed here. The candidate remains opaque text.
    tree = ast.parse(tests)
    ast.parse(setup)
    if task.source == "mbpp":
        if entry is not None or not any(isinstance(node, ast.Assert) for node in tree.body):
            raise ValueError("MBPP requires top-level assertions")
    elif task.source == "humaneval":
        if not isinstance(entry, str) or not entry.isidentifier() or keyword.iskeyword(entry):
            raise ValueError("HumanEval requires a Python entry point")
        checks = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "check"]
        if len(checks) != 1 or not any(isinstance(node, ast.Assert) for node in ast.walk(checks[0])):
            raise ValueError("HumanEval requires a check function with assertions")
        if not re.search(rf"(?m)^def\s+{re.escape(entry)}\s*\(", candidate):
            _, marker, stub = task.statement.partition(f"\n\n{CONTEXT_MARKER}\n")
            if not marker or not stub.strip() or len(stub) > 16384:
                raise ValueError("Missing HumanEval prompt stub")
            candidate = stub.rstrip() + "\n" + textwrap.indent(textwrap.dedent(candidate), "    ")
    else:
        raise ValueError("Unsupported code dataset")
    payload = json.dumps(
        {"candidate": candidate, "tests": tests, "setup": setup, "entry": entry}, ensure_ascii=False
    ).encode("utf8")
    if len(payload) > 131072:
        raise ValueError("Sandbox request exceeds the byte limit")
    return payload


def verify_pytest(task: TaskRecord, output: AgentOutputRecord) -> ScoreRecord:
    """Submit only source and test material. Never execute or import candidate code on the host."""
    digest = None
    try:
        payload = _payload(task, output.content)
    except (TypeError, ValueError, SyntaxError, RecursionError):
        result = docker_sandbox.Result("invalid_input", "Invalid submission or test specification")
    else:
        digest = hashlib.sha256(payload).hexdigest()
        result = docker_sandbox.execute(payload)
    valid = result.outcome in ("passed", "failed")
    return ScoreRecord(
        score_id=str(ulid.ULID()), output_id=output.output_id, layer="l3_verifier",
        rubric_version=VERSION, composite=float(result.outcome == "passed") if valid else None,
        details_json={
            "verifier": "pytest", "version": VERSION, "outcome": result.outcome,
            "reason": result.reason, "valid": valid, "task_id": task.task_id,
            "source": task.source, "request_sha256": digest, "image_id": result.image_id,
            "wall_seconds": docker_sandbox.WALL_SECONDS, "memory_bytes": docker_sandbox.MEMORY_BYTES,
            "output_limit_bytes": docker_sandbox.OUTPUT_BYTES, "output_bytes": result.output_bytes,
        },
    )
