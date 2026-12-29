"""Host-side verifier checks. Submitted text is never imported or run here."""

import json
import subprocess
from pathlib import Path

import pytest

from oasis.bench.ingest import load_raw_from_fixture, transform_raw_to_task
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers import docker_sandbox
from oasis.rtpm.l3_verifiers.pytest_verifier import VERSION, _payload, verify_pytest

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bench"


def task_for(source: str) -> TaskRecord:
    raw = load_raw_from_fixture(FIXTURES / f"{source}_real_shape_sample.jsonl")[1]
    return TaskRecord.model_validate({
        **transform_raw_to_task(raw, source=source, domain="code_generation"), "split": "eval",
    })


def output(text: str) -> AgentOutputRecord:
    return AgentOutputRecord(
        output_id="out", run_id="run", agent_id="agent", step=1,
        content=text, content_sha="content", prompt_sha="prompt",
    )


def test_mbpp_payload_preserves_tests_and_excludes_reference() -> None:
    task = task_for("mbpp")
    content = "Explanation\n\x60\x60\x60python\ndef sort_matrix(M):\n    return M\n\x60\x60\x60"
    request = json.loads(_payload(task, content))
    assert request["candidate"] == "def sort_matrix(M):\n    return M\n"
    assert "assert sort_matrix" in request["tests"]
    assert request["entry"] is None and request["setup"] == ""
    assert task.reference_answer not in request.values()


def test_humaneval_completion_and_full_function() -> None:
    task = task_for("humaneval")
    body = "    return a + b\n"
    payload = json.loads(_payload(task, body))
    assert payload["candidate"].startswith("def add_numbers(")
    assert payload["candidate"].endswith(body)
    assert payload["entry"] == "add_numbers"
    assert "def check(candidate)" in payload["tests"]
    standalone = "def add_numbers(a, b):\n    return 0"
    assert json.loads(_payload(task, standalone))["candidate"] == standalone


@pytest.mark.parametrize("text", ["", " ", "\x00", pytest.param("x" * 32769, id="too-long"), "\x60\x60\x60python\npass", "\x60\x60\x60py\nx\n\x60\x60\x60\n\x60\x60\x60py\ny\n\x60\x60\x60"])
def test_invalid_submission_does_not_start_docker(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_sandbox, "execute", lambda _: pytest.fail("Unexpected dispatch"))
    row = verify_pytest(task_for("mbpp"), output(text))
    assert row.composite is None and row.details_json["outcome"] == "invalid_input"


@pytest.mark.parametrize("spec", [None, "{}", "invalid", {"test_code": "pass"}, {"test_code": "assert ("}])
def test_invalid_test_data_is_unscorable(spec: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_sandbox, "execute", lambda _: pytest.fail("Unexpected dispatch"))
    task = task_for("mbpp").model_copy(update={"verifier_spec": spec})
    row = verify_pytest(task, output("pass"))
    assert row.composite is None and row.details_json["outcome"] == "invalid_input"


def test_empty_humaneval_check_is_unscorable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_sandbox, "execute", lambda _: pytest.fail("Unexpected dispatch"))
    task = task_for("humaneval").model_copy(update={
        "verifier_spec": {"entry_point": "add_numbers", "test_code": "def check(candidate): pass"},
    })
    row = verify_pytest(task, output("    return a + b"))
    assert row.composite is None and row.details_json["outcome"] == "invalid_input"


def test_docker_policy_has_no_host_access_or_pull() -> None:
    args = docker_sandbox._create_command(["docker"], "test", "sha256:example")
    for option in (
        "--pull=never", "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--ipc=none", "--pids-limit=16", "--cpus=1",
        "--memory=268435456", "--memory-swap=268435456", "--log-driver=none",
    ):
        assert option in args
    assert not any(arg.startswith(("--env", "--volume", "--mount", "--privileged")) for arg in args)
    assert any(arg.startswith("--tmpfs=/tmp:") and "size=16m" in arg for arg in args)


@pytest.mark.parametrize(("code", "report", "outcome"), [
    (0, b"OASIS_RESULT passed\n", "passed"), (1, b"OASIS_RESULT failed\n", "failed"),
    (0, b"", "infrastructure_error"), (1, b"", "infrastructure_error"),
    (0, b"OASIS_RESULT failed\n", "infrastructure_error"), (125, b"", "infrastructure_error"),
])
def test_only_a_completed_pytest_report_is_graded(code: int, report: bytes, outcome: str) -> None:
    assert docker_sandbox._classify(code, report, "id").outcome == outcome


def test_missing_docker_cannot_fall_back_to_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_sandbox.shutil, "which", lambda _: None)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("Unexpected process"))
    row = verify_pytest(task_for("mbpp"), output("pass"))
    assert row.composite is None and row.details_json["outcome"] == "infrastructure_error"


def test_cleanup_and_credential_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setenv("OASIS_TEST_SECRET", "sentinel")
    monkeypatch.setattr(docker_sandbox.shutil, "which", lambda _: "docker")
    image = "sha256:" + "a" * 64

    def run(args, **kwargs):
        assert set(kwargs["env"]) <= {"PATH", "SystemRoot"}
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=image.encode())

    def attach(args, env, payload, image_id):
        assert "OASIS_TEST_SECRET" not in env
        assert "sentinel" not in str(args)
        assert image_id == image
        return docker_sandbox.Result("timeout", "Exceeded deadline", image_id)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(docker_sandbox, "_attach", attach)
    row = verify_pytest(task_for("mbpp"), output("pass"))
    assert row.rubric_version == VERSION and row.composite is None
    assert row.details_json["outcome"] == "timeout"
    assert calls[-1][-3:-1] == ["rm", "-f"] and calls[-1][-1] == calls[1][calls[1].index("--name") + 1]
