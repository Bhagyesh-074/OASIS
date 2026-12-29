"""Run real code fixtures only in the explicitly provisioned Docker sandbox."""

import os
from pathlib import Path

import pytest

from oasis.bench.ingest import load_raw_from_fixture, transform_raw_to_task
from oasis.db.models import AgentOutputRecord, TaskRecord
from oasis.rtpm.l3_verifiers.pytest_verifier import verify_pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("OASIS_TEST_CODE_SANDBOX") != "1", reason="Requires the dedicated local sandbox image",
)
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "bench"


def run(source: str, text: str) -> str:
    raw = load_raw_from_fixture(FIXTURES / f"{source}_real_shape_sample.jsonl")[1]
    task = TaskRecord.model_validate({
        **transform_raw_to_task(raw, source=source, domain="code_generation"), "split": "eval",
    })
    output = AgentOutputRecord(
        output_id="out", run_id="run", agent_id="agent", step=1, content=text,
        content_sha="content", prompt_sha="prompt",
    )
    row = verify_pytest(task, output)
    assert row.details_json is not None
    details = row.details_json
    assert details["image_id"], details
    assert row.composite == {"passed": 1.0, "failed": 0.0}.get(details["outcome"])
    return str(details["outcome"])


@pytest.mark.parametrize(("source", "submission", "expected"), [
    ("mbpp", "def sort_matrix(M):\n    return sorted(M, key=sum)", "passed"),
    ("mbpp", "def sort_matrix(M):\n    return M", "failed"),
    ("humaneval", "    return a + b", "passed"),
    ("humaneval", "def add_numbers(a, b):\n    return a - b", "failed"),
    ("humaneval", "def add_numbers(a, b):\n    return a + b", "passed"),
    ("mbpp", "def sort_matrix(M):\n    return (", "failed"),
    ("mbpp", "import os\nos._exit(0)", "infrastructure_error"),
    ("mbpp", "while True:\n    pass", "timeout"),
    ("mbpp", "while True:\n    print('x' * 4096, flush=True)", "output_limit"),
])
def test_real_sandbox_outcomes(source: str, submission: str, expected: str) -> None:
    assert run(source, submission) == expected


def test_sandbox_has_no_host_credentials_or_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OASIS_TEST_SECRET", "sentinel")
    submission = '''
import os
from pathlib import Path
def sort_matrix(M):
    assert os.getuid() == 65534
    assert "OASIS_TEST_SECRET" not in os.environ
    assert "GITHUB_TOKEN" not in os.environ
    assert not Path("/var/run/docker.sock").exists()
    assert not Path("/github/workspace").exists()
    assert set(os.listdir("/sys/class/net")) == {"lo"}
    assert os.statvfs("/").f_flag & os.ST_RDONLY
    assert Path("/sys/fs/cgroup/memory.max").read_text().strip() == "268435456"
    assert Path("/sys/fs/cgroup/pids.max").read_text().strip() == "16"
    assert "CapEff:\\t0000000000000000" in Path("/proc/self/status").read_text()
    return sorted(M, key=sum)
'''
    assert run("mbpp", submission) == "passed"
