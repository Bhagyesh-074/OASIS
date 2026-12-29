"""Container entry point. The host never imports this module to evaluate submissions."""

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

REQUEST = Path("/tmp/request.json")


class Results:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            self.calls.append(report.outcome)


def test_submission() -> None:
    request = json.loads(REQUEST.read_bytes())
    scope: dict[str, Any] = {"__name__": "submission"}
    # Only this disposable container executes the three modules in a shared namespace.
    for field in ("setup", "candidate", "tests"):
        exec(compile(request[field], f"<{field}>", "exec"), scope)  # noqa: S102
    if request["entry"]:
        scope["check"](scope[request["entry"]])


def main() -> int:
    if sys.platform != "linux" or not Path("/.dockerenv").exists() or os.getuid() != 65534:
        return 2
    proc_status = Path("/proc/self/status").read_text()
    if "NoNewPrivs:\t1" not in proc_status or "CapEff:\t0000000000000000" not in proc_status:
        return 2
    if set(os.listdir("/sys/class/net")) != {"lo"} or not os.statvfs("/").f_flag & os.ST_RDONLY:
        return 2
    REQUEST.write_bytes(sys.stdin.buffer.read(131073))
    results = Results()
    status = pytest.main(
        [__file__, "-q", "-s", "--tb=no", "-p", "no:cacheprovider", "--disable-warnings"],
        plugins=[results],
    )
    if status == pytest.ExitCode.OK and results.calls == ["passed"]:
        print("\nOASIS_RESULT passed", flush=True)
        return 0
    if status == pytest.ExitCode.TESTS_FAILED and results.calls == ["failed"]:
        print("\nOASIS_RESULT failed", flush=True)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
