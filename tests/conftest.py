"""Keep default tests offline and isolate application data from the developer workspace."""

import os
import sys
from pathlib import Path

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--require-models", action="store_true", help="Fail if a pinned NLP model is unavailable")


_network_attempts: list[str] = []


def _block_network(event: str, args: tuple[object, ...]) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.gethostbyname", "socket.gethostbyaddr"}:
        # Windows implements asyncio's internal socket pair over loopback.
        if (
            event == "socket.connect" and sys._getframe(1).f_code.co_name == "_fallback_socketpair"
            and isinstance(args[1], tuple) and args[1][0] in {"127.0.0.1", "::1"}
        ):
            return
        _network_attempts.append(event)
        raise RuntimeError(f"Offline tests blocked {event}")


def pytest_sessionfinish(session: pytest.Session) -> None:
    # A dependency may catch a network failure and silently use a fallback.
    if _network_attempts:
        print("Blocked network attempts", _network_attempts)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("-m") != "real_download":
        sys.addaudithook(_block_network)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"


@pytest.fixture(autouse=True)
def isolate_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OASIS_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("OASIS_CACHE_DIR", str(tmp_path / "cache"))
