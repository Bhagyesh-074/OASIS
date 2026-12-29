"""Disposable, local-only Docker execution for the code verifier."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass
from typing import Literal

IMAGE = "oasis-code-verifier:1"
WALL_SECONDS = 8
OUTPUT_BYTES = 16384
MEMORY_BYTES = 256 * 1024 * 1024
Outcome = Literal["passed", "failed", "timeout", "output_limit", "infrastructure_error", "invalid_input"]


@dataclass(frozen=True)
class Result:
    outcome: Outcome
    reason: str
    image_id: str | None = None
    output_bytes: int = 0


def _create_command(docker: list[str], name: str, image_id: str) -> list[str]:
    return [
        *docker, "create", "--name", name, "--interactive", "--pull=never",
        "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--ipc=none", "--pids-limit=16",
        "--cpus=1", f"--memory={MEMORY_BYTES}", f"--memory-swap={MEMORY_BYTES}",
        "--ulimit=core=0", "--ulimit=nofile=64:64", "--ulimit=fsize=1048576:1048576",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--log-driver=none", image_id,
    ]


def _classify(code: int, output: bytes, image_id: str) -> Result:
    # An exit code alone cannot prove that pytest actually ran the test.
    last = output.rstrip().splitlines()[-1:]
    if code == 0 and last == [b"OASIS_RESULT passed"]:
        return Result("passed", "The complete pytest check passed", image_id, len(output))
    if code == 1 and last == [b"OASIS_RESULT failed"]:
        return Result("failed", "The submitted program failed the pytest check", image_id, len(output))
    return Result("infrastructure_error", "No valid pytest completion report", image_id, len(output))


def _attach(command: list[str], env: dict[str, str], payload: bytes, image_id: str) -> Result:
    """Bound both pipes even when the program writes continuously or never reads stdin."""
    output = bytearray()
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as process:
        stdin, stdout = process.stdin, process.stdout
        assert stdin is not None and stdout is not None

        def send() -> None:
            try:
                with stdin:
                    stdin.write(payload)
            except OSError:
                pass

        def receive() -> None:
            try:
                while len(output) <= OUTPUT_BYTES:
                    data = os.read(stdout.fileno(), min(4096, OUTPUT_BYTES + 1 - len(output)))
                    if not data:
                        break
                    output.extend(data)
                if len(output) > OUTPUT_BYTES:
                    process.kill()
            except OSError:
                process.kill()

        writer = threading.Thread(target=send, daemon=True)
        reader = threading.Thread(target=receive, daemon=True)
        writer.start()
        reader.start()
        try:
            process.wait(timeout=WALL_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            return Result("timeout", "The container exceeded its wall-time limit", image_id, len(output))
        finally:
            process.wait()
            writer.join()
            reader.join()
        if len(output) > OUTPUT_BYTES:
            return Result("output_limit", "The container exceeded its output limit", image_id, len(output))
        return _classify(process.returncode, bytes(output), image_id)


def execute(payload: bytes) -> Result:
    """Use a fresh Docker client configuration and never mount host paths or pass credentials."""
    binary = shutil.which("docker")
    if not binary:
        return Result("infrastructure_error", "Docker is unavailable")
    name = "oasis-verify-" + uuid.uuid4().hex
    env = {key: os.environ[key] for key in ("PATH", "SystemRoot") if key in os.environ}
    try:
        with tempfile.TemporaryDirectory(prefix="oasis-docker-") as config:
            docker = [binary, "--config", config]
            inspect = subprocess.run(
                [*docker, "image", "inspect", "--format={{.Id}}", IMAGE],
                env=env, capture_output=True, timeout=5, check=True,
            )
            image_id = inspect.stdout.decode("ascii").strip()
            if not image_id.startswith("sha256:") or len(image_id) != 71:
                return Result("infrastructure_error", "Invalid local sandbox image identity")
            try:
                subprocess.run(
                    _create_command(docker, name, image_id), env=env, capture_output=True,
                    timeout=10, check=True,
                )
                return _attach([*docker, "start", "-ai", name], env, payload, image_id)
            finally:
                subprocess.run(
                    [*docker, "rm", "-f", name], env=env, capture_output=True, timeout=10, check=True,
                )
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return Result("infrastructure_error", "Sandbox image, Docker runtime or container cleanup unavailable")
