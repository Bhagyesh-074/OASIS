# Step 03 reproducible baselines

The two Windows runs used separate disposable copies. The recovered workspace is based on `c11735d` with local changes. The upstream baseline is `94b99d9`. The combined candidate will be measured in step 04. This report records the state before integration.

## Reproduction

Use a fresh copy of each tree and its own `uv.lock`. Keep the original workspace and recovery copy outside the test directories. Run the following commands from each disposable root. The environment must have Python 3.11, uv, and the locked package cache. The commands use the source tree directly.

```powershell
uv sync --frozen --offline --no-python-downloads --python 3.11 --no-install-project
$env:PYTHONPATH = "$PWD\..\guard;$PWD\src"
$env:OASIS_NETWORK_LOG = "$PWD\..\network.log"
$env:PYTEST_ADDOPTS = "-o cache_dir=$PWD\..\pytest-cache"
$env:MYPY_CACHE_DIR = "$PWD\..\mypy-cache"
$env:RUFF_CACHE_DIR = "$PWD\..\ruff-cache"
$env:PYTHONHASHSEED = "0"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:LITELLM_LOCAL_MODEL_COST_MAP = "True"
$env:CUSTOM_TIKTOKEN_CACHE_DIR = "$PWD\..\tokens"
$env:OASIS_DB_PATH = "$PWD\..\test.db"
$env:OASIS_CACHE_DIR = "$PWD\..\cache"
.venv\Scripts\python.exe -m pytest --collect-only -q tests/
.venv\Scripts\python.exe -m pytest -q -rs tests/ --basetemp "$PWD\..\pytest-temp"
.venv\Scripts\python.exe -m ruff check src/ tests/
.venv\Scripts\python.exe -m mypy --strict src/
```

Use a different parent directory for each run. The baseline also used a temporary Python audit hook via `sitecustomize.py` on `PYTHONPATH`. It blocked DNS lookups, socket connections and datagram sends, allowing only the Windows internal loopback pair used by Python's `_fallback_socketpair`. The test processes ran with provider credentials removed. The opt-in download test was skipped.

Use the following guard in the temporary parent directory at `guard/sitecustomize.py`.

```python
import os
import sys

def deny_network(event, args):
    if event not in {"socket.connect", "socket.getaddrinfo", "socket.sendto",
                     "socket.gethostbyname", "socket.gethostbyaddr"}:
        return
    if (event == "socket.connect" and args[1][0] in ("127.0.0.1", "::1")
            and sys._getframe(1).f_code.co_name == "_fallback_socketpair"):
        return
    with open(os.environ["OASIS_NETWORK_LOG"], "a", encoding="utf-8") as log:
        log.write(event + "\n")
    raise RuntimeError("Offline baseline blocks network access")

sys.addaudithook(deny_network)
```

### Windows tokenizer setup

LiteLLM 1.98.0 attempted a DNS lookup while importing `cl100k_base`. Its bundled tokenizer bytes had CRLF line endings. The equivalent LF bytes matched the expected SHA-256 values in `tiktoken_ext/openai_public.py`. Prepare the cache before collection. Use the cached files from the development environment's `litellm/litellm_core_utils/tokenizers` directory. The fresh environment contained `cl100k_base`. The existing development cache supplied both files. The filename for each encoding is the SHA-1 of its URL in `tiktoken_ext/openai_public.py`. Preserve the filename, convert CRLF to LF and check the resulting bytes against the table. The test runs used cached assets. The two required filenames are `9b5ad71b2ce5302211f9c61530b329a4922fc6a4` for cl100k_base and `fb374d419588a4632f3f557e76b4b70aebbca790` for o200k_base.

| Encoding | SHA-256 |
|---|---|
| cl100k_base | 223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7 |
| o200k_base | 446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d |

The first collections overlapped package installation and hit incomplete Torch imports. The first local test run also blocked eight asyncio setups because the guard rejected internal socket pairs. The results below use the completed environments, verified cache and corrected guard. Step 12 should make the offline setup reproducible in CI.

## Environment

Python 3.11.15 on Windows x64, uv 0.12.0, pytest 9.1.1, Ruff 0.16.4, mypy 2.3.1, spaCy 3.8.16, Torch 2.13.0 and sentence-transformers 6.0.0. Each environment had 117 installed distributions checked against its lockfile. MiniLM weights and tokenizer were readable. The spaCy `en_core_web_sm` package was absent. The heuristic tests require both models.

| Input | SHA-256 |
|---|---|
| Local uv.lock | 32f998bedc7bec8da837d6fab1d570d0b848488ab2d7fc291101d6c67d2621eb |
| Main uv.lock | 60d7696deb562e81eda97e5f46ddc56efa1c9189510ae685e28147d665f0a578 |
| Main frontend/package-lock.json | e8cb0238de0391ff58666e7386d6247ccacf38cd7c0beb118d2c70e074f8eff4 |

The recovered frontend contains only its README. On main, `npm ci` installed 281 packages. With Node 24.18.0 and npm 11.6.0, `npm test` passed four tests across two files. `npm run build` completed TypeScript and Vite production builds. GitHub CI uses Node 20. The frontend has no separate lint script.

## Python checks

| Check | Recovered workspace | Main |
|---|---:|---:|
| Collected | 626 | 418 |
| Passed | 606 | 396 |
| Skipped | 20 | 20 |
| Failed assertions | 0 | 1 |
| Setup errors | 0 | 1 |
| Warnings | 8 | 2 |
| Ruff | Passed | Passed |
| Strict mypy | 6 errors in 4 files | 14 errors in 9 files |
| Source files checked by mypy | 75 | 62 |
| Blocked network events in final runs | 0 | 0 |

Both suites skipped 19 heuristic cases in `tests/unit/tce/test_heuristic.py` and the opt-in real download at `tests/unit/bench/test_ingest.py:479`. The recovered tree emitted eight legacy decision-log deprecations from `tests/unit/tce/test_log.py` and `src/oasis/tce/_log.py`. Main emitted a Starlette TestClient deprecation and an unraisable event-loop cleanup warning after the replay setup error.

### Main failures and follow-up

- `tests/integration/eval/test_runner.py:272` expected two simultaneous calls and observed one. The focused rerun reproduced the failure. The runner schedules calls through `asyncio.to_thread` and limits workers with a semaphore. A diagnostic with the same two tasks and a 50 ms FakeLLM delay showed second-call starts at 95.79, 72.66 and 122.16 ms after the first. With a 500 ms delay the calls overlapped in both trials. Step 45 should use explicit worker coordination to test overlap and verify the upper bound separately.
- `tests/invariant/eval/test_replay_purity.py:26` patched every socket connection before Windows created the asyncio loop. The setup failed on the internal loopback pair. Running the two affected tests with `-o asyncio_default_test_loop_scope=session` allowed the replay test to pass under the external network guard. Step 48 should construct the loop before applying the fixture and preserve the outbound network check.
- Step 12 should address the strict mypy findings and missing model asset. Step 08 covers the legacy decision-log warnings. The local baseline can be used to distinguish new integration failures from these existing issues.

### Strict typing locations

Paths are relative to `src/oasis/`. The configured CI check `python -m mypy src/oasis` passed on main with 62 files. The stricter command above exposes the following additional errors.

| File | Recovered lines | Main lines | Finding |
|---|---|---|---|
| adapters/autogen_adapter.py | 140 | 140 | Any returned as str |
| gateway/litellm_hooks.py | 53, 65 | 52, 64 | Untyped dict and Any returned as str |
| bench/ingest.py | 320, 619 | 320, 619 | Unused ignores |
| tce/heuristic.py | 19 | 16, 19, 20 | Unused ignores |
| tce/config.py | - | 15 | Unused ignore |
| bench/config.py | - | 11 | Unused ignore |
| eval/oracle_sweep.py | - | 25 | Unused ignore |
| eval/runner.py | - | 149 | Any returned as a dictionary |
| api/app.py | - | 58, 75 | Any returned as Response |

## Input integrity

The original checkout's 70 modified and untracked paths matched the recovery inventory. The copied inputs matched their source hashes after testing. The upstream test copy generated `data/tasks.jsonl` within its disposable directory. The original task data retained its SHA-256 digest. The integration review identifies the changes to port for step 04.
