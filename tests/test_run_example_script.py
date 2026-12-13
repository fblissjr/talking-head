"""Tests for the tracked `run.example.sh` launcher template."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_EXAMPLE = REPO_ROOT / "run.example.sh"


def _make_stub_venv(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "venv_bin"
    bin_dir.mkdir()
    log_file = tmp_path / "invocations.log"

    for name in (
        "talking-head",
        "talking-head-renderer",
        "talking-head-check",
        "talking-head-tune",
        "talking-head-bench",
        "talking-head-cleanup",
    ):
        script = bin_dir / name
        # `start` launches renderer + orchestrator under `wait -n` with an EXIT cleanup trap;
        # a brief pause after logging keeps the first instant-exiting stub from killing its sibling
        # before both have written to `log_file`.
        tail = "sleep 0.15\n" if name in ("talking-head", "talking-head-renderer") else ""
        script.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s:%s\\n" "{name}" "$*" >> "{log_file}"\n'
            f"{tail}"
        )
        script.chmod(0o755)

    # Stub python returning predictable endpoints from read_effective_endpoints
    py = bin_dir / "python"
    py.write_text('#!/usr/bin/env bash\necho "127.0.0.1 8765 127.0.0.1 8766"\n')
    py.chmod(0o755)
    return bin_dir, log_file


def test_run_example_syntax_and_help() -> None:
    assert RUN_EXAMPLE.is_file()
    assert os.access(RUN_EXAMPLE, os.X_OK)
    chk = subprocess.run(["bash", "-n", str(RUN_EXAMPLE)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    hlp = subprocess.run([str(RUN_EXAMPLE), "help"], capture_output=True, text=True)
    assert hlp.returncode == 0
    for token in ("start", "check", "tune", "bench", "cleanup", "mock", "--host", "--port"):
        assert token in hlp.stdout


def test_run_example_host_port_and_subcommand_forwarding(tmp_path: Path) -> None:
    bin_dir, log_file = _make_stub_venv(tmp_path)
    cfg = tmp_path / "custom.toml"
    cfg.write_text("[orchestrator]\nhost = '127.0.0.1'\nport = 8765\n")

    env = {**os.environ, "VENV_BIN": str(bin_dir)}

    # 1. start with --host and --port overrides
    r1 = subprocess.run(
        [str(RUN_EXAMPLE), "start", "--host", "0.0.0.0", "--port", "9999", "--config", str(cfg)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, r1.stderr
    assert "0.0.0.0:9999" in r1.stdout
    lines = log_file.read_text().splitlines()
    assert any(l.startswith("talking-head-renderer:") and f"--config {cfg}" in l for l in lines)
    assert any(
        l.startswith("talking-head:") and "--host 0.0.0.0" in l and "--port 9999" in l
        for l in lines
    )

    # 2. CLI --port= overrides env PORT while preserving env HOST
    log_file.write_text("")
    r2 = subprocess.run(
        [str(RUN_EXAMPLE), "start", "--port=9456", str(cfg)],
        env={**env, "HOST": "127.0.0.1", "PORT": "9123"},
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    lines2 = log_file.read_text().splitlines()
    assert any(
        l.startswith("talking-head:") and "--host 127.0.0.1" in l and "--port 9456" in l
        for l in lines2
    )

    # 3. mock forwards --host and --port
    log_file.write_text("")
    r3 = subprocess.run(
        [str(RUN_EXAMPLE), "mock", "--host=0.0.0.0", "--port", "8888"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0, r3.stderr
    assert "talking-head:--mock --host 0.0.0.0 --port 8888" in log_file.read_text()

    # 4. tune forwards extra flags cleanly
    log_file.write_text("")
    r4 = subprocess.run(
        [str(RUN_EXAMPLE), "tune", "--dry-run"],
        env={**env, "CONFIG": str(cfg)},
        capture_output=True,
        text=True,
    )
    assert r4.returncode == 0, r4.stderr
    assert f"talking-head-tune:--config {cfg} --dry-run" in log_file.read_text()

    # 5. unknown option on start exits 2
    r5 = subprocess.run(
        [str(RUN_EXAMPLE), "start", "--bogus-flag"],
        env={**env, "CONFIG": str(cfg)},
        capture_output=True,
        text=True,
    )
    assert r5.returncode == 2
