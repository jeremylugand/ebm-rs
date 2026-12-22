"""What a process can do to a model: fork after using every core, and run out
of space while saving. Not collected on Windows, which has neither fork nor
file size limits (see conftest.py)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

SETUP = """
import os, signal, sys, time
import numpy as np
from ebm_rs import Ebm, ExplainableBoostingRegressor
X = np.random.default_rng(0).normal(size=(200_000, 3))
fit = lambda: ExplainableBoostingRegressor(outer_bags=2, max_rounds=30, interactions=0).fit(
    X[:1000], X[:1000, 0]
)
model = fit().ebm_
"""


def run(code: str, *args: str) -> str:
    done = subprocess.run(  # noqa: S603 - our own code
        [sys.executable, "-W", "ignore", "-c", SETUP + code, *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.mark.parametrize("work", ["predict", "arrow", "fit"])
def test_a_forked_process_can_use_every_core(work: str) -> None:
    """Threads don't survive a fork: the child needs its own."""
    if work == "arrow":
        pytest.importorskip("pyarrow")
    out = run(
        """
import hashlib
def work():
    if sys.argv[1] == "fit":
        return hashlib.sha256(fit().to_json().encode()).hexdigest()
    data = X
    if sys.argv[1] == "arrow":
        import pyarrow as pa
        data = pa.table({name: X[:, j] for j, name in enumerate(model.feature_names)})
    return hashlib.sha256(model.predict(data).tobytes()).hexdigest()
want = work()
def child(depth):
    ok = work() == want and work() == want
    if depth:  # a child's own child
        ok = fork(depth - 1) and ok
    os._exit(0 if ok else 1)
def fork(depth):
    pid = os.fork()
    if pid == 0:
        child(depth)
    end = time.monotonic() + 30
    while time.monotonic() < end:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status == 0
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return False
print(fork(1), work() == want)
""",
        work,
    )
    assert out.split() == ["True", "True"]


def test_a_failed_save_keeps_the_old_file(tmp_path: Path) -> None:
    out = run(
        """
import resource
path = sys.argv[1]
model.save(path)
before = open(path, "rb").read()
resource.setrlimit(resource.RLIMIT_FSIZE, (len(before) // 2, resource.RLIM_INFINITY))
try:
    model.save(path)
except OSError as e:
    print(type(e).__name__)
print(open(path, "rb").read() == before, os.listdir(os.path.dirname(path)))
""",
        str(tmp_path / "model.json"),
    )
    assert out.splitlines() == ["OSError", "True ['model.json']"]
