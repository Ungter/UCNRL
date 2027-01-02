"""Keeps a training run going: python -m ucnrl.train.keep --run-name NAME [ppo.py's other options]

Starts ucnrl.train.ppo with the same options and its output in runs/NAME.log. Twice a recorded GPU step never came back (v30_lure
and v34_reflex, 2026-12-23: 100 % load, no progress), so when the log stands still for STALL_S the trainer is killed and goes on
from the run's own latest.pt, as it does after a crash. It gives up after three starts in a row that saved nothing.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from ucnrl.paths import ROOT

STALL_S = 420.0  # ten updates and a test take about two minutes, four on a busy machine


def command(args: list, latest: Path) -> list:
    """ppo.py's command line: from the run's own checkpoint once there is one, otherwise as given."""
    out = [sys.executable, "-u", "-m", "ucnrl.train.ppo", *args]
    if latest.exists():
        if "--resume" in out:
            k = out.index("--resume")
            del out[k:k + 2]
        out += ["--resume", str(latest)]
    return out


def stop(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":  # the venv's python.exe is a launcher: the trainer is its child
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.wait(timeout=60)


def size(path: Path) -> int:
    with path.open("rb") as f:  # stat() of a file another process writes can lag behind on Windows
        return f.seek(0, 2)


def main(args: list) -> int:
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d  # noqa: E731
    root, name = Path(opt("--out-dir", ROOT)), opt("--run-name", "")
    if not name:
        raise SystemExit("--run-name is needed")
    log, latest = root / "runs" / f"{name}.log", root / "checkpoints" / name / "latest.pt"
    saved = lambda: latest.stat().st_mtime if latest.exists() else 0.0  # noqa: E731
    fruitless = 0
    while fruitless < 3:
        before, stalled, seen, since = saved(), False, -1, time.monotonic()
        with log.open("a", encoding="utf-8") as f:
            f.write(f"[KEEP] {time.strftime('%Y-%m-%d %H:%M:%S')} start\n")
            f.flush()
            proc = subprocess.Popen(command(args, latest), stdout=f, stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    before_nap = time.monotonic()
                    time.sleep(5.0)
                    if size(log) != seen or time.monotonic() - before_nap > 60.0:  # (both were suspended for a while: the trainer gets its time again)
                        seen, since = size(log), time.monotonic()
                    elif time.monotonic() - since > STALL_S:
                        stalled = True
                        stop(proc)
            except BaseException:
                stop(proc)
                raise
            if proc.returncode == 0:
                return 0
            f.write(f"[KEEP] {time.strftime('%Y-%m-%d %H:%M:%S')} {'no progress, killed' if stalled else f'exit code {proc.returncode}'}\n")
        fruitless = fruitless + 1 if saved() == before else 0
        time.sleep(15.0)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
