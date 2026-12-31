"""The training keeper restarts a dead or hung trainer from the run's own checkpoint."""

from __future__ import annotations

import sys

from ucnrl.train import keep


def test_it_resumes_from_the_runs_own_checkpoint_once_there_is_one(tmp_path) -> None:
    args, latest = ["--run-name", "a", "--resume", "old.pt", "--seed", "3"], tmp_path / "latest.pt"
    assert keep.command(args, latest)[4:] == args
    latest.touch()
    assert keep.command(args, latest)[4:] == ["--run-name", "a", "--seed", "3", "--resume", str(latest)]


def test_a_hung_trainer_is_killed_and_started_again_until_it_ends_well(tmp_path, monkeypatch) -> None:
    (tmp_path / "runs").mkdir()
    ckpt = tmp_path / "checkpoints" / "a"
    ckpt.mkdir(parents=True)
    starts = []

    def command(args, latest):
        starts.append(latest.exists())
        hang = f"import time; print('upd'); open(r'{latest}', 'w').close(); time.sleep(60)"
        return [sys.executable, "-u", "-c", hang if len(starts) == 1 else "print('done')"]

    monkeypatch.setattr(keep, "command", command)
    monkeypatch.setattr(keep, "STALL_S", 1.0)
    monkeypatch.setattr(keep.time, "sleep", lambda s, wait=keep.time.sleep: wait(min(s, 0.3)))
    assert keep.main(["--run-name", "a", "--out-dir", str(tmp_path)]) == 0
    log = (tmp_path / "runs" / "a.log").read_text()
    assert starts == [False, True] and "no progress, killed" in log and log.rstrip().endswith("done")


def test_it_gives_up_when_nothing_is_ever_saved(tmp_path, monkeypatch) -> None:
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(keep, "command", lambda args, latest: [sys.executable, "-c", "raise SystemExit(3)"])
    monkeypatch.setattr(keep.time, "sleep", lambda s, wait=keep.time.sleep: wait(min(s, 0.1)))
    assert keep.main(["--run-name", "a", "--out-dir", str(tmp_path)]) == 1
    assert (tmp_path / "runs" / "a.log").read_text().count("exit code 3") == 3
