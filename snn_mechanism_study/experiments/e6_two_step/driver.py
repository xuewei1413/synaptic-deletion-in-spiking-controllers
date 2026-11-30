"""Bounded four-item batches; each subprocess resumes only incomplete items."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from ..e0_m1.full_io import run_lock
from .storage import PROJECT, complete, read, write_json, verify, now, space


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    with run_lock(guard):
        verify(root)
        def stage(name, limit=None):
            space(root)
            command = [sys.executable, "-m", "snn_mechanism_study.experiments.e6_two_step.run", name, "--root", str(root)]
            if limit is not None:
                command += ["--limit", str(limit)]
            write_json(root / "driver_state.json", {"status": "running", "stage": name, "pid": os.getpid(), "updated_utc": now()})
            subprocess.run(command, cwd=PROJECT, check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if complete(root / "checkpoint") is None:
                done = len(list((root / "trajectories").glob("*/attempt_*/completion.json")))
                if done < 2:
                    stage("run", 2 - done)
                stage("checkpoint")
            while len(list((root / "trajectories").glob("*/attempt_*/completion.json"))) < 56:
                stage("run", 4)
            stage("score")
            while complete(root / "delivery") is None:
                stage("review", 4)
            stage("verify")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(), "finished_utc": now()})
        except Exception as exc:
            write_json(root / "driver_failure.json", {"error": repr(exc), "created_utc": now()})
            write_json(root / "driver_state.json", {"status": "stopped_on_error", "pid": os.getpid(), "updated_utc": now()})
            raise


if __name__ == "__main__":
    main()
