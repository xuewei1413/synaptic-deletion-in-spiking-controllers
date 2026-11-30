"""Run bounded batches and resume complete units; no automatic budget expansion."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from .storage import PROJECT, read, write_json, complete, verify, now, space


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    session = uuid4().hex
    with run_lock(guard):
        verify(root)
        def stage(name, limit=None):
            space(root)
            command = [sys.executable, "-m", "snn_mechanism_study.experiments.e6_state_restoration.run", name, "--root", str(root)]
            if limit is not None:
                command += ["--limit", str(limit)]
            write_json(root / "driver_state.json", {"status": "running", "stage": name, "pid": os.getpid(),
                "session": session, "updated_utc": now()})
            subprocess.run(command, cwd=PROJECT, check=True, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if complete(root / "checkpoint") is None:
                count = len(list((root / "trajectories").glob("*/attempt_*/completion.json")))
                if count < 2:
                    stage("run", 2 - count)
                stage("checkpoint")
            while len(list((root / "trajectories").glob("*/attempt_*/completion.json"))) < 120:
                stage("run", 8)
            while complete(root / "scores") is None:
                stage("score", 8)
            while complete(root / "delivery") is None:
                stage("review", 8)
            stage("verify")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(), "session": session, "finished_utc": now()})
        except Exception as exc:
            write_json(root / ("driver_failure_" + session + ".json"), {"error": repr(exc), "created_utc": now()})
            write_json(root / "driver_state.json", {"status": "stopped_on_error", "pid": os.getpid(), "session": session, "updated_utc": now()})
            raise


if __name__ == "__main__":
    main()
