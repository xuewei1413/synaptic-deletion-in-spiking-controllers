"""One bounded, resumable background pipeline for E6.2."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
from snn_mechanism_study.experiments.e0_m1.full_io import run_lock
from .storage import PROJECT, STUDY, complete, count, read, now, write_json, verify_run, space


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside study workspace")
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    with run_lock(guard):
        verify_run(root)
        session = uuid4().hex
        def stage(name, limit=None, kind=None):
            space(root)
            command = [sys.executable, "-m", "snn_mechanism_study.experiments.e6_new_networks.run", name, "--root", str(root)]
            if limit is not None:
                command += ["--limit", str(limit)]
            if kind:
                command += ["--kind", kind]
            write_json(root / "driver_state.json", {"status": "running", "stage": name, "pid": os.getpid(),
                "session": session, "command": command, "updated_utc": now()})
            subprocess.run(command, cwd=PROJECT, check=True)
        try:
            generations = len(list((root / "training").glob("*/generations/*/attempt_*/completion.json")))
            if generations < 1:
                stage("train", 1)
            if complete(root / "checkpoints/training") is None:
                stage("checkpoint", kind="training")
            while complete(root / "training_gate") is None:
                stage("train", 8)
            gate = read(complete(root / "training_gate") / "gate.json")
            if gate["status"] != "eligible_networks_frozen":
                write_json(root / "driver_state.json", {"status": "insufficient_eligible_networks", "pid": os.getpid(),
                    "accepted": len(gate["networks"]), "attempts": gate["attempts_completed"], "finished_utc": now()})
                return
            stage("inventory")
            while complete(root / "anchor_gate") is None:
                stage("originals", 4)
            if count(root, "predictions") < 6:
                stage("predict", 6 - count(root, "predictions"))
            if complete(root / "checkpoints/predictions") is None:
                stage("checkpoint", kind="predictions")
            while complete(root / "prediction_gate") is None:
                stage("predict", 48)
            if count(root, "truth") < 4:
                stage("truth", 4 - count(root, "truth"))
            if complete(root / "checkpoints/truth") is None:
                stage("checkpoint", kind="truth")
            while complete(root / "truth_gate") is None:
                stage("truth", 16)
            while complete(root / "scores") is None:
                stage("score", 8)
            while complete(root / "delivery") is None:
                stage("review", 16)
            stage("verify")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(),
                "session": session, "finished_utc": now()})
        except Exception as exc:
            write_json(root / ("driver_failure_" + session + ".json"), {"status": "stopped_on_error", "pid": os.getpid(),
                "session": session, "error": repr(exc), "created_utc": now()})
            raise


if __name__ == "__main__":
    main()
