"""Start, inspect, pause and resume the approved E1 pilot."""

import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path
import subprocess
import sys
import json
from uuid import uuid4
from .common import create_run, verify_run, PROJECT, read_json, write_json, run_lock, now
from .campaign import worker, request_pause
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_identity, process_matches


def status(root):
    value = read_json(root / "progress.json")
    processes = [read_json(p).get("process") for p in sorted((root / "launches").glob("*.json"), reverse=True)] + [value.get("process")]
    live = next((p for p in processes if process_matches(p)), None)
    effective = "interrupted" if value["status"] == "running" and live is None else value["status"]
    return {**value, "worker_alive": live is not None, "effective_status": effective, "run_directory": str(root)}


def launch(root):
    with run_lock(root / "launch_guard"):
        verify_run(root)
        current = status(root)
        if current["worker_alive"]:
            raise RuntimeError("A pilot worker is already alive")
        if current["status"] in ("completed", "development_completed", "insufficient_eligible_networks"):
            raise RuntimeError("Pilot already finished; no additional network will be started")
        with run_lock(root): pass
        token = uuid4().hex
        stdout, stderr = root / "logs" / (token + "_stdout.log"), root / "logs" / (token + "_stderr.log")
        args = [sys.executable, "-B", "-u", "-m", "snn_mechanism_study.experiments.e1_m1.run_pilot", "worker", str(root)]
        kwargs = {"cwd": PROJECT, "stdin": subprocess.DEVNULL, "close_fds": True}
        if os.name == "nt":
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = 0
            kwargs.update(startupinfo=startup, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            kwargs["start_new_session"] = True
        with stdout.open("ab") as out, stderr.open("ab") as err:
            child = subprocess.Popen(args, stdout=out, stderr=err, **kwargs)
        value = {"at_utc": now(), "process": process_identity(child.pid), "command": args,
                 "stdout": stdout.relative_to(root).as_posix(), "stderr": stderr.relative_to(root).as_posix(), "detached": True, "automatic_login_task": False}
        write_json(root / "launches" / (token + ".json"), value)
        return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--development", action="store_true")
    start.add_argument("--pause-after-generation", type=int)
    for name in ("worker", "resume", "status", "pause"):
        command = sub.add_parser(name)
        command.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "start":
        if args.pause_after_generation is not None and not args.development:
            parser.error("A numeric pause threshold is a development acceptance option")
        root = create_run(args.development)
        if args.pause_after_generation is not None:
            request_pause(root, args.pause_after_generation)
        value = {"run_directory": str(root), "launch": launch(root)}
    else:
        root = args.directory.resolve()
        if args.command == "worker": return worker(root)
        if args.command == "resume": value = {"run_directory": str(root), "launch": launch(root)}
        elif args.command == "pause":
            request_pause(root)
            value = {"pause_requested": True}
        else: value = status(root)
    print(json.dumps(value, ensure_ascii=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
