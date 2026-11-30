"""Atomic run records and strict local artifact integrity checks."""

import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from .simulator import Result


PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT / "snn_mechanism_study"


@contextmanager
def run_lock(directory):
    """OS lock releases on process exit, including interruption or a restart."""
    with (Path(directory) / "execution.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("This run is already executing in another process") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_result(path, result):
    data = {name: getattr(result, name) for name in (
        "final_v", "final_spikes", "window_counts", "window_actions", "window_final_v")}
    if result.trace is not None:
        data.update({"trace_" + key: value for key, value in result.trace.items()})
    np.savez_compressed(path, **data)


def load_result(path):
    with np.load(path, allow_pickle=False) as arrays:
        trace = {k[6:]: arrays[k].copy() for k in arrays.files if k.startswith("trace_")}
        return Result(*(arrays[k].copy() for k in (
            "final_v", "final_spikes", "window_counts", "window_actions", "window_final_v")),
            trace or None)


def inside(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Artifact path leaves its run directory")
    return candidate


def verify_completion(root, entry):
    folder = inside(root, entry["path"])
    completion = folder / "completion.json"
    if sha256(completion) != entry["completion_sha256"]:
        raise ValueError("Completion record changed: " + str(folder))
    data = read_json(completion)
    for relative, digest in data["artifact_sha256"].items():
        file = inside(folder, relative)
        if sha256(file) != digest:
            raise ValueError("Artifact changed: " + str(file))
    return folder, data


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple))
                             else v for k, v in row.items()})
