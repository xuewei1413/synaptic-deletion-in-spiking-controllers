"""Supplemental legacy-edge audit and scheduler; frozen numerical sources unchanged."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import traceback
import unittest
import numpy as np
from .robustness_rc1_run import (ROOT, PROJECT, NETWORKS, read, sha, unit, sealed,
    receipt, check_ref, verify, gate, pin_unit, run_lock, write_json, now, status)
from .e5d_new_parents.storage import arrays


def edge_signature(edges):
    e = np.asarray(edges, np.int64).reshape((-1, 2))
    e = e[np.lexsort((e[:, 1], e[:, 0]))]
    if len(np.unique(e, axis=0)) != len(e):
        raise ValueError("Duplicate edge within a deletion set")
    return hashlib.sha256(e.tobytes()).hexdigest()


def no_collision(known, seed, edges):
    sig = edge_signature(edges)
    if sig in known[seed]:
        raise ValueError("Existing deletion set reused; stop without replacement")
    known[seed].add(sig)
    return sig


def freeze_guard(root):
    u = unit(root / "supplemental_guard_freeze")
    if u:
        for name, h in read(u / "record.json")["pinned"].items():
            if sha(Path(name)) != h:
                raise ValueError("Supplemental audit source/input changed: " + name)
        return u
    verify(root)
    from . import test_robustness_rc1_guard
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(test_robustness_rc1_guard))
    if not result.wasSuccessful():
        raise RuntimeError("Supplemental pure audit checks failed")
    known = {s: set() for s in NETWORKS}
    pins = {str(Path(__file__)): sha(Path(__file__)),
            str(Path(test_robustness_rc1_guard.__file__)): sha(Path(test_robustness_rc1_guard.__file__))}
    records = list(root.parent.glob("*/structures/*/attempt_*/record.json"))
    records += list(root.parent.glob("*/inputs/*/attempt_*/input.json"))
    used = []
    for path in sorted(records):
        if path.is_relative_to(root):
            continue
        meta = read(path)
        seed = meta.get("network_seed")
        if seed not in known:
            continue
        u = path.parent
        pin_unit(u, pins)
        d = arrays(u)
        if "w0" not in d or "wd" not in d:
            raise ValueError("Legacy structure missing saved original/deleted matrices")
        edges = np.argwhere(d["w0"] != d["wd"])
        if not len(edges) or np.any(d["wd"][tuple(edges.T)] != 0):
            raise ValueError("Expected a nonempty saved deletion structure")
        if meta.get("wd_sha256") != hashlib.sha256(d["wd"].tobytes()).hexdigest():
            raise ValueError("Legacy deleted matrix digest mismatch")
        known[seed].add(edge_signature(edges))
        used.append(dict(metadata=str(path), network_seed=seed, edges=len(edges)))
    if not all(known.values()):
        raise ValueError("Legacy structures must be covered for every mother")
    return sealed(root / "supplemental_guard_freeze", dict(
        reason="Original registry missed sibling graph/flat input references; independent saved-matrix audit",
        numerical_sources_changed=False, sampling_or_model_calls=0, pure_tests=result.testsRun,
        pinned=pins, legacy_records=used, known_edges={str(s): sorted(v) for s, v in known.items()},
        original_criteria=receipt(unit(root / "criteria_freeze"), root)))


def audit_block(root, block):
    verify(root)
    gu = freeze_guard(root)
    previous = unit(root / ("supplemental_edge_gate_" + block))
    if previous:
        for ref in read(previous / "record.json")["structures"].values():
            check_ref(root, ref)
        return previous
    gate(root, "structure_gate_" + block)
    known = {int(s): set(v) for s, v in read(gu / "record.json")["known_edges"].items()}
    if block == "B":
        au = audit_block(root, "A")
        for s, signatures in read(au / "record.json")["new_edges"].items():
            known[int(s)].update(signatures)
    new = {s: [] for s in NETWORKS}
    refs = gate(root, "structure_gate_" + block)["records"]
    for ref in refs.values():
        u = check_ref(root, ref)
        seed = read(u / "record.json")["network_seed"]
        data = arrays(u)
        for dose in range(1, 5):
            new[seed].append(no_collision(known, seed, data[f"selected_d{dose}"]))
    assert len(refs) == 512 and all(len(v) == 256 for v in new.values())
    return sealed(root / ("supplemental_edge_gate_" + block), dict(
        passed=True, block=block, full_sets_checked=2048, legacy_matrix_records=len(read(gu / "record.json")["legacy_records"]),
        new_edges={str(s): v for s, v in new.items()}, structures=refs,
        source_guard=receipt(gu, root), no_resampling=True, new_model_calls=0, new_environment_steps=0))


def drive(root):
    verify(root)
    gate(root, "resume_checkpoint")
    audit_block(root, "A")
    with run_lock(root / "driver_lock"):
        write_json(root / "driver.json", dict(stage="running", pid=__import__("os").getpid(),
            started_utc=now(), entry="robustness_rc1_guard", supplemental_edge_gates=True))
        try:
            while not unit(root / "truth_gate"):
                if not unit(root / "prediction_gate"):
                    command = ["forecasts", "--limit", "4"]
                elif not unit(root / "structure_gate_B"):
                    command = ["draw-B"]
                else:
                    audit_block(root, "B")
                    command = ["truth", "--limit", "4"]
                proc = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.robustness_rc1_run",
                    *command, "--root", str(root)], cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if proc.returncode:
                    raise RuntimeError("RC1 worker exit code " + str(proc.returncode))
                if command == ["draw-B"] and not unit(root / "structure_gate_B"):
                    raise RuntimeError("Incomplete B structure draw; preserve records for recovery audit")
            audit_block(root, "A")
            audit_block(root, "B")
            proc = subprocess.run([sys.executable, "-m", "snn_mechanism_study.experiments.robustness_rc1_review",
                "--root", str(root)], cwd=PROJECT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode:
                raise RuntimeError("RC1 reviewer exit code " + str(proc.returncode))
            write_json(root / "driver.json", dict(stage="completed", pid=__import__("os").getpid(),
                ended_utc=now(), entry="robustness_rc1_guard", supplemental_edge_gates=True))
        except Exception:
            write_json(root / "driver_failure.json", dict(time=now(), traceback=traceback.format_exc()))
            status(root, "stopped_preserving_records")
            raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("audit", "drive"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--block", choices=("A", "B"), default="A")
    args = ap.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(ROOT.parent.resolve()):
        raise ValueError("Invalid root")
    if args.command == "audit":
        with run_lock(root):
            u = audit_block(root, args.block)
            print("Legacy edge audit passed", args.block, sha(u / "completion.json"))
    else:
        drive(root)
