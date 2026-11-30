"""E6.5 inventory and immutable complete units, reusing frozen input loaders."""

from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from ..e6_two_step.storage import (PROJECT, STUDY, SOURCE, ORIGINAL, read, sha, write_json,
    complete, save_unit, verify_unit, arrays, load, truth, now, space)
from ..e6_new_parent_error_audit import Archive

PREVIOUS = STUDY / "results/E6_4_M1_two_step_20261028T070931_76ec2b"
PROTOCOL = STUDY / "protocols/E6_5_M1_long_memory_v1_20261028.md"
TOKEN = uuid4().hex


def progress(root, status, **extra):
    write_json(root / "progress.json", {"status": status,
        "trajectories_complete": len(list((root / "trajectories").glob("*/attempt_*/completion.json"))),
        "trajectories_planned": 64, "updated_utc": now(), **extra})


def prepare(tests):
    if list((STUDY / "results").glob("E6_5_M1_long_memory_*/plan.json")):
        raise AssertionError("Resume the existing E6.5 inventory")
    a = Archive(PREVIOUS)
    d = a.unit("delivery")
    a.pin(d / "completion.json", "cb814737ace7f32861790e6e2f84d3cdc86efa8f01270110bbf8b067fedc3b9a")
    assert read(d / "verification.json")["passed"]
    for name in ("plan.json", "manifest.json", "normalization/encoder.json"):
        a.pin(PREVIOUS / name)
    a.unit("scores")
    a.unit("startup")
    root = STUDY / "results" / ("E6_5_M1_long_memory_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    (root / "normalization").mkdir()
    shutil.copy2(PREVIOUS / "normalization/encoder.json", root / "normalization/encoder.json")
    old = read(PREVIOUS / "plan.json")
    plan = {"schema": "E6.5-M1-long-memory-v1", "primary": "memory_rebuild", "authorized_trajectories": 64,
        "conditions": old["conditions"], "trajectories": [], "new_training": 0, "new_truth": 0,
        "scientific_role": "seen_error_cases_development", "created_utc": now()}
    for case in plan["conditions"]:
        for variant in ("long20", "memory_rank", "memory_rebuild", "long36"):
            for mode in ("fixed_input", "closed_loop"):
                plan["trajectories"].append({"id": case["label"] + "__" + variant + "__" + mode,
                    "label": case["label"], "variant": variant, "mode": mode})
    assert len(plan["trajectories"]) == 64
    previous_manifest = read(PREVIOUS / "manifest.json")
    for name, expected in previous_manifest["historical_files"].items():
        a.pin(Path(name), expected)
    paths = []
    for name, expected in previous_manifest["source_sha256"].items():
        path = PROJECT / name
        assert sha(path) == expected
        paths.append(path)
    paths += list(Path(__file__).parent.glob("*.py")) + [PROTOCOL, STUDY / "docs/plans/2026-10-28-long-memory-design.md"]
    hashes = {}
    for path in sorted(set(paths)):
        rel = path.relative_to(PROJECT).as_posix()
        hashes[rel] = sha(path)
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    a.verify()
    write_json(root / "plan.json", plan)
    write_json(root / "manifest.json", {"source_sha256": hashes, "plan_sha256": sha(root / "plan.json"),
        "historical_files": a.files, "encoder_sha256": sha(root / "normalization/encoder.json"),
        "python": sys.version, "numpy": np.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "reused_controls.json": read(complete(PREVIOUS / "startup") / "reused_controls.json"),
        "authorization.json": {"new_predictions": 64, "new_training": 0, "new_truth": 0}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    root = root.resolve()
    assert root.is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert sha(root / "plan.json") == m["plan_sha256"]
    assert sha(root / "normalization/encoder.json") == m["encoder_sha256"]
    assert (sys.version, np.__version__) == (m["python"], m["numpy"])
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen source differs: " + rel)
    if historical:
        for name, expected in m["historical_files"].items():
            if sha(Path(name)) != expected:
                raise AssertionError("Historical source differs: " + name)
    return read(root / "plan.json")
