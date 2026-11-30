"""Immutable complete units and source-pinned bounded inventory."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from ..e3c_formula_audit_v2.run import PROJECT, STUDY, read, sha, write_json, complete, save_unit, verify_unit
from ..e6_new_parent_error_audit import Archive
from ..e6_prediction_pilot.storage import arrays
from ..e1_m1.common import load_encoder

SOURCE = STUDY / "results/E6_3_M1_state_restoration_20261028T011703_48f3ca"
ORIGINAL = STUDY / "results/E6_2_M1_new_networks_20261027T113211_a8ad38"
RECURRENCE = STUDY / "results/E6_3_M1_recurrence_audit_20261028T062811_1e1375"
PROTOCOL = STUDY / "protocols/E6_4_M1_two_step_protection_v1_20261028.md"
TOKEN = uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


def space(root):
    if shutil.disk_usage(root).free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; no history will be deleted")


def progress(root, status, **extra):
    write_json(root / "progress.json", {"status": status,
        "trajectories_complete": len(list((root / "trajectories").glob("*/attempt_*/completion.json"))),
        "trajectories_planned": 56, "updated_utc": now(), **extra})


def prepare(tests):
    if list((STUDY / "results").glob("E6_4_M1_two_step_*/plan.json")):
        raise AssertionError("Resume the existing E6.4 run")
    a, orig = Archive(SOURCE), Archive(ORIGINAL)
    a.pin(a.unit("delivery") / "completion.json", "c8e9c8e43711ab98678be874c88c22dd2ce7b9e6d85ab79530b0806b5a3f156c")
    a.pin(SOURCE / "plan.json")
    a.pin(SOURCE / "manifest.json")
    a.pin(RECURRENCE / "completion.json", "aadcb35178fe10534cc3e0dd622f2cfe799cf9d0e2eb36635d65a0a721ca0494")
    for name, expected in read(RECURRENCE / "completion.json")["files"].items():
        a.pin(RECURRENCE / name, expected)
    root = STUDY / "results" / ("E6_4_M1_two_step_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    (root / "normalization").mkdir()
    enc = SOURCE / "normalization/encoder.json"
    a.pin(enc)
    shutil.copy2(enc, root / "normalization/encoder.json")
    old = read(SOURCE / "plan.json")
    plan = {"schema": "E6.4-two-step-development-v1", "primary": "two_step_protect", "authorized_trajectories": 56,
        "scientific_role": "seen_error_cases_development", "new_training": 0, "new_truth": 0,
        "conditions": old["conditions"], "trajectories": [], "created_utc": now()}
    reused = []
    for c in plan["conditions"]:
        a.unit("inputs/" + c["label"])
        orig.unit("truth/" + c["source_case"]["id"])
        for role in ("baseline", "full_reference"):
            for mode in ("fixed_input", "closed_loop"):
                name = "trajectories/" + c["label"] + "__" + role + "__" + mode
                u = a.unit(name)
                if not read(u / "record.json")["reconstruction"]["passed"]:
                    raise AssertionError("Reused source control failed")
                reused.append({"id": name, "completion_sha256": sha(u / "completion.json")})
        for variant in ("capacity20", "two_step16", "two_step_protect") + (("target120",) if c["label"] in "BCDE" else ()):
            for mode in ("fixed_input", "closed_loop"):
                plan["trajectories"].append({"id": c["label"] + "__" + variant + "__" + mode,
                    "label": c["label"], "variant": variant, "mode": mode})
    assert len(plan["trajectories"]) == 56 and len(reused) == 32
    dependencies = read(SOURCE / "manifest.json")["source_sha256"]
    paths = [PROJECT / rel for rel in dependencies]
    for rel, expected in dependencies.items():
        if sha(PROJECT / rel) != expected:
            raise AssertionError("Historical execution source changed")
    paths += list(Path(__file__).parent.glob("*.py")) + [PROTOCOL,
        STUDY / "docs/plans/2026-10-28-two-step-protection-design.md"]
    hashes = {}
    for path in sorted(set(paths)):
        rel = path.relative_to(PROJECT).as_posix()
        hashes[rel] = sha(path)
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    a.verify()
    orig.verify()
    write_json(root / "plan.json", plan)
    write_json(root / "manifest.json", {"plan_sha256": sha(root / "plan.json"), "source_sha256": hashes,
        "historical_files": {**a.files, **orig.files}, "encoder_sha256": sha(root / "normalization/encoder.json"),
        "python": sys.version, "numpy": np.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "reused_controls.json": reused,
        "authorization.json": {"new_predictions": 56, "new_truth": 0, "new_training": 0}})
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
        for path, expected in m["historical_files"].items():
            if sha(Path(path)) != expected:
                raise AssertionError("Historical source changed: " + path)
    return read(root / "plan.json")


def load(root, case, mode):
    unit = complete(SOURCE / "inputs" / case["label"])
    data = arrays(unit)
    # Error times/spec and true neural state are intentionally absent from this return value.
    return data["w0"], data["wd"], data["initial_v"], load_encoder(root / "normalization"), read(unit / "environment.json"), data["replay"] if mode == "fixed_input" else None


def truth(case):
    return arrays(complete(ORIGINAL / "truth" / case["source_case"]["id"]))
