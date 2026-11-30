"""Pinned inputs, bounded inventories, immutable units and restart gates."""

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
from functools import lru_cache
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from ..e3c_output_cross.storage import (PROJECT, STUDY, np, gym, read, sha, write_json, save_unit,
    complete, verify_unit, arrays, receipt, now, existing, count, space, pin,
    context as old_context, verify as old_verify)

SOURCE = STUDY / "results/E3C_M1_structure_output_cross_20261029T011659_e892fd"
SOURCE_DELIVERY = "0db0cb307146e7f7a089f95e3f95e9fd0053ced71636f778619fa36e2d8aab77"
PROTOCOL = STUDY / "protocols/E3D_M1_fine_output_v1_20261029.md"
DESIGN = STUDY / "docs/plans/2026-10-29-fine-output-design.md"
TOKEN = uuid4().hex


def case(anchor, variant, op, mode):
    tag = "z" if not op["index"] else f"j{op['index']:02d}d{op['direction']}w{op['duration']}"
    return {"id": anchor["id"] + "__" + variant["key"] + "__" + tag + "__" + mode[0],
        "anchor_id": anchor["id"], "variant_id": variant["id"], "network_seed": anchor["network_seed"],
        "dose": variant["dose"], "replicate": variant["replicate"], "mode": mode, "operation": op}


def make_plan(phase, anchors, variants):
    from .kernel import operation
    ops = [operation()] + [operation(j, d, t) for j in ((8, 16) if phase == "calibration" else range(1, 33))
                          for d in (0, 1) for t in ((3,) if phase == "calibration" else (1, 3))]
    modes = ("fixed_input", "closed_loop") if phase == "calibration" else ("replay",)
    cases = [case(a, v, op, mode) for a in anchors for v in variants if v["network_seed"] == a["network_seed"]
             and (phase != "calibration" or v["key"] in ("s00", "s20r1")) for op in ops for mode in modes]
    cases.sort(key=lambda c: (bool(c["operation"]["index"]), c["id"]))
    expected = 80 if phase == "calibration" else 10320
    assert len(cases) == expected and len({c["id"] for c in cases}) == expected
    return {"phase": phase, "anchors": anchors, "cases": cases, "new_training": 0, "independent_confirmation": False}


@lru_cache(maxsize=6)
def plan(root, phase):
    if phase == "closed":
        u = complete(root / "selection")
        assert u, "Closed-loop selection is not sealed"
        p = read(u / "plan.json")
        assert len(p["cases"]) <= 1040
        return p
    return read(root / phase / "plan.json")


def progress(root, phase, status, saved=None, reviewed=None, **extra):
    stage = root / phase
    write_json(stage / "progress.json", {"phase": phase, "status": status,
        "records_complete": count(stage, "branches") if saved is None else saved, "records_planned": len(plan(root, phase)["cases"]),
        "reviews_complete": count(stage, "reviews") if reviewed is None else reviewed, "updated_utc": now(), **extra})


def permit(root, phase):
    if phase in ("scan", "closed"):
        d = complete(root / "calibration/delivery")
        assert d and read(d / "verification.json")["passed"], "Calibration gate not passed"
        assert complete(root / "endpoint_gate"), "Full-model endpoint challenge missing"
    if phase == "closed":
        assert complete(root / "scan/delivery") and complete(root / "selection"), "Scan/selection gate missing"
    if phase not in ("calibration", "scan", "closed"):
        raise ValueError("Unknown phase")


@lru_cache(maxsize=4)
def ledger(root_text, aid, vid):
    return arrays(complete(Path(root_text) / "drives" / (aid + "__" + vid)))


def full_context(root, aid, vid):
    return old_context(str(SOURCE), aid, vid)


@lru_cache(maxsize=6)
def old_sham(phase, aid, vid, mode):
    p = read(SOURCE / phase / "plan.json")
    c = next(c for c in p["cases"] if c["anchor_id"] == aid and c["variant_id"] == vid
             and c["mode"] == mode and c["operation"]["arm"] == "sham")
    return arrays(complete(SOURCE / phase / "branches" / c["id"]))


def prepare(tests):
    if list((STUDY / "results").glob("E3D_M1_fine_output_*/manifest.json")):
        raise AssertionError("Resume the registered E3-D root")
    old_verify(SOURCE, historical=True)
    source_delivery = complete(SOURCE / "delivery")
    assert source_delivery and sha(source_delivery / "completion.json") == SOURCE_DELIVERY
    root = STUDY / "results" / ("E3D_M1_fine_output_" + now().replace("-", "").replace(":", "").split(".")[0] + "_" + uuid4().hex[:6])
    root.mkdir()
    space(root)
    m = read(SOURCE / "manifest.json")
    pins = dict(m["historical_files"])
    pins[str(SOURCE / "manifest.json")] = sha(SOURCE / "manifest.json")
    for rel, digest in m["registered_files"].items():
        pins[str(SOURCE / rel)] = digest
    pin(source_delivery, pins)
    variants = read(SOURCE / "structures.json")
    registered_units = []
    for v in variants:
        u = SOURCE / v["reference"]["unit"]
        pin(u, pins)
        w = arrays(u)["wd"]
        assert not np.any(w[:, -2:]) and not np.any(np.diag(w))
    for phase in ("calibration", "measurement"):
        p = read(SOURCE / phase / "plan.json")
        chosen_variants = [v for v in variants if phase == "measurement" or v["key"] in ("s00", "s20r1")]
        for a in p["anchors"]:
            pin(complete(SOURCE / "anchors" / a["id"]), pins)
            for v in chosen_variants:
                if v["network_seed"] != a["network_seed"]:
                    continue
                for mode in ("fixed_input", "closed_loop"):
                    sc = next(c for c in p["cases"] if c["anchor_id"] == a["id"] and c["variant_id"] == v["id"] and c["mode"] == mode and c["operation"]["arm"] == "sham")
                    pin(complete(SOURCE / phase / "branches" / sc["id"]), pins)
                s = old_sham(phase, a["id"], v["id"], "fixed_input")
                u = save_unit(root / "drives" / (a["id"] + "__" + v["id"]),
                    {"source.json": {"source_root": str(SOURCE), "phase": phase, "anchor_id": a["id"], "variant_id": v["id"]}},
                    {"initial": s["start_v"][0, -2:], "incoming": s["dense_synaptic"][:, :, -2:],
                     "observations": s["observations"], "start_v": s["start_v"][:, -2:],
                     "dense_v_pre": s["dense_v_pre"][:, :, -2:], "dense_v_post": s["dense_v_post"][:, :, -2:],
                     "dense_spikes": s["dense_spikes"][:, :, -2:], "counts": s["counts"][:, -2:],
                     "actions": s["actions"], "window_final_v": s["window_final_v"][:, -2:]})
                registered_units.append(receipt(u, root))
        name = "calibration" if phase == "calibration" else "scan"
        (root / name).mkdir()
        write_json(root / name / "plan.json", make_plan(name, p["anchors"], variants))
        if phase == "measurement":
            for c in p["cases"]:
                if c["mode"] == "fixed_input" and c["operation"]["arm"] == "voltage" and c["operation"]["duration"] in (1, 3):
                    pin(complete(SOURCE / phase / "branches" / c["id"]), pins)
    (root / "closed").mkdir()
    write_json(root / "structures.json", variants)
    write_json(root / "config.json", {"schema": "E3D-M1-fine-output-v1", "source_root": str(SOURCE), "source_delivery": SOURCE_DELIVERY,
        "calibration_branches": 80, "scan_records": 10320, "closed_upper_bound": 1040, "new_training": 0,
        "amplitude_indices": list(range(33)), "amplitude_denominator": 40, "durations": [1, 3],
        "selection": "W0 first exposed-action transition; neighboring grid indices; no-transition fixed 8/16/32", "created_utc": now()})
    sources = {PROJECT / rel for rel in m["source_sha256"]}
    sources.update(Path(__file__).parent.glob("*.py"))
    sources.update((PROTOCOL, DESIGN))
    hashes = {}
    for file in sorted(sources):
        rel = file.relative_to(PROJECT).as_posix()
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
        hashes[rel] = sha(file)
    registered = ("config.json", "structures.json", "calibration/plan.json", "scan/plan.json")
    write_json(root / "manifest.json", {"registered_files": {n: sha(root / n) for n in registered}, "registered_units": registered_units,
        "source_sha256": hashes, "historical_files": pins, "python": sys.version, "numpy": np.__version__,
        "gymnasium": gym.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": read(root / "config.json")})
    for phase in ("calibration", "scan"):
        progress(root, phase, "prepared_not_started")
    return root


def verify(root, historical=False):
    assert root.resolve().is_relative_to((STUDY / "results").resolve())
    m = read(root / "manifest.json")
    assert (sys.version, np.__version__, gym.__version__) == (m["python"], m["numpy"], m["gymnasium"])
    for rel, expected in m["registered_files"].items():
        assert sha(root / rel) == expected, rel
    for rel, expected in m["source_sha256"].items():
        assert sha(PROJECT / rel) == expected and sha(root / "execution_sources" / rel) == expected, rel
    for ref in m["registered_units"]:
        unit = root / ref["unit"]
        assert sha(unit / "completion.json") == ref["completion_sha256"]
        verify_unit(unit)
    if historical:
        for path, expected in m["historical_files"].items():
            assert sha(path) == expected, path
