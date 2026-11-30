"""Frozen post-hoc inventory and independently pinned source records."""

import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
from uuid import uuid4
import numpy as np
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import PROJECT, STUDY, read, sha, write_json, complete, save_unit
from snn_mechanism_study.experiments.e6_new_parent_error_audit import Archive
from snn_mechanism_study.experiments.e6_prediction_pilot.storage import arrays
from snn_mechanism_study.experiments.e1_m1.common import load_encoder

ORIGINAL = STUDY / "results/E6_2_M1_new_networks_20261027T113211_a8ad38"
AUDIT = STUDY / "results/E6_2_M1_action_error_audit_20261028T003824_198fe5"
AUDIT_SHA = "e44887ddc5ea0b8c2de76ad17fdda8406fae96becbe9bb991164ddbb7d058a4e"
PROTOCOL = STUDY / "protocols/E6_3_M1_targeted_state_restoration_v1_20261028.md"
ROLES = ("baseline", "oracle_once", "wrong_sign", "wrong_site", "protect_once", "protect_interval", "full_reference")
EARLY = {"A": [(200, 4, 47), (200, 5, 11), (201, 4, 110)],
    "B": [(250, 3, 120)], "C": [(106, 3, 120)], "D": [(245, 3, 120)], "E": [(125, 3, 120)],
    "F": [(331, 7, 66)], "G": [(159, 9, 26)],
    "H": [(149, 3, 96), (149, 4, 8), (149, 4, 25), (149, 4, 118)]}
LATE = {"A": (201, 2, 42), "B": (250, 4, 120), "C": (106, 4, 120), "D": (245, 4, 120),
        "E": (125, 4, 120), "F": (332, 1, 66), "G": (165, 4, 26), "H": (150, 1, 32)}
TOKEN = uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


def point(w, k, j):
    return {"q": (w - 1) * 20 + k - 1, "window": w, "tick": k, "neuron": j}


def role_spec(case, role):
    spec = copy.deepcopy(case["spec"])
    if role not in ("oracle_once", "wrong_sign", "wrong_site"):
        for key in ("true_value", "delta", "baseline_value"):
            spec["late"].pop(key, None)
    return spec


def distances(w):
    d, queue = [129] * 128, [126, 127]
    d[126] = d[127] = 0
    for t in queue:
        for s in range(128):
            if w[t, s] and d[s] == 129:
                d[s] = d[t] + 1
                queue.append(s)
    return d


def prepare(tests):
    if sha(AUDIT / "completion.json") != AUDIT_SHA:
        raise AssertionError("Error audit identity differs")
    if list((STUDY / "results").glob("E6_3_M1_state_restoration_*/plan.json")):
        raise AssertionError("Existing run must be resumed")
    for name, expected in read(AUDIT / "completion.json")["files"].items():
        if sha(AUDIT / name) != expected:
            raise AssertionError("Audit member differs")
    archive = Archive(ORIGINAL)
    for name in ("manifest.json", "config.json", "normalization/encoder.json"):
        archive.pin(ORIGINAL / name)
    archive.unit("delivery")
    archive.unit("scores")
    inventory = read(archive.unit("validation_inventory") / "plan.json")
    root = STUDY / "results" / ("E6_3_M1_state_restoration_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir()
    (root / "normalization").mkdir()
    shutil.copy2(ORIGINAL / "normalization/encoder.json", root / "normalization/encoder.json")
    plan = {"schema": "E6.3-M1-targeted-state-restoration-v1", "scientific_role": "post_hoc_mechanism_development",
        "authorized_trajectories": 120, "new_training": False, "new_truth": False,
        "conditions": [], "trajectories": [], "source_root": str(ORIGINAL), "audit_root": str(AUDIT),
        "audit_completion_sha256": AUDIT_SHA, "created_utc": now()}
    for label in "ABCDEFGH":
        detail = read(AUDIT / (label + "_details.json"))
        source_case = next(c for c in inventory["cases"] if c["id"] == detail["case"]["id"])
        actual = archive.arrays("truth/" + source_case["id"])
        baseline = archive.arrays("predictions/" + source_case["id"] + "__risk16")
        raw = archive.arrays("structures/" + source_case["variant_id"])
        af = archive.unit("anchors/" + source_case["anchor_id"])
        initial = archive.arrays("anchors/" + source_case["anchor_id"])["initial_v"]
        p = point(*LATE[label])
        w, k, j = p["window"] - 1, p["tick"] - 1, p["neuron"]
        state = np.where(baseline["correction_mask"][w, k], baseline["dense_v_post"][w, k], baseline["reference_post"][w, k])
        relevant = {n["neuron"] for e in detail["first_action_output_events"] for n in e["influence_graph"]["nodes"]}
        relevant.update(x[2] for x in EARLY[label])
        d = distances(raw["wd"])
        indegree = np.count_nonzero(raw["wd"], axis=1)
        outdegree = np.count_nonzero(raw["wd"], axis=0)
        pool = [s for s in range(8, 126) if s not in relevant and s != j]
        def key(s):
            return (abs(d[s] - d[j]), abs(int(outdegree[s]) - int(outdegree[j])),
                    abs(int(indegree[s]) - int(indegree[j])), abs(float(state[s] - state[j])), s)
        control = min(pool, key=key)
        p.update(true_value=float(actual["dense_v_post"][w, k, j]), baseline_value=float(state[j]),
            delta=float(actual["dense_v_post"][w, k, j] - state[j]), control_neuron=control,
            control_matching_key=list(key(control)), excluded_relevant_neurons=sorted(relevant))
        if p["delta"] == 0 or not np.array_equal(actual["observations"][:w + 1], baseline["observations"][:w + 1]):
            raise AssertionError("Late restoration must precede first input divergence and change state")
        spec = {"late": p, "early": [point(*x) for x in EARLY[label]],
            "end_q": detail["first_action_window"] * 20 - 1, "first_action_window": detail["first_action_window"]}
        case = {"label": label, "source_case": source_case, "spec": spec,
            "has_boundary_control": label in "AFGH", "post_hoc_target_selection": True,
            "true_windows": len(actual["actions"]), "baseline_windows": len(baseline["actions"])}
        unit = save_unit(root / "inputs" / label, {"case.json": case, "environment.json": read(af / "environment.json")},
            {"w0": raw["w0"], "wd": raw["wd"], "initial_v": initial, "replay": actual["observations"]})
        case["input_unit"] = unit.relative_to(root).as_posix()
        case["input_completion_sha256"] = sha(unit / "completion.json")
        plan["conditions"].append(case)
        for role in ROLES + (("clear_boundary",) if label in "AFGH" else ()):
            for mode in ("closed_loop", "fixed_input"):
                plan["trajectories"].append({"id": label + "__" + role + "__" + mode,
                    "label": label, "role": role, "mode": mode,
                    "control": role in ("baseline", "full_reference")})
    assert len(plan["trajectories"]) == 120
    archive.verify()
    old_manifest = read(ORIGINAL / "manifest.json")
    sources = dict(old_manifest["source_sha256"])
    for name, expected in old_manifest["source_sha256"].items():
        if sha(PROJECT / name) != expected:
            raise AssertionError("Original numerical source changed before preparation")
    paths = list(Path(__file__).parent.glob("*.py")) + [PROTOCOL, STUDY / "experiments/e6_new_parent_error_audit.py"]
    paths += [PROJECT / name for name in sources]
    hashes = {}
    for path in sorted(set(paths)):
        rel = path.relative_to(PROJECT).as_posix()
        hashes[rel] = sha(path)
        target = root / "execution_sources" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_json(root / "plan.json", plan)
    write_json(root / "manifest.json", {"source_sha256": hashes, "plan_sha256": sha(root / "plan.json"),
        "encoder_sha256": sha(root / "normalization/encoder.json"), "historical_files": archive.files,
        "audit_members": {str(AUDIT / n): h for n, h in read(AUDIT / "completion.json")["files"].items()},
        "python": sys.version, "numpy": np.__version__, "created_utc": now()})
    save_unit(root / "startup", {"tests.json": tests, "authorization.json": {"trajectories": 120,
        "reference_replays_included": 16, "new_training": 0, "new_mothers": 0, "new_deletion_truths": 0}})
    progress(root, "prepared")
    return root


def verify(root, historical=False):
    root = root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise AssertionError("Run outside results")
    m = read(root / "manifest.json")
    assert m["plan_sha256"] == sha(root / "plan.json")
    assert (m["python"], m["numpy"]) == (sys.version, np.__version__)
    assert m["encoder_sha256"] == sha(root / "normalization/encoder.json")
    for rel, expected in m["source_sha256"].items():
        if sha(PROJECT / rel) != expected or sha(root / "execution_sources" / rel) != expected:
            raise AssertionError("Frozen source differs: " + rel)
    if historical:
        for path, expected in {**m["historical_files"], **m["audit_members"]}.items():
            if sha(Path(path)) != expected:
                raise AssertionError("Historical record changed")
    plan = read(root / "plan.json")
    for case in plan["conditions"]:
        unit = complete(root / "inputs" / case["label"])
        assert unit.relative_to(root).as_posix() == case["input_unit"]
        assert sha(unit / "completion.json") == case["input_completion_sha256"]
    return plan


def progress(root, status, **extra):
    units = list((root / "trajectories").glob("*/attempt_*/completion.json"))
    write_json(root / "progress.json", {"status": status, "trajectories_complete": len(units), "trajectories_planned": 120,
        "updated_utc": now(), **extra})


def space(root):
    if shutil.disk_usage(root).free < 5 * 1024 ** 3:
        raise RuntimeError("Less than 5 GiB free; history will not be deleted")


def load(root, case, role, mode):
    unit = complete(root / "inputs" / case["label"])
    data = arrays(unit)
    return data["w0"], data["wd"], data["initial_v"], load_encoder(root / "normalization"), read(unit / "environment.json"), role_spec(case, role), data["replay"] if mode == "fixed_input" else None
