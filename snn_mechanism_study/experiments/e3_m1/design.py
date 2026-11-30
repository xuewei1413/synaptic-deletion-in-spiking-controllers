"""Deterministic operations and approved design, sealed before E3 trajectories."""

from itertools import product
from pathlib import Path

from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT, STUDY, np, read_json, sha256, now,
)
from .io import write_json
from snn_mechanism_study.experiments.e2_m1.storage import verify_design as e2_design

PROTOCOL = STUDY / "protocols/E3_M1_output_tolerance_v1_20261023.md"
DRAFT = STUDY / "protocols/E3_M1_directed_tolerance_draft_20261023.md"
DESIGN = PROTOCOL.with_suffix(".json")
FREEZE = PROTOCOL.with_suffix(".freeze.json")
DIRECTIONS = {"common": (1.0, 1.0), "differential": (1.0, -1.0)}
AMPLITUDES = (0.1, 0.4, 1.0, 2.0)
ENGINEERING = ((5, 1, "common", 1, 0.1), (5, 1, "differential", -1, 2.0),
               (5, 5, "common", -1, 0.4), (5, 5, "differential", 1, 1.0),
               (15, 1, "common", -1, 1.0), (15, 1, "differential", 1, 0.4),
               (15, 5, "common", 1, 2.0), (15, 5, "differential", -1, 0.1))


def operation(phase, length, direction="sham", sign=0, amplitude=0.0):
    if phase not in (5, 15) or length not in (1, 5):
        raise ValueError("Unregistered phase or duration")
    if direction == "sham":
        if sign != 0 or amplitude != 0:
            raise ValueError("Sham must have zero sign and amplitude")
        label = f"p{phase:02d}_l{length}_sham"
    else:
        if direction not in DIRECTIONS or sign not in (-1, 1) or amplitude not in AMPLITUDES:
            raise ValueError("Unregistered direction, sign or amplitude")
        label = f"p{phase:02d}_l{length}_{direction}_{'pos' if sign == 1 else 'neg'}_a{int(amplitude*10):02d}"
    vector = np.asarray(DIRECTIONS.get(direction, (0.0, 0.0)))
    delta = sign * amplitude * 0.4 / np.sqrt(length) * vector
    return {"id": label, "phase": phase, "length": length, "direction": direction,
            "sign": sign, "amplitude": amplitude, "delta_output": delta.tolist(),
            "budget": 2 * amplitude**2, "is_sham": direction == "sham",
            "injection_ticks_1based": list(range(phase, phase + length))}


def operations():
    result = [operation(p, length) for p, length in product((5, 15), (1, 5))]
    result += [operation(p, length, d, s, a) for p, length, d, s, a in
               product((5, 15), (1, 5), DIRECTIONS, (-1, 1), AMPLITUDES)]
    return result


def cases_for(design, engineering):
    result = []
    engineer_ids = {operation(*x)["id"] for x in ENGINEERING}
    for anchor in design["anchors"]:
        for op in design["operations"]:
            selected = anchor["network_seed"] == 261022100 and anchor["episode_seed"] == 261026002
            if engineering and not op["is_sham"] and not (selected and op["id"] in engineer_ids):
                continue
            for mode in ("fixed_input", "closed_loop"):
                result.append({"id": anchor["id"] + "_" + op["id"] + "_" + mode,
                               "anchor_id": anchor["id"], "operation_id": op["id"],
                               "network_seed": anchor["network_seed"], "episode_seed": anchor["episode_seed"],
                               "mode": mode, "is_sham": op["is_sham"]})
    if len(result) != (160 if engineering else 2176):
        raise ValueError("Unexpected E3 inventory")
    return result


def freeze():
    if DESIGN.exists() or FREEZE.exists():
        verify_design()
        return DESIGN
    old = e2_design()
    anchors = [a for a in old["anchors"] if a["episode_seed"] in (261026002, 261026003)]
    value = {"schema": "E3-A-M1-design-v1", "created_at_utc": now(),
             "authorization": {"user_reply": "同意", "implementation": True,
                               "engineering_acceptance": True, "development_launch": False},
             "formal_confirmation": False, "e2_outcomes_seen": True,
             "anchors": anchors, "operations": operations(), "sources": old["sources"],
             "environment_versions": old["environment_versions"], "model": old["model"],
             "planned_development_branches": 2176, "planned_engineering_branches": 160,
             "injection_position": "before_native_leak_first_window_only",
             "voltage_atol": 1e-12, "recovery_rms_threshold_units": 1e-6,
             "recovery_hold_internal_steps": 5, "auxiliary_d100_reference": 0.05}
    if len(anchors) != 16:
        raise ValueError("Unexpected E3 anchors")
    cases_for(value, True)
    cases_for(value, False)
    write_json(DESIGN, value)
    write_json(FREEZE, {"created_at_utc": now(), "artifacts_sha256": {
        p.relative_to(PROJECT).as_posix(): sha256(p) for p in (DESIGN, PROTOCOL, DRAFT)}})
    return DESIGN


def verify_design():
    for relative, expected in read_json(FREEZE)["artifacts_sha256"].items():
        if sha256(PROJECT / relative) != expected:
            raise ValueError("Frozen E3 artifact changed: " + relative)
    value = read_json(DESIGN)
    old = e2_design()
    expected = [a for a in old["anchors"] if a["episode_seed"] in (261026002, 261026003)]
    if value["anchors"] != expected or value["sources"] != old["sources"] or value["operations"] != operations():
        raise ValueError("E3 source or operation inventory changed")
    return value
