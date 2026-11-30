"""Approved deterministic calibration grid with unit-length output directions."""

import math
from itertools import product

PHASES = (3, 15)
MAGNITUDES = (0.2, 0.8, 3.2, 12.8)
SEEDS = tuple(range(261022100, 261022104))
EPISODE = 261026003
RAYS = {
    "common_pos": (1 / math.sqrt(2), 1 / math.sqrt(2)),
    "common_neg": (-1 / math.sqrt(2), -1 / math.sqrt(2)),
    "differential_pos": (1 / math.sqrt(2), -1 / math.sqrt(2)),
    "differential_neg": (-1 / math.sqrt(2), 1 / math.sqrt(2)),
    "output0_pos": (1.0, 0.0), "output0_neg": (-1.0, 0.0),
    "output1_pos": (0.0, 1.0), "output1_neg": (0.0, -1.0),
}
LABELS = dict(zip(RAYS, ("共同正向", "共同负向", "差分正向", "差分负向",
                       "输出0正向", "输出0负向", "输出1正向", "输出1负向")))


def operation(phase, ray="sham", magnitude=0.0):
    if phase not in PHASES:
        raise ValueError("Unregistered phase")
    if ray == "sham":
        if magnitude != 0:
            raise ValueError("Sham magnitude must be zero")
        direction, label = (0.0, 0.0), f"p{phase:02d}_sham"
    else:
        if ray not in RAYS or magnitude not in MAGNITUDES:
            raise ValueError("Unregistered direction or magnitude")
        direction = RAYS[ray]
        label = f"p{phase:02d}_{ray}_r{int(magnitude * 10):03d}"
    return {"id": label, "phase": phase, "ray": ray, "magnitude": magnitude,
            "direction": list(direction), "delta_output": [magnitude * x for x in direction],
            "threshold_normalized_length": magnitude / 0.4,
            "threshold_normalized_square_budget": (magnitude / 0.4) ** 2,
            "is_sham": ray == "sham", "length": 1}


def operations():
    zeros = [operation(p) for p in PHASES]
    return zeros + [operation(p, ray, r) for p, ray, r in product(PHASES, RAYS, MAGNITUDES)]


def cases(anchors):
    return [{"id": anchor["id"] + "_" + op["id"], "anchor_id": anchor["id"],
             "network_seed": anchor["network_seed"], "operation_id": op["id"],
             "mode": "fixed_input", "is_sham": op["is_sham"]}
            for anchor, op in product(anchors, operations())]
