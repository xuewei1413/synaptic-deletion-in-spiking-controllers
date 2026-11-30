"""Supplemental read-only nested-seed audit; no sampling or model execution."""

from pathlib import Path
from .e3c_formula_audit_v2.run import read, sha, complete
from .generalization_g2_run import freeze
from .generalization_gf2_run import ROOT, SEEDS, gate, verify


def nested_seeds(value, seeded=False):
    if isinstance(value, dict):
        result = set()
        for key, item in value.items():
            result.update(nested_seeds(item, seeded or "seed" in key.lower()))
        return result
    if isinstance(value, list):
        result = set()
        for item in value:
            result.update(nested_seeds(item, seeded))
        return result
    return {value} if seeded and type(value) is int else set()


def audit(root):
    assert nested_seeds({"sampling_seeds": {"A": [1, 2], "B": [3]}}) == {1, 2, 3}
    assert nested_seeds({"ordinary": [7], "seed": True}) == set()
    verify(root)
    registry = gate(root, "registration")
    known = set()
    for path, digest in registry["source_sha256"].items():
        p = Path(path)
        assert sha(p) == digest
        if p.suffix == ".json":
            known.update(nested_seeds(read(p)))
    proposed = set(SEEDS["A"]) | set(SEEDS["B"])
    if proposed & known or set(SEEDS["A"]) & set(SEEDS["B"]):
        raise ValueError("GF2 seed collision; preserve all existing draws and stop")
    record = dict(passed=True, auditor_sha256=sha(Path(__file__)),
        historical_source_files=len(registry["source_sha256"]),
        legacy_registered_values=registry["registered_seed_values"],
        recursively_inherited_seed_values=len(known), proposed_count=len(proposed),
        overlaps=[], same_approved_seeds=True, no_model_calls=True, no_reset_or_step=True,
        timing="Supplement after first registered forecast, before background driver; no values or draws changed",
        reason="Legacy collector drops seed ancestry inside dictionaries such as sampling_seeds/A; this audit retains ancestry",
        registration_completion_sha256=sha(complete(root/"registration")/"completion.json"))
    unit = freeze(root/"nested_seed_audit", record)
    print("GF2 nested seed audit passed", len(known), "historical values; receipt", sha(unit/"completion.json"))
    return record


if __name__ == "__main__":
    audit(ROOT)
