"""Read-only completion recount; no simulation, fitting or intervention execution."""

from pathlib import Path
import numpy as np
from .e4_pathway.storage import (STUDY, FINE, read, sha, complete, arrays, receipt,
                                 pin, save_unit, verify, now)

ROOT = STUDY / "results/E4_M1_pathway_20261030T003932_84a6cb"


def main():
    root = ROOT
    assert complete(root / "completion_audit") is None
    plan = verify(root, historical=True)
    delivery = complete(root / "delivery")
    pins = {str(root / "manifest.json"): sha(root / "manifest.json"), str(Path(__file__)): sha(Path(__file__))}
    pin(delivery, pins)
    analysis = complete(root / "analysis")
    pin(analysis, pins)
    official = {r["case_id"]: r for r in read(analysis / "rows.json")}
    recounted = []
    for c in plan["cases"]:
        tu, pu = (complete(root / k / c["id"]) for k in ("truth", "predictions"))
        pin(tu, pins)
        pin(pu, pins)
        t, p = arrays(tu), arrays(pu)
        a = t["actions"].tolist() == p["actions"].tolist()
        s = np.array_equal(t["dense_spikes"][:, :, -2:], p["dense_spikes"][:, :, -2:])
        assert official[c["id"]]["whole_actions_exact"] == a
        assert official[c["id"]]["whole_output_spikes_exact"] == s
        recounted.append({"case": c["id"], "whole_actions_exact": a, "whole_output_spikes_exact": bool(s)})
        del t, p
    comparisons, originals = [], []
    oldplan = read(complete(FINE / "selection") / "plan.json")
    for spec in plan["specs"]:
        label = spec["id"]
        base = arrays(complete(root / "truth" / (label + "__baseline__c")))
        for role in ("restore", "matched", "late", "restore_block", "block_only"):
            data = arrays(complete(root / "truth" / (label + "__" + role + "__c")))
            comparisons.append({"chain": label, "role": role, "baseline_windows": len(base["actions"]),
                "windows": len(data["actions"]), "first_counts": data["counts"][0, -2:].tolist(),
                "same_full_actions": bool(np.array_equal(base["actions"], data["actions"])),
                "same_full_output_spikes": bool(np.array_equal(base["dense_spikes"][:, :, -2:], data["dense_spikes"][:, :, -2:])),
                "same_full_environment": bool(np.array_equal(base["environment_state_after"], data["environment_state_after"])),
                "same_full_hidden_post": bool(np.array_equal(base["dense_v_post"][:, :, :126], data["dense_v_post"][:, :, :126]))})
            if role == "restore":
                restored = data
        oldspec = spec["source_contrast"]
        oc = next(c for c in oldplan["cases"] if c["anchor_id"] == spec["anchor_id"] and c["dose"] == 0
                  and all(c["operation"][k] == oldspec[k] for k in ("index", "direction", "duration")))
        ou = complete(FINE / "closed/branches" / oc["id"])
        pin(ou, pins)
        original = arrays(ou)
        off = spec["source_offset"]
        original_actions = original["actions"][off:]
        n = min(len(original_actions), len(restored["actions"]))
        differences = np.flatnonzero(original_actions[:n] != restored["actions"][:n])
        originals.append({"chain": label, "original_reference": receipt(ou, FINE),
            "different_hidden_start_entries": int(np.count_nonzero(original["start_v"][off, 8:126] != base["start_v"][0, 8:126])),
            "restored_first_action_equals_original": bool(restored["actions"][0] == original_actions[0]),
            "restored_first_window_output_spikes_equals_original": bool(np.array_equal(restored["dense_spikes"][0, :, -2:], original["dense_spikes"][off, :, -2:])),
            "first_later_action_difference_from_original": int(differences[0] + 1) if len(differences) else None,
            "original_remaining_windows": len(original_actions), "restored_windows": len(restored["actions"])})
    verify(root, historical=True)
    assert all(sha(Path(p)) == h for p, h in pins.items())
    for c in comparisons:
        if c["role"] != "restore":
            assert c["same_full_actions"] and c["same_full_output_spikes"] and c["same_full_environment"]
    unit = save_unit(root / "completion_audit", {"verification.json": {"passed": True, "recounted": recounted,
        "comparisons": comparisons, "original_state_contrasts": originals, "new_simulations": 0,
        "source_hashes": pins, "created_utc": now()}})
    print(sha(unit / "completion.json"), flush=True)
    print(originals, flush=True)


if __name__ == "__main__":
    main()
