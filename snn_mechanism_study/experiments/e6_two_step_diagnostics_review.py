"""Independent recount of the separately saved F/H graph and development statistics."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from pathlib import Path
import shutil
import numpy as np
from .e6_new_parent_error_review import read, write, sha, close, arrays, unit


def main(root):
    diagnostic = root / "posthoc_diagnostics"
    for name, expected in read(diagnostic / "completion.json")["files"].items():
        assert sha(diagnostic / name) == expected
    sources = read(diagnostic / "sources.json")
    for p, expected in sources.items():
        assert sha(Path(p)) == expected
    plan = read(root / "plan.json")
    source = root.parent / "E6_2_M1_new_networks_20261027T113211_a8ad38"
    scores = read(unit(root, "scores") / "rows.json")
    checked, projections, residual, roots = 0, 0, 0., []
    for label in ("F", "H"):
        detail = read(diagnostic / (label + "_failure.json"))
        c = next(c for c in plan["conditions"] if c["label"] == label)
        p = arrays(root, "trajectories/" + label + "__two_step_protect__closed_loop")
        t = arrays(source, "truth/" + c["source_case"]["id"])
        wd = arrays(root.parent / "E6_3_M1_state_restoration_20261028T011703_48f3ca", "inputs/" + label)["wd"]
        n = min(len(p["actions"]), len(t["actions"]))
        ps, ts = (x["dense_spikes"][:n].reshape(-1, 128).astype(int) for x in (p, t))
        pu, tu = (x["dense_v_pre"][:n].reshape(-1, 128) for x in (p, t))
        ev = p["effective_v_post"][:n].reshape(-1, 128) - t["dense_v_post"][:n].reshape(-1, 128)
        comp = p["effective_v_post"][:n].reshape(-1, 128) - p["dense_v_post"][:n].reshape(-1, 128)
        prev_s = np.vstack((np.zeros(128, int), (ps - ts)[:-1]))
        prev_s[::20] = 0
        for graph in detail["graphs"]:
            for node in graph:
                q, j = node["q"], node["neuron"]
                history = .8 * ev[q - 1, j]
                syn = sum(float(wd[j, s]) * int(prev_s[q, s]) for s in range(128))
                error = abs(pu[q, j] - tu[q, j] - history - syn)
                residual = max(error, residual)
                close(error, 0)
                close(history, node["history"])
                close(syn, node["synaptic"])
                terms = node["budget"]["sums"]
                start = (node["budget"]["start"]["window"] - 1) * 20 + node["budget"]["start"]["tick"] - 1
                for name in ("compression", "synaptic", "reset"):
                    value = 0.
                    for tick in range(start, q):
                        factor = .8 ** (q - tick)
                        if name == "compression":
                            v = comp[tick, j]
                        elif name == "synaptic":
                            v = sum(float(wd[j, s]) * int(prev_s[tick, s]) for s in range(128))
                        else:
                            v = ts[tick, j] * tu[tick, j] - ps[tick, j] * pu[tick, j]
                        value += factor * v
                    close(value, terms[name])
                for drop in node["budget"]["compression_terms"]:
                    w, k, dj = drop["window"] - 1, drop["tick"] - 1, drop["neuron"]
                    dq = w * 20 + k
                    close(comp[dq, dj] * .8 ** (q - dq), drop["weighted_error"])
                    assert not p["correction_mask"][w, k, dj]
                    assert p["two_step_priority"][w, k, dj] == 0
                    assert not p["released"][w, k, dj] and not p["capacity_evicted"][w, k, dj]
                    roots.append({"label": label, "window": w + 1, "tick": k + 1, "neuron": dj,
                        "ticks_to_recorded_event": q - dq, "trigger_priority": 0})
                    projections += 1
                checked += 1
    policy = []
    for row in scores:
        p = arrays(root, "trajectories/" + row["id"])
        extras = (p["correction_mask"] & ~p["base_correction_mask"])[:, :, 8:126]
        assert int(p["triggered"].sum()) == row["trigger_events"]
        assert int(p["released"].sum()) == row["normal_releases"]
        assert int(p["capacity_evicted"].sum()) == row["capacity_evictions"]
        assert int(p["correction_mask"][:, :, 8:126].sum(axis=2).max()) == row["max_hidden_retained"]
        policy.append({"id": row["id"], "mean_extra_outside_base": float(extras.sum(axis=2).mean()),
            "max_extra_outside_base": int(extras.sum(axis=2).max()), "triggers": row["trigger_events"],
            "normal_releases": row["normal_releases"], "capacity_evictions": row["capacity_evictions"]})
    for p, expected in sources.items():
        assert sha(Path(p)) == expected
    output = root / "diagnostic_review"
    output.mkdir(exist_ok=False)
    shutil.copy2(Path(__file__), output / "review_source.py")
    write(output / "verification.json", {"passed": True, "nodes": checked, "compression_terms": projections,
        "max_scalar_residual": residual, "independent_policy_rows": len(policy), "new_simulations": 0, "root_flags": roots})
    write(output / "policy_costs.json", policy)
    write(output / "completion.json", {"files": {p.name: sha(p) for p in output.iterdir() if p.is_file()}})
    print((output / "verification.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    main(parser.parse_args().root.resolve())
