"""Fixed-amplitude budget development using causal schedule prefixes."""

import argparse
from pathlib import Path

import numpy as np

from .e0_m1.full_io import run_lock
from .e2_m1.environment import clone
from .e5d_new_parents.predict import sealed_request
from .e5d_new_parents.storage import arrays, complete, context, read, save_unit, sha, write_json
from .e5e_confirm32 import choose
from .e5e_repeated import Pulse, VoltageMemory, endpoints, native_window, predicted_window, replay


def native_schedule(args, pulses):
    """Use the same native rollout for the expanded experimental budget."""
    return rollout(args, 0, pulses)[0]


def rollout(args, cap, prefix=(), extend_at=1000):
    w0, wd, initial, enc, snap = args
    env, obs = clone(snap)
    env._max_episode_steps = env._elapsed_steps + 1000
    state, actor, prior = initial.copy(), VoltageMemory(w0, wd, initial), None
    fixed = {p.window: p for p in prefix}
    assert len(fixed) == len(prefix) and all(abs(p.delta) == .6 and p.window < 500 for p in prefix)
    rows, delivered, ledger = {}, [], []
    try:
        for i in range(1000):
            p = fixed.get(i)
            available = bool(cap and i < 500 and len(delivered) < cap)
            if available and i >= extend_at:
                assert p is None
                p, log = choose(actor, prior, args, env, obs, i, 6)
                if log:
                    ledger.append(log)
            if available:
                _, _, prior, actor = predicted_window(actor, prior, *args[:4], obs, p)
            if p:
                delivered.append(p)
            a, _, trace, state = native_window(state, wd, enc.encode(obs) / 5., p)
            obs, _, failed, truncated, _ = env.step(a)
            for key, value in {"actions": a, "environment_state_after": np.asarray(env.unwrapped.state).copy(),
                               "terminated": failed, "truncated": truncated,
                               "voltage_injection": trace["voltage_injection"],
                               "output_spikes": trace["dense_spikes"][:, -2:]}.items():
                rows.setdefault(key, []).append(value)
            if failed or truncated:
                break
    finally:
        env.close()
    return {k: np.asarray(v) for k, v in rows.items()}, delivered, ledger


def run(source, old, root):
    request = sealed_request(source)
    old_rows = [r for r in read(old / "summary.json") if r["arm"] == "every_step"]
    assert len(old_rows) == 12
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        config = {"source_plan": sha(source / "plan.json"), "development_reference": sha(old / "summary.json"),
                  "code": {name: sha(Path(__file__).with_name(name)) for name in
                           ("e5e_budget_sweep.py", "e5e_confirm32.py", "e5e_repeated.py")},
                  "groups": [r["group"] for r in old_rows], "caps": [0, 1, 2, 4, 8, 16, 32],
                  "step_check_interval": 1, "risk_margin": .20, "screen": 8, "confirm": 32,
                  "absolute_amplitude": .6, "assist": 500, "horizon": 1000,
                  "advance_rule": "at least two backgrounds newly reach withdrawal relative to cap 8"}
        path = root / "plan.json"
        if path.exists():
            assert read(path) == config
        else:
            write_json(path, config)
        inputs, schedules, outcomes = {}, {}, {}
        for r in old_rows:
            gid = r["group"]
            group = next(g for g in request["groups"] if g["id"] == gid)
            raw, enc, snap = context(source, group)
            args = inputs[gid] = raw["w0"], raw["wd"], raw["initial_v"], enc, snap
            source_unit = complete(old / "cases" / (gid + "_every_step"))
            p = [Pulse(**d) for d in read(source_unit / "pulses.json")]
            assert len(p) == r["pulse_count"] <= 8 and all(abs(x.delta) == .6 for x in p)
            # Before the eighth delivery the old policy always allowed all 0.6 options.
            for d in read(source_unit / "decisions.json"):
                if d.get("selected"):
                    assert abs(d["selected"]["delta"]) == .6
            dest = root / "expanded" / gid
            u = complete(dest)
            if not u:
                extension = p[-1].window + 1 if len(p) == 8 else 1000
                data, delivered, ledger = rollout(args, 32 if len(p) == 8 else 0, p, extension)
                old_data = arrays(source_unit)
                check = min(extension, len(old_data["actions"]))
                for key in ("actions", "environment_state_after", "voltage_injection"):
                    np.testing.assert_array_equal(data[key][:check], old_data[key][:check])
                assert delivered[:len(p)] == p and len(delivered) <= 32
                u = save_unit(dest, {"pulses.json": [vars(x) for x in delivered], "decisions.json": ledger}, data)
            schedules[gid] = [Pulse(**x) for x in read(u / "pulses.json")]
            print(gid, "expanded", len(schedules[gid]), len(arrays(u)["actions"]), flush=True)

        def measure(cap):
            for gid, pulses in schedules.items():
                if (gid, cap) in outcomes:
                    continue
                dest = root / "cases" / f"{gid}_{cap:02d}"
                u = complete(dest)
                if not u:
                    p = pulses[:cap]
                    data = native_schedule(inputs[gid], p)
                    result = {"group": gid, "cap": cap, **endpoints(data, inputs[gid][-1], 500)}
                    assert result["pulse_count"] == len(p) <= cap
                    u = save_unit(dest, {"result.json": result, "pulses.json": [vars(x) for x in p]}, data)
                outcomes[gid, cap] = read(u / "result.json")
            return {gid for gid in schedules if outcomes[gid, cap]["withdrawal_outcome"] != "not_reached"}

        coarse = {cap: measure(cap) for cap in config["caps"]}
        qualifying = [cap for cap in (16, 32) if len(coarse[cap] - coarse[8]) >= 2 and
                      len(coarse[cap]) > len(coarse[8])]
        selected = None
        if qualifying:
            upper = max(qualifying, key=lambda cap: (len(coarse[cap]), -cap))
            lower = 8 if upper == 16 else 16
            target = len(coarse[upper])
            for cap in range(lower + 1, upper + 1):
                good = measure(cap)
                if len(good) >= target and len(good - coarse[8]) >= 2:
                    selected = cap
                    break
            assert selected is not None
        write_json(root / "summary.json", {"rows": list(outcomes.values()), "selected_cap": selected,
                                          "coarse_reached": {str(k): sorted(v) for k, v in coarse.items()},
                                          "advance": selected is not None})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "old", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(a.source.resolve(), a.old.resolve(), a.output.resolve())
