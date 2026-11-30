"""Prespecified output operations and untreated-only anchor selection."""

from snn_mechanism_study.experiments.e1_m1.common import np

SEEDS = tuple(range(261022100, 261022104))
CALIBRATION_EPISODE = 261026000
ETA, CAP, COMMON = 0.05, 12.8, 0.8


def operation(arm="sham", direction=None, phase=1, coverage=1, duration=1):
    value = dict(arm=arm, direction=direction, phase=phase, coverage=coverage,
                 duration=duration, eta=ETA, cap=CAP, common_increment=COMMON)
    validate(value)
    return value


def validate(op):
    if set(op) != set(operation_keys()):
        raise ValueError("Incomplete operation")
    if op["arm"] not in ("sham", "aligned", "common", "interface"):
        raise ValueError("Unknown operation arm")
    if op["phase"] not in (1, 15) or op["coverage"] not in (1, 3, 6):
        raise ValueError("Unregistered phase or coverage")
    if op["duration"] not in (1, 3, 10, 30):
        raise ValueError("Unregistered duration")
    if (op["eta"], op["cap"], op["common_increment"]) != (ETA, CAP, COMMON):
        raise ValueError("Operation constants changed")
    if op["arm"] in ("aligned", "interface") and op["direction"] not in (0, 1):
        raise ValueError("Binary action direction required")
    if op["arm"] == "common" and op["direction"] not in (-1, 1):
        raise ValueError("Common direction must be signed")
    if op["arm"] == "sham" and op["direction"] is not None:
        raise ValueError("Sham has no direction")
    if op["arm"] == "interface" and (op["phase"], op["coverage"], op["duration"]) != (1, 1, 30):
        raise ValueError("Interface control is exactly 30 environment steps")
    if op["arm"] != "interface" and op["duration"] == 30:
        raise ValueError("Thirty windows reserved for interface control")


def operation_keys():
    return ("arm", "direction", "phase", "coverage", "duration", "eta", "cap", "common_increment")


def output_delta(native_pre, op, window_index, tick):
    validate(op)
    if np.asarray(native_pre).shape != (2,) or not np.isfinite(native_pre).all():
        raise ValueError("Two finite native pre-threshold voltages required")
    requested = np.zeros(2)
    active = window_index < op["duration"] and op["phase"] <= tick < op["phase"] + op["coverage"]
    if active and op["arm"] == "aligned":
        # Preserve an already suitable event; cross the threshold only if needed.
        for channel in (0, 1):
            want = channel == op["direction"]
            if bool(native_pre[channel] >= 0.4) != want:
                requested[channel] = (0.4 + (ETA if want else -ETA)) - native_pre[channel]
    elif active and op["arm"] == "common":
        requested[:] = op["direction"] * COMMON
    return requested, np.clip(requested, -CAP, CAP)


def cases_for(anchor, calibration=False):
    aid = anchor["id"]
    entries = []

    def add(op, modes):
        tag = "{}_d{}_p{}_k{}_w{}".format(op["arm"], op["direction"], op["phase"], op["coverage"], op["duration"])
        for mode in modes:
            entries.append(dict(id=aid + "_" + tag + "_" + mode, anchor_id=aid,
                                network_seed=anchor["network_seed"], mode=mode, operation=op,
                                is_sham=op["arm"] == "sham"))
    add(operation(), ("fixed_input", "closed_loop"))
    for phase in (1, 15):
        for k in (1, 3, 6):
            for duration in (1, 3, 10):
                for direction in (0, 1):
                    modes = ["fixed_input"]
                    if not calibration or (phase, k, duration) == (1, 6, 10):
                        modes.append("closed_loop")
                    add(operation("aligned", direction, phase, k, duration), modes)
        for sign in (-1, 1):
            add(operation("common", sign, phase, 3, 3), ["fixed_input"] if calibration else ["fixed_input", "closed_loop"])
    for direction in (0, 1):
        add(operation("interface", direction, duration=30), ["closed_loop"])
    return sorted(entries, key=lambda c: not c["is_sham"])


def select_anchors(records):
    """Two states per time/direction cell, distinct episodes within each cell."""
    selected, coverage = [], []
    for seed in SEEDS:
        pool = [r for r in records if r["network_seed"] == seed and r["episode_seed"] != CALIBRATION_EPISODE]
        used_episodes = set()
        for band, low, high in (("early", 20, 100), ("late", 200, 300)):
            for motion in ("returning", "outward"):
                candidates = []
                for record in pool:
                    states = record["states"]
                    stop = min(high, record["steps"] - 19)
                    for index in range(low, stop):
                        x, _, theta, omega = states[index]
                        if (theta * omega >= 0) != (motion == "outward"):
                            continue
                        score = abs(theta) / (12 * np.pi / 180) + abs(x) / 2.4
                        candidates.append((float(score), record["episode_seed"], index, record))
                best_by_episode = {}
                for item in sorted(candidates, key=lambda p: (-p[0], p[1], p[2])):
                    best_by_episode.setdefault(item[1], item)
                options = list(best_by_episode.values())
                if len(options) < 2:
                    raise ValueError("Untreated anchor cell not covered: {} {} {}".format(seed, band, motion))
                chosen = []
                for extreme in ("high", "low"):
                    available = [p for p in options if p[1] not in {q[1] for q in chosen}]
                    fresh = [p for p in available if p[1] not in used_episodes]
                    available = fresh or available
                    order = (lambda p: (-p[0], p[1], p[2])) if extreme == "high" else (lambda p: (p[0], p[1], p[2]))
                    item = min(available, key=order)
                    chosen.append(item)
                    used_episodes.add(item[1])
                    score, episode, index, record = item
                    state = record["states"][index]
                    selected.append(dict(id="n{}_e{}_a{:03d}".format(seed, episode, index), network_seed=seed,
                        episode_seed=episode, completed_environment_steps=index, record_unit=record["record_unit"],
                        original_episode_steps=record["steps"], band=band, motion=motion, extreme=extreme,
                        state=state.tolist(), untreated_position_score=score,
                        pole_fraction_of_limit=float(abs(state[2])/(12*np.pi/180)),
                        cart_fraction_of_limit=float(abs(state[0])/2.4)))
                coverage.append(dict(network_seed=seed, band=band, motion=motion,
                                     eligible_episodes=len(options), eligible_states=len(candidates)))
        if len(used_episodes) < 4:
            raise ValueError("Fewer than four distinct untreated episodes")
    if len(selected) != 32 or len({a["id"] for a in selected}) != 32:
        raise ValueError("Anchor grid differs")
    return selected, coverage
