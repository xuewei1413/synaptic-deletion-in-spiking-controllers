"""Post-summary diagnosis of threshold/reset shielding, using saved traces only."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .analyze import PROJECT, SOURCE, read_json, save_json, read_npz


def diagnose(root):
    if (root / "diagnostics.json").exists():
        raise FileExistsError("Diagnosis is already written")
    rows = pd.read_csv(root / "all_conditions.csv")
    provenance = read_json(root / "provenance.json")
    units = {key: SOURCE / value for key, value in provenance["source_units"].items()}
    recorded = {}
    baseline_cache = {}
    baseline_rows, event_rows, changed_rows, recoveries = [], [], [], []
    for row in rows.itertuples(index=False):
        unit = units[row.id_fixed]
        refs = read_json(unit / "references.json")
        baseline_unit = SOURCE / refs["baseline"]["unit"]
        key = str(baseline_unit)
        if key not in baseline_cache:
            with read_npz(baseline_unit, "trajectory.npz", recorded) as saved:
                baseline_cache[key] = {name: saved[name].copy() for name in ("dense_v_pre", "dense_v_post", "dense_spikes", "counts", "dense_counts_after")}
        base = baseline_cache[key]
        with read_npz(unit, "trajectory.npz", recorded) as saved:
            pre, post = saved["dense_v_pre"][..., -2:].copy(), saved["dense_v_post"][..., -2:].copy()
            spike = saved["dense_spikes"][..., -2:].copy()
            events = {name: saved["injection_" + name].copy() for name in ("tick", "before", "nominal_delta", "actual_delta", "after", "after_leak")}
        for index, tick in enumerate(events["tick"]):
            for channel in (0, 1):
                bpre = float(base["dense_v_pre"][0, tick - 1, 126 + channel])
                bpost = float(base["dense_v_post"][0, tick - 1, 126 + channel])
                entry = {"id_fixed": row.id_fixed, "network_seed": row.network_seed, "episode_seed": row.episode_seed,
                         "anchor": row.anchor, "phase": row.phase, "length": row.length,
                         "direction": row.direction, "sign": row.sign, "amplitude": row.amplitude,
                         "tick": int(tick), "channel": channel,
                         "baseline_pre": bpre, "baseline_post": bpost, "baseline_margin_to_threshold": bpre - 0.4,
                         "baseline_fired": bool(base["dense_spikes"][0, tick - 1, 126 + channel]),
                         "pre": float(pre[0, tick - 1, channel]), "post": float(post[0, tick - 1, channel]),
                         "fired": bool(spike[0, tick - 1, channel]),
                         "before_injection": float(events["before"][index, 126 + channel]),
                         "actual_delta": float(events["actual_delta"][index, 126 + channel])}
                entry["direct_leaked_delta"] = 0.8 * entry["actual_delta"]
                event_rows.append(entry)
        if row.fixed_count_changed:
            delta = spike != base["dense_spikes"][..., -2:]
            for window, tick, channel in np.argwhere(delta):
                changed_rows.append({"id_fixed": row.id_fixed, "window": int(window) + 1, "tick": int(tick) + 1,
                                     "channel": int(channel), "baseline_pre": float(base["dense_v_pre"][window, tick, 126 + channel]),
                                     "pre": float(pre[window, tick, channel]), "baseline_post": float(base["dense_v_post"][window, tick, 126 + channel]),
                                     "post": float(post[window, tick, channel]),
                                     "baseline_count0": float(base["counts"][window, -2]), "baseline_count1": float(base["counts"][window, -1]),
                                     "count0": float(spike[window, :, 0].sum()), "count1": float(spike[window, :, 1].sum())})
        last = int(row.phase + row.length - 1)
        difference = np.max(np.abs(post - base["dense_v_post"][..., -2:]), axis=2).reshape(-1)
        tail_equal = next((index + 1 for index in range(last - 1, len(difference)) if np.all(difference[index:] == 0)), None)
        recoveries.append({"id_fixed": row.id_fixed, "last_injection_tick": last,
                           "exact_post_voltage_coalescence_tick": tail_equal,
                           "exact_coalescence_elapsed": None if tail_equal is None else tail_equal - last})
    events = pd.DataFrame(event_rows)
    unique = events.drop_duplicates(["network_seed", "episode_seed", "anchor", "tick", "channel"])
    if len(unique) != 320:
        raise ValueError("Unexpected unique intervention-site inventory")
    for (network, episode, anchor), group in rows.groupby(["network_seed", "episode_seed", "anchor"]):
        chosen = group.iloc[0]
        unit = units[chosen.id_fixed]
        baseline_unit = SOURCE / read_json(unit / "references.json")["baseline"]["unit"]
        base = baseline_cache[str(baseline_unit)]
        for tick in range(1, 21):
            for channel in (0, 1):
                baseline_rows.append({"network_seed": network, "episode_seed": episode, "anchor": anchor,
                                      "tick": tick, "channel": channel,
                                      "pre": base["dense_v_pre"][0, tick - 1, 126 + channel],
                                      "post": base["dense_v_post"][0, tick - 1, 126 + channel],
                                      "fired": bool(base["dense_spikes"][0, tick - 1, 126 + channel]),
                                      "prefix_count": base["dense_counts_after"][0, tick - 1, 126 + channel]})
    changed = pd.DataFrame(changed_rows)
    exact = pd.DataFrame(recoveries)
    unique.to_csv(root / "unique_target_sites.csv", index=False, encoding="utf-8-sig")
    events.to_csv(root / "all_injection_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(baseline_rows).to_csv(root / "baseline_first_window.csv", index=False, encoding="utf-8-sig")
    changed.to_csv(root / "changed_spike_details.csv", index=False, encoding="utf-8-sig")
    exact.to_csv(root / "exact_voltage_recovery.csv", index=False, encoding="utf-8-sig")
    fired = unique[unique.baseline_fired]
    silent = unique[~unique.baseline_fired]
    result = {"posthoc_diagnosis": True, "reason": "Only two conditions changed counts; no actions or behavioral losses",
              "unique_target_channel_ticks": len(unique), "baseline_fired_target_ticks": int(unique.baseline_fired.sum()),
              "baseline_silent_target_ticks": int((~unique.baseline_fired).sum()),
              "active_target_min_pre": float(fired.baseline_pre.min()), "active_target_max_pre": float(fired.baseline_pre.max()),
              "active_target_min_threshold_margin": float(fired.baseline_margin_to_threshold.min()),
              "silent_target_pre_values": sorted(silent.baseline_pre.unique().tolist()),
              "max_abs_direct_leaked_delta": float(events.direct_leaked_delta.abs().max()),
              "before_injection_nonzero_entries": int((events.before_injection != 0).sum()),
              "actual_injected_channel_events": len(events), "changed_firing_events": int((events.baseline_fired != events.fired).sum()),
              "post_reset_voltage_nonzero_difference_events": int((events.baseline_post != events.post).sum()),
              "exact_post_coalescence_censored": int(exact.exact_coalescence_elapsed.isna().sum()),
              "exact_post_coalescence_max_elapsed": float(exact.exact_coalescence_elapsed.max()),
              "exact_post_coalescence_at_last_injection": int((exact.exact_coalescence_elapsed == 0).sum()),
              "exact_post_coalescence_one_tick_later": int((exact.exact_coalescence_elapsed == 1).sum()),
              "read_source_sha256": recorded}
    save_json(root / "diagnostics.json", result)
    print({k: v for k, v in result.items() if k != "read_source_sha256"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    diagnose(parser.parse_args().directory.resolve())
