"""Diagnose where count differences form in the 16 baseline first windows."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .analyze import save_json


def analyze_startup(root):
    if (root / "startup_diagnostics.json").exists():
        raise FileExistsError("Startup diagnosis already exists")
    data = pd.read_csv(root / "baseline_first_window.csv")
    rows = []
    for key, group in data.groupby(["network_seed", "episode_seed", "anchor"], sort=True):
        counts = group.pivot(index="tick", columns="channel", values="prefix_count").sort_index()
        fired = group.pivot(index="tick", columns="channel", values="fired").sort_index()
        margin = counts[0] - counts[1]
        stable = next(tick for tick in range(1, 21) if np.all(margin.loc[tick:] == margin.iloc[-1]))
        rows.append({"network_seed": key[0], "episode_seed": key[1], "anchor": key[2],
                     "baseline_count0": int(counts[0].iloc[-1]), "baseline_count1": int(counts[1].iloc[-1]),
                     "final_margin": int(margin.iloc[-1]), "action": int(margin.iloc[-1] < 0),
                     "margin_stable_from_tick": stable, "both_fire_all_ticks6_to20": bool(fired.loc[6:].all().all())})
    pd.DataFrame(rows).to_csv(root / "baseline_startup_by_anchor.csv", index=False, encoding="utf-8-sig")
    events = pd.read_csv(root / "all_injection_events.csv")
    result = {"posthoc_diagnosis": True, "anchors": len(rows),
              "all_both_firing_ticks6_to20": all(x["both_fire_all_ticks6_to20"] for x in rows),
              "latest_margin_stable_from_tick": max(x["margin_stable_from_tick"] for x in rows),
              "margin_stable_from_tick_counts": pd.Series([x["margin_stable_from_tick"] for x in rows]).value_counts().sort_index().to_dict(),
              "baseline_first_action_counts": pd.Series([x["action"] for x in rows]).value_counts().to_dict(),
              "active_target_min_actual_pre_by_length": events[events.baseline_fired].groupby("length").pre.min().to_dict(),
              "baseline_firing_channels_by_tick": data.groupby("tick").fired.sum().to_dict()}
    save_json(root / "startup_diagnostics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    analyze_startup(parser.parse_args().directory.resolve())
