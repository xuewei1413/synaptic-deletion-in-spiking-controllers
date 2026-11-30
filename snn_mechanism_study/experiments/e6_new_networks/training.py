"""Original GA kernels with independent seeds and generation-level receipts."""

import os
import time
import numpy as np
from snn_mechanism_study.experiments.e1_m1 import search
from snn_mechanism_study.experiments.e1_m1.common import scaffold, new_unit, seal, UnifiedSNNController, ControllerProtocol
from .storage import (read, sha, save_unit, complete, arrays, receipt, check_ref, write_json, enc,
                      now, space, progress, weight_signature, count, PROCESS_TOKEN)


def max_generations(cfg):
    return cfg["training_budget_cap"] // (cfg["pop_size"] * cfg["episodes_per_candidate"])


def choose_candidate(scores):
    if not scores or not np.isfinite(scores).all():
        raise AssertionError("Empty or nonfinite candidate scores")
    return int(np.argmax(scores))


def checkpoint(parent, state, rows, previous, seed, cfg, elapsed):
    folder = new_unit(parent)
    search.save_checkpoint(folder, state, rows, previous)
    write_json(folder / "runtime.json", {"seconds": elapsed, "pid": os.getpid(), "network_seed": seed,
        "created_utc": now(), "config_training_cap": cfg["training_budget_cap"], "worker_token": PROCESS_TOKEN})
    seal(folder)
    return folder


def accepted(root, cfg):
    result = []
    for seed in cfg["evolution_seeds"]:
        folder = complete(root / "networks" / f"n{seed}")
        if folder:
            meta = read(folder / "network.json")
            if meta["screen_mean"] < cfg["screen_mean_minimum"] or meta["network_seed"] != seed:
                raise AssertionError("Saved network eligibility differs")
            result.append({"network_seed": seed, "screen_mean": meta["screen_mean"], "reference": receipt(folder, root)})
    if len(result) > cfg["target_networks"]:
        raise AssertionError("Too many accepted networks")
    return result


def train(root, cfg, limit=None):
    if complete(root / "training_gate"):
        return
    encoder, produced = enc(root), 0
    # Recover a selected network saved just before interruption of its trial receipt.
    for item in accepted(root, cfg):
        parent = root / "training" / f"n{item['network_seed']}" / "result"
        if complete(parent) is None:
            meta = read(check_ref(root, item["reference"]) / "network.json")
            save_unit(parent, {"result.json": {"network_seed": item["network_seed"], "eligible": True,
                "screen_mean": meta["screen_mean"], "training_episodes": meta["training_episodes"],
                "selected_index": meta["selected_index"], "screening": meta["screening"], "created_utc": now()}})
    old = {v["weights_sha256"] for v in read(root / "manifest.json")["old_parent_weights"]}
    for seed in cfg["evolution_seeds"]:
        current_accepted = accepted(root, cfg)
        if len(current_accepted) == cfg["target_networks"]:
            break
        folder = root / "training" / f"n{seed}"
        result = complete(folder / "result")
        if result:
            continue
        sc = scaffold(seed)
        start = complete(folder / "initial")
        if start is None:
            start = checkpoint(folder / "initial", search.initialize(seed, cfg), [], None, seed, cfg, 0.)
        state = search.load_checkpoint(start, cfg)
        if state["generation"] != 0:
            raise AssertionError("Initial checkpoint is not generation zero")
        previous = sha(start / "completion.json")
        for generation in range(1, max_generations(cfg) + 1):
            unit = complete(folder / "generations" / f"g{generation:04d}")
            if unit:
                if read(unit / "parent.json")["previous_completion_sha256"] != previous:
                    raise AssertionError("Generation checkpoint chain differs")
                state = search.load_checkpoint(unit, cfg)
                if state["generation"] != generation:
                    raise AssertionError("Generation index differs")
            else:
                space(root)
                started = time.perf_counter()
                state, rows = search.generation(state, cfg, lambda a, seeds: search.evaluate(a, seeds, sc, encoder))
                unit = checkpoint(folder / "generations" / f"g{generation:04d}", state, rows, previous,
                                  seed, cfg, time.perf_counter() - started)
                produced += 1
                progress(root, "training", current_network_seed=seed, current_generation=generation,
                    generations_per_attempt=max_generations(cfg), current_attempt_index=cfg["evolution_seeds"].index(seed) + 1)
                print(f"train {seed}: generation {generation}/{max_generations(cfg)}; eligible {len(current_accepted)}/8", flush=True)
            previous = sha(unit / "completion.json")
            if limit is not None and produced >= limit:
                return
        scores = []
        for i, a in enumerate(state["archive"]):
            unit = complete(folder / "selection" / f"candidate_{i:03d}")
            if unit is None:
                space(root)
                started = time.perf_counter()
                episodes = search.evaluate(a, cfg["selection_seeds"], sc, encoder)
                unit = save_unit(folder / "selection" / f"candidate_{i:03d}", {
                    "selection.json": {"episodes": episodes, "mean": float(np.mean([r["return"] for r in episodes])),
                        "seconds": time.perf_counter() - started, "pid": os.getpid()}}, {"adjacency": a.astype(np.uint8)})
                produced += 1
            np.testing.assert_array_equal(arrays(unit)["adjacency"], a)
            scores.append(read(unit / "selection.json")["mean"])
            progress(root, "selecting_original_performance", current_network_seed=seed, candidates_scored=len(scores))
            if limit is not None and produced >= limit:
                return
        index = choose_candidate(scores)
        adjacency = state["archive"][index]
        screen = complete(folder / "screening")
        if screen is None:
            space(root)
            rows = search.evaluate(adjacency, cfg["screen_seeds"], sc, encoder)
            screen = save_unit(folder / "screening", {"screen.json": {"episodes": rows,
                "mean": float(np.mean([r["return"] for r in rows])), "selected_index": index,
                "candidate_scores": scores, "pid": os.getpid(), "created_utc": now()}})
            produced += 1
        sm = read(screen / "screen.json")
        if sm["selected_index"] != index or sm["candidate_scores"] != scores:
            raise AssertionError("Screening candidate changed")
        mean = sm["mean"]
        eligible = mean >= cfg["screen_mean_minimum"]
        if eligible:
            weights = adjacency * (.6 * np.where(sc.neuron_types == -1, -1., 1.))[None, :]
            np.testing.assert_array_equal(weights, UnifiedSNNController(sc, adjacency, encoder, ControllerProtocol()).W)
            fingerprint = weight_signature(weights)
            known = old | {read(check_ref(root, n["reference"]) / "network.json")["weights_sha256"]
                           for n in current_accepted if n["network_seed"] != seed}
            if fingerprint in known:
                raise AssertionError("Newly selected network duplicates an old or accepted signed graph")
            parent = root / "networks" / f"n{seed}"
            if complete(parent) is None:
                save_unit(parent, {"network.json": {"network_seed": seed, "selected_index": index,
                    "candidate_scores": scores, "screen_mean": mean, "weights_sha256": fingerprint,
                    "training_generations": state["generation"], "training_episodes": state["evaluations"],
                    "screening": receipt(screen, root), "selected_using_prediction_accuracy": False,
                    "encoder_sha256": sha(root / "normalization/encoder.json"), "created_utc": now()}},
                    {"a0": adjacency.astype(np.uint8), "w0": weights, "types": sc.neuron_types, "modules": sc.module_labels})
        save_unit(folder / "result", {"result.json": {"network_seed": seed, "eligible": eligible,
            "screen_mean": mean, "training_episodes": state["evaluations"], "selected_index": index,
            "screening": receipt(screen, root), "created_utc": now()}})
        progress(root, "network_screening_complete", current_network_seed=seed, latest_screen_mean=mean,
                 latest_eligible=eligible)
        print(f"screen {seed}: mean {mean}; eligible {eligible}; accepted {len(accepted(root, cfg))}/8", flush=True)
        if limit is not None and produced >= limit:
            return
    networks = accepted(root, cfg)
    status = "eligible_networks_frozen" if len(networks) == cfg["target_networks"] else "insufficient_eligible_networks"
    save_unit(root / "training_gate", {"gate.json": {"status": status, "networks": networks,
        "attempts_completed": count_training_attempts(root, cfg), "config_sha256": sha(root / "config.json"),
        "prediction_count": count(root, "predictions"), "truth_count": count(root, "truth"), "created_utc": now()}})
    progress(root, status)


def count_training_attempts(root, cfg):
    return sum(complete(root / "training" / f"n{seed}" / "result") is not None for seed in cfg["evolution_seeds"])
