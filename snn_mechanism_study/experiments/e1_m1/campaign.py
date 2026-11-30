"""Resumable one-worker pilot, with immutable generations and episodes."""

import io
import time
import traceback
import unittest
from .common import (
    np, gym, ObservationEncoder, now, config, verify_run, scaffold, load_encoder,
    npz, read_json, write_json, run_lock, sha256, new_unit, complete_unit,
    seal, ensure_disk,
    digest,
)
from . import search
from .dynamics import record_episode, history_probes
from .analysis import analyze_network
from snn_mechanism_study.experiments.e0_m1.campaign_process import process_identity


class Paused(Exception):
    pass


def update(root, state):
    state["updated_at_utc"] = now()
    write_json(root / "progress.json", state)
    lines = ["# E1 M1 先导进度", "", f"状态：{state['status']}；阶段：{state['phase']}。",
             f"已完成先导网络：{len(state['accepted'])}；当前种子：{state.get('current_seed', '无')}。", "",
             "| 进化种子 | 状态 | 完整代 | 已记训练回合 | 筛查均值 |", "| --- | --- | ---: | ---: | ---: |"]
    for seed, value in state["attempts"].items():
        lines.append(f"| {seed} | {value.get('status', 'pending')} | {value.get('generation', 0)} | {value.get('training_episodes', 0)} | {value.get('screen_mean', '')} |")
        if value.get("report"):
            lines.append(f"\n[种子 {seed} 中文报告]({(root / value['report'] / 'report_zh.md').as_posix()})\n")
    if state.get("error"):
        lines += ["", "运行已停止，错误及已有结果均保留，见 progress.json。"]
    lines += ["", "本次为 E1 先导，不是 E6 正式独立检验。没有设置开机任务。"]
    (root / "progress_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def request_pause(root, after_generation=None):
    from uuid import uuid4
    cfg = read_json(root / "config.json")
    if after_generation is not None and not cfg["development"]:
        raise ValueError("Numeric pause threshold is for acceptance only")
    token = uuid4().hex
    write_json(root / "control_requests" / (token + ".json"), {"id": token, "after_generation": after_generation})


def check_pause(root, state, generation=0):
    for path in sorted((root / "control_requests").glob("*.json")):
        value = read_json(path)
        if value["id"] in state["acknowledged_pause"]:
            continue
        if value["after_generation"] is not None and generation < value["after_generation"]:
            continue
        state["acknowledged_pause"].append(value["id"])
        raise Paused()


def unit(root, parent, cfg, state, action):
    existing = complete_unit(parent)
    if existing is not None:
        return existing
    check_pause(root, state, state.get("current_generation", 0))
    ensure_disk(root, cfg)
    folder = new_unit(parent)
    started = time.perf_counter()
    action(folder)
    write_json(folder / "runtime.json", {"elapsed_seconds": time.perf_counter() - started})
    seal(folder)
    return folder


def gate(root, cfg, state):
    from . import test_e1
    from snn_mechanism_study.experiments.e0_m1 import test_e0_m1, test_full_e0, test_batch_campaign
    folder = new_unit(root / "startup_checks")
    log = io.StringIO()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_e0_m1, test_full_e0, test_batch_campaign, test_e1))
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (folder / "tests.txt").write_text(log.getvalue(), encoding="utf-8")
    write_json(folder / "summary.json", {"tests": result.testsRun, "passed": result.wasSuccessful()})
    seal(folder)
    if not result.wasSuccessful():
        raise RuntimeError("Startup checks failed; no training was started")
    state["startup_checks"] = str(folder.relative_to(root)).replace("\\", "/")


def normalization(folder, cfg):
    env = gym.make("CartPole-v1")
    rng = np.random.RandomState(cfg["normalization_action_seed"])
    all_obs, obs_rows, next_rows, actions, seeds = [], [], [], [], []
    try:
        for seed in cfg["normalization_seeds"]:
            obs, _ = env.reset(seed=seed)
            all_obs.append(obs.copy())
            for _ in range(500):
                action = int(rng.randint(0, 2))
                obs_rows.append(obs.copy())
                obs, _, terminated, truncated, _ = env.step(action)
                all_obs.append(obs.copy())
                next_rows.append(obs.copy())
                actions.append(action)
                seeds.append(seed)
                if terminated or truncated:
                    break
    finally:
        env.close()
    values = np.asarray(all_obs, dtype=np.float64)
    sigma = values.std(0)
    sigma[sigma < 1e-8] = 1.0
    encoder = ObservationEncoder(values.mean(0), sigma, clip=cfg["normalization_clip"], input_gain=cfg["input_gain"])
    encoder.save(folder / "encoder.json")
    npz(folder / "random_policy.npz", observations=obs_rows, next_observations=next_rows, actions=actions, episode_seed=seeds, statistics_observations=values)
    write_json(folder / "normalization.json", {"episodes": len(cfg["normalization_seeds"]), "steps": len(actions), "random_policy_only": True})


def train(root, attempt, cfg, progress, seed, sc, encoder):
    current = search.initialize(seed, cfg)
    previous_hash = None
    total_gens = cfg["training_budget_cap"] // (cfg["pop_size"] * cfg["episodes_per_candidate"])
    for gen in range(1, total_gens + 1):
        parent = attempt / "generations" / f"gen_{gen:04d}"
        folder = complete_unit(parent)
        if folder is not None:
            if read_json(folder / "parent.json")["previous_completion_sha256"] != previous_hash:
                raise ValueError("Generation checkpoint chain mismatch")
            current = search.load_checkpoint(folder, cfg)
            if current["generation"] != gen:
                raise ValueError("Generation checkpoint index mismatch")
        else:
            check_pause(root, progress, current["generation"])
            ensure_disk(root, cfg)
            folder = new_unit(parent)
            started = time.perf_counter()
            current, rows = search.generation(current, cfg, lambda a, s: search.evaluate(a, s, sc, encoder))
            search.save_checkpoint(folder, current, rows, previous_hash)
            write_json(folder / "runtime.json", {"elapsed_seconds": time.perf_counter() - started})
            seal(folder)
        previous_hash = sha256(folder / "completion.json")
        progress["current_generation"] = gen
        item = progress["attempts"][str(seed)]
        item.update(generation=gen, training_episodes=current["evaluations"], status="training", last_generation_seconds=read_json(folder / "runtime.json")["elapsed_seconds"])
        update(root, progress)
        check_pause(root, progress, gen)
    return current


def select(root, attempt, cfg, state, search_state, sc, encoder):
    scores = []
    for i, adjacency in enumerate(search_state["archive"]):
        def action(folder, a=adjacency):
            rows = search.evaluate(a, cfg["selection_seeds"], sc, encoder)
            write_json(folder / "episodes.json", rows)
            npz(folder / "adjacency.npz", adjacency=a.astype(np.uint8))
        folder = unit(root, attempt / "selection" / f"candidate_{i:03d}", cfg, state, action)
        with np.load(folder / "adjacency.npz", allow_pickle=False) as data:
            if not np.array_equal(data["adjacency"], adjacency):
                raise ValueError("Selection candidate differs from final archive")
        scores.append(float(np.mean([r["return"] for r in read_json(folder / "episodes.json")])))
    best = int(np.argmax(scores))
    adjacency = search_state["archive"][best]
    def selected(folder):
        npz(folder / "network.npz", adjacency=adjacency.astype(np.uint8), neuron_types=sc.neuron_types, module_labels=sc.module_labels)
        write_json(folder / "selection.json", {"candidate_scores": scores, "selected_index": best, "selection_mean": scores[best]})
    folder = unit(root, attempt / "selected", cfg, state, selected)
    with np.load(folder / "network.npz", allow_pickle=False) as data:
        if not np.array_equal(data["adjacency"], adjacency):
            raise ValueError("Selected network mismatch")
    return adjacency


def worker(root):
    root = root.resolve()
    with run_lock(root):
        cfg = verify_run(root)
        state = read_json(root / "progress.json")
        if state["status"] in ("completed", "development_completed", "insufficient_eligible_networks"):
            return 0
        state.update(status="running", phase="startup", process=process_identity(__import__("os").getpid()), error=None)
        state["sessions"].append({"started_at_utc": now(), "process": state["process"]})
        update(root, state)
        try:
            gate(root, cfg, state)
            state["phase"] = "normalization"
            update(root, state)
            folder = unit(root, root / "normalization", cfg, state, lambda f: normalization(f, cfg))
            encoder = load_encoder(folder)
            for seed in cfg["evolution_seeds"]:
                if len(state["accepted"]) >= cfg["target_networks"]:
                    break
                key = str(seed)
                if seed in state["accepted"]:
                    continue
                attempt = root / "attempts" / key
                attempt.mkdir(exist_ok=True)
                sc = scaffold(seed)
                state["current_seed"] = seed
                state["current_generation"] = 0
                state["attempts"].setdefault(key, {})
                state["phase"] = "training"
                update(root, state)
                search_state = train(root, attempt, cfg, state, seed, sc, encoder)
                state["phase"] = "selection"
                update(root, state)
                adjacency = select(root, attempt, cfg, state, search_state, sc, encoder)
                def screening(f): write_json(f / "episodes.json", search.evaluate(adjacency, cfg["screen_seeds"], sc, encoder))
                screen = unit(root, attempt / "screening", cfg, state, screening)
                mean = float(np.mean([r["return"] for r in read_json(screen / "episodes.json")]))
                state["attempts"][key]["screen_mean"] = mean
                if mean < cfg["screen_mean_minimum"]:
                    state["attempts"][key]["status"] = "screen_failed"
                    update(root, state)
                    continue
                state["phase"] = "task_records_and_probes"
                state["attempts"][key]["status"] = "recording"
                update(root, state)
                for episode_seed in cfg["record_seeds"]:
                    def record(f, s=episode_seed):
                        arrays, metadata = record_episode(adjacency, sc, encoder, s)
                        npz(f / "trajectory.npz", **arrays)
                        write_json(f / "episode.json", metadata)
                    record_folder = unit(root, attempt / "records" / str(episode_seed), cfg, state, record)
                    metadata = read_json(record_folder / "episode.json")
                    if (metadata["episode_seed"] != episode_seed or metadata["adjacency_sha256"] != digest(adjacency.astype(np.uint8).tobytes())
                        or metadata["encoder_stats_hash"] != encoder.stats_hash() or metadata["scaffold_type_hash"] != sc.type_hash()):
                        raise ValueError("Task record identity differs from the requested network or episode")
                    def probe(f):
                        with np.load(record_folder / "trajectory.npz", allow_pickle=False) as data:
                            arrays = {k: data[k] for k in ("actions", "start_v", "observations", "counts")}
                        responses, metadata = history_probes(adjacency, sc, encoder, arrays, cfg["probe_decision_index"], cfg["probe_windows"])
                        npz(f / "responses.npz", **responses)
                        write_json(f / "probe.json", metadata)
                    unit(root, attempt / "probes" / str(episode_seed), cfg, state, probe)
                    state["attempts"][key]["recorded_episodes"] = len([s for s in cfg["record_seeds"] if complete_unit(attempt / "records" / str(s))])
                    update(root, state)
                state["phase"] = "pilot_analysis"
                update(root, state)
                folder = unit(root, attempt / "analysis", cfg, state, lambda f: analyze_network(f, attempt, cfg, seed))
                state["attempts"][key].update(status="completed", report=str(folder.relative_to(root)).replace("\\", "/"))
                state["accepted"].append(seed)
                update(root, state)
            state["phase"] = "finished"
            state["status"] = ("development_completed" if cfg["development"] else "completed") if len(state["accepted"]) == cfg["target_networks"] else "insufficient_eligible_networks"
        except Paused:
            state["status"] = "paused"
        except KeyboardInterrupt:
            state["status"] = "interrupted"
        except Exception:
            state["status"] = "failed"
            state["error"] = traceback.format_exc()
            print(state["error"], flush=True)
        state["sessions"][-1].update(finished_at_utc=now(), status=state["status"])
        update(root, state)
        return 1 if state["status"] == "failed" else 0
