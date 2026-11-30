"""Original topology operators with complete generation checkpoints."""

from .common import (
    np, gym, UnifiedSNNController, ControllerProtocol, build_allowed_mask,
    init_population, tournament_select, mutate_edge_swap, verify_topology_invariants,
    rng_json, restore_rng, digest, npz, read_json, write_json,
)


def evaluate(adjacency, seeds, sc, encoder):
    ctrl = UnifiedSNNController(sc, adjacency, encoder, ControllerProtocol())
    env = gym.make("CartPole-v1")
    rows = []
    try:
        for seed in seeds:
            value = ctrl.rollout(env, 500, seed=seed)
            rows.append({"seed": seed, "return": value["total_reward"], "steps": value["n_steps"]})
    finally:
        env.close()
    return rows


def initialize(seed, cfg):
    rng = np.random.RandomState(seed)
    population = init_population(cfg["pop_size"], build_allowed_mask(128, 8, 2), cfg["edge_count"], rng)
    return {"generation": 0, "evaluations": 0, "rng": rng_json(rng), "history": [], "population": np.asarray(population), "archive": np.empty((0, 128, 128))}


def generation(state, cfg, evaluator):
    gen = state["generation"] + 1
    rng = restore_rng(state["rng"])
    count = cfg["episodes_per_candidate"]
    start = ((gen // cfg["rotation_generations"]) * count) % len(cfg["train_seeds"])
    seeds = [cfg["train_seeds"][(start + i) % len(cfg["train_seeds"])] for i in range(count)]
    population = list(state["population"])
    rows, fitness = [], []
    for i, adjacency in enumerate(population):
        result = evaluator(adjacency, seeds)
        if len(result) != count:
            raise ValueError("Missing training episode")
        fitness.append(float(np.mean([r["return"] for r in result])))
        rows.extend({**r, "candidate": i, "generation": gen, "adjacency_sha256": digest(adjacency.astype(np.uint8).tobytes())} for r in result)
    fitness = np.asarray(fitness)
    order = np.argsort(fitness)[::-1]
    archive = list(state["archive"])
    best = population[order[0]]
    if not any(np.array_equal(best, a) for a in archive):
        archive.append(best.copy())
        archive = archive[-cfg["archive_limit"]:]
    next_pop = [population[i].copy() for i in order[:cfg["elite"]]]
    allowed = build_allowed_mask(128, 8, 2)
    while len(next_pop) < cfg["pop_size"]:
        parent = tournament_select(population, fitness, cfg["tournament"], rng)
        next_pop.append(mutate_edge_swap(parent, allowed, rng=rng, lam=cfg["mutation_lambda"]))
    evaluations = state["evaluations"] + len(population) * count
    if evaluations > cfg["training_budget_cap"]:
        raise ValueError("Training episode cap exceeded")
    history = state["history"] + [{"generation": gen, "best": float(fitness.max()), "mean": float(fitness.mean()), "evaluations": evaluations}]
    return {"generation": gen, "evaluations": evaluations, "rng": rng_json(rng), "history": history, "population": np.asarray(next_pop), "archive": np.asarray(archive)}, rows


def save_checkpoint(folder, state, rows, previous_hash):
    npz(folder / "population.npz", population=state["population"].astype(np.uint8), archive=state["archive"].astype(np.uint8))
    write_json(folder / "state.json", {k: v for k, v in state.items() if k not in ("population", "archive")})
    write_json(folder / "episodes.json", rows)
    write_json(folder / "parent.json", {"previous_completion_sha256": previous_hash})


def load_checkpoint(folder, cfg):
    state = read_json(folder / "state.json")
    with np.load(folder / "population.npz", allow_pickle=False) as arrays:
        state.update({k: arrays[k].astype(np.float64) for k in ("population", "archive")})
    if len(state["population"]) != cfg["pop_size"]:
        raise ValueError("Checkpoint population size mismatch")
    allowed = build_allowed_mask(128, 8, 2)
    for adj in [*state["population"], *state["archive"]]:
        ok, why = verify_topology_invariants(adj, allowed, cfg["edge_count"])
        if not ok: raise ValueError(why)
    expected = state["generation"] * cfg["pop_size"] * cfg["episodes_per_candidate"]
    if state["evaluations"] != expected or expected > cfg["training_budget_cap"]:
        raise ValueError("Checkpoint budget identity mismatch")
    restore_rng(state["rng"])
    return state
