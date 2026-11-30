"""Frozen configuration and immutable, hash-checked execution units."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[3]
STUDY = PROJECT / "snn_mechanism_study"
sys.path.insert(0, str(PROJECT / "code"))

import gymnasium as gym
import numpy as np
from experiments_v2.core.protocol import ControllerProtocol, TASK_SPECS, TopologyBudget
from experiments_v2.core.encoder import ObservationEncoder
from experiments_v2.core.scaffold import NeuronScaffold
from experiments_v2.core.controller import UnifiedSNNController
from experiments_v2.core.connection_mask import build_allowed_mask
from experiments_v2.topology_search.topology_ops import (
    init_population, mutate_edge_swap, tournament_select, verify_topology_invariants,
)
from snn_mechanism_study.experiments.e0_m1.full_io import read_json, write_json, run_lock, sha256

PROTOCOL = STUDY / "protocols/E1_M1_pilot_v1_20261022.md"


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def config(development=False):
    return {
        "schema": "E1-M1-pilot-v1", "development": development,
        "study_date": "2026-10-22", "model": "M1-L", "task": "CartPole-v1",
        "evolution_seeds": list(range(261022100, 261022108)) if not development else [261027000],
        "target_networks": 4 if not development else 1,
        "normalization_seeds": list(range(261022200, 261022300)) if not development else [261027001, 261027002, 261027003, 261027004],
        "normalization_action_seed": 261022300,
        "train_seeds": list(range(261023000, 261023100)),
        "selection_seeds": list(range(261024000, 261024010)),
        "screen_seeds": list(range(261025000, 261025020)),
        "record_seeds": list(range(261026000, 261026010)),
        "screen_mean_minimum": 450 if not development else 0,
        "training_budget_cap": 20000 if not development else 240,
        "pop_size": 30, "elite": 6, "tournament": 3, "mutation_lambda": 2.0,
        "episodes_per_candidate": 4, "rotation_generations": 5, "archive_limit": 30,
        "edge_count": TopologyBudget().edge_count(), "normalization_clip": 3.0, "input_gain": 8.0,
        "record_fit_episodes": 6, "record_audit_episodes": 4,
        "probe_decision_index": 20, "probe_windows": 6,
        "ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0],
        "minimum_free_bytes": 5 * 1024**3,
        "numeric_threads": 1, "formal_confirmation": False,
    }


def source_files():
    paths = list((STUDY / "experiments/e1_m1").glob("*.py"))
    paths += list((STUDY / "experiments/e0_m1").glob("*.py"))
    paths += list((PROJECT / "code/experiments_v2/core").glob("*.py"))
    paths += list((PROJECT / "code/experiments_v2/topology_search").glob("*.py"))
    paths += [PROJECT / "code/experiments_v2/__init__.py", PROTOCOL]
    return sorted(set(paths))


def create_run(development=False):
    tag = "acceptance" if development else "pilot"
    root = STUDY / "results" / ("E1_M1_" + tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6])
    root.mkdir(parents=True)
    cfg = config(development)
    write_json(root / "config.json", cfg)
    hashes = {}
    for source in source_files():
        relative = source.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        hashes[relative.as_posix()] = sha256(source)
    write_json(root / "manifest.json", {
        "created_at_utc": now(), "config_sha256": sha256(root / "config.json"),
        "source_sha256": hashes, "python": sys.version, "numpy": np.__version__,
        "gymnasium": gym.__version__, "protocol_sha256": sha256(PROTOCOL),
    })
    for name in ("logs", "launches", "control_requests", "attempts", "launch_guard"):
        (root / name).mkdir()
    write_json(root / "progress.json", {"status": "created", "phase": "startup", "accepted": [], "attempts": {}, "acknowledged_pause": [], "sessions": []})
    return root


def verify_run(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    if sha256(root / "config.json") != manifest["config_sha256"]:
        raise ValueError("Frozen configuration changed")
    for relative, expected in manifest["source_sha256"].items():
        if sha256(PROJECT / relative) != expected or sha256(root / "execution_sources" / relative) != expected:
            raise ValueError("Source changed: " + relative)
    if (manifest["python"], manifest["numpy"], manifest["gymnasium"]) != (sys.version, np.__version__, gym.__version__):
        raise ValueError("Execution environment changed")
    for marker in root.rglob("completion.json"):
        if "execution_sources" not in marker.relative_to(root).parts:
            verify_unit(marker.parent)
    return read_json(root / "config.json")


def npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def new_unit(parent):
    parent = Path(parent)
    folder = parent / ("attempt_" + uuid4().hex)
    folder.mkdir(parents=True)
    return folder


def seal(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.name != "completion.json":
            with path.open("r+b") as stream:
                stream.flush()
                os.fsync(stream.fileno())
            files[path.name] = sha256(path)
    write_json(folder / "completion.json", {"finished_at_utc": now(), "files": files})
    return sha256(folder / "completion.json")


def verify_unit(folder):
    value = read_json(folder / "completion.json")
    for name, expected in value["files"].items():
        if Path(name).name != name or sha256(folder / name) != expected:
            raise ValueError("Unit artifact integrity failure: " + str(folder / name))
    return value


def complete_unit(parent):
    paths = sorted(Path(parent).glob("attempt_*/completion.json"))
    if not paths:
        return None
    for path in paths:
        verify_unit(path.parent)
    # A second completed attempt should never silently replace the first one.
    first = read_json(paths[0])["files"]
    if any(read_json(p)["files"] != first for p in paths[1:]):
        raise ValueError("Conflicting complete attempts: " + str(parent))
    return paths[0].parent


def ensure_disk(root, cfg):
    if shutil.disk_usage(root).free < cfg["minimum_free_bytes"]:
        raise RuntimeError("Less than 5 GiB free space; experiment stopped")


def scaffold(seed):
    return NeuronScaffold.from_seed(seed, TASK_SPECS["CartPole"], ControllerProtocol())


def load_encoder(folder):
    value = read_json(folder / "encoder.json")
    encoder = ObservationEncoder(np.array(value["mu"]), np.array(value["sigma"]), clip=value["clip"], input_gain=value["input_gain"])
    if encoder.stats_hash() != value["stats_hash"]:
        raise ValueError("Encoder integrity mismatch")
    return encoder


def rng_json(rng):
    algorithm, keys, pos, gaussian, cached = rng.get_state()
    return {"algorithm": algorithm, "keys": keys.tolist(), "position": pos, "gaussian": gaussian, "cached": cached}


def restore_rng(value):
    rng = np.random.RandomState()
    rng.set_state((value["algorithm"], np.array(value["keys"], dtype=np.uint32), value["position"], value["gaussian"], value["cached"]))
    return rng
