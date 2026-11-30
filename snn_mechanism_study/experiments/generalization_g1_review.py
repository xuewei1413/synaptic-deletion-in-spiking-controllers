"""Saved-record review; no reset, environment step or controller forward calls."""

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np


STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY / "results/M1_generalization_G0_G1_20261111_v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def unit(parent):
    paths = list(Path(parent).glob("attempt_*/completion.json"))
    if len(paths) != 1:
        raise ValueError("Expected one sealed unit: " + str(parent))
    folder = paths[0].parent
    c = read(paths[0])
    for name, digest in c["files"].items():
        assert Path(name).name == name and sha(folder / name) == digest
    return folder


def arrays(folder):
    with np.load(folder / "curves.npz", allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def env_after(states, actions):
    x, xd, th, td = np.asarray(states).T
    force = np.where(np.asarray(actions) == 1, 10., -10.)
    st, ct = np.sin(th), np.cos(th)
    temp = (force + .05 * np.square(td) * st) / 1.1
    ta = (9.8 * st - ct * temp) / (.5 * (4./3. - .1 * np.square(ct) / 1.1))
    xa = temp - .05 * ta * ct / 1.1
    return np.stack((x + .02*xd, xd + .02*xa, th + .02*td, td + .02*ta), axis=1)


def audit_native(data, weights, enc, require_end=True):
    pre = data["threshold_pre"]
    n = len(pre)
    assert pre.shape == (n, 20, 128) and 0 < n <= 500
    s = np.unpackbits(data["spikes_packed"], count=128, axis=-1, bitorder="little").astype(bool)
    np.testing.assert_array_equal(s, pre >= .4)
    post = np.where(s, 0., pre)
    previous_v = np.concatenate((data["start_v"][:, None, :], post[:, :-1, :]), axis=1)
    previous_s = np.concatenate((np.zeros((n, 1, 128)), s[:, :-1, :].astype(float)), axis=1)
    calculated = .8 * previous_v
    calculated += previous_s @ weights.T
    calculated[:, :, :8] += data["encoded_drive"][:, None, :] / 5.
    residual = float(np.max(np.abs(calculated - pre)))
    assert residual <= 1e-12
    np.testing.assert_array_equal(post[:, -1], data["window_final_v"])
    np.testing.assert_array_equal(data["start_v"][0], np.zeros(128))
    np.testing.assert_array_equal(data["start_v"][1:], data["window_final_v"][:-1])
    np.testing.assert_array_equal(s.sum(axis=1), data["counts"])
    np.testing.assert_array_equal(np.argmax(data["counts"][:, -2:], axis=1), data["actions"])
    obs = data["observations"]
    np.testing.assert_array_equal(obs, data["environment_states"].astype(np.float32))
    np.testing.assert_array_equal(data["next_observations"], data["environment_state_after"].astype(np.float32))
    np.testing.assert_array_equal(data["environment_states"][1:], data["environment_state_after"][:-1])
    z = (obs.astype(float) - np.array(enc["mu"])) / np.array(enc["sigma"])
    clipped = np.clip(z, -enc["clip"], enc["clip"])
    drive = np.empty((n, 8))
    drive[:, ::2] = enc["input_gain"] * np.maximum(clipped, 0)
    drive[:, 1::2] = enc["input_gain"] * np.maximum(-clipped, 0)
    np.testing.assert_array_equal(z, data["preclip_z"])
    np.testing.assert_array_equal(drive, data["encoded_drive"])
    np.testing.assert_array_equal(np.abs(z) > enc["clip"], data["clipped_coordinate_mask"])
    env_residual = float(np.max(np.abs(env_after(data["environment_states"], data["actions"]) - data["environment_state_after"])))
    assert env_residual <= 1e-12
    after = data["environment_state_after"]
    physical = (np.abs(after[:, 0]) > 2.4) | (np.abs(after[:, 2]) > 12*np.pi/180)
    np.testing.assert_array_equal(physical, data["terminated"])
    np.testing.assert_array_equal(data["elapsed_steps"], np.arange(n))
    np.testing.assert_array_equal(data["rewards"], np.ones(n))
    assert not data["terminated"][:-1].any() and not data["truncated"][:-1].any()
    if require_end:
        assert bool(data["truncated"][-1]) == (n == 500)
        assert bool(data["terminated"][-1] or data["truncated"][-1])
    return dict(native_residual=residual, environment_residual=env_residual,
        steps=n, failed=bool(physical[-1]), completed=bool(n == 500 and not physical[-1]))


def bootstrap(results):
    rng = np.random.default_rng(96111101)
    complete, time = np.zeros((8, 16, 4)), np.zeros((8, 16, 4))
    distributions = ("D0", "Dtheta", "Domega", "Dv")
    for r in results:
        i, j, k = r["network_seed"] - 261300100, r["base_index"], distributions.index(r["distribution"])
        complete[i, j, k], time[i, j, k] = r["completed"], r["steps"] / 500.
    macro_c, macro_t, per_c = [], [], []
    for _ in range(10000):
        bases = (np.arange(8)[:, None] + 8*rng.integers(0, 2, (8, 2))).ravel()
        parents = rng.integers(0, 8, 8)
        cm, tm = complete[:, bases].mean(axis=1), time[:, bases].mean(axis=1)
        macro_c.append(cm[parents].mean(axis=0))
        macro_t.append(tm[parents].mean(axis=0))
        per_c.append(cm)
    mc, mt, pc = np.array(macro_c), np.array(macro_t), np.array(per_c)
    interval = lambda x: np.quantile(x, [.025, .975], axis=0).T.tolist()
    return dict(replicates=10000, seed=96111101,
        macro_completion_mean=complete.mean(axis=(0, 1)).tolist(),
        macro_completion_95=interval(mc), macro_normalized_duration_mean=time.mean(axis=(0, 1)).tolist(),
        macro_normalized_duration_95=interval(mt),
        paired_completion_change_from_D0_mean=(complete.mean(axis=(0, 1))-complete.mean(axis=(0, 1))[0]).tolist(),
        paired_completion_change_from_D0_95=interval(mc-mc[:, :1]),
        per_mother_completion_95=np.quantile(pc, [.025, .975], axis=0).transpose(1, 2, 0).tolist(),
        interpretation="Descriptive paired two-level/sign-stratified bootstrap; eight mothers, not a universal rate")


def review(root):
    manifest, plan = read(root / "manifest.json"), read(root / "plan.json")
    assert all(sha(Path(p)) == h for p, h in manifest["pinned"].items())
    assert sha(root / "plan.json") == manifest["plan_sha256"]
    assert sha(root / "config.json") == manifest["config_sha256"]
    unit(root / "truth_gate")
    pu = unit(root / "prediction_gate")
    prediction_seal = datetime.fromisoformat(read(pu / "completion.json")["finished_at_utc"])
    enc = read(root / "normalization/encoder.json")
    source = Path(plan["source_network_root"])
    wcache = {}
    rows, max_neural, max_env, signed_zeros = [], 0., 0., 0
    first_input, first_counts, first_actions = {}, {}, {}
    result_reservations = {"forecasts": set(), "truth": set()}
    for branch in plan["branches"]:
        key, seed = branch["id"], branch["network_seed"]
        if seed not in wcache:
            folder = source / branch["network_reference"]["unit"]
            assert sha(folder / "completion.json") == branch["network_reference"]["completion_sha256"]
            with np.load(folder / "curves.npz", allow_pickle=False) as z:
                wcache[seed] = z["w0"].copy()
        aunit, bunit = unit(root / "forecasts" / key), unit(root / "truth" / key)
        prediction, actual = arrays(aunit), arrays(bunit)
        assert set(prediction) == set(actual)
        for field in actual:
            a, b = prediction[field], actual[field]
            assert a.dtype == b.dtype and a.shape == b.shape
            np.testing.assert_array_equal(a, b)
            if a.dtype.kind == "f":
                signed_zeros += int(np.count_nonzero((a == 0) & (b == 0) & (np.signbit(a) != np.signbit(b))))
        measured = audit_native(actual, wcache[seed], enc)
        max_neural = max(max_neural, measured["native_residual"])
        max_env = max(max_env, measured["environment_residual"])
        record = read(bunit / "record.json")
        for name in ("steps", "failed", "completed"):
            assert measured[name] == record["metrics"][name]
        for mode, folder in (("forecasts", aunit), ("truth", bunit)):
            ref = read(folder / "record.json")["reservation"]
            reserve = root / ref["unit"]
            assert sha(reserve / "completion.json") == ref["completion_sha256"]
            r = read(reserve / "record.json")
            assert r["key"] == key and r["mode"] == mode
            result_reservations[mode].add(ref["unit"])
            if mode == "truth":
                assert prediction_seal <= datetime.fromisoformat(read(reserve / "completion.json")["finished_at_utc"])
        s = np.unpackbits(actual["spikes_packed"][0], count=128, axis=-1, bitorder="little")
        ident = (seed, branch["base_index"], branch["distribution"])
        first_input[ident], first_counts[ident], first_actions[ident] = s[:, :8].copy(), actual["counts"][0].tolist(), int(actual["actions"][0])
        rows.append({**branch, **record["metrics"], "record": str(bunit.relative_to(root))})
        if len(rows) % 32 == 0:
            print("REVIEW", len(rows), "/512", flush=True)
    assert len(rows) == 512
    for mode in ("forecasts", "truth"):
        for key in plan["repeats"]:
            original, repeated = unit(root / mode / key), unit(root / "repeats" / mode / key)
            a, b = arrays(original), arrays(repeated)
            assert set(a) == set(b)
            for field in a:
                assert a[field].dtype == b[field].dtype and a[field].tobytes() == b[field].tobytes()
            ref = read(repeated / "record.json")["reservation"]
            reserve = root / ref["unit"]
            assert sha(reserve / "completion.json") == ref["completion_sha256"]
            assert read(reserve / "record.json")["key"] == key + "__repeat"
            result_reservations[mode].add(ref["unit"])
    budget_results = {}
    for mode in ("forecasts", "truth"):
        counts, prior, reservations = dict(primary=0, repeat=0, retry=0), set(), set()
        for i, parent in enumerate(sorted((root / "budget" / mode).glob("r[0-9]*"))):
            folder = unit(parent)
            r = read(folder / "record.json")
            expected = "retry" if r["key"] in prior else "repeat" if r["key"].endswith("__repeat") else "primary"
            assert r["sequence"] == i and r["mode"] == mode and r["conservative_charge"] == 1 and r["category"] == expected
            prior.add(r["key"])
            counts[expected] += 1
            reservations.add(folder.relative_to(root).as_posix())
        assert counts["primary"] == 512 and counts["repeat"] == 16 and counts["retry"] <= 16 and sum(counts.values()) <= 544
        assert result_reservations[mode] <= reservations
        budget_results[mode] = {**counts, "reserved": sum(counts.values()), "completed": 528,
            "charged_without_completed_result": len(reservations - result_reservations[mode])}
    summary = dict(stage="G0_G1", formal_forecasts=512, formal_truth=512, repeats_each=16,
        known_mothers=8, new_training=0, holdout_states_generated=0,
        exact_values_all_saved_fields=512, signed_zero_bit_differences=signed_zeros,
        maximum_native_residual=max_neural, maximum_environment_residual=max_env,
        budgets=budget_results, by_network_and_distribution=[], input_alias=[], bootstrap=bootstrap(rows),
        scope="Development initial-distribution measurements, not new mothers or a causal generalization mechanism proof",
        no_perturbation_prediction_is_full_reference_replay=True)
    for seed in range(261300100, 261300108):
        for d in ("D0", "Dtheta", "Domega", "Dv"):
            part = [r for r in rows if r["network_seed"] == seed and r["distribution"] == d]
            summary["by_network_and_distribution"].append(dict(network_seed=seed, distribution=d,
                n=16, completed=sum(r["completed"] for r in part), failures=sum(r["failed"] for r in part),
                mean_steps=float(np.mean([r["steps"] for r in part])),
                minimum_steps=min(r["steps"] for r in part),
                mean_clipped_fraction=float(np.mean([r["clipped_coordinate_fraction"] for r in part]))))
    for d in ("Dtheta", "Domega", "Dv"):
        flags = [[np.array_equal(first_input[(seed, b, "D0")], first_input[(seed, b, d)]) for b in range(16)] for seed in range(261300100, 261300108)]
        summary["input_alias"].append(dict(distribution=d, unique_base_pairs=16,
            identical_first_window_input_pattern=int(sum(flags[0])),
            input_alias_same_across_mothers=all(f == flags[0] for f in flags),
            first_action_same_by_mother={str(seed):sum(first_actions[(seed,b,"D0")] == first_actions[(seed,b,d)] for b in range(16)) for seed in range(261300100,261300108)}))
    assert all(sha(Path(p)) == h for p, h in manifest["pinned"].items())
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to((STUDY / "results").resolve()):
        raise ValueError("Review root outside results")
    from .e0_m1.full_io import run_lock
    from .e3c_formula_audit_v2.run import complete, save_unit, write_json
    with run_lock(root):
        if complete(root / "delivery"):
            print("G0/G1 delivery already complete; no new computation")
            return
        summary, rows = review(root)
        for name, value in (("summary.json", summary), ("conditions.json", rows)):
            path = root / name
            if path.exists():
                assert read(path) == value
            else:
                write_json(path, value)
        text = ["# G0/G1初态泛化开发测量结果", "", "512正式预测与512真值、两路各16重复均完成。8个既有母网，没有新训练或多因素组合真值。", "",
            "所有保存字段的预测/真值数值逐项精确一致；浮点符号零差异另列于summary。此轮无编辑，预测包含完整原网参照重放，不作为压缩泛化或因果机制的新证明。", "",
            "| 母网 | 条件 | 完成/16 | 平均步数 | 最短步数 |", "| --- | --- | ---: | ---: | ---: |"]
        for r in summary["by_network_and_distribution"]:
            text.append(f"| {r['network_seed']} | {r['distribution']} | {r['completed']} | {r['mean_steps']:.2f} | {r['minimum_steps']} |")
        text += ["", "## 输入层核对", ""]
        for r in summary["input_alias"]:
            text.append(f"- {r['distribution']}：16个基础配对中，{r['identical_first_window_input_pattern']}个首窗输入发放模式与D0相同；跨母网一致性={r['input_alias_same_across_mothers']}。这是输入事件层描述，不直接等于动作错误。")
        text += ["", "## 解释范围", "", "这里只测单因素开发分布，不能宣称已经找到泛化强弱的因果来源。不同物理坐标单位不相加，背景失败不删，重复回合不当独立母网。", "",
            "完整逐条件、配对/分层区间和预算见summary.json、conditions.json。后续历史交叉、路径干预及DC新组合仍未启动，需要另行授权。", "",
            f"原生神经分账最大残差{summary['maximum_native_residual']:.6g}，物理转移最大残差{summary['maximum_environment_residual']:.6g}；数据来源摘要前后不变。"]
        path = root / "RESULTS_ZH.md"
        content = "\n".join(text) + "\n"
        if path.exists():
            assert path.read_text(encoding="utf-8") == content
        else:
            path.write_text(content, encoding="utf-8")
        result = dict(passed=True, table_and_equation_review=True, external_blind_peer_review=False,
            saved_formal_branches_checked=512, repeated_units_checked=32,
            all_predictions_sealed_before_first_truth=True, conservative_budget_checked=True,
            new_environment_steps=0, new_controller_rollouts=0)
        ru = complete(root / "independent_implementation_review") or save_unit(root / "independent_implementation_review", {"record.json":result})
        save_unit(root / "delivery", {"record.json": dict(summary_sha256=sha(root / "summary.json"),
            report_sha256=sha(root / "RESULTS_ZH.md"), conditions_sha256=sha(root / "conditions.json"),
            review_completion_sha256=sha(ru / "completion.json"))})
        write_json(root / "status.json", dict(stage="completed_reviewed", forecasts=512,
            native_truth=512, forecast_repeats=16, truth_repeats=16, new_training=0, G2_G4_started=False))
    print("G0/G1 COMPLETE: 512+512, 16+16 repeat checks, saved-record review passed", flush=True)


if __name__ == "__main__":
    main()
