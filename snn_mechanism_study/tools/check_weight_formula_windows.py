"""Small prediction-first replay from archived M1 states, without environment steps."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from snn_mechanism_study.experiments.e1_m1.common import complete_unit, load_encoder, verify_unit
from snn_mechanism_study.experiments.e1_m1.dynamics import window
from snn_mechanism_study.experiments.e5e_automatic_protection_model import AutomaticMemory


STUDY = Path(__file__).resolve().parents[1]
RC1 = STUDY / "results/M1_robustness_RC1_20261116_v1"
OUT = STUDY / "docs/plans/_checks/weight-formula-three-window-pilot"
NETS = tuple(range(261300100, 261300108))
START = 20
WINDOWS = 3
SALT = 2026111803
ARMS = tuple((name, delete) for name in ("U0", "Uminus", "H2") for delete in (False, True))
KEYS = ("pre", "post", "spikes", "counts", "actions")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def key(net):
    return f"n{net}_b00"


def arm_id(name, delete):
    return f"{name}_{'d20' if delete else 'd0'}"


def pack(traces):
    out = {}
    for name, trace in traces.items():
        for field, array in trace.items():
            out[f"{name}__{field}"] = array
    return out


def trace_rows():
    return {k: [] for k in KEYS}


def append_row(rows, action, counts, pre, post, spikes):
    for k, value in zip(KEYS, (pre, post, spikes, np.asarray(counts, int), action)):
        rows[k].append(value)


def frozen_model(w0, w1, v0, obs, enc):
    actor = AutomaticMemory(w0, w1, v0, "automatic")
    rows = trace_rows()
    for x in obs:
        a, c, trace = actor.forward(enc.encode(x) * 1.0 / 5.0)
        append_row(rows, a, c, trace["dense_v_pre"], trace["dense_v_post"], trace["dense_spikes"])
    return {k: np.asarray(v) for k, v in rows.items()}


def exact_model(w, v0, obs, enc):
    rows = trace_rows()
    v = v0.copy()
    for x in obs:
        a, c, v, trace = window(w, enc, v, x, record=True)
        append_row(rows, a, c, trace["v_pre"], trace["v_post"], trace["spikes"])
    return {k: np.asarray(v) for k, v in rows.items()}


def field(w0, net):
    rng = np.random.default_rng(np.random.SeedSequence([SALT, net]))
    g = np.abs(w0)
    for sign in (1, -1):
        mask = np.sign(w0) == sign
        draw = rng.uniform(-1., 1., size=int(mask.sum()))
        if len(draw) < 2:
            continue
        draw -= draw.mean()
        peak = np.abs(draw).max()
        if peak:
            g[mask] = .6 * (1. + .5 * draw / peak)
        assert abs(g[mask].sum() - abs(w0[mask]).sum()) < 1e-12
    return g


def setup():
    plan = read(RC1 / "plan.json")
    sources = [RC1 / "plan.json", RC1 / "normalization/encoder.json", Path(__file__).resolve()]
    inputs, skipped = {}, []
    for n in NETS:
        k = key(n)
        entry = plan["networks"][str(n)]
        net = Path(plan["network_root"]) / entry["unit"]
        assert sha(net / "completion.json") == entry["completion_sha256"]
        verify_unit(net)
        base = complete_unit(RC1 / "truth" / f"A_{k}_d0")
        lesion = complete_unit(RC1 / "structures/A" / k)
        assert base is not None and lesion is not None
        for unit in (net, base, lesion):
            sources.extend(unit / file for file in ("completion.json", "curves.npz"))
        with np.load(net / "curves.npz", allow_pickle=False) as z:
            w0 = z["w0"]
        assert w0.shape == (128, 128) and np.isin(w0, [-.6, 0., .6]).all()
        with np.load(base / "curves.npz", allow_pickle=False) as z:
            obs = z["observations"][START:START + WINDOWS]
            if len(obs) != WINDOWS:
                skipped.append(n)
                continue
            v0 = z["start_v"][START]
        with np.load(lesion / "curves.npz", allow_pickle=False) as z:
            pairs = z["selected_d4"]
        assert len(pairs) == int(.2 * np.count_nonzero(w0[8:126, 8:126]))
        assert np.all((8 <= pairs) & (pairs < 126)) and np.all(w0[tuple(pairs.T)] != 0)
        assert len(np.unique(pairs, axis=0)) == len(pairs)
        mask = np.zeros_like(w0, dtype=bool)
        mask[tuple(pairs.T)] = True
        inputs[k] = dict(w0=w0, v0=v0, obs=obs, mask=mask, h2=field(w0, n))
    for file in (
        "e1_m1/dynamics.py", "e5e_automatic_protection_model.py", "e5e_boundary_protection_model.py",
        "e5_predictive_correction/model.py", "e6_long_memory/model.py", "e6_risk_retention/model.py",
    ):
        sources.append(STUDY / "experiments" / file)
    return inputs, {str(p): sha(p) for p in sources}, skipped


def matrices(data, name, delete):
    w0 = data["w0"]
    present = w0 != 0.
    g = data["h2"] if name == "H2" else np.where(present, .45 if name == "Uminus" else .6, 0.)
    d = data["mask"] if delete else np.zeros_like(present)
    w1 = np.where(d, 0., np.sign(w0) * g)
    e = np.where(d, w0, 0.)
    h = np.where(d, 0., np.sign(w0) * (g - np.abs(w0)))
    assert np.array_equal(w1 != 0, present & ~d)
    np.testing.assert_allclose(w1, w0 - e + h, rtol=0, atol=1e-15)
    return w1, e, h


def forecast():
    OUT.mkdir(parents=True, exist_ok=False)
    inputs, pins, skipped = setup()
    save_json(OUT / "criteria.json", dict(
        created_utc=now(), networks=NETS, skipped_short_prefix=skipped,
        start_after=START, windows=WINDOWS, arms=ARMS, heterogeneity_seed_salt=SALT,
        data_and_source_sha256=pins, environment_steps=0, training=0,
        primary="frozen AutomaticMemory with actual W; scope is fixed input and reused backgrounds",
        ablation="hold W at the U0 amplitudes with matched deletion; exact native arithmetic",
        metrics=["output spike mismatches", "output count errors", "action errors",
                 "W5/W8 residuals", "teacher-forced direct-H ablation"],
    ))
    np.savez_compressed(OUT / "inputs.npz", **pack(inputs))
    enc = load_encoder(RC1 / "normalization")
    forecasts = {}
    for k, data in inputs.items():
        for name, delete in ARMS:
            w1, _, _ = matrices(data, name, delete)
            tag = f"{k}_{arm_id(name, delete)}"
            forecasts[tag] = frozen_model(data["w0"], w1, data["v0"], data["obs"], enc)
    np.savez_compressed(OUT / "forecasts.npz", **pack(forecasts))
    save_json(OUT / "forecast_seal.json", dict(
        sealed_utc=now(), branches=len(forecasts),
        sha256={name: sha(OUT / name) for name in ("criteria.json", "inputs.npz", "forecasts.npz")},
    ))
    print(f"Forecasts sealed: {len(forecasts)} branches")


def unpack(file):
    blocks = {}
    with np.load(file, allow_pickle=False) as z:
        for token in z.files:
            block, field_name = token.split("__", 1)
            blocks.setdefault(block, {})[field_name] = z[token]
    return blocks


def error(pred, actual):
    output_diff = pred["spikes"][..., -2:] != actual["spikes"][..., -2:]
    counts_diff = abs(pred["counts"][:, -2:] - actual["counts"][:, -2:])
    return dict(
        output_spike_errors=int(output_diff.sum()),
        output_count_abs_error=int(counts_diff.sum()),
        actions_wrong=int(np.count_nonzero(pred["actions"] != actual["actions"])),
        pre_voltage_max=float(np.max(abs(pred["pre"] - actual["pre"]))),
    )


def ledger(reference, actual, w1, e, h):
    post_diff = actual["post"] - reference["post"]
    start_diff = np.concatenate((np.zeros_like(post_diff[:1, -1:]), post_diff[:-1, -1:]))
    prev_v_diff = np.concatenate((start_diff, post_diff[:, :-1]), axis=1)
    prev_ref_s = np.pad(reference["spikes"][:, :-1], ((0, 0), (1, 0), (0, 0))).astype(float)
    prev_s1 = np.pad(actual["spikes"][:, :-1], ((0, 0), (1, 0), (0, 0))).astype(float)
    h_term = prev_ref_s @ h.T
    ds = (prev_s1 - prev_ref_s) @ w1.T
    delta = actual["pre"] - reference["pre"]
    predicted = .8 * prev_v_diff - prev_ref_s @ e.T + h_term + ds
    reset = (~actual["spikes"]) * delta - (actual["spikes"].astype(float) - reference["spikes"]) * reference["pre"]
    omitted_pre = actual["pre"] - h_term
    # Diagnose robust one-step threshold changes, not a free-running forecast.
    stable = (np.abs(actual["pre"] - .4) > 1e-12) & (np.abs(omitted_pre - .4) > 1e-12)
    omitted = stable & ((omitted_pre >= .4) != actual["spikes"])
    residual = float(np.max(abs(delta - predicted)))
    reset_residual = float(np.max(abs(actual["post"] - reference["post"] - reset)))
    assert residual < 1e-12 and reset_residual < 1e-12
    return dict(W5_max_residual=residual, W8_max_residual=reset_residual,
                direct_H_max=float(np.max(abs(h_term))),
                omit_H_threshold_errors=int(omitted.sum()),
                omit_H_output_threshold_errors=int(omitted[..., -2:].sum()))


def row_summary(rows):
    return dict(
        branches=len(rows), windows=len(rows) * WINDOWS,
        exact_action_branches=sum(row["weighted"]["actions_wrong"] == 0 for row in rows),
        exact_output_branches=sum(row["weighted"]["output_spike_errors"] == 0 for row in rows),
        weighted_actions_wrong=sum(row["weighted"]["actions_wrong"] for row in rows),
        ignore_strength_actions_wrong=sum(row["ignored"]["actions_wrong"] for row in rows),
        weighted_output_spike_errors=sum(row["weighted"]["output_spike_errors"] for row in rows),
        ignore_strength_output_spike_errors=sum(row["ignored"]["output_spike_errors"] for row in rows),
        weighted_output_count_abs_error=sum(row["weighted"]["output_count_abs_error"] for row in rows),
        ignore_strength_output_count_abs_error=sum(row["ignored"]["output_count_abs_error"] for row in rows),
        omit_H_threshold_errors=sum(row["ledger"]["omit_H_threshold_errors"] for row in rows),
        omit_H_output_threshold_errors=sum(row["ledger"]["omit_H_output_threshold_errors"] for row in rows),
        W5_max_residual=max(row["ledger"]["W5_max_residual"] for row in rows),
        W8_max_residual=max(row["ledger"]["W8_max_residual"] for row in rows),
    )


def validate():
    seal = read(OUT / "forecast_seal.json")
    assert not (OUT / "summary.json").exists() and not (OUT / "native.npz").exists()
    for name, digest in seal["sha256"].items():
        assert sha(OUT / name) == digest
    criteria = read(OUT / "criteria.json")
    for path, digest in criteria["data_and_source_sha256"].items():
        assert sha(Path(path)) == digest
    inputs, predictions = (unpack(OUT / name) for name in ("inputs.npz", "forecasts.npz"))
    assert len(predictions) == seal["branches"] == len(inputs) * len(ARMS)
    started = now()
    enc = load_encoder(RC1 / "normalization")
    rows, truths = [], {}
    for k, data in inputs.items():
        native = {}
        for name, delete in ARMS:
            w1, _, _ = matrices(data, name, delete)
            native[name, delete] = exact_model(w1, data["v0"], data["obs"], enc)
        for name, delete in ARMS:
            tag = f"{k}_{arm_id(name, delete)}"
            w1, e, h = matrices(data, name, delete)
            t = native[name, delete]
            truths[tag] = t
            ignored = native["U0", delete]
            rows.append(dict(branch=tag, configuration=name, deleted=delete,
                             weighted=error(predictions[tag], t), ignored=error(ignored, t),
                             ledger=ledger(native["U0", False], t, w1, e, h),
                             actual_actions=t["actions"].tolist(),
                             weighted_actions=predictions[tag]["actions"].tolist(),
                             ignored_actions=ignored["actions"].tolist(),
                             actual_output_counts=t["counts"][:, -2:].tolist(),
                             ignored_output_counts=ignored["counts"][:, -2:].tolist()))
    assert rows
    np.savez_compressed(OUT / "native.npz", **pack(truths))
    summary = dict(
        truth_started_utc=started, forecast_seal_sha256=sha(OUT / "forecast_seal.json"),
        native_sha256=sha(OUT / "native.npz"), baseline_archived_inputs=True,
        environment_steps=0, truth_branches=len(rows), skipped=criteria["skipped_short_prefix"],
        global_stats=row_summary(rows),
        changed_strength=row_summary([r for r in rows if r["configuration"] != "U0"]),
        by_arm={arm_id(name, delete): row_summary([r for r in rows
                if (r["configuration"], r["deleted"]) == (name, delete)]) for name, delete in ARMS},
        rows=rows,
    )
    save_json(OUT / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("forecast", "validate"))
    args = parser.parse_args()
    (forecast if args.phase == "forecast" else validate)()
