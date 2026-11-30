"""Independent local ledgers and recorded CartPole transition checks."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .e5d_new_parents.storage import arrays, check_ref, complete, read, receipt, save_unit, sha


def physical_update(state, action, params):
    x, velocity, angle, angular_velocity = state
    force = params["force_mag"] if action == 1 else -params["force_mag"]
    cosine, sine = np.cos(angle), np.sin(angle)
    temp = (force + params["polemass_length"] * np.square(angular_velocity) * sine) / params["total_mass"]
    angular_acceleration = (params["gravity"] * sine - cosine * temp) / (
        params["length"] * (4. / 3. - params["masspole"] * np.square(cosine) / params["total_mass"]))
    acceleration = temp - params["polemass_length"] * angular_acceleration * cosine / params["total_mass"]
    assert params["kinematics_integrator"] == "euler"
    dt = params["tau"]
    return np.asarray((x + dt * velocity, velocity + dt * acceleration,
                       angle + dt * angular_velocity, angular_velocity + dt * angular_acceleration))


def run(root, source):
    reconstruction = complete(root / "reconstruction")
    mechanism = complete(root / "mechanism")
    assert reconstruction and mechanism
    z = arrays(reconstruction)
    report = read(mechanism / "report.json")
    manifest = read(complete(root / "manifest") / "manifest.json")
    assert all(sha(Path(path)) == digest for path, digest in manifest["files"].items())
    roots = report["clean_projection_roots_in_ancestry"]
    assert [(v["q"], v["neuron"]) for v in roots] == [(4059, 57)]
    assert all(v["recorded_dependency_path"] is None for v in report["paths_from_first_hidden_to_outputs"])
    pp = z["p_dense_v_pre"].reshape(-1, 128)
    tp = z["t_dense_v_pre"].reshape(-1, 128)
    ps = z["p_dense_spikes"].reshape(-1, 128).astype(int)
    ts = z["t_dense_spikes"].reshape(-1, 128).astype(int)
    effective = z["p_effective_v_post"].reshape(-1, 128)
    raw = z["p_dense_v_post"].reshape(-1, 128)
    tv = z["t_dense_v_post"].reshape(-1, 128)
    residuals = {}

    def equal(name, actual, expected):
        residual = float(np.abs(np.asarray(actual) - expected).max())
        assert residual <= 1e-12, (name, actual, expected)
        residuals[name] = residual

    equal("root_pre", [pp[4059, 57], tp[4059, 57]], [.6, .6])
    equal("root_raw_reset", [raw[4059, 57], tv[4059, 57]], [0., 0.])
    equal("root_projection", effective[4059, 57] - raw[4059, 57], -.48)
    assert ps[4059, 57] == ts[4059, 57] == 1
    equal("first_57_error_decay", pp[4069, 57] - tp[4069, 57], -.48 * .8 ** 10)
    equal("second_57_phase_error", pp[4075, 57] - tp[4075, 57],
          -.48 * .8 ** 16 + tp[4069, 57] * .8 ** 6)
    assert (ps[4069, 57], ts[4069, 57], ps[4075, 57], ts[4075, 57]) == (0, 1, 1, 0)
    for q, j, sources in ((4076, 9, [57]), (4076, 44, [57]), (4077, 26, [44]),
                           (4077, 68, [9]), (4078, 68, [26]), (4082, 127, [109]),
                           (4082, 38, [109]), (4083, 94, [38]), (4084, 126, [94])):
        delta = z["wd"][j] * (ps[q - 1] - ts[q - 1])
        assert np.flatnonzero(delta).tolist() == sources
        history = .8 * (effective[q - 1, j] - tv[q - 1, j])
        equal(f"edge_{q}_{j}", pp[q, j] - tp[q, j], history + delta.sum())
    equal("109_two_sources", pp[4078, 109] - tp[4078, 109], 1.2)
    equal("109_before_reset", pp[4079, 109] - tp[4079, 109], .8 * 1.2 + .6)
    equal("109_cross_window_raw_states", [effective[4079, 109], tv[4079, 109]], [0., -.864])
    equal("109_state_not_spike_carry", pp[4081, 109] - tp[4081, 109], .864 * .8 ** 2)
    assert ps[4081, 109] == 1 and ts[4081, 109] == 0
    assert z["p_counts"][204, -2:].tolist() == [16, 18]
    assert z["t_counts"][204, -2:].tolist() == [17, 17]
    assert int(np.argmax(z["p_counts"][204, -2:])) == 1
    assert int(np.argmax(z["t_counts"][204, -2:])) == 0
    summary = read(source / "summary.json")
    decision = next(v for v in summary["decisions"] if v["case"] == "v04")
    case = next(v for v in summary["cases"] if v["id"] == "v04")
    punit = check_ref(source, decision["candidate_forecasts"]["legacy"])
    tunit = check_ref(source, summary["raw_results"]["v04_legacy"]["record"])
    p, t = arrays(punit), arrays(tunit)
    params = read(check_ref(source, case["input"]) / "input.json")["checkpoint"]["parameters"]
    assert len(t["actions"]) == 221
    assert np.flatnonzero(p["actions"][:221] != t["actions"]).tolist() == [204]
    np.testing.assert_array_equal(p["environment_states"][:204], t["environment_states"][:204])
    for label, record in (("forecast", p), ("truth", t)):
        residual = 0.
        for i in range(1, 221):
            expected = physical_update(record["environment_states"][i - 1], int(record["actions"][i]), params)
            residual = max(residual, float(np.abs(record["environment_states"][i] - expected).max()))
        assert residual <= 1e-12
        residuals[label + "_recorded_physics"] = residual
    assert t["environment_states"][220, 2] > params["theta_threshold_radians"]
    assert abs(t["environment_states"][220, 0]) < params["x_threshold"]
    assert abs(p["environment_states"][220, 2]) < params["theta_threshold_radians"]
    own = Path(__file__)
    archive = root / "execution_sources/experiments" / own.name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(own, archive)
    assert sha(own) == sha(archive)
    result = {"reconstruction": receipt(reconstruction, root), "mechanism": receipt(mechanism, root),
              "source_sha256": sha(own), "independent_identity_residuals": residuals,
              "critical_clean_projection": roots[0], "first_global_hidden_error_not_in_output_ancestry": True,
              "only_action_difference_in_shared221_windows": 204,
              "before_action205": t["environment_states"][203].tolist(),
              "after_action205_forecast": p["environment_states"][204].tolist(),
              "after_action205_truth": t["environment_states"][204].tolist(),
              "at_window221_forecast": p["environment_states"][220].tolist(),
              "at_window221_truth": t["environment_states"][220].tolist(),
              "parameters": params, "environment_step_calls": 0, "new_truth_branches": 0,
              "local_term_checks_are_not_closed_loop_restoration": True}
    assert all(sha(Path(path)) == digest for path, digest in manifest["files"].items())
    old = complete(root / "independent_review")
    if old:
        assert read(old / "review.json") == result
    else:
        old = save_unit(root / "independent_review", {"review.json": result})
    print("verified local ledger and 440 recorded physical transitions; no environment step")
    print(residuals)
    print(old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.source.resolve())
