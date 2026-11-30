"""Independent completion checks without running any additional branches."""

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from pathlib import Path
import shutil
from snn_mechanism_study.experiments.e1_m1.common import np, read_json, complete_unit, new_unit, seal, sha256, now
from snn_mechanism_study.experiments.e3_m1.io import write_json
from snn_mechanism_study.experiments.e3_a_boundary.storage import verify_run, arrays


def check(root, measurement=None):
    root=root.resolve();plan=verify_run(root);state=read_json(root/"progress.json")
    if plan["kind"]!="calibration" or state["status"]!="calibration_completed":
        raise ValueError("Completed calibration required")
    analysis=complete_unit(root/"analysis")
    summary=read_json(analysis/"summary.json")
    pairs=[]
    behavior_keys=("observations","next_observations","environment_states","environment_state_after",
                   "elapsed_steps","actions","rewards","terminated","truncated")
    for seed in range(261022100,261022104):
        for direction in (0,1):
            def selected(arm):
                return next(c for c in plan["cases"] if c["network_seed"]==seed and c["mode"]=="closed_loop"
                    and c["operation"]["arm"]==arm and c["operation"]["direction"]==direction)
            a,b=selected("aligned"),selected("interface")
            au,bu=(complete_unit(root/"branches"/c["id"]) for c in (a,b))
            da,db=arrays(au/"trajectory.npz"),arrays(bu/"trajectory.npz")
            same_by_key={key:np.array_equal(da[key],db[key]) for key in behavior_keys}
            same=all(same_by_key.values())
            common=min(len(da["actions"]),len(db["actions"]))
            action_diff=np.flatnonzero(da["actions"][:common]!=db["actions"][:common])
            pairs.append(dict(network_seed=seed,direction=direction,behavior_identical=same,
                remaining_steps=len(da["actions"]),aligned_case=a["id"],interface_case=b["id"],
                interface_remaining_steps=len(db["actions"]),same_by_key=same_by_key,
                first_action_difference_between_controls=None if not len(action_diff) else int(action_diff[0])+1,
                output_spikes_different=not np.array_equal(da["dense_spikes"][:,:,-2:],db["dense_spikes"][:,:,-2:])))
    zero=[]
    for case in plan["cases"]:
        if case["is_sham"] and case["mode"]=="closed_loop":
            metrics=read_json(complete_unit(root/"branches"/case["id"])/"metrics.json")
            zero.append(dict(network_seed=case["network_seed"],remaining_steps=metrics["remaining_steps"],
                             termination_kind=metrics["termination_kind"],lost_steps=metrics["lost_steps"]))
    candidate=read_json(root/"measurement_candidate.json")
    anchors=candidate["anchors"]
    cells=[]
    for seed in range(261022100,261022104):
        selected=[a for a in anchors if a["network_seed"]==seed]
        if len(selected)!=8 or any(a["episode_seed"]==261026000 for a in selected):
            raise ValueError("Calibration leakage into anchor selection")
        cells.append(dict(network_seed=seed,anchors=len(selected),distinct_episodes=len({a["episode_seed"] for a in selected}),
            pole_limit_fraction_min=min(a["pole_fraction_of_limit"] for a in selected),
            pole_limit_fraction_max=max(a["pole_fraction_of_limit"] for a in selected),
            baseline_episodes_with_early_termination=sum(a["original_episode_steps"]<500 for a in selected)))
    fixed_windows=1312*20
    closed_windows=sum((500-a["completed_environment_steps"])*43 for a in anchors)
    rates=summary["resource_projection"]
    projection=dict(maximum_selected_fixed_windows=fixed_windows,maximum_selected_closed_windows=closed_windows,
        maximum_selected_total_windows=fixed_windows+closed_windows,
        scaled_trajectory_bytes=(fixed_windows+closed_windows)*rates["observed_bytes_per_window_max"],
        scaled_execution_seconds_range=[(fixed_windows+closed_windows)*rates["observed_seconds_per_window_min"],
                                       (fixed_windows+closed_windows)*rates["observed_seconds_per_window_max"]],
        caveat="Selected-anchor upper horizon, observed unit costs; not a guarantee; final whole-run audit overhead additional")
    prepared=None
    if measurement is not None:
        measurement=measurement.resolve();mp=verify_run(measurement);ms=read_json(measurement/"progress.json")
        if mp["kind"]!="measurement" or mp["anchors"]!=anchors or mp["planned_branches"]!=2688:
            raise ValueError("Prepared measurement differs from registered candidate")
        completed=sum(complete_unit(measurement/"branches"/c["id"]) is not None for c in mp["cases"])
        if completed or ms["status"]!="prepared" or ms["sessions"]:
            raise ValueError("Main measurement unexpectedly started")
        prepared=dict(path=str(measurement),completed_branches=0,planned_branches=2688,
            snapshots=len(mp["anchors"]),status=ms["status"],plan_sha256=sha256(measurement/"plan.json"))
    result=dict(passed=True,checked_at_utc=now(),no_new_simulation=True,calibration_branches=184,
        completed_in_distinct_processes=len({s["pid"] for s in state["sessions"]})>=2,
        resumed_units_unchanged=all(s["resumed_units_unchanged"] for s in state["sessions"]),
        original_zero_closed_loop=zero,strong_vs_interface_pairs=pairs,measurement_anchor_coverage=cells,
        resource_projection=projection,prepared_measurement=prepared,
        source_sha256=sha256(Path(__file__)),analysis_completion_sha256=sha256(analysis/"completion.json"),
        initial_check_note="Initial diagnostic asserted full trajectory identity from equal survival times and stopped; corrected to report differences. No simulation or saved numerical data changed.")
    unit=new_unit(root/"completion_checks")
    shutil.copy2(__file__,unit/"check_source.py")
    shutil.copy2(Path(__file__).with_name("e3_boundary_completion_checks_initial.py"),unit/"initial_check_source.py")
    write_json(unit/"checks.json",result);seal(unit)
    print(dict(passed=True,unit=unit.relative_to(root).as_posix(),checks=result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("directory",type=Path)
    parser.add_argument("--measurement",type=Path)
    args=parser.parse_args();check(args.directory,measurement=args.measurement)
