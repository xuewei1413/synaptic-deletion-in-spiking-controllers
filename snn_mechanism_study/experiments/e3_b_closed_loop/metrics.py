"""Audit actual transitions, pre-divergence correspondence and paired outcomes."""

from snn_mechanism_study.experiments.e1_m1.common import np
from snn_mechanism_study.experiments.e2_m1.environment import clone
from .design import CORE, ENV


def paired_measures(data, reference):
    n, n0 = len(data["actions"]), len(reference["actions"])
    common = min(n,n0)
    diff = data["actions"][:common] != reference["actions"][:common]
    indexes = np.flatnonzero(diff)
    first = None if not len(indexes) else int(indexes[0])+1
    term, trunc = bool(data["terminated"][-1]), bool(data["truncated"][-1])
    kind = "boundary_termination" if term and trunc else "physical_termination" if term else "time_limit" if trunc else "invalid"
    if kind == "invalid":
        raise ValueError("Branch did not finish naturally")
    state_diff = data["environment_state_after"][:common]-reference["environment_state_after"][:common]
    result = {"remaining_steps":n, "reference_steps":n0, "lost_steps":n0-n,
              "remaining_reward":float(data["rewards"].sum()), "reference_reward":float(reference["rewards"].sum()),
              "lost_reward":float(reference["rewards"].sum()-data["rewards"].sum()),
              "D100":float((reference["rewards"][:100].sum()-data["rewards"][:100].sum())/100),
              "termination_kind":kind, "maintained_to_cap":kind=="time_limit",
              "action_changed":bool(diff.any()), "first_action_difference_window":first,
              "action_difference_count":int(diff.sum()), "action0_to_1":int(((reference["actions"][:common]==0)&(data["actions"][:common]==1)).sum()),
              "action1_to_0":int(((reference["actions"][:common]==1)&(data["actions"][:common]==0)).sum()),
              "late_after100_loss":bool(n>100 and n<n0), "common_observed_steps":common}
    for i,name in enumerate(("cart_position","cart_velocity","pole_angle","pole_angular_velocity")):
        absolute = np.abs(data["environment_state_after"][:,i])
        delta = np.abs(state_diff[:,i])
        result.update({name+"_absolute_peak":float(absolute.max()), name+"_difference_peak":float(delta.max()),
                       name+"_difference_peak_first100":float(delta[:100].max()),
                       name+"_difference_mean_last20_common":float(delta[-20:].mean()),
                       name+"_difference_at_end_common":float(delta[-1])})
    return result


def environment_audit(data, ending, snapshot):
    env, obs = clone(snapshot)
    n = len(data["actions"])
    try:
        for wi,action in enumerate(data["actions"]):
            np.testing.assert_array_equal(obs,data["observations"][wi])
            np.testing.assert_array_equal(env.unwrapped.state,data["environment_states"][wi])
            if env._elapsed_steps != data["elapsed_steps"][wi] or env.unwrapped.np_random.bit_generator.state != ending["environment_rng_before"][wi]:
                raise ValueError("Environment clock or RNG mismatch")
            obs,reward,term,trunc,_ = env.step(int(action))
            np.testing.assert_array_equal(obs,data["next_observations"][wi])
            np.testing.assert_array_equal(env.unwrapped.state,data["environment_state_after"][wi])
            if (reward,term,trunc)!=(data["rewards"][wi],data["terminated"][wi],data["truncated"][wi]):
                raise ValueError("Environment outcome mismatch")
            if (term or trunc) != (wi==n-1):
                raise ValueError("Trajectory continued after termination or stopped early")
        if env._elapsed_steps != ending["elapsed_steps_end"] or env.unwrapped.np_random.bit_generator.state != ending["environment_rng_end"]:
            raise ValueError("Environment ending mismatch")
    finally:
        env.close()


def quality(data, ending, snapshot, initial, weights, encoder, op, reference, fixed=None):
    n = len(data["actions"])
    clock = snapshot["wrappers"][0]["fields"]["_elapsed_steps"]
    if not 1<=n<=500-clock or ending["windows"]!=n or not ending["environment_advanced"]:
        raise ValueError("Invalid closed-loop length")
    for key,value in data.items():
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite array: "+key)
    for key in CORE+ENV:
        if len(data[key])!=n:
            raise ValueError("Incomplete record: "+key)
    if data["dense_spikes"].shape!=(n,20,128):
        raise ValueError("Full neural record required")
    np.testing.assert_array_equal(data["counts"],data["dense_spikes"].sum(axis=1))
    np.testing.assert_array_equal(data["dense_counts_after"],np.cumsum(data["dense_spikes"],axis=1))
    np.testing.assert_array_equal(data["actions"],np.argmax(data["counts"][:,-2:],axis=1))
    np.testing.assert_array_equal(data["dense_spikes"],data["dense_v_pre"]>=0.4)
    np.testing.assert_array_equal(data["dense_v_post"][data["dense_spikes"]],0)
    np.testing.assert_array_equal(data["dense_v_post"][~data["dense_spikes"]],data["dense_v_pre"][~data["dense_spikes"]])
    np.testing.assert_array_equal(data["start_v"][0],initial["v"])
    np.testing.assert_array_equal(data["start_v"][1:],data["window_final_v"][:-1])
    np.testing.assert_array_equal(data["window_final_v"],data["dense_v_post"][:,-1])
    np.testing.assert_array_equal(data["observations"][1:],data["next_observations"][:-1])
    np.testing.assert_array_equal(data["environment_states"][1:],data["environment_state_after"][:-1])
    np.testing.assert_array_equal(data["observations"],data["environment_states"].astype(np.float32))
    np.testing.assert_array_equal(data["elapsed_steps"],np.arange(clock,clock+n))
    previous_spikes = np.zeros_like(data["dense_spikes"],dtype=float)
    previous_spikes[:,1:] = data["dense_spikes"][:,:-1]
    current = previous_spikes @ weights.T
    current_error = float(np.max(np.abs(current-data["dense_synaptic"])))
    if current_error>1e-12:
        raise ValueError("Recorded neural current does not follow native spikes")
    np.testing.assert_array_equal(data["dense_synaptic"][:,0],0)
    before = np.empty_like(data["dense_v_post"])
    before[:,0],before[:,1:] = data["start_v"],data["dense_v_post"][:,:-1]
    expected_pre = before*0.8+data["dense_synaptic"]
    drives = np.asarray([encoder.encode(obs)*1.0/5.0 for obs in data["observations"]])
    expected_pre[:,:,:8] += drives[:,None,:]
    phase,target = op["phase"]-1,op["target"]
    expected_delta = np.zeros(128)
    if target is not None:
        expected_delta[target] = op["delta_v"]
    expected_pre[0,phase] += 0.8*expected_delta
    voltage_error = float(np.max(np.abs(expected_pre-data["dense_v_pre"])))
    if voltage_error>1e-12:
        raise ValueError("Unregistered voltage update")
    np.testing.assert_array_equal(data["injection_tick"],[phase+1])
    np.testing.assert_array_equal(data["injection_nominal_delta"][0],expected_delta)
    actual = data["injection_actual_delta"][0]
    np.testing.assert_array_equal(actual[expected_delta==0],0)
    injection_error = float(np.max(np.abs(actual-expected_delta)))
    if injection_error>1e-12:
        raise ValueError("Injection mismatch")
    np.testing.assert_array_equal(data["injection_after"]-data["injection_before"],data["injection_actual_delta"])
    np.testing.assert_array_equal(data["injection_after_leak"],data["injection_after"]*0.8)
    environment_audit(data,ending,snapshot)
    measures = paired_measures(data,reference)
    divergence = measures["first_action_difference_window"]
    cut = min(n,len(reference["actions"])) if divergence is None else divergence
    for key in ("observations","environment_states","elapsed_steps"):
        np.testing.assert_array_equal(data[key][:cut],reference[key][:cut])
    after_cut = cut if divergence is None else cut-1
    for key in ("next_observations","environment_state_after","rewards","terminated","truncated"):
        np.testing.assert_array_equal(data[key][:after_cut],reference[key][:after_cut])
    if op["arm"]=="sham":
        if n!=len(reference["actions"]):
            raise ValueError("Sham lost original steps")
        for key in tuple(k for k in CORE if k!="window_final_filters")+ENV:
            np.testing.assert_array_equal(data[key],reference[key],err_msg="Sham differs: "+key)
    fixed_cut = 0
    if fixed is not None:
        fixed_cut = min(cut,len(fixed["actions"]))
        for key in CORE:
            np.testing.assert_array_equal(data[key][:fixed_cut],fixed[key][:fixed_cut],err_msg="Fixed-prefix differs: "+key)
    return {"passed":True, "current_max_error":current_error, "voltage_max_error":voltage_error,
            "injection_max_error":injection_error, "environment_transitions_checked":n,
            "fixed_input_prefix_windows_checked":fixed_cut, **measures}
