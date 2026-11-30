"""Arithmetic accounting of existing native arrays; no dynamics or environment calls."""

import numpy as np

TOL = 1e-12


def point(w, k):
    return {"window_one": int(w)+1, "tick_one": int(k)+1}


def first(mask):
    indices=np.argwhere(mask)
    return None if not len(indices) else point(*indices[0][:2])


def readout_pressure(c0, cd):
    c0,cd=np.asarray(c0),np.asarray(cd)
    m0=c0[:,1]-c0[:,0]; md=cd[:,1]-cd[:,0]
    distance=np.where(m0>0,m0,1-m0)
    directed=np.where(m0>0,m0-md,md-m0)
    pressure=directed/distance
    np.testing.assert_array_equal(pressure>=1,(m0>0)!=(md>0))
    return m0,md,distance,pressure


def common_prefix(a,b):
    n=min(len(a["actions"]),len(b["actions"]))
    idx=np.flatnonzero(a["actions"][:n]!=b["actions"][:n])
    stop=int(idx[0])+1 if len(idx) else n
    for field in ("observations","environment_states","elapsed_steps"):
        np.testing.assert_array_equal(a[field][:stop],b[field][:stop])
    return stop,int(idx[0])+1 if len(idx) else None


def previous(data,w,k):
    post=data["start_v"][w] if k==0 else data["dense_v_post"][w,k-1]
    spikes=np.zeros(128) if k==0 else data["dense_spikes"][w,k-1].astype(float)
    return post,spikes


def event_ledger(a,b,w0,wd,w,k,j,parents=True):
    v0,s0=previous(a,w,k); vd,sd=previous(b,w,k)
    history=.8*(vd[j]-v0[j]); removed=-(w0-wd)[j]*s0
    propagated=wd[j]*(sd-s0)
    u0,ud=float(a["dense_v_pre"][w,k,j]),float(b["dense_v_pre"][w,k,j])
    residual=ud-u0-history-float(removed.sum())-float(propagated.sum())
    assert abs(residual)<TOL
    ds=int(b["dense_spikes"][w,k,j])-int(a["dense_spikes"][w,k,j])
    start_delta=float(b["start_v"][w,j]-a["start_v"][w,j])
    carry=(.8**(k+1))*start_delta if not b["dense_spikes"][w,:k,j].any() else 0.
    state_age=0
    flat_before=w*20+k-1
    for pos in range(flat_before,-1,-1):
        wi,ki=divmod(pos,20)
        if abs(float(b["dense_v_post"][wi,ki,j]-a["dense_v_post"][wi,ki,j]))<=TOL: break
        state_age+=1
    account={**point(w,k),"neuron":int(j),"pre_original":u0,"pre_deleted":ud,"spike_delta":ds,
        "history":float(history),"removed_net":float(removed.sum()),"propagated_net":float(propagated.sum()),
        "removed_edge_absolute_sum":float(np.abs(removed).sum()),"window_start_delta":start_delta,
        "window_start_carry_in_pre_fixed_event_gates":float(carry),"consecutive_nonzero_post_difference_ticks":state_age,
        "fixed_ledger_without_history_fires":bool(u0+float(removed.sum())+float(propagated.sum())>=.4),
        "fixed_ledger_without_propagation_fires":bool(ud-float(propagated.sum())>=.4),
        "residual":float(residual),"incoming_events":[]}
    for source in np.flatnonzero((removed!=0)|(propagated!=0)):
        source=int(source)
        x={"source":source,"original_spike":int(s0[source]),"deleted_spike":int(sd[source]),
            "removed_input":float(removed[source]),"propagated_input":float(propagated[source]),
            "original_weight":float(w0[j,source]),"deleted_weight":float(wd[j,source])}
        if parents and k>0 and propagated[source]!=0:
            x["source_event_account"]=event_ledger(a,b,w0,wd,w,k-1,source,False)
        account["incoming_events"].append(x)
    return account


def analyze_pair(a,b,f0,fd,w0,wd):
    stop,action=common_prefix(a,b)
    n=stop; e=w0-wd
    shape=(n,20)
    active_edge=np.zeros(shape,bool); direct_net=np.zeros(shape,bool)
    history_out=np.zeros(shape+(2,)); propagated_out=np.zeros_like(history_out)
    deleted_net_l1=np.zeros(shape); deleted_edge_l1=np.zeros(shape)
    max_residual=max_reset=0.
    for wi in range(n):
        for k in range(20):
            v0,s0=previous(a,wi,k); vd,sd=previous(b,wi,k)
            hist=.8*(vd-v0); removed=-e@s0; propagated=wd@(sd-s0)
            actual=b["dense_v_pre"][wi,k]-a["dense_v_pre"][wi,k]
            max_residual=max(max_residual,float(np.max(np.abs(actual-hist-removed-propagated))))
            so=a["dense_spikes"][wi,k].astype(int); st=b["dense_spikes"][wi,k].astype(int)
            reset=(1-st)*actual-(st-so)*a["dense_v_pre"][wi,k]
            max_reset=max(max_reset,float(np.max(np.abs((b["dense_v_post"][wi,k]-a["dense_v_post"][wi,k])-reset))))
            absolute=float(np.abs(e*s0[None,:]).sum())
            active_edge[wi,k]=absolute>0
            direct_net[wi,k]=np.max(np.abs(removed))>TOL
            deleted_net_l1[wi,k]=np.abs(removed).sum(); deleted_edge_l1[wi,k]=absolute
            history_out[wi,k]=hist[-2:]; propagated_out[wi,k]=propagated[-2:]
    assert max_residual<TOL and max_reset<TOL
    spike_difference=a["dense_spikes"][:n]!=b["dense_spikes"][:n]
    current_difference=np.abs(a["dense_synaptic"][:n,:,-2:]-b["dense_synaptic"][:n,:,-2:])>TOL
    output_event=first(spike_difference[:,:,-2:].any(axis=2))
    hidden_event=first(spike_difference[:,:,8:126].any(axis=2))
    count_indices=np.flatnonzero(np.any(a["counts"][:n,-2:]!=b["counts"][:n,-2:],axis=1))
    timeline={"deleted_edge_active":first(active_edge),"nonzero_net_deletion_input":first(direct_net),
        "hidden_spike":hidden_event,"output_current":first(current_difference.any(axis=2)),
        "output_spike":output_event,"output_count_window_one":int(count_indices[0])+1 if len(count_indices) else None,
        "action_window_one":action,"common_input_windows_including_first_action":stop}
    accounts=[]; selected=set()
    if hidden_event:
        w,k=hidden_event["window_one"]-1,hidden_event["tick_one"]-1
        selected.update((w,k,int(j)) for j in np.flatnonzero(spike_difference[w,k,8:126])+8)
    if output_event:
        w,k=output_event["window_one"]-1,output_event["tick_one"]-1
        selected.update((w,k,int(j)) for j in np.flatnonzero(spike_difference[w,k,-2:])+126)
    if action:
        w=action-1
        selected.update((w,int(k),int(j)+126) for k,j in np.argwhere(spike_difference[w,:,-2:]))
    for w,k,j in sorted(selected): accounts.append(event_ledger(a,b,w0,wd,w,k,j))
    c0,cd=a["counts"][:n,-2:],b["counts"][:n,-2:]
    m0,md,distance,pressure=readout_pressure(c0,cd)
    action_detail=None
    if action:
        wi=action-1; changes=spike_difference[wi,:,-2:]
        signed=b["dense_spikes"][wi,:,-2:].astype(int)-a["dense_spikes"][wi,:,-2:].astype(int)
        assert int((signed[:,1]-signed[:,0]).sum())==int(md[wi]-m0[wi])
        action_detail={"window_one":action,"counts_original":c0[wi].astype(int).tolist(),"counts_deleted":cd[wi].astype(int).tolist(),
            "margin_original":int(m0[wi]),"margin_deleted":int(md[wi]),"boundary_distance":int(distance[wi]),
            "directed_readout_pressure":float(pressure[wi]),"output_changed_events":int(changes.sum()),
            "absolute_total_count_change":int(abs(cd[wi].sum()-c0[wi].sum()))}
    whole=min(len(a["actions"]),len(b["actions"]))
    states=b["environment_state_after"]
    fixed_spikes=f0["dense_spikes"][:,:,-2:]!=fd["dense_spikes"][:,:,-2:]
    fixed_counts=f0["counts"][:,-2:]!=fd["counts"][:,-2:]
    full={"original_steps":len(a["actions"]),"deleted_steps":len(b["actions"]),
        "post_action_input_difference_is_feedback_not_same_input_effect":bool(action),
        "all_common_length_action_disagreements":int(np.sum(a["actions"][:whole]!=b["actions"][:whole])),
        "first_action_to_last_recorded_step_gap":len(b["actions"])-action if action else None,
        "min_cart_safety_margin":float(np.min(2.4-np.abs(states[:,0]))),
        "min_angle_safety_margin_radians":float(np.min(12*np.pi/180-np.abs(states[:,2]))),
        "first_action_environment_before":b["environment_states"][action-1].tolist() if action else None,
        "last_environment_after":states[-1].tolist(),
        "first6_output_changed_events":int(fixed_spikes.sum()),
        "first6_count_changed_windows":int(np.any(fixed_counts,axis=1).sum()),
        "first6_action_changed_windows":int(np.sum(f0["actions"]!=fd["actions"])),
        "first6_absolute_count_difference":int(np.abs(fd["counts"][:,-2:]-f0["counts"][:,-2:]).sum())}
    stats={"timeline":timeline,"first_action":action_detail,"event_accounts":accounts,"closed_outcome_descriptors":full,
        "decomposition_max_residual":max_residual,"reset_identity_max_residual":max_reset,
        "deleted_input_cancellation_ratio_shared_prefix":float(deleted_net_l1.sum()/deleted_edge_l1.sum()) if deleted_edge_l1.sum() else None,
        "accounting_not_isolated_node_causal_intervention":True}
    derived={"output_history":history_out,"output_event_propagation":propagated_out,
        "output_pre_delta":b["dense_v_pre"][:n,:,-2:]-a["dense_v_pre"][:n,:,-2:],
        "deleted_net_l1":deleted_net_l1,"deleted_edge_absolute_l1":deleted_edge_l1,
        "original_output_counts":c0,"deleted_output_counts":cd,"original_margin":m0,"deleted_margin":md,
        "readout_boundary_distance":distance,"directed_readout_pressure":pressure}
    return stats,derived
