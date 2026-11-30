"""New logging and mechanism extraction around the frozen M1 calculation."""

from copy import deepcopy
import numpy as np
from .e1_m1.dynamics import window
from .e2_m1.environment import clone
from .e5e_automatic_protection_model import AutomaticMemory
from .structure_state_cross_core import trajectory_metrics


def scaled_snapshot(base,scale):
    if scale not in (1.,2.): raise ValueError('Unregistered scale')
    cp=deepcopy(base); state=np.asarray(base['state'],float)*scale
    cp['state']=state.tolist(); cp['observation']=state.astype(np.float32).tolist()
    assert cp['wrappers'][0]['fields']['_elapsed_steps']==0
    return cp


def run_branch(w0,wd,snapshot,encoder,prediction):
    actor=AutomaticMemory(w0,wd,np.zeros(128),'automatic') if prediction else None
    state=np.zeros(128); rows={}; env,obs=clone(snapshot)
    try:
        for _ in range(500):
            initial=actor.state() if actor else state.copy()
            if actor:
                action,counts,tr=actor.forward(encoder.encode(obs)/5.)
                final=actor.state()
                values={k:tr[k] for k in ('dense_v_pre','dense_v_post','dense_spikes','dense_synaptic','effective_v_post','reference_pre','reference_post','reference_spikes')}
                values.update(guard_saved=tr['guard_saved_mask'],guard_incoming=tr['guard_incoming_mask'],core_mask=tr['base_correction_mask'],memory_mask=tr['memory_mask'])
            else:
                action,counts,state,tr=window(wd,encoder,state,obs,True); final=state.copy()
                values={'dense_'+k:v for k,v in tr.items()}
                values.update(effective_v_post=tr['v_post'],guard_saved=np.zeros((20,128),bool),guard_incoming=np.zeros((20,128),bool),core_mask=np.zeros((20,128),bool),memory_mask=np.zeros((20,128),bool))
            before=np.asarray(env.unwrapped.state).copy(); clock=env._elapsed_steps; observation=obs.copy()
            obs,reward,terminated,truncated,_=env.step(int(action))
            values.update(observations=observation,start_v=initial,window_final_v=final,actions=action,counts=np.asarray(counts,dtype=float),
                environment_states=before,elapsed_steps=clock,environment_state_after=np.asarray(env.unwrapped.state).copy(),
                next_observations=obs.copy(),rewards=reward,terminated=terminated,truncated=truncated)
            after=np.asarray(env.unwrapped.state)
            values.update(cart_margin=2.4-abs(after[0]),angle_margin=12*np.pi/180-abs(after[2]),
                cart_outward_speed=np.sign(after[0])*after[1],angle_outward_speed=np.sign(after[2])*after[3],
                compression_injection=values['effective_v_post']-values['dense_v_post'])
            for key,value in values.items(): rows.setdefault(key,[]).append(np.array(value,copy=True))
            if terminated or truncated: break
    finally: env.close()
    data={k:np.asarray(v) for k,v in rows.items()}
    return data,trajectory_metrics(data,'closed_loop')


def location(mask):
    pos=np.argwhere(mask)
    return None if not len(pos) else {'window_zero':int(pos[0,0]),'tick_zero':int(pos[0,1]),'window_one':int(pos[0,0])+1,'tick_one':int(pos[0,1])+1}


def previous(data,w,k):
    return (data['start_v'][w] if k==0 else data['effective_v_post'][w,k-1],
            np.zeros(128) if k==0 else data['dense_spikes'][w,k-1].astype(float))


def ledger(a,b,w0,wd,w,k,j,parents=True):
    va,sa=previous(a,w,k); vb,sb=previous(b,w,k)
    h=.8*(vb[j]-va[j]); d=-(w0-wd)[j]*sa; p=wd[j]*(sb-sa)
    ua,ub=float(a['dense_v_pre'][w,k,j]),float(b['dense_v_pre'][w,k,j])
    assert abs(ub-ua-h-d.sum()-p.sum())<1e-12
    terms={'history':float(h),'deletion':float(d.sum()),'propagation':float(p.sum())}
    maximum=max(abs(x) for x in terms.values())
    dominant=sorted(key for key,value in terms.items() if maximum>1e-12 and maximum-abs(value)<=1e-12)
    carry=(.8**(k+1))*float(b['start_v'][w,j]-a['start_v'][w,j]) if not b['dense_spikes'][w,:k,j].any() else 0.
    out={'window_zero':w,'tick_zero':k,'window_one':w+1,'tick_one':k+1,'neuron':j,'original_pre':ua,'deleted_pre':ub,
        'spike_delta':int(b['dense_spikes'][w,k,j])-int(a['dense_spikes'][w,k,j]),'terms':terms,'dominant_terms':dominant,
        'term_signs':{key:0 if abs(value)<=1e-12 else 1 if value>0 else -1 for key,value in terms.items()},
        'fixed_gate_window_start_carry':carry,'incoming':[]}
    for source in np.flatnonzero((d!=0)|(p!=0)):
        src=int(source); item={'source':src,'deleted_input':float(d[src]),'event_input':float(p[src])}
        if parents and k>0 and p[src]!=0: item['parent']=ledger(a,b,w0,wd,w,k-1,src,False)
        out['incoming'].append(item)
    return out


def extract(a,b,w0,wd):
    common=min(len(a['actions']),len(b['actions'])); differences=np.flatnonzero(a['actions'][:common]!=b['actions'][:common])
    first_action=int(differences[0]) if len(differences) else None
    n=first_action+1 if first_action is not None else common
    for field in ('observations','environment_states','elapsed_steps'): np.testing.assert_array_equal(a[field][:n],b[field][:n])
    sp=a['dense_spikes'][:n]!=b['dense_spikes'][:n]
    active=np.zeros((n,20),bool); direct=np.zeros_like(active); net=np.zeros((n,20)); total=np.zeros_like(net); residual=0.
    for w in range(n):
        for k in range(20):
            va,sa=previous(a,w,k); vb,sb=previous(b,w,k)
            d=-(w0-wd)@sa; p=wd@(sb-sa); h=.8*(vb-va)
            error=b['dense_v_pre'][w,k]-a['dense_v_pre'][w,k]-h-d-p
            residual=max(residual,float(np.max(np.abs(error))))
            total[w,k]=np.abs((w0-wd)*sa[None,:]).sum(); net[w,k]=np.abs(d).sum()
            active[w,k]=total[w,k]>0; direct[w,k]=np.max(np.abs(d))>1e-12
    assert residual<1e-12
    out_event=location(sp[:,:,-2:].any(axis=2)); selected=set()
    if out_event:
        w,k=out_event['window_zero'],out_event['tick_zero']
        selected.update((w,k,int(j)+126) for j in np.flatnonzero(sp[w,k,-2:]))
    if first_action is not None:
        selected.update((first_action,int(k),int(j)+126) for k,j in np.argwhere(sp[first_action,:,-2:]))
    accounts=[ledger(a,b,w0,wd,w,k,j) for w,k,j in sorted(selected)]
    # Fixed disturbed spike gates partition carried state; this is accounting, not isolated causation.
    components={key:np.zeros(128) for key in ('deletion','propagation','reset','compression')}
    wanted={}
    for x in accounts: wanted.setdefault((x['window_zero'],x['tick_zero'],x['neuron']),[]).append(x)
    for account in accounts:
        for item in account['incoming']:
            if 'parent' in item:
                x=item['parent']; wanted.setdefault((x['window_zero'],x['tick_zero'],x['neuron']),[]).append(x)
    for w in range(n):
        for k in range(20):
            va,sa=previous(a,w,k); vb,sb=previous(b,w,k)
            for (ow,ok,j),items in wanted.items():
                if (ow,ok)==(w,k):
                    for account in items:
                        account['history_components']={key:float(.8*value[j]) for key,value in components.items()}
                        assert abs(sum(account['history_components'].values())-account['terms']['history'])<1e-12
            sd=b['dense_spikes'][w,k].astype(float); delta_s=sd-a['dense_spikes'][w,k]
            for key in components: components[key]=.8*(1-sd)*components[key]
            components['deletion']+=(1-sd)*(-(w0-wd)@sa)
            components['propagation']+=(1-sd)*(wd@(sb-sa))
            components['reset']-=delta_s*a['dense_v_pre'][w,k]
            components['compression']+=b['effective_v_post'][w,k]-b['dense_v_post'][w,k]-(a['effective_v_post'][w,k]-a['dense_v_post'][w,k])
            assert np.max(np.abs(sum(components.values())-(b['effective_v_post'][w,k]-a['effective_v_post'][w,k])))<1e-12
    m0=a['counts'][:n,127]-a['counts'][:n,126]; md=b['counts'][:n,127]-b['counts'][:n,126]
    dist=np.where(m0>0,m0,1-m0); pressure=np.where(m0>0,m0-md,md-m0)/dist
    np.testing.assert_array_equal(pressure>=1,a['actions'][:n]!=b['actions'][:n])
    ci=np.flatnonzero(np.any(a['counts'][:n,-2:]!=b['counts'][:n,-2:],axis=1))
    return {'same_input_prefix_windows':n,'first_action_window_zero':first_action,'first_action_window_one':None if first_action is None else first_action+1,
        'first_hidden_event':location(sp[:,:,8:126].any(axis=2)),'first_output_event':out_event,
        'first_output_current':location(np.any(np.abs(a['dense_synaptic'][:n,:,-2:]-b['dense_synaptic'][:n,:,-2:])>1e-12,axis=2)),
        'first_deleted_active':location(active),'first_nonzero_net_deleted':location(direct),'first_count_window_one':int(ci[0])+1 if len(ci) else None,
        'first_action_right_censored':first_action is None,'prefix_accounting_max_residual':residual,'event_accounts':accounts,
        'margin_original':m0.astype(int).tolist(),'margin_deleted':md.astype(int).tolist(),'readout_pressure':pressure.tolist(),
        'first6_shared_input_windows':min(6,n),'no_old_six_window_risk_probability_applied':True,
        'deleted_net_absolute_sum_per_tick':net.tolist(),'deleted_edge_absolute_sum_per_tick':total.tolist()}


def event_map(features):
    result={}
    for x in features['event_accounts']:
        key=f"{x['window_zero']}:{x['tick_zero']}:{x['neuron']}"
        result[key]=x
    return result


def compare_features(predicted,actual):
    a,b=event_map(predicted),event_map(actual); shared=sorted(set(a)&set(b))
    parents_a={f"{key}:{p['source']}":p['parent'] for key,x in a.items() for p in x['incoming'] if 'parent' in p}
    parents_b={f"{key}:{p['source']}":p['parent'] for key,x in b.items() for p in x['incoming'] if 'parent' in p}
    common=sorted(set(parents_a)&set(parents_b))
    return {'output_event_keys_predicted':sorted(a),'output_event_keys_actual':sorted(b),'output_event_set_exact':set(a)==set(b),
        'parent_event_keys_predicted':sorted(parents_a),'parent_event_keys_actual':sorted(parents_b),'parent_event_set_exact':set(parents_a)==set(parents_b),
        'output_ledger_labels_exact':set(a)==set(b) and all(a[k]['dominant_terms']==b[k]['dominant_terms'] and a[k]['term_signs']==b[k]['term_signs'] for k in shared),
        'parent_ledger_labels_exact':set(parents_a)==set(parents_b) and all(parents_a[k]['dominant_terms']==parents_b[k]['dominant_terms'] and parents_a[k]['term_signs']==parents_b[k]['term_signs'] for k in common),
        'shared_parent_accounts':len(common),'parent_dominant_labels_correct':sum(parents_a[k]['dominant_terms']==parents_b[k]['dominant_terms'] for k in common),
        'parent_term_value_max_error':max((abs(parents_a[k]['terms'][t]-parents_b[k]['terms'][t]) for k in common for t in ('history','deletion','propagation')),default=0.)}
