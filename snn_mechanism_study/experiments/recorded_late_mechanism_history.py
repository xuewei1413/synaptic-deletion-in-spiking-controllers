"""Conditional accounting of recorded history, not a simulated state intervention."""

from pathlib import Path
import shutil
import numpy as np

from .e3c_formula_audit_v2.run import read,sha,complete,save_unit
from .e5d_new_parents.storage import arrays,check_ref


def history_components(a,b,w0,wd,n):
    components=np.zeros((3,128))
    pre_parts=np.zeros((n,20,3,128)); maximum=0.
    for w in range(n):
        s0=sd=np.zeros(128)
        for k in range(20):
            du=components*.8
            du[0]+=-(w0-wd)@s0
            du[1]+=wd@(sd-s0)
            pre_parts[w,k]=du
            actual=b['dense_v_pre'][w,k]-a['dense_v_pre'][w,k]
            maximum=max(maximum,float(np.max(np.abs(du.sum(axis=0)-actual))))
            s0=a['dense_spikes'][w,k].astype(float); sd=b['dense_spikes'][w,k].astype(float)
            components=du*(1-sd)[None,:]
            components[2]-=(sd-s0)*a['dense_v_pre'][w,k]
            post=b['dense_v_post'][w,k]-a['dense_v_post'][w,k]
            maximum=max(maximum,float(np.max(np.abs(components.sum(axis=0)-post))))
    assert maximum<1e-12
    return pre_parts,maximum


def run():
    study=Path(__file__).resolve().parents[1]
    root=study/'results/M1_late_response_synthesis_20261109_v1'; source=study/'results/M1_layer_rule_holdout_20261108_v1'
    manifest=read(root/'manifest.json'); assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    summary,plan=read(root/'summary.json'),read(source/'plan.json')
    details={}; max_residual=0.; all_accounts=carry_accounts=0
    for row in summary['records']:
        aid,gid=row['trial'],row['graph']
        a=arrays(complete(source/'truth'/f'{aid}_z_closed_loop')); b=arrays(complete(source/'truth'/f'{aid}_{gid}_closed_loop'))
        weights=arrays(check_ref(source,plan['graphs'][gid])); n=row['timeline']['common_input_windows_including_first_action']
        parts,residual=history_components(a,b,weights['w0'],weights['wd'],n); max_residual=max(max_residual,residual)
        selected=[]
        for x in row['event_accounts']:
            if x['neuron']<126: continue
            for parent in x['incoming_events']:
                y=parent.get('source_event_account')
                if not y: continue
                all_accounts+=1
                if abs(y['window_start_carry_in_pre_fixed_event_gates'])<=1e-12: continue
                carry_accounts+=1
                w,k,j=y['window_one']-1,y['tick_one']-1,y['neuron']
                p=parts[w,k,:,j]
                selected.append({'output_event_window_one':x['window_one'],'output_event_tick_one':x['tick_one'],'output_neuron':x['neuron'],
                    'parent':y,'parent_to_output_input_change':parent['propagated_input'],
                    'accumulated_deleted_input_component':float(p[0]),'accumulated_event_propagation_component':float(p[1]),
                    'accumulated_reset_difference_component':float(p[2]),'sum_minus_actual_delta':float(p.sum()-(y['pre_deleted']-y['pre_original']))})
        details[row['pair_id']]={'cross_window_output_parent_accounts':selected,'component_identity_max_residual':residual}
    result={'pair_details':details,'source_sha256':sha(Path(__file__)),'summary_sha256':sha(root/'summary.json'),
        'component_identity_max_residual':max_residual,'output_parent_accounts':all_accounts,'cross_window_output_parent_accounts':carry_accounts,
        'decomposition_is_conditional_on_recorded_event_gates_not_independent_causal_effects':True,'consecutive_state_age_is_not_single_pulse_age':True,
        'new_model_rollouts':0,'new_environment_steps':0,'new_truth':0,'new_fit':0}
    assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    old=complete(root/'history_accounting')
    if old: assert read(old/'history.json')==result
    else: old=save_unit(root/'history_accounting',{'history.json':result})
    dest=root/'history_sources'; dest.mkdir(exist_ok=True)
    if not (dest/Path(__file__).name).exists(): shutil.copy2(Path(__file__),dest/Path(__file__).name)
    assert sha(dest/Path(__file__).name)==sha(Path(__file__))
    print(old); print('HISTORY_RESIDUAL',max_residual,'CROSS_WINDOW_PARENTS',carry_accounts,'/',all_accounts)
    for pair,entry in details.items():
        if not pair.startswith(('a07_','a15_')): continue
        for x in entry['cross_window_output_parent_accounts']:
            print(pair,'parent',x['parent']['neuron'],'window',x['parent']['window_one'],
                'components',[x[k] for k in ('accumulated_deleted_input_component','accumulated_event_propagation_component','accumulated_reset_difference_component')])


if __name__=='__main__': run()
