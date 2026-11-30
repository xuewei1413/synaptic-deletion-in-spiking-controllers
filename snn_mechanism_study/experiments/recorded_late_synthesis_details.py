"""Reverse-time scalar check and readout directions in old fixed-input probes."""

from pathlib import Path
import shutil
import numpy as np

from .e3c_formula_audit_v2.run import read,sha,complete,save_unit
from .e5d_new_parents.storage import arrays,check_ref


def forcing(a,b,e,wd,w,k,j):
    s0=np.zeros(128) if k==0 else a['dense_spikes'][w,k-1].astype(float)
    sd=np.zeros(128) if k==0 else b['dense_spikes'][w,k-1].astype(float)
    return -float(e[j]@s0),float(wd[j]@(sd-s0))


def reverse_account(a,b,e,wd,w,k,j):
    d,p=forcing(a,b,e,wd,w,k,j)
    result=np.array([d,p,0.]); factor=.8
    for pos in range(w*20+k-1,-1,-1):
        wi,ki=divmod(pos,20)
        gate=1-int(b['dense_spikes'][wi,ki,j])
        d,p=forcing(a,b,e,wd,wi,ki,j)
        ds=int(b['dense_spikes'][wi,ki,j])-int(a['dense_spikes'][wi,ki,j])
        result+=factor*np.array([gate*d,gate*p,-ds*a['dense_v_pre'][wi,ki,j]])
        factor*=.8*gate
        if factor==0: break
    return result


def run():
    study=Path(__file__).resolve().parents[1]
    root=study/'results/M1_late_response_synthesis_20261109_v1'; source=study/'results/M1_layer_rule_holdout_20261108_v1'
    manifest=read(root/'manifest.json'); assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    s=read(root/'summary.json'); plan=read(source/'plan.json')
    hu=complete(root/'history_accounting'); hs=read(hu/'history.json')
    details={}; reverse_checks=[]
    for row in s['records']:
        aid,gid=row['trial'],row['graph']
        f0=arrays(complete(source/'truth'/f'{aid}_z_fixed_input')); fd=arrays(complete(source/'truth'/f'{aid}_{gid}_fixed_input'))
        windows=[]
        for wi in range(6):
            c0,cd=f0['counts'][wi,-2:],fd['counts'][wi,-2:]
            m0,md=int(c0[1]-c0[0]),int(cd[1]-cd[0])
            direction=(m0-md) if m0>0 else (md-m0)
            pressure=direction/(m0 if m0>0 else 1-m0)
            windows.append({'window_one':wi+1,'counts_original':c0.astype(int).tolist(),'counts_deleted':cd.astype(int).tolist(),
                'margin_original':m0,'margin_deleted':md,'directed_readout_pressure':pressure,'counts_changed':bool(np.any(c0!=cd)),
                'action_changed':bool((m0>0)!=(md>0))})
        details[row['pair_id']]=windows
        entries=hs['pair_details'][row['pair_id']]['cross_window_output_parent_accounts']
        if not entries: continue
        a=arrays(complete(source/'truth'/f'{aid}_z_closed_loop')); b=arrays(complete(source/'truth'/f'{aid}_{gid}_closed_loop'))
        weights=arrays(check_ref(source,plan['graphs'][gid])); e=weights['w0']-weights['wd']
        for x in entries:
            y=x['parent']; w,k,j=y['window_one']-1,y['tick_one']-1,y['neuron']
            actual=reverse_account(a,b,e,weights['wd'],w,k,j)
            expected=np.array([x[key] for key in ('accumulated_deleted_input_component','accumulated_event_propagation_component','accumulated_reset_difference_component')])
            error=float(np.max(np.abs(actual-expected))); assert error<1e-12
            assert abs(float(actual.sum())-(y['pre_deleted']-y['pre_original']))<1e-12
            reverse_checks.append({'pair':row['pair_id'],'parent':j,'window_one':w+1,'tick_one':k+1,
                'reverse_components':actual.tolist(),'maximum_error':error})
    fn=[r for r in s['records'] if r['group']=='false_negative']
    delayed_output=[r['pair_id'] for r in fn if r['timeline']['output_spike']['window_one']>6]
    delayed_readout=[r['pair_id'] for r in fn if r['timeline']['output_spike']['window_one']<=6]
    changed_early=[w for r in fn for w in details[r['pair_id']] if w['counts_changed']]
    result={'source_sha256':sha(Path(__file__)),'summary_sha256':sha(root/'summary.json'),'history_reference_sha256':sha(hu/'history.json'),
        'early_readout_windows':details,'false_negative_delayed_output_pairs':delayed_output,'false_negative_delayed_readout_pairs':delayed_readout,
        'false_negative_early_count_changed_windows':len(changed_early),
        'false_negative_early_changed_windows_away_or_same_margin':sum(w['directed_readout_pressure']<=0 for w in changed_early),
        'reverse_history_checks':reverse_checks,'reverse_history_maximum_error':max(x['maximum_error'] for x in reverse_checks),
        'all_pairs_hidden_changes_in_first_window':all(r['timeline']['hidden_spike']['window_one']==1 for r in s['records']),
        'all_pairs_eventual_action_difference':all(r['timeline']['action_window_one'] is not None for r in s['records']),
        'new_environment_steps':0,'new_rollouts':0,'new_fit':0,'posthoc_not_new_validation':True}
    assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    old=complete(root/'detail_review')
    if old: assert read(old/'details.json')==result
    else: old=save_unit(root/'detail_review',{'details.json':result})
    dest=root/'detail_sources'; dest.mkdir(exist_ok=True)
    if not (dest/Path(__file__).name).exists(): shutil.copy2(Path(__file__),dest/Path(__file__).name)
    assert sha(dest/Path(__file__).name)==sha(Path(__file__))
    print(old)
    print('DELAYED OUTPUT',delayed_output,'DELAYED READOUT',delayed_readout)
    print('EARLY CHANGED WINDOWS',len(changed_early),'AWAY OR SAME',result['false_negative_early_changed_windows_away_or_same_margin'])
    print('REVERSE CHECK',len(reverse_checks),result['reverse_history_maximum_error'])
    for r in fn:
        print(r['pair_id'],[w for w in details[r['pair_id']] if w['counts_changed']][:2])


if __name__=='__main__': run()
