"""Independent saved-array timing, vectorized identity and proximal-ledger review."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import numpy as np

from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,check_ref


def run(root):
    study=Path(__file__).resolve().parents[1]
    source=study/'results/M1_layer_rule_holdout_20261108_v1'
    manifest=read(root/'manifest.json'); summary=read(root/'summary.json'); plan=read(source/'plan.json')
    assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    reviewed={}; max_residual=0.; ledger_count=0
    for row in summary['records']:
        aid,gid=row['trial'],row['graph']; unit=complete(root/'pairs'/row['pair_id']); assert unit
        assert read(unit/'record.json')==row
        a=arrays(complete(source/'truth'/f'{aid}_z_closed_loop')); b=arrays(complete(source/'truth'/f'{aid}_{gid}_closed_loop'))
        raw=arrays(check_ref(source,plan['graphs'][gid])); w0,wd=raw['w0'],raw['wd']; e=w0-wd
        common=min(len(a['actions']),len(b['actions']))
        idx=np.flatnonzero(a['actions'][:common]!=b['actions'][:common]); action=int(idx[0])+1 if len(idx) else None
        n=action if action else common
        assert row['timeline']['action_window_one']==action and row['timeline']['common_input_windows_including_first_action']==n
        for field in ('observations','environment_states','elapsed_steps'): np.testing.assert_array_equal(a[field][:n],b[field][:n])
        def shifted(d,field,initial=None):
            x=np.zeros_like(d[field][:n],dtype=float); x[:,1:]=d[field][:n,:-1]
            if initial: x[:,0]=d[initial][:n]
            return x
        av,bv=shifted(a,'dense_v_post','start_v'),shifted(b,'dense_v_post','start_v')
        asp,bsp=shifted(a,'dense_spikes'),shifted(b,'dense_spikes')
        history=.8*(bv-av); removed=-(asp.reshape(-1,128)@e.T).reshape(n,20,128)
        propagation=((bsp-asp).reshape(-1,128)@wd.T).reshape(n,20,128)
        actual=b['dense_v_pre'][:n]-a['dense_v_pre'][:n]
        residual=float(np.max(np.abs(actual-history-removed-propagation)))
        assert residual<1e-12; max_residual=max(max_residual,residual)
        derivative=arrays(unit)
        np.testing.assert_allclose(derivative['output_history'],history[:,:,-2:],rtol=0,atol=1e-12)
        np.testing.assert_allclose(derivative['output_event_propagation'],propagation[:,:,-2:],rtol=0,atol=1e-12)
        for field,sl in (('hidden_spike',slice(8,126)),('output_spike',slice(126,128))):
            events=np.argwhere(np.any(a['dense_spikes'][:n,:,sl]!=b['dense_spikes'][:n,:,sl],axis=2))
            expected=None if not len(events) else {'window_one':int(events[0,0])+1,'tick_one':int(events[0,1])+1}
            assert row['timeline'][field]==expected
        c0,cd=a['counts'][:n,-2:],b['counts'][:n,-2:]
        for d in (a,b):
            np.testing.assert_array_equal(np.argmax(d['counts'][:,-2:],axis=1),d['actions'])
            np.testing.assert_array_equal(d['dense_spikes'].sum(axis=1),d['counts'])
        if action:
            m0,md=int(c0[-1,1]-c0[-1,0]),int(cd[-1,1]-cd[-1,0])
            pressure=(m0-md)/m0 if m0>0 else (md-m0)/(1-m0)
            assert row['first_action']['directed_readout_pressure']==pressure>=1
        accounts=list(row['event_accounts'])
        while accounts:
            x=accounts.pop(); w,k,j=x['window_one']-1,x['tick_one']-1,x['neuron']
            assert x['pre_original']==float(a['dense_v_pre'][w,k,j]) and x['pre_deleted']==float(b['dense_v_pre'][w,k,j])
            assert abs(x['history']-history[w,k,j])<1e-12 and abs(x['removed_net']-removed[w,k,j])<1e-12 and abs(x['propagated_net']-propagation[w,k,j])<1e-12
            assert abs(x['pre_deleted']-x['pre_original']-x['history']-x['removed_net']-x['propagated_net'])<1e-12
            for parent in x['incoming_events']:
                src=parent['source']
                assert parent['original_spike']==int(asp[w,k,src]) and parent['deleted_spike']==int(bsp[w,k,src])
                assert parent['removed_input']==float(-e[j,src]*asp[w,k,src])
                assert parent['propagated_input']==float(wd[j,src]*(bsp[w,k,src]-asp[w,k,src]))
                if 'source_event_account' in parent: accounts.append(parent['source_event_account'])
            ledger_count+=1
        reviewed[row['pair_id']]={'shared_input_windows':n,'max_residual':residual,'first_action_window_one':action}
        print('REVIEWED',len(reviewed),row['pair_id'],flush=True)
    assert Counter(x['group'] for x in summary['records'])=={'false_negative':8,'false_positive':2,'retained_other':10,'new_failure_other':10,'background_failed':2}
    assert all(sha(Path(p))==h for p,h in manifest['pinned'].items())
    result={'reviewed_pairs':reviewed,'pairs':len(reviewed),'proximal_accounts_including_parents':ledger_count,
        'vectorized_difference_identity_max_residual':max_residual,'source_pins_unchanged':len(manifest['pinned']),
        'new_model_rollouts':0,'new_truth':0,'new_training':0,'summary_sha256':sha(root/'summary.json'),'review_source_sha256':sha(Path(__file__))}
    old=complete(root/'independent_review')
    if old: assert read(old/'review.json')==result
    else: old=save_unit(root/'independent_review',{'review.json':result})
    dest=root/'review_sources'; dest.mkdir(exist_ok=True)
    if not (dest/Path(__file__).name).exists(): shutil.copy2(Path(__file__),dest/Path(__file__).name)
    assert sha(dest/Path(__file__).name)==sha(Path(__file__))
    write_json(root/'status.json',{'stage':'completed_reviewed','pairs_complete':32,'new_native_steps':0,'new_training':0,'indicators_not_yet_frozen':True})
    print(old); print('IDENTITY RESIDUAL',max_residual,'LEDGERS',ledger_count)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('root',type=Path); run(p.parse_args().root.resolve())
