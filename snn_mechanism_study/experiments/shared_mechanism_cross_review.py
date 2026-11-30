"""Read saved native equations, temporal gates and frozen mechanism labels independently."""

import argparse
from pathlib import Path
import numpy as np
from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,check_ref
from .layer_rule_holdout_review import native_check


def account_check(a,b,w0,wd,x):
    w,k,j=x['window_zero'],x['tick_zero'],x['neuron']
    va=a['start_v'][w] if k==0 else a['dense_v_post'][w,k-1]
    vb=b['start_v'][w] if k==0 else b['dense_v_post'][w,k-1]
    sa=np.zeros(128) if k==0 else a['dense_spikes'][w,k-1].astype(float)
    sb=np.zeros(128) if k==0 else b['dense_spikes'][w,k-1].astype(float)
    terms={'history':float(.8*(vb[j]-va[j])),'deletion':float(-np.dot(w0[j]-wd[j],sa)),'propagation':float(np.dot(wd[j],sb-sa))}
    maximum=max(map(abs,terms.values()))
    dominant=sorted(t for t,v in terms.items() if maximum>1e-12 and maximum-abs(v)<=1e-12)
    assert x['dominant_terms']==dominant
    assert x['term_signs']=={t:0 if abs(v)<=1e-12 else 1 if v>0 else -1 for t,v in terms.items()}
    assert max(abs(x['terms'][t]-v) for t,v in terms.items())<1e-12
    assert abs(sum(terms.values())-(b['dense_v_pre'][w,k,j]-a['dense_v_pre'][w,k,j]))<1e-12
    assert abs(sum(x['history_components'].values())-terms['history'])<1e-12
    assert abs(x['history_components']['compression'])<1e-12
    changed=np.flatnonzero(((w0[j]-wd[j])*sa!=0)|(wd[j]*(sb-sa)!=0)).tolist()
    assert [z['source'] for z in x['incoming']]==changed
    for item in x['incoming']:
        src=item['source']
        assert abs(item['deleted_input']+(w0-wd)[j,src]*sa[src])<1e-12
        assert abs(item['event_input']-wd[j,src]*(sb[src]-sa[src]))<1e-12
        if 'parent' in item:
            assert k>0 and item['event_input']!=0
            assert item['parent']['window_zero']==w and item['parent']['tick_zero']==k-1 and item['parent']['neuron']==src
            account_check(a,b,w0,wd,item['parent'])


def run(root):
    m,p,s=read(root/'manifest.json'),read(root/'plan.json'),read(root/'summary.json')
    assert all(sha(Path(f))==h for f,h in m['pinned'].items())
    assert sha(root/'plan.json')==m['plan_sha256'] and sha(root/'normalization/encoder.json')==m['encoder_sha256']
    encoder=load_encoder(root/'normalization')
    pg,zg=complete(root/'prediction_gate'),complete(root/'zero_truth_gate'); assert pg and zg
    g,z=read(pg/'record.json'),read(zg/'record.json'); assert len(g['records'])==64 and len(g['mechanisms'])==32 and len(z['records'])==32
    forecasts=list((root/'forecasts').glob('*/attempt_*/completion.json')); native=list((root/'truth').glob('*/attempt_*/completion.json'))
    assert len(forecasts)==len(native)==64
    assert max(f.stat().st_mtime_ns for f in forecasts)<(pg/'completion.json').stat().st_mtime_ns<min(f.stat().st_mtime_ns for f in native)
    assert max(f.stat().st_mtime_ns for f in (root/'mechanism_predictions').glob('*/attempt_*/completion.json'))<(pg/'completion.json').stat().st_mtime_ns
    nonzero=[f for f in native if f.parent.parent.name not in z['records']]
    assert max((check_ref(root,ref)/'completion.json').stat().st_mtime_ns for ref in z['records'].values())<(zg/'completion.json').stat().st_mtime_ns<min(f.stat().st_mtime_ns for f in nonzero)
    for t in p['trials']:
        cp=read(complete(root/'initial_states'/t['id'])/'record.json'); assert cp['environment_steps']==0
        expected=np.random.default_rng(t['episode_seed']).uniform(-.05,.05,size=4)
        np.testing.assert_array_equal(cp['native']['state'],expected)
        np.testing.assert_array_equal(cp['initial_x2']['state'],expected*2)
        for condition in ('native','initial_x2'):
            snap=cp[condition]
            assert snap['wrappers'][0]['fields']['_elapsed_steps']==0 and snap['wrappers'][0]['fields']['_max_episode_steps']==500
            np.testing.assert_array_equal(snap['observation'],np.asarray(snap['state']).astype(np.float32))
        original={k:v for k,v in cp['native'].items() if k not in ('state','observation')}
        scaled={k:v for k,v in cp['initial_x2'].items() if k not in ('state','observation')}; assert original==scaled
    for seed,ref in p['graphs'].items():
        u=check_ref(root,ref); meta=read(u/'record.json'); raw=arrays(u); w0=raw['w0']; edges=np.argwhere((w0[8:126,8:126]!=0))+8
        count=int(.2*len(edges)); chosen=edges[np.sort(np.random.RandomState(meta['deletion_seed']).choice(len(edges),count,replace=False))]
        np.testing.assert_array_equal(raw['edges'],chosen)
        expected=w0.copy(); expected[tuple(chosen.T)]=0.; np.testing.assert_array_equal(expected,raw['wd'])
        assert meta['wd_sha256'] not in meta['prior_signatures'] and meta['deleted_count']==count
    reviewed={}
    for b in p['branches']:
        key=b['id']; pu=check_ref(root,g['records'][key]); tu=complete(root/'truth'/key); a,pred=arrays(tu),arrays(pu)
        snap=read(complete(root/'initial_states'/b['trial'])/'record.json')[b['condition']]
        raw=arrays(check_ref(root,p['graphs'][str(b['network_seed'])])); weights=raw['w0'] if b['structure']=='original' else raw['wd']
        np.testing.assert_array_equal(a['start_v'][0],np.zeros(128)); np.testing.assert_array_equal(pred['start_v'][0],np.zeros(128))
        info=native_check(a,weights,encoder,snap)
        assert not a['guard_saved'].any() and not a['guard_incoming'].any() and not a['compression_injection'].any()
        np.testing.assert_array_equal(a['effective_v_post'],a['dense_v_post'])
        np.testing.assert_array_equal(a['next_observations'],a['environment_state_after'].astype(np.float32))
        after=a['environment_state_after']
        for field,expected in [('cart_margin',2.4-np.abs(after[:,0])),('angle_margin',12*np.pi/180-np.abs(after[:,2])),('cart_outward_speed',np.sign(after[:,0])*after[:,1]),('angle_outward_speed',np.sign(after[:,2])*after[:,3])]:
            np.testing.assert_array_equal(a[field],expected)
        failed=(np.abs(after[:,0])>2.4)|(np.abs(after[:,2])>12*np.pi/180)
        np.testing.assert_array_equal(a['terminated'],failed); assert not failed[:-1].any()
        assert a['terminated'][-1] or a['truncated'][-1]
        assert len(a['actions'])<=500 and a['truncated'][-1]==(len(a['actions'])==500)
        if b['structure']=='original':
            for field in a:
                assert a[field].dtype==pred[field].dtype
                np.testing.assert_array_equal(a[field],pred[field])
        out=s['comparisons'][key]
        for field,flag in [('actions','actions_whole_exact'),('dense_spikes','output_spikes_whole_exact'),('counts','output_counts_whole_exact')]:
            av,pv=a[field],pred[field]
            if field=='dense_spikes': av,pv=av[:,:,-2:],pv[:,:,-2:]
            if field=='counts': av,pv=av[:,-2:],pv[:,-2:]
            assert out[flag]==bool(np.array_equal(av,pv))
        assert out['environment_whole_exact']==bool(np.array_equal(after,pred['environment_state_after']))
        assert out['duration_and_failure_exact']==((len(a['actions']),bool(a['terminated'].any()))==(len(pred['actions']),bool(pred['terminated'].any())))
        reviewed[key]=info; print('REVIEW',len(reviewed),key,flush=True)
    account_count=0
    for row in s['rows']:
        trial,condition=row['trial'],row['condition']; base=f'{trial}_{condition}_'
        a,b=(arrays(complete(root/'truth'/(base+arm))) for arm in ('original','deleted20'))
        raw=arrays(check_ref(root,p['graphs'][str(row['network_seed'])])); w0,wd=raw['w0'],raw['wd']
        f=read(check_ref(root,row['truth_features'])/'record.json'); n=f['same_input_prefix_windows']
        diff=np.flatnonzero(a['actions'][:min(len(a['actions']),len(b['actions']))]!=b['actions'][:min(len(a['actions']),len(b['actions']))])
        assert f['first_action_window_one']==(int(diff[0])+1 if len(diff) else None)
        for field in ('observations','environment_states'): np.testing.assert_array_equal(a[field][:n],b[field][:n])
        m0=a['counts'][:n,127]-a['counts'][:n,126]; md=b['counts'][:n,127]-b['counts'][:n,126]
        pressure=np.where(m0>0,m0-md,md-m0)/np.where(m0>0,m0,1-m0)
        np.testing.assert_array_equal(pressure,f['readout_pressure'])
        np.testing.assert_array_equal(pressure>=1,a['actions'][:n]!=b['actions'][:n])
        expected=set(); changed=a['dense_spikes'][:n,:,-2:]!=b['dense_spikes'][:n,:,-2:]
        events=np.argwhere(changed)
        if len(events):
            first=tuple(events[0,:2]); expected.update((int(w),int(k),int(j)+126) for w,k,j in events if tuple((w,k))==first)
        if len(diff): expected.update((int(w),int(k),int(j)+126) for w,k,j in events if w==diff[0])
        assert {(x['window_zero'],x['tick_zero'],x['neuron']) for x in f['event_accounts']}==expected
        for x in f['event_accounts']: account_check(a,b,w0,wd,x); account_count+=1
        good=not a['terminated'].any() and bool(a['truncated'][-1]); bad=bool(b['terminated'].any())
        assert row['new_failure']==bool(good and bad) and row['background_failure']==bool(a['terminated'].any())
    assert all(sha(Path(f))==h for f,h in m['pinned'].items())
    result={'engineering_and_provenance_passed':True,'native_branches_reviewed':64,'zero_bitwise_branches':32,
        'mechanism_pairs_reviewed':32,'output_event_accounts_reviewed':account_count,'reviewed':reviewed,
        'all_predictions_and_mechanism_labels_precede_truth':True,'zero_truth_precedes_deleted_truth':True,
        'summary_sha256':sha(root/'summary.json'),'source_sha256':sha(Path(__file__))}
    old=complete(root/'independent_review')
    if old: assert read(old/'review.json')==result
    else: old=save_unit(root/'independent_review',{'review.json':result})
    write_json(root/'status.json',{'stage':'completed_reviewed','forecasts':64,'native_truth':64,'new_training':0,
        'process':s['process_exact_counts'],'mechanism':s['mechanism_exact_counts'],'review_reference':str(old.relative_to(root))})
    print('REVIEWED',old,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
