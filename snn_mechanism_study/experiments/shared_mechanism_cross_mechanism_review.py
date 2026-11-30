"""Supplemental signed-event, compressed-state and component reconstruction audit."""

import argparse
from pathlib import Path
import shutil
import numpy as np
from .e1_m1.common import load_encoder
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,check_ref


def event_keys(features,signed=False):
    outputs={}; parents={}
    for x in features['event_accounts']:
        key=f"{x['window_zero']}:{x['tick_zero']}:{x['neuron']}"+(f":{x['spike_delta']}" if signed else '')
        outputs[key]=x
        for item in x['incoming']:
            if 'parent' in item:
                parent=item['parent']; pk=key+':'+str(item['source'])+(f":{parent['spike_delta']}" if signed else '')
                parents[pk]=parent
    return outputs,parents


def scoring(predicted,actual,signed=False):
    a,pa=event_keys(predicted,signed);b,pb=event_keys(actual,signed)
    def labels(x,y):
        return set(x)==set(y) and all(x[k]['dominant_terms']==y[k]['dominant_terms'] and x[k]['term_signs']==y[k]['term_signs'] for k in x)
    return {'output_event_set_exact':set(a)==set(b),'parent_event_set_exact':set(pa)==set(pb),
        'output_ledger_labels_exact':labels(a,b),'parent_ledger_labels_exact':labels(pa,pb)}


def first(mask):
    pos=np.argwhere(mask)
    if len(pos)==0:return None
    w,k=map(int,pos[0]);return {'window_zero':w,'tick_zero':k,'window_one':w+1,'tick_one':k+1}


def check_neural(data,weights,w0,encoder,prediction):
    raw=data['dense_v_post']; effective=data['effective_v_post'];sp=data['dense_spikes']
    np.testing.assert_array_equal(sp,data['dense_v_pre']>=.4)
    np.testing.assert_array_equal(raw,np.where(sp,0.,data['dense_v_pre']))
    np.testing.assert_array_equal(effective-raw,data['compression_injection'])
    np.testing.assert_array_equal(data['start_v'][1:],effective[:-1,-1]);np.testing.assert_array_equal(data['window_final_v'],effective[:,-1])
    residual=0.;ref_residual=0.
    if prediction:
        core,cache,guard=(data[k] for k in ('core_mask','memory_mask','guard_saved'))
        assert not (core&cache).any() and np.max(core[:,:,8:126].sum(axis=2))<=20 and np.max(cache.sum(axis=2))<=16
        assert not guard[:,:19].any() and np.max(guard.sum(axis=2))<=1
        reconstructed=np.where(core,raw,data['reference_post'])
        cached_delta=raw-np.where(core,raw,data['reference_post'])
        reconstructed[cache]+=cached_delta[cache]
        reconstructed[guard]=raw[guard]
        np.testing.assert_array_equal(reconstructed,effective)
        np.testing.assert_array_equal(data['guard_incoming'][1:,0],guard[:-1,-1])
        assert not data['guard_incoming'][:,1:].any() and not data['guard_incoming'][0].any()
    for w,obs in enumerate(data['observations']):
        drive=encoder.encode(obs)/5.;prev=data['start_v'][w];ss=np.zeros(128)
        ref_prev=np.zeros(128) if w==0 else data['reference_post'][w-1,-1] if prediction else None
        rs=np.zeros(128)
        for k in range(20):
            syn=weights@ss; u=.8*prev+syn;u[:8]+=drive
            residual=max(residual,float(np.max(np.abs(u-data['dense_v_pre'][w,k]))))
            np.testing.assert_array_equal(syn,data['dense_synaptic'][w,k])
            if prediction:
                ru=.8*ref_prev+w0@rs;ru[:8]+=drive
                ref_residual=max(ref_residual,float(np.max(np.abs(ru-data['reference_pre'][w,k]))))
                np.testing.assert_array_equal(data['reference_spikes'][w,k],data['reference_pre'][w,k]>=.4)
                np.testing.assert_array_equal(data['reference_post'][w,k],np.where(data['reference_spikes'][w,k],0.,data['reference_pre'][w,k]))
                ref_prev=data['reference_post'][w,k];rs=data['reference_spikes'][w,k].astype(float)
            prev=effective[w,k];ss=sp[w,k].astype(float)
    assert residual<1e-12 and ref_residual<1e-12
    return {'state_equation_max_residual':residual,'reference_equation_max_residual':ref_residual,'compression_reconstruction_exact':True}


def check_pair(a,b,w0,wd,f):
    common=min(len(a['actions']),len(b['actions']));diff=np.flatnonzero(a['actions'][:common]!=b['actions'][:common])
    n=int(diff[0])+1 if len(diff) else common
    assert f['same_input_prefix_windows']==n and f['first_action_window_one']==(int(diff[0])+1 if len(diff) else None)
    changed=a['dense_spikes'][:n]!=b['dense_spikes'][:n]
    assert first(changed[:,:,8:126].any(axis=2))==f['first_hidden_event']
    assert first(changed[:,:,-2:].any(axis=2))==f['first_output_event']
    assert first((np.abs(a['dense_synaptic'][:n,:,-2:]-b['dense_synaptic'][:n,:,-2:])>1e-12).any(axis=2))==f['first_output_current']
    expected=set();events=np.argwhere(changed[:,:,-2:])
    if len(events):
        start=tuple(events[0,:2]);expected.update((int(w),int(k),int(j)+126) for w,k,j in events if (w,k)==start)
    if len(diff):expected.update((int(w),int(k),int(j)+126) for w,k,j in events if w==diff[0])
    assert {(x['window_zero'],x['tick_zero'],x['neuron']) for x in f['event_accounts']}==expected
    locations={}
    for x in f['event_accounts']:
        locations.setdefault((x['window_zero'],x['tick_zero']),[]).append(x)
        for item in x['incoming']:
            if 'parent' in item:
                y=item['parent'];locations.setdefault((y['window_zero'],y['tick_zero']),[]).append(y)
    state_parts=np.zeros((4,128));max_error=0.;count=0
    for w in range(n):
        np.testing.assert_array_equal(a['observations'][w],b['observations'][w])
        for k in range(20):
            av=a['start_v'][w] if k==0 else a['effective_v_post'][w,k-1]
            bv=b['start_v'][w] if k==0 else b['effective_v_post'][w,k-1]
            sa=np.zeros(128) if k==0 else a['dense_spikes'][w,k-1].astype(float)
            sb=np.zeros(128) if k==0 else b['dense_spikes'][w,k-1].astype(float)
            direct=-(w0-wd)@sa;prop=wd@(sb-sa);history=.8*(bv-av)
            error=b['dense_v_pre'][w,k]-a['dense_v_pre'][w,k]-history-direct-prop
            max_error=max(max_error,float(np.max(np.abs(error))))
            assert abs(f['deleted_net_absolute_sum_per_tick'][w][k]-np.abs(direct).sum())<1e-12
            assert abs(f['deleted_edge_absolute_sum_per_tick'][w][k]-np.abs((w0-wd)*sa[None,:]).sum())<1e-12
            for x in locations.get((w,k),[]):
                j=x['neuron']; terms={'history':float(history[j]),'deletion':float(direct[j]),'propagation':float(prop[j])}
                assert x['spike_delta']==int(b['dense_spikes'][w,k,j])-int(a['dense_spikes'][w,k,j])
                assert max(abs(x['terms'][t]-v) for t,v in terms.items())<1e-12
                maximum=max(map(abs,terms.values()))
                assert x['dominant_terms']==sorted(t for t,v in terms.items() if maximum>1e-12 and maximum-abs(v)<=1e-12)
                assert x['term_signs']=={t:0 if abs(v)<=1e-12 else 1 if v>0 else -1 for t,v in terms.items()}
                dv=-(w0[j]-wd[j])*sa;pv=wd[j]*(sb-sa)
                sources=np.flatnonzero((dv!=0)|(pv!=0)).tolist()
                assert [item['source'] for item in x['incoming']]==sources
                for item in x['incoming']:
                    src=item['source']
                    assert abs(item['deleted_input']-dv[src])<1e-12 and abs(item['event_input']-pv[src])<1e-12
                    if 'parent' in item:
                        parent=item['parent'];assert k>0 and pv[src]!=0
                        assert (parent['window_zero'],parent['tick_zero'],parent['neuron'])==(w,k-1,src)
                for index,name in enumerate(('deletion','propagation','reset','compression')):
                    assert abs(x['history_components'][name]-.8*state_parts[index,j])<1e-12
                count+=1
            gate=1-b['dense_spikes'][w,k].astype(float)
            state_parts*=.8*gate
            state_parts[0]+=gate*direct;state_parts[1]+=gate*prop
            state_parts[2]-=(b['dense_spikes'][w,k].astype(float)-a['dense_spikes'][w,k])*a['dense_v_pre'][w,k]
            state_parts[3]+=(b['effective_v_post'][w,k]-b['dense_v_post'][w,k])-(a['effective_v_post'][w,k]-a['dense_v_post'][w,k])
            err=state_parts.sum(axis=0)-(b['effective_v_post'][w,k]-a['effective_v_post'][w,k])
            max_error=max(max_error,float(np.max(np.abs(err))))
    assert max_error<1e-12
    return {'accounts_including_parent_occurrences':count,'component_reconstruction_max_residual':max_error}


def run(root):
    p,s,m=read(root/'plan.json'),read(root/'summary.json'),read(root/'manifest.json')
    assert all(sha(Path(f))==h for f,h in m['pinned'].items())
    encoder=load_encoder(root/'normalization');neural={};pairs={}
    expected={t['id']+'_'+condition for t in p['trials'] for condition in ('native','initial_x2')}
    assert len(s['rows'])==32 and {r['pair'] for r in s['rows']}==expected
    for b in p['branches']:
        raw=arrays(check_ref(root,p['graphs'][str(b['network_seed'])]));w=raw['w0'] if b['structure']=='original' else raw['wd']
        data=arrays(complete(root/'forecasts'/b['id']))
        neural[b['id']]=check_neural(data,w,raw['w0'],encoder,True)
        actual=arrays(complete(root/'truth'/b['id']))
        assert s['comparisons'][b['id']]['hidden_spikes_whole_exact']==bool(np.array_equal(data['dense_spikes'][:,:,8:126],actual['dense_spikes'][:,:,8:126]))
    for row in s['rows']:
        pair=row['pair'];raw=arrays(check_ref(root,p['graphs'][str(row['network_seed'])]));w0,wd=raw['w0'],raw['wd']
        pf=read(complete(root/'mechanism_predictions'/pair)/'record.json');tf=read(check_ref(root,row['truth_features'])/'record.json')
        reports={}
        for stage,features in (('forecasts',pf),('truth',tf)):
            a,b=(arrays(complete(root/stage/(pair+'_'+arm))) for arm in ('original','deleted20'))
            reports[stage]=check_pair(a,b,w0,wd,features)
        unsigned=scoring(pf,tf);signed=scoring(pf,tf,True)
        assert all(row['mechanism_comparison'][k]==v for k,v in unsigned.items())
        pairs[pair]={'source_scores_recomputed':unsigned,'signed_event_scores':signed,'component_audits':reports}
        print('SIGNED_MECHANISM_REVIEW',len(pairs),pair,signed,flush=True)
    totals={k:sum(v['source_scores_recomputed'][k] for v in pairs.values()) for k in s['mechanism_exact_counts']}
    assert totals==s['mechanism_exact_counts']
    result={'saved_predictions_checked':64,'unique_pairs_checked':32,'all_source_scores_recomputed':True,
        'unsigned_counts':totals,'signed_counts':{k:sum(v['signed_event_scores'][k] for v in pairs.values()) for k in totals},
        'neural':neural,'pairs':pairs,'summary_sha256':sha(root/'summary.json'),'source_sha256':sha(Path(__file__)),
        'new_simulations':0,'component_derivations_and_compression_independently_checked':True}
    u=complete(root/'mechanism_independent_review')
    if u: assert read(u/'review.json')==result
    else:u=save_unit(root/'mechanism_independent_review',{'review.json':result})
    dest=root/'review_sources'/Path(__file__).name;dest.parent.mkdir(exist_ok=True)
    if not dest.exists():shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    write_json(root/'mechanism_review_summary.json',result)
    print('SIGNED_COUNTS',result['signed_counts'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
