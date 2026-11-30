"""Bounded fresh mothers and prediction-first local connection interventions."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import unittest
from unittest.mock import patch
from uuid import uuid4
import numpy as np

from .e0_m1.full_io import run_lock
from .e1_m1.common import gym,load_encoder
from .e2_m1.environment import capture
from .e2_lesion.edits import hh_edges,sample_edges
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .e6_new_networks import training
from .e6_new_networks.storage import weight_signature,space
from .layer_rule_holdout import integer_ids
from .shared_mechanism_cross_core import scaled_snapshot
from .structure_state_cross_core import exact_comparison
from .final_mechanism_model import rollout
from .final_mechanism_selection import select_route
from .final_mechanism_budget import EvaluationBudget

STUDY=Path(__file__).resolve().parents[1]
PROJECT=STUDY.parent
RESULTS=STUDY/'results'
ROOT=RESULTS/'M1_final_mechanism_new_parents_20261110_v1'
PRIOR=RESULTS/'M1_shared_mechanism_cross_20261109_v1'
PARENT=RESULTS/'E5E_M1_automatic_new_parents_20261105_v1'
PHASES=('prepare','train','inputs','predict','truth','analyze','review','drive','status','checkpoint')


def now():return datetime.now(timezone.utc).isoformat()


def freeze(parent,meta,data=None):
    meta=json.loads(json.dumps(meta,ensure_ascii=False))
    u=complete(parent)
    if u:
        assert read(u/'record.json')==meta
        return u
    return save_unit(parent,{'record.json':meta},data)


def configuration():
    old=read(PARENT/'config.json')
    names=('pop_size','elite','tournament','mutation_lambda','episodes_per_candidate','rotation_generations','archive_limit','edge_count')
    cfg={k:old[k] for k in names}
    cfg.update(schema='M1-final-frozen-mechanism-new-mothers-v1',target_networks=8,training_budget_cap=20000,
        evolution_seeds=list(range(261310100,261310112)),train_seeds=list(range(261311000,261311100)),
        selection_seeds=list(range(261312000,261312010)),screen_seeds=list(range(261313000,261313020)),
        record_seeds=list(range(61270001,61270009)),deletion_seeds=list(range(71270001,71270009)),
        screen_mean_minimum=450.,prediction_limit=208,validation_truth_limit=208,originals_limit=16,
        numeric_threads=1,normalization_refit=False,prediction_refit=False,physical_corrections=0,
        conditions=['native','initial_x2'],roles=['B','R','M','L','RB','K'],episode_cap=500,
        deletion_fraction=.2,post_anchor_fixed_windows=20,no_sample_replacement=True)
    assert training.max_generations(cfg)==166
    return cfg


def verify(root):
    m=read(root/'manifest.json');assert sha(root/'config.json')==m['config_sha256']
    assert sha(root/'normalization/encoder.json')==m['encoder_sha256']
    assert (sys.version,np.__version__,gym.__version__)==(m['python'],m['numpy'],m['gymnasium'])
    assert all(sha(Path(p))==h for p,h in m['pinned'].items())
    for name,h in m['pinned'].items():
        p=Path(name)
        if p.suffix=='.py' and p.is_relative_to(PROJECT):
            dest=root/'execution_sources'/p.relative_to(PROJECT)
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
            assert sha(dest)==h
    assert check_ref(root,m['startup_reference'])==complete(root/'startup')
    for name in ('plan','branch_plan'):
        u=complete(root/name)
        if u:
            mirror=root/(name+'.json')
            if not mirror.exists():shutil.copy2(u/'record.json',mirror)
            assert sha(mirror)==sha(u/'record.json')
    return read(root/'config.json')


def status(root,stage,**extra):
    generations=list((root/'training').glob('*/generations/*/attempt_*/completion.json'))
    networks=training.accepted(root,read(root/'config.json'))
    budgets=[read(p) for p in (root/'training').glob('*/budget_status.json')]
    value={'stage':stage,'updated_at_utc':now(),'accepted_networks':len(networks),'target_networks':8,
        'attempts_max':12,'attempts_completed':len(list((root/'training').glob('*/result/attempt_*/completion.json'))),
        'training_generations_complete':len(generations),'training_episodes_complete':120*len(generations),
        'training_completed_cached_episodes':sum(v['completed_cached_training'] for v in budgets),
        'training_reserved_conservative_upper':sum(v['training_reserved'] for v in budgets),
        'selection_reserved_separate':sum(v['selection_reserved'] for v in budgets),
        'screen_reserved_separate':sum(v['screen_reserved'] for v in budgets),
        'generations_per_attempt':166,'training_cap_per_attempt':20000,'screening_and_selection_extra':True,
        'forecasts_complete':len(list((root/'forecasts').glob('*/attempt_*/completion.json'))),
        'truth_complete':len(list((root/'truth').glob('*/attempt_*/completion.json'))),
        'forecast_limit':208,'truth_limit':208,
        'forecast_attempts_reserved':len(list((root/'attempt_budget/forecasts').glob('*/attempt_*/completion.json'))),
        'truth_attempts_reserved':len(list((root/'attempt_budget/truth').glob('*/attempt_*/completion.json'))),**extra}
    write_json(root/'status.json',value)
    return value


def prepare(root):
    if (root/'manifest.json').exists():return verify(root)
    cfg=configuration();pins=dict(read(PRIOR/'manifest.json')['pinned'])
    source_names=('final_mechanism_run.py','final_mechanism_model.py','final_mechanism_selection.py','final_mechanism_review.py',
        'final_mechanism_budget.py','test_final_mechanism_budget.py',
        'test_final_mechanism_model.py','test_final_mechanism_selection.py','test_final_mechanism_pipeline.py')
    for name in source_names:
        p=Path(__file__).with_name(name);pins[str(p.resolve())]=sha(p)
    optional=Path(__file__).with_name('test_final_mechanism_review.py')
    if optional.exists():pins[str(optional.resolve())]=sha(optional)
    for rel in ('docs/plans/2026-11-10-new-parent-mechanism-intervention-design.md','protocols/M1_final_new_parent_mechanism_v1_20261110.md','protocols/M1_final_mechanism_report_template_zh.md'):
        p=STUDY/rel;pins[str(p.resolve())]=sha(p)
    history=set();paths=set(RESULTS.glob('*/config.json'))|set(RESULTS.glob('*/plan.json'))|set(RESULTS.glob('*/context_plan.json'))
    paths|=set(RESULTS.glob('*/collection_plan/attempt_*/plan.json'))|set(RESULTS.glob('*/*/attempt_*/*plan.json'))
    for p in sorted(paths):
        if p.resolve().is_relative_to(root):continue
        pins[str(p.resolve())]=sha(p);history|=integer_ids(read(p))
    groups=[set(cfg[k]) for k in ('evolution_seeds','train_seeds','selection_seeds','screen_seeds','record_seeds','deletion_seeds')]
    assert all(not group.intersection(history) and all(not group.intersection(earlier) for earlier in groups[:i]) for i,group in enumerate(groups))
    old_weights={}
    for p in RESULTS.glob('*/networks/*/attempt_*/network.json'):
        meta=read(p)
        if 'weights_sha256' in meta:
            old_weights[meta['weights_sha256']]=meta['network_seed'];pins[str(p.resolve())]=sha(p)
    old_weights.update({v['weights_sha256']:v['network_seed'] for v in read(PARENT/'manifest.json')['old_parent_weights']})
    assert old_weights
    norm=PARENT/'normalization/encoder.json';pins[str(norm.resolve())]=sha(norm)
    assert all(sha(Path(p))==h for p,h in pins.items())
    root.mkdir(parents=True,exist_ok=True);space(root)
    identity=hashlib.sha256(json.dumps({'pins':pins,'config':cfg,'normalization':sha(norm)},sort_keys=True).encode('utf-8')).hexdigest()
    startup=complete(root/'startup')
    if startup:
        sm=read(startup/'record.json');assert sm['setup_identity']==identity
        tests,calibration=sm['tests'],sm['old_record_calibration']
    else:
        tests=unit_checks();calibration=old_calibration()
    write_json(root/'config.json',cfg);(root/'normalization').mkdir(exist_ok=True)
    shutil.copy2(norm,root/'normalization/encoder.json')
    startup=freeze(root/'startup',{'tests':tests,'old_record_calibration':calibration,'setup_identity':identity,'no_new_training_before_freeze':True,
        'historical_seeds_checked':len(history),'known_weights':len(old_weights),'training_attempts_max':12,
        'training_each_cap':20000,'training_full_generation_cap':19920,'forecasts_max':208,'truth_max':208})
    write_json(root/'manifest.json',{'pinned':pins,'config_sha256':sha(root/'config.json'),
        'encoder_sha256':sha(root/'normalization/encoder.json'),'old_parent_weights':[{'network_seed':seed,'weights_sha256':sig} for sig,seed in sorted(old_weights.items())],
        'startup_reference':receipt(startup,root),'created_at_utc':now(),'python':sys.version,'numpy':np.__version__,'gymnasium':gym.__version__,'authorization':'按8新母网、208条上限推进（推荐）'})
    for name,h in pins.items():
        p=Path(name)
        if p.suffix=='.py' and p.is_relative_to(PROJECT):
            dest=root/'execution_sources'/p.relative_to(PROJECT);dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest);assert sha(dest)==h
    status(root,'prepared');return cfg


def unit_checks():
    names=['test_final_mechanism_model','test_final_mechanism_selection','test_final_mechanism_pipeline','test_final_mechanism_budget']
    if Path(__file__).with_name('test_final_mechanism_review.py').exists():names.append('test_final_mechanism_review')
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName('snn_mechanism_study.experiments.'+m) for m in names)
    out=io.StringIO();result=unittest.TextTestRunner(stream=out,verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError(out.getvalue())
    return {'tests_run':result.testsRun,'passed':True,'output':out.getvalue()}


def old_calibration():
    from .final_mechanism_model import ScheduledMemory
    enc=load_encoder(PRIOR/'normalization');plan=read(PRIOR/'plan.json');checked=[];coverage={}
    for key in ('g00_native_deleted20','g04_native_deleted20','g05_initial_x2_deleted20','g13_initial_x2_deleted20'):
        pu=complete(PRIOR/'forecasts'/key);data=arrays(pu);meta=read(pu/'record.json')
        raw=arrays(check_ref(PRIOR,plan['graphs'][str(meta['network_seed'])]));actor=ScheduledMemory(raw['w0'],raw['wd'],np.zeros(128))
        for w,obs in enumerate(data['observations']):
            np.testing.assert_array_equal(actor.state(),data['start_v'][w])
            action,counts,tr=actor.forward(enc.encode(obs)/5.)
            assert action==data['actions'][w];np.testing.assert_array_equal(counts,data['counts'][w])
            for field in ('dense_v_pre','dense_v_post','dense_synaptic','dense_spikes','effective_v_post','reference_pre','reference_post','reference_spikes'):
                np.testing.assert_array_equal(tr[field],data[field][w])
            np.testing.assert_array_equal(actor.state(),data['window_final_v'][w])
        checked.append({'key':key,'windows':len(data['actions']),'completion_sha256':sha(pu/'completion.json')})
    for t in plan['trials']:
        raw=arrays(check_ref(PRIOR,plan['graphs'][str(t['network_seed'])]))
        for condition in ('native','initial_x2'):
            base=t['id']+'_'+condition
            a,b=(arrays(complete(PRIOR/'forecasts'/(base+'_'+s))) for s in ('original','deleted20'))
            types=arrays(check_ref(PARENT,t['parent_reference']))['types']
            selection=select_route(a,b,raw['w0'],raw['wd'],types)
            coverage[base]={'eligible':selection['eligible'],'reason':selection.get('reason'),'spec':selection.get('spec')}
    return {'old_forecast_replays':checked,'old_selection_coverage':coverage,'new_environment_steps':0,'new_training':0}


def train_batch(root,limit):
    cfg=verify(root)
    if not complete(root/'resume_checkpoint'):
        assert not list((root/'training').glob('*/generations/*/attempt_*/completion.json')), 'Reload first generation in a fresh process before continuing'
        limit=1
    status(root,'training_batch_running')
    evaluator=EvaluationBudget(root,cfg,training.search.evaluate)
    with patch.object(training,'progress',lambda r,stage,**kw:status(r,stage,**kw)),patch.object(training.search,'evaluate',evaluator):
        training.train(root,cfg,limit)
    gate=complete(root/'training_gate')
    if gate:
        status(root,read(gate/'gate.json')['status'])
    else:status(root,'training_batch_complete')


def inputs(root):
    cfg=verify(root);gate=complete(root/'training_gate');assert gate
    assert read(gate/'gate.json')['status']=='eligible_networks_frozen'
    networks=training.accepted(root,cfg);assert len(networks)==8
    freeze(root/'inventory',{'networks':networks,'selected_on_original_task_only':True})
    if complete(root/'plan'):return read(root/'plan.json')
    backgrounds=[]
    for i,parent in enumerate(networks):
        seed=parent['network_seed'];raw=arrays(check_ref(root,parent['reference']));w0=raw['w0']
        n=len(hh_edges(raw['a0']));edges=sample_edges(raw['a0'],int(.2*n),cfg['deletion_seeds'][i]);wd=w0.copy();wd[tuple(edges.T)]=0.
        gu=freeze(root/'structures'/str(seed),{'network_seed':seed,'deletion_seed':cfg['deletion_seeds'][i],
            'hh_denominator':n,'deleted_count':len(edges),'actual_fraction':len(edges)/n,'wd_sha256':weight_signature(wd)},
            {**raw,'wd':wd,'edges':edges})
        su=complete(root/'initial_states'/str(seed))
        if not su:
            env=gym.make('CartPole-v1')
            try:obs,_=env.reset(seed=cfg['record_seeds'][i]);snap=capture(env,obs)
            finally:env.close()
            su=freeze(root/'initial_states'/str(seed),{'episode_seed':cfg['record_seeds'][i],'native':scaled_snapshot(snap,1.),'initial_x2':scaled_snapshot(snap,2.),'preparation_environment_steps':0})
        initial=read(su/'record.json')
        for condition in cfg['conditions']:
            backgrounds.append({'id':f'n{i:02d}_{condition}','network_seed':seed,'condition':condition,'episode_seed':cfg['record_seeds'][i],
                'snapshot':initial[condition],'graph':receipt(gu,root),'parent_reference':parent['reference'],'initial_reference':receipt(su,root)})
    plan={'backgrounds':backgrounds,'mothers':networks,'known_before_training':False,'all_native_from_reset':True}
    u=freeze(root/'plan',plan);shutil.copy2(u/'record.json',root/'plan.json');return plan


def key(cid,role,mode):return f'{cid}_{role}_{mode}'


def case(cid,role,mode):return {'id':key(cid,role,mode),'background':cid,'role':role,'mode':mode}


def context(root,b,role):
    raw=arrays(check_ref(root,b['graph']));spec=None
    if role not in ('O','B'):
        selection=read(complete(root/'selections'/b['id'])/'record.json');assert selection['eligible'];spec=selection['spec']
    return raw,b['snapshot'],spec


def make_one(root,b,c,prediction,encoder):
    name='forecasts' if prediction else 'truth';u=complete(root/name/c['id'])
    if u:return u
    raw,snapshot,spec=context(root,b,c['role'])
    replay=arrays(complete(root/'stimuli'/b['id']))['observations'] if c['mode']=='fixed_input' else None
    wd=raw['w0'] if c['role']=='O' else raw['wd'];role='B' if c['role']=='O' else c['role']
    reserve_branch(root,name,c['id'])
    data,metrics=rollout(raw['w0'],wd,snapshot,encoder,spec,role,c['mode'],prediction,replay)
    if not prediction and c['role']=='O':
        pred=arrays(complete(root/'forecasts'/c['id']))
        for field in data:
            np.testing.assert_array_equal(data[field],pred[field])
    u=freeze(root/name/c['id'],{**c,'network_seed':b['network_seed'],'metrics':metrics,'prediction':prediction,'created_at_utc':now()},data)
    print(name,c['id'],len(data['actions']),flush=True);return u


def reserve_branch(root,kind,cid):
    assert kind in ('forecasts','truth')
    folder=root/'attempt_budget'/kind
    count=len(list(folder.glob('*/attempt_*/completion.json')))
    if count>=208:raise RuntimeError(f'{kind} attempted-rollout budget exhausted; no unapproved retry')
    return save_unit(folder/uuid4().hex,{'reservation.json':{'case':cid,'kind':kind,'charge':1,'ordinal':count+1,
        'reserved_before_rollout':True,'created_at_utc':now()}})


def predict(root,limit):
    verify(root);plan=inputs(root);enc=load_encoder(root/'normalization');made=0
    if complete(root/'prediction_gate'):return
    assert not list((root/'truth').glob('*/attempt_*/completion.json'))
    for b in plan['backgrounds']:
        for role in ('O','B'):
            c=case(b['id'],role,'closed_loop');old=complete(root/'forecasts'/c['id'])
            if not old and made>=limit:return
            make_one(root,b,c,True,enc);made+=not bool(old)
    cases=[];selections={}
    for b in plan['backgrounds']:
        cid=b['id'];su=complete(root/'selections'/cid)
        if not su:
            raw=arrays(check_ref(root,b['graph']))
            a,d=(arrays(complete(root/'forecasts'/key(cid,r,'closed_loop'))) for r in ('O','B'))
            selection=select_route(a,d,raw['w0'],raw['wd'],raw['types']);su=freeze(root/'selections'/cid,selection)
        selection=read(su/'record.json');selections[cid]=receipt(su,root)
        d=arrays(complete(root/'forecasts'/key(cid,'B','closed_loop')))
        anchor=selection['spec']['anchor_window'] if selection['eligible'] else 0
        length=min(len(d['observations']),anchor+20,500)
        freeze(root/'stimuli'/cid,{'forecast_reference':receipt(complete(root/'forecasts'/key(cid,'B','closed_loop')),root),
            'length':length,'anchor_window':anchor,'target_window_available':selection['eligible'],
            'no_true_future_inputs':True,'actual_post_anchor_windows':max(0,length-anchor)}, {'observations':d['observations'][:length]})
        roles=['B']
        if selection['eligible']:
            roles+=['R','RB','K']
            if selection['spec'].get('matched') is not None:roles+=['M']
            if selection['spec'].get('late_tick') is not None:roles+=['L']
        cases.append(case(cid,'O','closed_loop'))
        cases.extend(case(cid,r,m) for r in ('B','R','M','L','RB','K') if r in roles for m in ('fixed_input','closed_loop'))
    assert len(cases)<=208 and len({c['id'] for c in cases})==len(cases)
    bp={'cases':cases,'available_cases':len(cases),'maximum_cases':208,'selections':selections,'missing_not_replaced':True}
    u=freeze(root/'branch_plan',bp);shutil.copy2(u/'record.json',root/'branch_plan.json')
    by_id={b['id']:b for b in plan['backgrounds']};records={}
    for c in cases:
        old=complete(root/'forecasts'/c['id'])
        if not old and made>=limit:return
        u=make_one(root,by_id[c['background']],c,True,enc);made+=not bool(old);records[c['id']]=receipt(u,root)
    freeze(root/'prediction_gate',{'records':records,'selections':selections,'available_cases':len(cases),'truth_count_at_seal':0,
        'branch_plan_reference':receipt(complete(root/'branch_plan'),root),'plan_reference':receipt(complete(root/'plan'),root)})
    status(root,'all_forecasts_sealed',available_cases=len(cases))


def require_prediction_gate(root):
    u=complete(root/'prediction_gate')
    if not u:raise ValueError('All forecasts and route choices must be sealed before native truth')
    g=read(u/'record.json');assert len(g['records'])==g['available_cases']<=208
    for ref in list(g['records'].values())+list(g['selections'].values()):check_ref(root,ref)
    return g


def truth(root,limit):
    verify(root);g=require_prediction_gate(root);enc=load_encoder(root/'normalization');plan=read(root/'plan.json')
    cases=read(root/'branch_plan.json')['cases'];by_id={b['id']:b for b in plan['backgrounds']};made=0
    for original in (True,False):
        if not original:
            z=complete(root/'zero_truth_gate');assert z and len(read(z/'record.json')['records'])==16
        for c in cases:
            if (c['role']=='O')!=original:continue
            old=complete(root/'truth'/c['id'])
            if not old and made>=limit:return
            make_one(root,by_id[c['background']],c,False,enc);made+=not bool(old)
        if original:
            records={c['id']:receipt(complete(root/'truth'/c['id']),root) for c in cases if c['role']=='O'}
            freeze(root/'zero_truth_gate',{'records':records,'original_all_fields_bitwise':True})
    records={c['id']:receipt(complete(root/'truth'/c['id']),root) for c in cases}
    freeze(root/'truth_gate',{'records':records,'available_cases':len(cases)})
    status(root,'all_truth_complete',available_cases=len(cases))


def local_outcome(data,spec):
    w,k,j,o=spec['anchor_window'],spec['tick'],spec['target'],spec['output']
    if w>=len(data['actions']):return {'available':False,'reason':'branch_ended_before_frozen_anchor'}
    return {'available':True,'parent_pre':float(data['dense_v_pre'][w,k,j]),'parent_spike':int(data['dense_spikes'][w,k,j]),
        'output_current':float(data['dense_synaptic'][w,k+1,o]),'output_pre':float(data['dense_v_pre'][w,k+1,o]),
        'output_spike':int(data['dense_spikes'][w,k+1,o]),'target_action':int(data['actions'][w]),
        'output_counts':data['counts'][w,-2:].astype(int).tolist(),'restore_current':float(data['edit_current'][w,k,j])}


def analyze(root):
    verify(root);g=require_prediction_gate(root);assert complete(root/'truth_gate')
    plan=read(root/'plan.json');bp=read(root/'branch_plan.json');comparisons={};mechanisms={}
    for c in bp['cases']:
        pu=check_ref(root,g['records'][c['id']]);tu=complete(root/'truth'/c['id']);p,a=arrays(pu),arrays(tu)
        comp=exact_comparison(p,a,c['mode']);comp.update(case=c,predicted_metrics=read(pu/'record.json')['metrics'],actual_metrics=read(tu/'record.json')['metrics'])
        n=min(len(a['actions']),len(p['actions']))
        comp['hidden_pre_max_error_shared_length']=float(np.max(np.abs(p['dense_v_pre'][:n,:,8:126]-a['dense_v_pre'][:n,:,8:126])))
        comparisons[c['id']]=comp
    for b in plan['backgrounds']:
        selection=read(complete(root/'selections'/b['id'])/'record.json')
        if not selection['eligible']:
            mechanisms[b['id']]={'eligible':False,'selection':selection};continue
        spec=selection['spec']
        for mode in ('fixed_input','closed_loop'):
            modes={}
            for kind in ('forecasts','truth'):
                roles={c['role']:local_outcome(arrays(complete(root/kind/c['id'])),spec) for c in bp['cases'] if c['background']==b['id'] and c['mode']==mode and c['role']!='O'}
                interaction=None
                if all(r in roles and roles[r]['available'] for r in ('B','R','RB','K')):
                    interaction=(roles['R']['output_current']-roles['B']['output_current'])-(roles['RB']['output_current']-roles['K']['output_current'])
                modes[kind]={'roles':roles,'output_current_interaction':interaction}
            pred,actual=modes['forecasts'],modes['truth']
            modes['interaction_correct']=None if pred['output_current_interaction'] is None or actual['output_current_interaction'] is None else abs(pred['output_current_interaction']-actual['output_current_interaction'])<1e-12
            modes['parent_directions_correct']={r:(pred['roles'][r].get('parent_spike')==v.get('parent_spike')) for r,v in actual['roles'].items() if v['available'] and pred['roles'].get(r,{}).get('available')}
            mechanisms[b['id']+'_'+mode]={'eligible':True,'spec':spec,**modes}
    flags=('actions_whole_exact','output_counts_whole_exact','output_spikes_whole_exact')
    closed=[v for v in comparisons.values() if v['case']['mode']=='closed_loop']
    summary={'comparisons':comparisons,'mechanisms':mechanisms,'available_cases':len(comparisons),'limit':208,
        'exact_counts':{f:sum(v[f] for v in comparisons.values()) for f in flags},
        'closed_cases':len(closed),'closed_environment_exact':sum(v['environment_whole_exact'] for v in closed),
        'closed_end_exact':sum(v['duration_and_failure_exact'] for v in closed),
        'eligible_backgrounds':sum(read(complete(root/'selections'/b['id'])/'record.json')['eligible'] for b in plan['backgrounds']),
        'network_count':8,'new_fitting':0,'selected_on_control_improvement':False,'all_native_started_from_reset':True,
        'no_route_or_control_replacement':True}
    freeze(root/'analysis',summary);write_json(root/'summary.json',summary);status(root,'completed_pending_review',available_cases=len(comparisons))


def deliver(root):
    cfg=verify(root);review=complete(root/'independent_review');assert review
    audit=read(review/'review.json')
    assert audit['engineering_and_provenance_passed'] and audit['summary_conforms'] and audit['source_counters_conform']
    s=read(root/'summary.json');plan=read(root/'plan.json');startup=read(complete(root/'startup')/'record.json')
    closed=[v for v in s['comparisons'].values() if v['case']['mode']=='closed_loop']
    rows=[]
    for b in plan['backgrounds']:
        vals=[]
        for role in ('O','B','R','M','L','RB','K'):
            u=complete(root/'truth'/key(b['id'],role,'closed_loop'))
            vals.append(str(len(arrays(u)['actions'])) if u else 'NA')
        rows.append('| '+b['id']+' | '+' | '.join(vals)+' |')
    mechanisms=[v for v in s['mechanisms'].values() if v.get('eligible')]
    evaluated=[v for v in mechanisms if v.get('interaction_correct') is not None]
    template=(STUDY/'protocols/M1_final_mechanism_report_template_zh.md').read_text(encoding='utf-8')
    text=template.format(available_cases=s['available_cases'],test_count=startup['tests']['tests_run'],
        eligible=s['eligible_backgrounds'],actions_exact=s['exact_counts']['actions_whole_exact'],
        output_counts_exact=s['exact_counts']['output_counts_whole_exact'],output_spikes_exact=s['exact_counts']['output_spikes_whole_exact'],
        closed_cases=len(closed),environment_exact=s['closed_environment_exact'],end_exact=s['closed_end_exact'],
        interaction_correct=sum(v['interaction_correct'] for v in evaluated),interaction_evaluated=len(evaluated),
        behavior_table='\n'.join(rows),summary_sha256=sha(root/'summary.json'),finished_at_utc=now())
    path=root/'RESULTS_ZH.md'
    if path.exists():assert path.read_text(encoding='utf-8').split('## 1.')[1:]==text.split('## 1.')[1:]
    else:path.write_text(text,encoding='utf-8')
    meta={'summary_sha256':sha(root/'summary.json'),'report_sha256':sha(path),'review_reference':receipt(review,root),
        'available_cases':s['available_cases'],'limits':[208,208],'tests':startup['tests']['tests_run'],
        'new_retuning':0,'new_automatic_followup_authorized':False,'finished_at_utc':now()}
    if not complete(root/'delivery'):save_unit(root/'delivery',{'delivery.json':meta})
    status(root,'completed_reviewed',available_cases=s['available_cases'],report_sha256=sha(path))


def checkpoint(root):
    cfg=verify(root);gens=sorted((root/'training').glob('*/generations/*/attempt_*/completion.json'))
    assert len(gens)>=1
    first=gens[0].parent;state=training.search.load_checkpoint(first,cfg)
    assert state['generation']==1 and state['evaluations']==120
    refs={str(f.relative_to(root)):sha(f) for f in first.iterdir() if f.is_file()}
    first_pid=read(first/'runtime.json')['pid'];assert first_pid!=os.getpid()
    freeze(root/'resume_checkpoint',{'first_generation_files':refs,'loaded_generation':state['generation'],'training_episodes':120,
        'source_chain_verified':True,'first_worker_pid':first_pid,'loaded_in_another_process':True})
    print('CHECKPOINT verified',state['generation'],state['evaluations'],flush=True)


def drive(root):
    (root/'driver_lock').mkdir(exist_ok=True)
    with run_lock(root/'driver_lock'):
        verify(root)
        cp=complete(root/'resume_checkpoint');assert cp, 'First-generation cross-process reload gate is required'
        for f,h in read(cp/'record.json')['first_generation_files'].items():assert sha(root/f)==h
        while not complete(root/'delivery'):
            if (root/'STOP').exists():status(root,'stopped_at_batch_boundary');return
            space(root);tg=complete(root/'training_gate')
            if tg and read(tg/'gate.json')['status']!='eligible_networks_frozen':
                status(root,'insufficient_networks_no_extension');return
            if not tg:phase='train'
            elif not complete(root/'prediction_gate'):phase='predict'
            elif not complete(root/'truth_gate'):phase='truth'
            elif not complete(root/'analysis'):phase='analyze'
            else:phase='review'
            write_json(root/'driver.json',{'status':'running','phase':phase,'pid':os.getpid(),'updated_at_utc':now()})
            command=[sys.executable,'-m','snn_mechanism_study.experiments.final_mechanism_run',phase,'--root',str(root),'--limit','4' if phase in ('train','truth') else '2']
            worker=subprocess.Popen(command,cwd=PROJECT)
            write_json(root/'driver.json',{'status':'running','phase':phase,'pid':os.getpid(),'worker_pid':worker.pid,'updated_at_utc':now()})
            returncode=worker.wait()
            if returncode:raise RuntimeError(f'{phase} worker stopped with exit {returncode}; no automatic retry')
            status(root,phase+'_batch_complete')
        write_json(root/'driver.json',{'status':'completed','pid':os.getpid(),'updated_at_utc':now()})
        status(root,'completed_reviewed',delivery_reference=receipt(complete(root/'delivery'),root))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=PHASES);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--limit',type=int,default=4)
    args=p.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    try:
        if args.command=='drive':drive(root);return
        with run_lock(root):
            if args.command=='prepare':prepare(root)
            elif args.command=='train':train_batch(root,args.limit)
            elif args.command=='inputs':inputs(root)
            elif args.command=='predict':predict(root,args.limit)
            elif args.command=='truth':truth(root,args.limit)
            elif args.command=='analyze':analyze(root)
            elif args.command=='checkpoint':checkpoint(root)
            elif args.command=='review':
                from .final_mechanism_review import run
                run(root)
                deliver(root)
            elif args.command=='status':print(json.dumps(read(root/'status.json'),ensure_ascii=False,indent=2))
    except BaseException:
        save_unit(root/'failures'/uuid4().hex,{'failure.json':{'command':args.command,'created_at_utc':now(),'traceback':traceback.format_exc(),'records_preserved':True}})
        raise


if __name__=='__main__':main()
