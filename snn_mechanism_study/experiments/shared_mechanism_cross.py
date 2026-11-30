"""Frozen structure by initial-distribution forecasts, followed by gated native truth."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import traceback
from uuid import uuid4
import numpy as np
from .e0_m1.full_io import run_lock
from .e1_m1.common import gym, load_encoder
from .e2_m1.environment import capture
from .e2_lesion.edits import hh_edges, sample_edges
from .e3c_formula_audit_v2.run import read, sha, complete, save_unit, write_json
from .e5d_new_parents.storage import arrays, check_ref, receipt
from .structure_state_cross import freeze, pin_unit
from .structure_state_cross_core import exact_comparison
from .layer_rule_holdout import integer_ids
from .shared_mechanism_cross_core import run_branch, scaled_snapshot, extract, compare_features

STUDY=Path(__file__).resolve().parents[1]
PROJECT=STUDY.parent
RESULTS=STUDY/'results'
PARENT=RESULTS/'E5E_M1_automatic_new_parents_20261105_v1'
DEVELOPMENT=RESULTS/'M1_late_response_synthesis_20261109_v1'
ROOT=RESULTS/'M1_shared_mechanism_cross_20261109_v1'
DESIGN=STUDY/'protocols/M1_shared_mechanism_cross_v1_20261109_plan.json'
DESIGN_SHA='6c9b25d669b28bce80add30e214069f2cada06516769cd737ebc06a726d68746'


def frozen(path,meta,data=None):
    return freeze(path,json.loads(json.dumps(meta,ensure_ascii=False)),data)


def verify(root):
    m=read(root/'manifest.json')
    assert all(sha(Path(p))==h for p,h in m['pinned'].items())
    assert sha(root/'plan.json')==m['plan_sha256']
    assert sha(root/'normalization/encoder.json')==m['encoder_sha256']
    return read(root/'plan.json')


def prepare(root):
    if (root/'manifest.json').exists(): return verify(root)
    assert sha(DESIGN)==DESIGN_SHA
    design=read(DESIGN)
    pins=dict(read(DEVELOPMENT/'manifest.json')['pinned'])
    for name in ('shared_mechanism_cross.py','shared_mechanism_cross_core.py','shared_mechanism_cross_review.py','test_shared_mechanism_cross.py'):
        p=Path(__file__).with_name(name); pins[str(p.resolve())]=sha(p)
    for rel in ('protocols/M1_shared_mechanism_cross_v1_20261109_plan.json','protocols/M1_shared_mechanism_cross_v1_20261109.md','protocols/M1_shared_mechanism_metrics_v1_20261109.md','docs/plans/2026-11-09-shared-mechanism-execution.md'):
        p=STUDY/rel; pins[str(p.resolve())]=sha(p)
    assert sha(DEVELOPMENT/'summary.json')=='b4da1bccc33e334f4b17805a42d12c55f181745928650934b2807055d9c46347'
    pins[str((DEVELOPMENT/'summary.json').resolve())]=sha(DEVELOPMENT/'summary.json')
    seen=set()
    paths=set(RESULTS.glob('*/plan.json'))|set(RESULTS.glob('*/config.json'))|set(RESULTS.glob('*/context_plan.json'))|set(RESULTS.glob('*/collection_plan/attempt_*/plan.json'))|set(RESULTS.glob('*/*/attempt_*/*plan.json'))|set(RESULTS.glob('*/*config.json'))
    for p in sorted(paths):
        if p.resolve().is_relative_to(root): continue
        pins[str(p.resolve())]=sha(p); seen|=integer_ids(read(p))
    fresh={t['episode_seed'] for t in design['trials']}|{t['deletion_seed'] for t in design['trials']}
    assert not seen.intersection(fresh), 'Registered seed collision; stop without replacement'
    prior={t['network_seed']:set() for t in design['trials']}
    # Metadata archives include all prior variants of these mothers; no trajectories are run.
    records=list(RESULTS.glob('*/structures/*/attempt_*/record.json'))+list(RESULTS.glob('*/inputs/*/attempt_*/input.json'))
    for p in records:
        if p.resolve().is_relative_to(root): continue
        meta=read(p); seed=meta.get('network_seed'); signature=meta.get('wd_sha256')
        if seed in prior and signature:
            prior[seed].add(signature); pin_unit(p.parent,pins)
    assert all(prior.values())
    root.mkdir(parents=True,exist_ok=True)
    graphs={}
    for t in design['trials'][::2]:
        seed=t['network_seed']; pu=check_ref(PARENT,t['parent_reference']); pin_unit(pu,pins)
        w0=arrays(pu)['w0']; binary=(w0!=0).astype(np.uint8); denominator=len(hh_edges(binary))
        edges=sample_edges(binary,int(.2*denominator),t['deletion_seed']); wd=w0.copy(); wd[tuple(edges.T)]=0.
        sig=hashlib.sha256(wd.tobytes()).hexdigest()
        assert sig not in prior[seed], 'Previously used matrix; stop without reseeding'
        gu=frozen(root/'structures'/str(seed),{'network_seed':seed,'deletion_seed':t['deletion_seed'],'deleted_count':len(edges),
            'hh_denominator':denominator,'actual_fraction':len(edges)/denominator,'wd_sha256':sig,'prior_signatures':sorted(prior[seed])},
            {'w0':w0,'wd':wd,'edges':edges})
        graphs[str(seed)]=receipt(gu,root)
    source_norm=PARENT/'normalization/encoder.json'; pins[str(source_norm.resolve())]=sha(source_norm)
    (root/'normalization').mkdir(exist_ok=True); shutil.copy2(source_norm,root/'normalization/encoder.json')
    assert all(sha(Path(p))==h for p,h in pins.items())
    plan={**design,'status':'execution_authorized','authorization':'2026-11-09 用户：启动','design_sha256':DESIGN_SHA,
        'graphs':graphs,'no_environment_preparation_steps':True,'source_design_preserved':True}
    write_json(root/'plan.json',plan)
    write_json(root/'manifest.json',{'pinned':pins,'plan_sha256':sha(root/'plan.json'),'encoder_sha256':sha(root/'normalization/encoder.json')})
    for name,h in pins.items():
        p=Path(name)
        if p.suffix=='.py' and p.is_relative_to(PROJECT):
            dest=root/'execution_sources'/p.relative_to(PROJECT); dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest); assert sha(dest)==h
    write_json(root/'status.json',{'stage':'prepared','forecasts':0,'native_truth':0,'new_training':0})
    return plan


def starts(root):
    plan=verify(root)
    for t in plan['trials']:
        if complete(root/'initial_states'/t['id']): continue
        env=gym.make('CartPole-v1')
        try:
            obs,_=env.reset(seed=t['episode_seed']); base=capture(env,obs)
        finally: env.close()
        frozen(root/'initial_states'/t['id'],{**t,'native':scaled_snapshot(base,1.),'initial_x2':scaled_snapshot(base,2.),'environment_steps':0})
    print('INITIAL_STATES 16 draws; no environment preparation actions',flush=True)


def branch_id(trial,condition,structure):
    return f'{trial}_{condition}_{structure}'


def inputs(root,plan,b):
    raw=arrays(check_ref(root,plan['graphs'][str(b['network_seed'])]))
    initial=read(complete(root/'initial_states'/b['trial'])/'record.json')[b['condition']]
    return raw['w0'],raw['w0'] if b['structure']=='original' else raw['wd'],initial


def prediction_gate(root):
    u=complete(root/'prediction_gate')
    if not u: raise ValueError('All predictions and mechanism accounts must be sealed first')
    g=read(u/'record.json'); assert len(g['records'])==64 and len(g['mechanisms'])==32
    for ref in list(g['records'].values())+list(g['mechanisms'].values()): check_ref(root,ref)
    return g


def predict(root,limit=None):
    plan=verify(root); encoder=load_encoder(root/'normalization'); records={}; added=0
    for b in plan['branches']:
        key=b['id']; u=complete(root/'forecasts'/key)
        if not u:
            if limit is not None and added>=limit: return
            data,metrics=run_branch(*inputs(root,plan,b),encoder,True)
            u=frozen(root/'forecasts'/key,{**b,'metrics':metrics},data); added+=1
        records[key]=receipt(u,root)
        write_json(root/'status.json',{'stage':'predicting','forecasts':len(records),'native_truth':0,'forecast_limit':64})
        print('PREDICTION',len(records),key,read(u/'record.json')['metrics']['steps'],flush=True)
    mechanisms={}
    for t in plan['trials']:
        raw=arrays(check_ref(root,plan['graphs'][str(t['network_seed'])]))
        for condition in ('native','initial_x2'):
            pair=t['id']+'_'+condition
            u=complete(root/'mechanism_predictions'/pair)
            if not u:
                a=arrays(check_ref(root,records[branch_id(t['id'],condition,'original')]))
                b=arrays(check_ref(root,records[branch_id(t['id'],condition,'deleted20')]))
                u=frozen(root/'mechanism_predictions'/pair,extract(a,b,raw['w0'],raw['wd']))
            mechanisms[pair]=receipt(u,root)
    frozen(root/'prediction_gate',{'records':records,'mechanisms':mechanisms,'all_64_forecasts_and_32_mechanism_accounts_sealed':True})
    print('PREDICTION_GATE sealed; 64 predictions, 32 mechanism accounts',flush=True)


def truth(root,limit=None):
    plan=verify(root); g=prediction_gate(root); encoder=load_encoder(root/'normalization'); added=0
    for structure in ('original','deleted20'):
        if structure=='deleted20':
            z=complete(root/'zero_truth_gate'); assert z and len(read(z/'record.json')['records'])==32
        for b in plan['branches']:
            if b['structure']!=structure: continue
            key=b['id']; u=complete(root/'truth'/key)
            if not u:
                if limit is not None and added>=limit: return
                data,metrics=run_branch(*inputs(root,plan,b),encoder,False)
                if structure=='original':
                    pred=arrays(check_ref(root,g['records'][key]))
                    for field in data: np.testing.assert_array_equal(data[field],pred[field])
                    for suffix in ('pre','post','spikes'): np.testing.assert_array_equal(pred['reference_'+suffix],data['dense_'+('v_'+suffix if suffix!='spikes' else suffix)])
                u=frozen(root/'truth'/key,{**b,'metrics':metrics,'zero_bitwise':structure=='original'},data); added+=1
            count=len(list((root/'truth').glob('*/attempt_*/completion.json')))
            write_json(root/'status.json',{'stage':'native_truth','forecasts':64,'native_truth':count,'truth_limit':64})
            print('TRUTH',count,key,read(u/'record.json')['metrics']['steps'],flush=True)
        if structure=='original':
            refs={b['id']:receipt(complete(root/'truth'/b['id']),root) for b in plan['branches'] if b['structure']=='original'}
            frozen(root/'zero_truth_gate',{'records':refs,'all_32_original_truth_bitwise':True})


def analyze(root):
    plan=verify(root); g=prediction_gate(root); comparisons={}; rows=[]
    for b in plan['branches']:
        key=b['id']; pu=check_ref(root,g['records'][key]); tu=complete(root/'truth'/key); assert tu
        p,a=arrays(pu),arrays(tu); n=min(len(a['actions']),len(p['actions']))
        comparisons[key]={**exact_comparison(p,a,'closed_loop'),'network_seed':b['network_seed'],'condition':b['condition'],
            'structure':b['structure'],'hidden_spikes_whole_exact':bool(np.array_equal(p['dense_spikes'][:,:,8:126],a['dense_spikes'][:,:,8:126])),
            'hidden_pre_max_error_shared_windows':float(np.max(np.abs(p['dense_v_pre'][:n,:,8:126]-a['dense_v_pre'][:n,:,8:126]))),
            'actual_metrics':read(tu/'record.json')['metrics'],'predicted_metrics':read(pu/'record.json')['metrics']}
    for t in plan['trials']:
        raw=arrays(check_ref(root,plan['graphs'][str(t['network_seed'])]))
        for condition in ('native','initial_x2'):
            pair=t['id']+'_'+condition; ou=complete(root/'truth'/branch_id(t['id'],condition,'original')); du=complete(root/'truth'/branch_id(t['id'],condition,'deleted20'))
            a,b=arrays(ou),arrays(du); predicted=read(check_ref(root,g['mechanisms'][pair])/'record.json')
            features=extract(a,b,raw['w0'],raw['wd']); u=frozen(root/'mechanism_truth'/pair,features)
            om,dm=(read(x/'record.json')['metrics'] for x in (ou,du))
            rows.append({'pair':pair,'trial':t['id'],'network_seed':t['network_seed'],'condition':condition,
                'original':om,'deleted':dm,'new_failure':bool(om['completed'] and dm['failed']),
                'background_failure':om['failed'],'original_return':float(a['rewards'].sum()),'deleted_return':float(b['rewards'].sum()),
                'first_action_window_one':features['first_action_window_one'],'first_output_event':features['first_output_event'],
                'output_changed_but_actions_same':features['first_output_event'] is not None and features['first_action_right_censored'],
                'actions_changed_but_control_held':features['first_action_window_one'] is not None and dm['completed'],
                'first_output_later_than_six':features['first_output_event'] is not None and features['first_output_event']['window_one']>6,
                'first_action_later_than_six':features['first_action_window_one'] is not None and features['first_action_window_one']>6,
                'truth_features':receipt(u,root),'mechanism_comparison':compare_features(predicted,features)})
            print('MECHANISM',pair,'first action',features['first_action_window_one'],'completed',om['completed'],dm['completed'],flush=True)
    conditions={}
    for condition in ('native','initial_x2'):
        rs=[r for r in rows if r['condition']==condition]
        conditions[condition]={'pairs':len(rs),'original_completed':sum(r['original']['completed'] for r in rs),'deleted_completed':sum(r['deleted']['completed'] for r in rs),
            'new_failures':sum(r['new_failure'] for r in rs),'background_failures':sum(r['background_failure'] for r in rs),
            'actions_changed_control_held':sum(r['actions_changed_but_control_held'] for r in rs)}
    paired=[]
    for t in plan['trials']:
        r={x['condition']:x for x in rows if x['trial']==t['id']}
        paired.append({'trial':t['id'],'network_seed':t['network_seed'],'native_original_return':r['native']['original_return'],
            'scaled_original_return':r['initial_x2']['original_return'],'native_deleted_return':r['native']['deleted_return'],
            'scaled_deleted_return':r['initial_x2']['deleted_return'],'deletion_new_failure_native':r['native']['new_failure'],
            'deletion_new_failure_scaled':r['initial_x2']['new_failure']})
    flags=('actions_whole_exact','output_counts_whole_exact','output_spikes_whole_exact','hidden_spikes_whole_exact','environment_whole_exact','duration_and_failure_exact')
    mf=('output_event_set_exact','parent_event_set_exact','output_ledger_labels_exact','parent_ledger_labels_exact')
    summary={'rows':rows,'comparisons':comparisons,'paired_distribution_outcomes':paired,'condition_outcomes':conditions,
        'process_exact_counts':{f:sum(c[f] for c in comparisons.values()) for f in flags},
        'mechanism_exact_counts':{f:sum(r['mechanism_comparison'][f] for r in rows) for f in mf},
        'by_mother':{str(seed):[r for r in paired if r['network_seed']==seed] for seed in sorted({t['network_seed'] for t in plan['trials']})},
        'available_pairs':32,'available_branches':64,'new_training':0,'corrections':0,'retuning':False,
        'unrepresented_categories':{'no_output_event':sum(r['first_output_event'] is None for r in rows),
            'no_action_divergence':sum(r['first_action_window_one'] is None for r in rows)},
        'initial_distribution_only_not_dynamics_generalization':True,'no_structure_quality_ranking':True}
    frozen(root/'analysis',summary); write_json(root/'summary.json',summary)
    write_json(root/'status.json',{'stage':'completed_pending_review','forecasts':64,'native_truth':64,'process':summary['process_exact_counts'],'mechanism':summary['mechanism_exact_counts']})
    print('SUMMARY',summary['process_exact_counts'],summary['mechanism_exact_counts'],conditions,flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=('prepare','starts','predict','truth','analyze','all')); p.add_argument('--root',type=Path,default=ROOT); p.add_argument('--limit',type=int)
    args=p.parse_args(); root=args.root.resolve(); root.mkdir(parents=True,exist_ok=True)
    try:
        with run_lock(root):
            if args.command in ('prepare','all'): prepare(root)
            if args.command in ('starts','all'): starts(root)
            if args.command in ('predict','all'): predict(root,args.limit)
            if args.command in ('truth','all'): truth(root,args.limit)
            if args.command in ('analyze','all'): analyze(root)
    except BaseException:
        save_unit(root/'failures'/uuid4().hex,{'failure.json':{'command':args.command,'traceback':traceback.format_exc(),'records_preserved':True}})
        raise


if __name__=='__main__': main()
