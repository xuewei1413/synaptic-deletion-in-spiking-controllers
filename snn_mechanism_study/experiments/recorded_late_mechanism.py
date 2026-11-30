"""Resumable synthesis of already sealed truth; numerical rollout is forbidden."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import shutil
from unittest.mock import patch

from .e0_m1.full_io import run_lock
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,receipt,check_ref
from .structure_state_cross import freeze,pin_unit
from .recorded_late_mechanism_core import analyze_pair

STUDY=Path(__file__).resolve().parents[1]
PROJECT=STUDY.parent
SOURCE=STUDY/'results/M1_layer_rule_holdout_20261108_v1'
ROOT=STUDY/'results/M1_late_response_synthesis_20261109_v1'
SOURCE_HASH='98407ac2e96ffa0d18731b6c31096ba49d4e9765c535bf26b416a02025d44285'


def check_sources():
    m=read(SOURCE/'manifest.json')
    assert all(sha(Path(p))==h for p,h in m['pinned'].items())
    assert sha(SOURCE/'summary.json')==SOURCE_HASH
    review=complete(SOURCE/'independent_review'); assert review
    assert read(review/'review.json')['summary_sha256']==SOURCE_HASH
    return m


def setup(root):
    m=check_sources()
    if (root/'manifest.json').exists():
        pins=read(root/'manifest.json')['pinned']
        assert all(sha(Path(p))==h for p,h in pins.items())
        return
    pins=dict(m['pinned'])
    for name in ('recorded_late_mechanism.py','recorded_late_mechanism_core.py','recorded_late_mechanism_review.py','test_recorded_late_mechanism.py'):
        p=Path(__file__).with_name(name); pins[str(p)]=sha(p)
    for p in (STUDY/'docs/plans/2026-11-09-recorded-late-mechanism-analysis.md',SOURCE/'summary.json',SOURCE/'plan.json',SOURCE/'manifest.json'):
        pins[str(p)]=sha(p)
    for d in (SOURCE/'truth',SOURCE/'structures',SOURCE/'prefixes'):
        for c in d.glob('*/attempt_*/completion.json'): pin_unit(c.parent,pins)
    for name in ('independent_review','interpretation','completion_checks','delivery'):
        pin_unit(complete(SOURCE/name),pins)
    for rel in ('M1_robustness_mechanism_synthesis_20261106_v1/summary.json','M1_structure_state_cross_20261106_v1/summary.json',
                'M1_structure_state_cross_20261106_v1/RESULTS_ZH.md','E4_M1_pathway_20261030T003932_84a6cb/interpretation_zh.md'):
        p=STUDY/'results'/rel; pins[str(p)]=sha(p)
    for p in [PROJECT/'_generalization_v10f.py',PROJECT/'_analyze_generalization_v10f.py',PROJECT/'_phase8/v10f_generalization_morph.csv',*sorted((PROJECT/'tmp/v10f_generalization').glob('*.json'))]:
        pins[str(p)]=sha(p)
    write_json(root/'manifest.json',{'source_summary_sha256':SOURCE_HASH,'pinned':pins,'new_native_steps':0,'posthoc_development_only':True})
    dest=root/'execution_sources'; dest.mkdir(exist_ok=True)
    for name in ('recorded_late_mechanism.py','recorded_late_mechanism_core.py','recorded_late_mechanism_review.py','test_recorded_late_mechanism.py'):
        shutil.copy2(Path(__file__).with_name(name),dest/name)


def legacy_inventory():
    paths=sorted((PROJECT/'tmp/v10f_generalization').glob('*.json'))
    records=[read(p) for p in paths]
    return {'examined_summary_files':len(paths),'network_seeds':sorted(r['seed'] for r in records),
        'overlap_with_current_eight_mothers':sorted({r['seed'] for r in records}&set(range(261300100,261300108))),
        'fields_in_examined_summaries':sorted(set().union(*(r.keys() for r in records))),
        'examined_files_include_full_neural_trajectories':False,
        'old_script_observation_noise_implementation':'adds Gaussian noise to raw observations, despite introductory z-noise wording',
        'old_script_initial_state_implementation':'scales unwrapped physical state and passes it to controller; inspect precision and observation parity before reuse',
        'mechanism_or_new_validation_not_established_by_these_summaries':True,
        'new_environment_steps':0}


def summarize(records):
    groups={}
    for label in ('false_negative','false_positive','retained_other','new_failure_other','background_failed'):
        rows=[x for x in records if x['group']==label]
        def ranges(path):
            values=[]
            for r in rows:
                value=r
                for key in path: value=value[key] if value is not None else None
                if value is not None: values.append(value)
            return [min(values),max(values)] if values else None
        groups[label]={'pairs':len(rows),'independent_mothers':len({r['network_seed'] for r in rows}),
            'first_output_spike_window_range':ranges(('timeline','output_spike','window_one')),
            'first_action_window_range':ranges(('timeline','action_window_one')),
            'first_action_to_end_gap_range':ranges(('closed_outcome_descriptors','first_action_to_last_recorded_step_gap')),
            'first_action_event_counts':dict(Counter(r['first_action']['output_changed_events'] for r in rows if r['first_action'])),
            'first_action_counts':[{'pair':r['pair_id'],**r['first_action']} for r in rows if r['first_action']]}
    all_events=[x for r in records for x in r['event_accounts']]
    return {'groups':groups,'all_pairs':len(records),'selected_event_accounts':len(all_events),
        'decomposition_max_residual':max(r['decomposition_max_residual'] for r in records),
        'reset_identity_max_residual':max(r['reset_identity_max_residual'] for r in records),
        'window_start_carry_nonzero_event_accounts':sum(abs(x['window_start_carry_in_pre_fixed_event_gates'])>1e-12 for x in all_events),
        'positive_history_and_propagation_opposing_event_accounts':sum(x['history']*x['propagated_net']<0 for x in all_events),
        'old_early_risk_model_unchanged':True,'new_model_prediction_errors_not_being_diagnosed':True,
        'new_training':0,'new_truth':0,'new_environment_steps':0,'new_model_rollouts':0,'new_fit':0}


def run(root):
    setup(root)
    source=read(SOURCE/'summary.json'); plan=read(SOURCE/'plan.json')
    output=[]
    for row in source['rows']:
        pair,aid,gid=row['pair_id'],row['trial'],row['graph']
        old=complete(root/'pairs'/pair)
        if old: meta=read(old/'record.json')
        else:
            a=arrays(complete(SOURCE/'truth'/f'{aid}_z_closed_loop'))
            b=arrays(complete(SOURCE/'truth'/f'{aid}_{gid}_closed_loop'))
            f0=arrays(complete(SOURCE/'truth'/f'{aid}_z_fixed_input'))
            fd=arrays(complete(SOURCE/'truth'/f'{aid}_{gid}_fixed_input'))
            matrix=arrays(check_ref(SOURCE,plan['graphs'][gid]))
            stats,derived=analyze_pair(a,b,f0,fd,matrix['w0'],matrix['wd'])
            group=('background_failed' if not row['baseline_complete'] else
                   'false_negative' if row['new_failure'] and row['early_risk']<.5 else
                   'false_positive' if not row['new_failure'] and row['early_risk']>=.5 else
                   'new_failure_other' if row['new_failure'] else 'retained_other')
            meta={**stats,'pair_id':pair,'trial':aid,'graph':gid,'network_seed':row['network_seed'],'group':group,
                'original_phase':row['phase_actual'],'original_early_risk':row['early_risk'],
                'baseline_complete':row['baseline_complete'],'new_failure':row['new_failure'],
                'actual_metrics':row['deleted_actual'],'new_native_steps':0}
            freeze(root/'pairs'/pair,meta,derived)
        output.append(meta)
        write_json(root/'status.json',{'stage':'analyzing_saved_records','pairs_complete':len(output),'pairs_planned':32,'new_native_steps':0})
        print('ACCOUNTED',len(output),pair,meta['group'],meta['timeline'],flush=True)
    assert Counter(r['group'] for r in output)=={'false_negative':8,'false_positive':2,'retained_other':10,'new_failure_other':10,'background_failed':2}
    legacy=legacy_inventory(); summary={**summarize(output),'records':output,'legacy_generalization_inventory':legacy}
    freeze(root/'analysis',summary)
    write_json(root/'summary.json',summary)
    m=read(root/'manifest.json'); assert all(sha(Path(p))==h for p,h in m['pinned'].items())
    write_json(root/'status.json',{'stage':'completed_pending_review','pairs_complete':32,'new_native_steps':0,'new_training':0,'indicators_not_yet_frozen':True})
    print('SUMMARY',{k:v for k,v in summary.items() if k not in ('records','groups')},flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); args=p.parse_args()
    root=args.root.resolve(); root.mkdir(parents=True,exist_ok=True)
    with run_lock(root),ExitStack() as guards:
        checks=[guards.enter_context(patch(name,side_effect=AssertionError('New numerical rollout forbidden in recorded synthesis')))
                for name in ('gymnasium.make','snn_mechanism_study.experiments.e1_m1.dynamics.window','snn_mechanism_study.experiments.structure_state_cross_core.rollout')]
        run(root)
        assert all(c.call_count==0 for c in checks)


if __name__=='__main__': main()
