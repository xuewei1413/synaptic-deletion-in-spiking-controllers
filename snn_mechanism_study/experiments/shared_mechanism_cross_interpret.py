"""Read-only interpretation of the frozen 64-branch cross; no simulation or fitting."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import numpy as np
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .e5d_new_parents.storage import arrays,check_ref


def run(root):
    p,s=read(root/'plan.json'),read(root/'summary.json')
    review=read(complete(root/'independent_review')/'review.json'); assert review['summary_sha256']==sha(root/'summary.json')
    details=[]; aggregates={}
    for r in s['rows']:
        f=read(check_ref(root,r['truth_features'])/'record.json'); pf=read(complete(root/'mechanism_predictions'/r['pair'])/'record.json')
        labels=Counter(); parents=Counter(); compress=0.; history=0.; reset=0.; deletion=0.; propagation=0.
        for x in f['event_accounts']:
            labels['+'.join(x['dominant_terms']) or 'none']+=1
            for item in x['incoming']:
                if 'parent' in item:
                    y=item['parent']; parents['+'.join(y['dominant_terms']) or 'none']+=1
                    history=max(history,abs(y['terms']['history']))
                    reset=max(reset,abs(y['history_components']['reset']))
                    deletion=max(deletion,abs(y['history_components']['deletion']))
                    propagation=max(propagation,abs(y['history_components']['propagation']))
                    compress=max(compress,abs(y['history_components']['compression']))
        key=f"{r['trial']}_{r['condition']}_deleted20"
        prediction=arrays(complete(root/'forecasts'/key)); actual=arrays(complete(root/'truth'/key))
        n=min(len(actual['actions']),len(prediction['actions']))
        row={'pair':r['pair'],'network_seed':r['network_seed'],'condition':r['condition'],'new_failure':r['new_failure'],
            'background_failure':r['background_failure'],'completed':r['deleted']['completed'],
            'first_output_window':None if f['first_output_event'] is None else f['first_output_event']['window_one'],
            'first_action_window':f['first_action_window_one'],'same_input_prefix':f['same_input_prefix_windows'],
            'output_dominant_labels':dict(labels),'parent_dominant_labels':dict(parents),
            'parent_history_max':history,'parent_accumulated_deletion_max':deletion,'parent_accumulated_propagation_max':propagation,
            'parent_accumulated_reset_max':reset,'native_compression_component_max':compress,
            'early_readout_counts':dict(Counter('away_or_unchanged' if x<=0 else 'toward_not_crossed' if x<1 else 'crossed' for x in f['readout_pressure'][:6])),
            'early_shared_input_available':f['first6_shared_input_windows'],
            'first_output_time_exact':pf['first_output_event']==f['first_output_event'],
            'first_action_time_exact':pf['first_action_window_one']==f['first_action_window_one'],
            'same_length_prefix_continuous_hidden_max_error':float(np.max(np.abs(prediction['dense_v_pre'][:n,:,8:126]-actual['dense_v_pre'][:n,:,8:126]))),
            'compression_injected_positions':int(np.count_nonzero(np.abs(prediction['compression_injection'])>1e-12)),
            'guards_saved':int(prediction['guard_saved'].sum()),'guards_used':int(prediction['guard_incoming'].sum()),
            'prediction_process':s['comparisons'][key],'mechanism':r['mechanism_comparison']}
        details.append(row)
    for condition in ('native','initial_x2'):
        rs=[r for r in details if r['condition']==condition]
        aggregates[condition]={'first_output_later_than_6':sum(r['first_output_window'] is not None and r['first_output_window']>6 for r in rs),
            'first_action_later_than_6':sum(r['first_action_window'] is not None and r['first_action_window']>6 for r in rs),
            'no_output_event':sum(r['first_output_window'] is None for r in rs),'no_action_change':sum(r['first_action_window'] is None for r in rs),
            'first_output_time_correct':sum(r['first_output_time_exact'] for r in rs),'first_action_time_correct':sum(r['first_action_time_exact'] for r in rs),
            'output_dominant_counts':dict(sum((Counter(r['output_dominant_labels']) for r in rs),Counter())),
            'parent_dominant_counts':dict(sum((Counter(r['parent_dominant_labels']) for r in rs),Counter())),
            'hidden_pre_max':max(r['same_length_prefix_continuous_hidden_max_error'] for r in rs),
            'guards_saved':sum(r['guards_saved'] for r in rs),'guards_used':sum(r['guards_used'] for r in rs)}
    out_of_native_support=[]
    for t in p['trials']:
        cp=read(complete(root/'initial_states'/t['id'])/'record.json')
        if np.any(np.abs(cp['initial_x2']['state'])>.05): out_of_native_support.append(t['id'])
    pattern_changes=[r for r in s['paired_distribution_outcomes'] if r['deletion_new_failure_native']!=r['deletion_new_failure_scaled']]
    result={'summary_sha256':sha(root/'summary.json'),'review_sha256':sha(complete(root/'independent_review')/'review.json'),
        'details':details,'aggregate':aggregates,'scaled_states_outside_native_support':out_of_native_support,
        'paired_new_failure_category_changes':pattern_changes,'new_simulations':0,'new_fitting':0,'source_sha256':sha(Path(__file__))}
    old=complete(root/'interpretation')
    if old: assert read(old/'interpretation.json')==result
    else: old=save_unit(root/'interpretation',{'interpretation.json':result})
    dest=root/'interpretation_sources'/Path(__file__).name;dest.parent.mkdir(exist_ok=True)
    if not dest.exists():shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    write_json(root/'interpretation_summary.json',result)
    print('INTERPRETATION',aggregates,'outside support',len(out_of_native_support),'changed',pattern_changes,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
