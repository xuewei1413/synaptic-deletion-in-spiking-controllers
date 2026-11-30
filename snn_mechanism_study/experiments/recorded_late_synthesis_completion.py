"""Reuse sealed analysis with JSON-key normalization and no numerical recalculation."""

import json
from pathlib import Path
import shutil
from unittest.mock import patch

from . import recorded_late_mechanism as driver
from .e0_m1.full_io import run_lock
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json


def run():
    root=driver.ROOT
    assert complete(root/'analysis') and complete(root/'independent_review')
    before={str(p.relative_to(root)):sha(p) for p in root.glob('**/completion.json') if not any(k in p.parts for k in ('completion_checks','delivery'))}
    summary_sha=sha(root/'summary.json'); original_freeze=driver.freeze
    def normalized_freeze(parent,meta,curves=None):
        canonical=json.loads(json.dumps(meta,ensure_ascii=False,allow_nan=False))
        return original_freeze(parent,canonical,curves)
    with run_lock(root),patch.object(driver,'freeze',side_effect=normalized_freeze),patch.object(driver,'analyze_pair',side_effect=AssertionError('New accounting forbidden')) as account,patch('gymnasium.make',side_effect=AssertionError('New environment forbidden')) as env,patch('snn_mechanism_study.experiments.e1_m1.dynamics.window',side_effect=AssertionError('New native step forbidden')) as native,patch('snn_mechanism_study.experiments.structure_state_cross_core.rollout',side_effect=AssertionError('New rollout forbidden')) as rollout:
        driver.run(root)
        assert account.call_count==env.call_count==native.call_count==rollout.call_count==0
    after={str(p.relative_to(root)):sha(p) for p in root.glob('**/completion.json') if not any(k in p.parts for k in ('completion_checks','delivery'))}
    assert before==after and sha(root/'summary.json')==summary_sha
    result={'completed_unit_hashes':before,'completed_units':len(before),'summary_sha256':summary_sha,
        'source_sha256':sha(Path(__file__)),'new_pair_accounting_calls':0,'new_native_steps':0,'new_environment_calls':0,'new_rollout_calls':0,
        'json_integer_counter_keys_canonicalized_for_metadata_comparison':True,'frozen_driver_and_old_records_not_modified':True}
    old=complete(root/'completion_checks')
    if old: assert read(old/'audit.json')==result
    else: old=save_unit(root/'completion_checks',{'audit.json':result})
    dest=root/'completion_sources'; dest.mkdir(exist_ok=True)
    if not (dest/Path(__file__).name).exists(): shutil.copy2(Path(__file__),dest/Path(__file__).name)
    assert sha(dest/Path(__file__).name)==sha(Path(__file__))
    write_json(root/'status.json',{'stage':'completed_reviewed','pairs_complete':32,'new_native_steps':0,'new_training':0,
        'mechanism_definitions_frozen':True,'cross_design_status':'design_frozen_not_started','completion_reuse_passed':True})
    print(old); print('UNCHANGED COMPLETED UNITS',len(before))


if __name__=='__main__': run()
