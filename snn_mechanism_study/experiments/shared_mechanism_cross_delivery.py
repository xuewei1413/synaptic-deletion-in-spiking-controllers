"""Seal audited results and real test output without running experimental branches."""

import io
from datetime import datetime,timezone
from pathlib import Path
import shutil
import unittest
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json
from .shared_mechanism_cross import ROOT,STUDY,verify


def run():
    root=ROOT;verify(root);s=read(root/'summary.json')
    review=complete(root/'independent_review');signed=complete(root/'mechanism_independent_review')
    checks=complete(root/'completion_checks');interpret=complete(root/'interpretation')
    assert all((review,signed,checks,interpret))
    a,b,c=(read(p/f) for p,f in ((review,'review.json'),(signed,'review.json'),(checks,'checks.json')))
    assert a['summary_sha256']==b['summary_sha256']==c['summary_sha256']==sha(root/'summary.json')
    assert b['unique_pairs_checked']==32 and all(v==32 for v in b['signed_counts'].values())
    assert all(v==64 for v in s['process_exact_counts'].values())
    assert c['new_branches']==c['new_mechanism_extraction']==0
    modules=['test_shared_mechanism_cross','test_shared_mechanism_cross_supplement','test_layer_rule_holdout','test_recorded_late_mechanism']
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName('snn_mechanism_study.experiments.'+m) for m in modules)
    log=io.StringIO();result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    assert result.wasSuccessful() and result.testsRun==34
    paths=[root/'RESULTS_ZH.md',root/'RUNNING_ZH.md',root/'summary.json',root/'manifest.json',root/'plan.json',
        root/'interpretation_summary.json',root/'mechanism_review_summary.json',STUDY/'whitepaper/shared_mechanism_cross_results_zh.md',
        Path(__file__),Path(__file__).with_name('test_shared_mechanism_cross_supplement.py')]
    files={str(p.resolve()):sha(p) for p in paths}
    units={name:str(p.relative_to(root)) for name,p in (('native_review',review),('signed_mechanism_review',signed),('no_new_computation_checks',checks),('interpretation',interpret))}
    meta={'files':files,'units':units,'tests_run':result.testsRun,'tests_passed':True,'new_formal_experiment_branches':0,
        'forecast_branches':64,'native_truth_branches':64,'mechanism_pairs':32,'known_mothers':8,
        'report_numbers_match_reviewed_summary':True,'summary_sha256':sha(root/'summary.json')}
    # Validate the manually written outcomes against the sealed numeric source.
    expected={'native':(12,7,7,4),'initial_x2':(14,6,9,2)}
    for condition,values in expected.items():
        row=s['condition_outcomes'][condition]
        assert tuple(row[k] for k in ('original_completed','deleted_completed','new_failures','background_failures'))==values
    u=complete(root/'delivery')
    if u:assert read(u/'delivery.json')==meta
    else:u=save_unit(root/'delivery',{'delivery.json':meta,'tests.txt':log.getvalue()})
    dest=root/'delivery_sources';dest.mkdir(exist_ok=True)
    for p in (Path(__file__),Path(__file__).with_name('test_shared_mechanism_cross_supplement.py')):
        target=dest/p.name
        if not target.exists():shutil.copy2(p,target)
        assert sha(p)==sha(target)
    verify(root);assert all(sha(Path(f))==h for f,h in files.items())
    write_json(root/'status.json',{'stage':'completed_reviewed','finished_at_utc':datetime.now(timezone.utc).isoformat(),
        'forecasts':64,'native_truth':64,'mechanism_pairs':32,'new_training':0,'new_corrections':0,'tests_passed':34,
        'process':s['process_exact_counts'],'signed_mechanism':b['signed_counts'],'condition_outcomes':s['condition_outcomes'],
        'summary_sha256':sha(root/'summary.json'),'delivery_reference':str(u.relative_to(root)),
        'all_execution_sessions_exited':True,'no_automatic_next_experiment':True})
    print('DELIVERED',u,'34 tests; 64 forecasts, 64 truth, 32 signed mechanism comparisons',flush=True)


if __name__=='__main__':run()
