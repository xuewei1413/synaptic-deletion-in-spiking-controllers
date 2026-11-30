"""Completion re-entry with all new numerical rollouts explicitly forbidden."""

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

from . import layer_rule_holdout as driver
from .e0_m1.full_io import run_lock
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit,write_json


def run(root):
    driver.verify(root)
    review=complete(root/"independent_review"); assert review
    summary_sha=sha(root/"summary.json")
    assert read(review/"review.json")["summary_sha256"]==summary_sha
    excluded=("completion_checks","delivery")
    before={str(p.relative_to(root)):sha(p) for p in root.glob("**/completion.json") if not any(k in p.relative_to(root).parts for k in excluded)}
    with run_lock(root),patch.object(driver,"rollout",side_effect=AssertionError("New rollout forbidden")) as rollout,patch.object(driver,"native_window",side_effect=AssertionError("New prefix forbidden")) as window,patch.object(driver.gym,"make",side_effect=AssertionError("New environment forbidden")) as env:
        driver.setup(root); driver.prefixes(root); driver.forecast(root); driver.truth(root); driver.analyze(root)
        assert rollout.call_count==window.call_count==env.call_count==0
    after={str(p.relative_to(root)):sha(p) for p in root.glob("**/completion.json") if not any(k in p.relative_to(root).parts for k in excluded)}
    assert before==after and sha(root/"summary.json")==summary_sha
    s=read(root/"summary.json"); driver.verify(root)
    result={"completed_unit_count":len(before),"completed_unit_hashes":before,"summary_sha256":summary_sha,
        "source_sha256":sha(Path(__file__)),"cross_process_reentry_passed":True,"new_rollout_calls":0,"new_prefix_calls":0,"new_environment_calls":0,
        "available_forecasts":s["available_branches"],"new_training":0,"formal_sources_unchanged":True}
    old=complete(root/"completion_checks")
    if old: assert read(old/"audit.json")==result
    else: old=save_unit(root/"completion_checks",{"audit.json":result})
    dest=root/"completion_sources"/Path(__file__).name; dest.parent.mkdir(exist_ok=True)
    if not dest.exists(): shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    write_json(root/"status.json",{"stage":"completed_reviewed","forecasts":s["available_branches"],"native_truth":s["available_branches"],
        "stage_correct_counts":s["phase_correct_counts"],"early_brier_better_than_both_baselines":s["early_brier_better_than_both_baselines"],
        "completion_reentry_passed":True,"new_training":0})
    print(old); print("UNCHANGED COMPLETED UNITS",len(before))


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("root",type=Path); run(p.parse_args().root.resolve())
