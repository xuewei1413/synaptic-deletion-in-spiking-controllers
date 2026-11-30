"""Checkpoint and no-new-computation completion checks outside frozen execution sources."""

import argparse
from pathlib import Path
from unittest.mock import patch
import shutil
from .e3c_formula_audit_v2.run import read,sha,complete,save_unit
from .e5d_new_parents.storage import receipt,check_ref
from .shared_mechanism_cross import ROOT,prepare,starts,predict,truth,analyze,verify


def run(root,command):
    if command=='checkpoint':
        keys=['g00_native_original','g00_native_deleted20']
        refs={k:receipt(complete(root/'forecasts'/k),root) for k in keys}
        assert not complete(root/'prediction_gate') and not list((root/'truth').glob('*/attempt_*/completion.json'))
        values={'refs':refs,'forecasts':2,'truth':0,'first_predictor_process_exited':True}
        old=complete(root/'resume_checkpoint')
        if old: assert read(old/'checkpoint.json')==values
        else: save_unit(root/'resume_checkpoint',{'checkpoint.json':values})
    else:
        for ref in read(complete(root/'resume_checkpoint')/'checkpoint.json')['refs'].values(): check_ref(root,ref)
        before=sha(root/'summary.json')
        counts={p.relative_to(root).as_posix():sha(p) for p in root.glob('**/completion.json')}
        with patch('snn_mechanism_study.experiments.shared_mechanism_cross.run_branch',side_effect=AssertionError('No new branch')),patch('snn_mechanism_study.experiments.shared_mechanism_cross.extract',side_effect=AssertionError('No recomputation')):
            prepare(root);starts(root);predict(root);truth(root)
        assert sha(root/'summary.json')==before
        assert all(sha(root/p)==h for p,h in counts.items())
        verify(root)
        values={'first_two_checkpoint_receipts_unchanged':True,'complete_units_reused':len(counts),
            'new_branches':0,'new_mechanism_extraction':0,'summary_unchanged':True,'summary_sha256':before,
            'source_sha256':sha(Path(__file__))}
        old=complete(root/'completion_checks')
        if old: assert read(old/'checks.json')==values
        else: save_unit(root/'completion_checks',{'checks.json':values})
    dest=root/'completion_sources'/Path(__file__).name; dest.parent.mkdir(exist_ok=True)
    if not dest.exists(): shutil.copy2(Path(__file__),dest)
    assert sha(dest)==sha(Path(__file__))
    print(command,values,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('checkpoint','complete'));p.add_argument('--root',type=Path,default=ROOT)
    args=p.parse_args();run(args.root.resolve(),args.command)
