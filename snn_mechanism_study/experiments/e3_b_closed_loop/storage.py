"""Freeze selection and archive all inputs independently of earlier experiments."""

from datetime import datetime,timezone
from functools import lru_cache
from pathlib import Path
import shutil
import sys
import time
import traceback
from uuid import uuid4

from snn_mechanism_study.experiments.e1_m1 import common
from snn_mechanism_study.experiments.e1_m1.common import (
    PROJECT,STUDY,np,gym,now,read_json,sha256,verify_unit,complete_unit,new_unit,npz,seal,load_encoder,
)
from snn_mechanism_study.experiments.e3_m1.io import write_json
from .design import select_cases,original_reference
from .kernel import simulate
from .metrics import quality

SOURCE=STUDY/"results/E3_B_M1_pilot_20261026T013102_04e6c2"
PROTOCOL=STUDY/"protocols/E3_B_M1_closed_loop_v1_20261026.md"
DESIGN,FREEZE=PROTOCOL.with_suffix(".json"),PROTOCOL.with_suffix(".freeze.json")


def prepare():
    if DESIGN.exists() or FREEZE.exists():
        raise FileExistsError("Closed-loop plan already frozen; continue its saved run")
    prior=read_json(SOURCE/"plan.json");manifest=read_json(SOURCE/"manifest.json");state=read_json(SOURCE/"progress.json")
    if state["status"]!="pilot_completed" or sha256(SOURCE/"plan.json")!="4523d28d0b6f06ee2f903e5aa24ce2420e2185492c5e103b67319d7cb5d0aa85":
        raise ValueError("Original completed pilot differs")
    if (np.__version__,gym.__version__)!=("1.26.4","1.2.2"):
        raise ValueError("Original numerical runtime required")
    for rel,expected in manifest["source_sha256"].items():
        if sha256(PROJECT/rel)!=expected or sha256(SOURCE/"execution_sources"/rel)!=expected:
            raise ValueError("Frozen dependency changed: "+rel)
    audit_unit=SOURCE/state["audit"]
    verify_unit(audit_unit)
    if sha256(audit_unit/"completion.json")!="cf34e464a836875a9ad803bde435fb1dd7b53efaa6fc3062b983815be605bd84":
        raise ValueError("Source audit changed")
    audit=read_json(audit_unit/"audit.json")
    root=STUDY/"results"/("E3_B_M1_closed_loop_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid4().hex[:6])
    root.mkdir()
    copied={}

    def archive_file(source,destination):
        target=root/destination
        target.parent.mkdir(parents=True,exist_ok=True)
        digest=sha256(source)
        shutil.copy2(source,target)
        copied[destination]={"source":source.relative_to(PROJECT).as_posix(),"sha256":digest}
        return destination

    def archive_unit(source,destination,expected=None):
        value=verify_unit(source)
        if expected is not None and sha256(source/"completion.json")!=expected:
            raise ValueError("Unit differs from source audit")
        for name in (*value["files"],"completion.json"):
            archive_file(source/name,destination+"/"+name)
        return destination

    prior_path=archive_file(SOURCE/"plan.json","selection/source_plan.json")
    archive_unit(audit_unit,"selection/source_audit")
    selection_metrics={}
    metrics={}
    for case in prior["cases"]:
        entry=audit["branches"][case["id"]]
        unit=SOURCE/entry["unit"]
        verify_unit(unit)
        if sha256(unit/"completion.json")!=entry["sha256"]:
            raise ValueError("Fixed branch is not the audited unit")
        selection_metrics[case["id"]]=archive_file(unit/"metrics.json","selection/metrics/"+case["id"]+".json")
        metrics[case["id"]]=read_json(unit/"metrics.json")
    cases=select_cases(prior,metrics)
    normalization=archive_unit(SOURCE/prior["normalization"],"inputs/normalization")
    links={}
    for anchor in prior["anchors"]:
        aid=anchor["id"]
        links[aid]={key:archive_unit(SOURCE/prior["input_links"][aid][key],"inputs/"+aid+"/"+key)
                    for key in ("snapshot","network")}
        links[aid]["original_record"]=archive_unit(PROJECT/anchor["record_unit"],"inputs/"+aid+"/original_record")
    fixed_links={}
    for case in cases:
        entry=audit["branches"][case["id"]]
        fixed_links[case["id"]]=archive_unit(SOURCE/entry["unit"],"fixed_inputs/"+case["id"],entry["sha256"])
    plan={"schema":"E3-B-M1-closed-loop-v1","created_at_utc":now(),"study_date":"2026-10-26",
          "authorization":"User confirmed: 按104条闭环先导推进（推荐）",
          "independent_confirmation":False,"fixed_input_outcomes_seen":True,
          "source_run":SOURCE.relative_to(PROJECT).as_posix(),"source_plan":prior_path,
          "source_audit_completion_sha256":sha256(audit_unit/"completion.json"),
          "selection_metrics":selection_metrics,"cases":cases,"anchors":prior["anchors"],
          "input_links":links,"fixed_links":fixed_links,"normalization":normalization,"source_inputs":copied,
          "planned_branches":104,"treated_branches":96,"sham_branches":8,"maximum_remaining_steps":480,
          "maximum_environment_steps":49920,"dense_recording":"all neurons, all 20 ticks, every surviving window",
          "numeric_threads":1,"minimum_free_bytes":5*1024**3,
          "environment":"CartPole-v1 with original 500-step TimeLimit; own actions and observations",
          "first_batch_branches":12,"protocol_sha256":sha256(PROTOCOL)}
    write_json(DESIGN,plan)
    write_json(FREEZE,{"created_at_utc":now(),"artifacts_sha256":{
        p.relative_to(PROJECT).as_posix():sha256(p) for p in (PROTOCOL,DESIGN)}})
    write_json(root/"plan.json",plan)
    files=common.source_files()+list(Path(__file__).parent.glob("*.py"))
    files+=list((STUDY/"experiments/e3_b_pilot").glob("*.py"))
    files+=[STUDY/"experiments/e2_m1/environment.py",STUDY/"experiments/e3_m1/io.py",
            Path(__file__).parent/"README.md",PROTOCOL,DESIGN,FREEZE]
    hashes={}
    for path in sorted(set(files)):
        relative=path.relative_to(PROJECT)
        target=root/"execution_sources"/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[relative.as_posix()]=sha256(path)
    write_json(root/"manifest.json",{"created_at_utc":now(),"python":sys.version,"numpy":np.__version__,
        "gymnasium":gym.__version__,"source_sha256":hashes,"plan_sha256":sha256(root/"plan.json"),"freeze_sha256":sha256(FREEZE)})
    for name in ("branches","startup_checks","audit","analysis","control_requests","logs"):
        (root/name).mkdir()
    write_json(root/"progress.json",{"status":"prepared","planned_branches":104,"completed_branches":0,
               "sessions":[],"current":None,"error":None,"updated_at_utc":now()})
    verify_run(root)
    return root


@lru_cache(maxsize=4)
def load_context(root,aid):
    root=Path(root);plan=read_json(root/"plan.json");links=plan["input_links"][aid]
    def arrays(path):
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k].copy() for k in z.files}
    initial=arrays(root/links["snapshot"]/"initial_state.npz")
    network=arrays(root/links["network"]/"network.npz")
    record=arrays(root/links["original_record"]/"trajectory.npz")
    anchor=next(a for a in plan["anchors"] if a["id"]==aid)
    reference=original_reference(record,anchor)
    snapshot=read_json(root/links["snapshot"]/"environment.json")
    np.testing.assert_array_equal(initial["v"],reference["start_v"][0])
    np.testing.assert_array_equal(np.asarray(snapshot["observation"],dtype=np.float32),reference["observations"][0])
    np.testing.assert_array_equal(snapshot["state"],reference["environment_states"][0])
    encoder=load_encoder(root/plan["normalization"])
    for value in (*initial.values(),*network.values(),*reference.values()):
        value.flags.writeable=False
    return network["weights"],encoder,snapshot,initial,reference


def fixed_arrays(root,case):
    plan=read_json(root/"plan.json")
    with np.load(root/plan["fixed_links"][case["id"]]/"trajectory.npz",allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def verify_run(root):
    root=Path(root).resolve();m,p=read_json(root/"manifest.json"),read_json(root/"plan.json")
    if (m["python"],m["numpy"],m["gymnasium"])!=(sys.version,np.__version__,gym.__version__):
        raise ValueError("Runtime changed")
    if sha256(root/"plan.json")!=m["plan_sha256"] or sha256(FREEZE)!=m["freeze_sha256"]:
        raise ValueError("Frozen plan changed")
    for rel,h in m["source_sha256"].items():
        if sha256(PROJECT/rel)!=h or sha256(root/"execution_sources"/rel)!=h:
            raise ValueError("Source changed: "+rel)
    for rel,value in p["source_inputs"].items():
        if sha256(root/rel)!=value["sha256"] or sha256(PROJECT/value["source"])!=value["sha256"]:
            raise ValueError("Input changed: "+rel)
    prior=read_json(root/p["source_plan"])
    ms={key:read_json(root/rel) for key,rel in p["selection_metrics"].items()}
    if select_cases(prior,ms)!=p["cases"]:
        raise ValueError("Unregistered selection")
    for c in p["cases"]:
        unit=complete_unit(root/"branches"/c["id"])
        if unit is not None and read_json(unit/"case.json")!=c:
            raise ValueError("Saved identity changed")
    return p


def execute_case(root,plan,case):
    parent=root/"branches"/case["id"]
    previous=complete_unit(parent)
    if previous is not None:
        return previous
    if list(parent.glob("attempt_*/failure.json")):
        raise ValueError("Prior failed branch requires review")
    sham=None if case["is_sham"] else complete_unit(root/"branches"/case["sham_id"])
    if not case["is_sham"] and sham is None:
        raise ValueError("Matched zero branch must complete first")
    if shutil.disk_usage(root).free<plan["minimum_free_bytes"]:
        raise RuntimeError("Less than 5 GiB free; no branch started")
    unit,started=new_unit(parent),time.perf_counter()
    write_json(unit/"case.json",case)
    try:
        weights,encoder,snapshot,initial,reference=load_context(str(root),case["anchor_id"])
        data,ending=simulate(weights,encoder,snapshot,initial,case["operation"])
        fixed=fixed_arrays(root,case)
        metrics=quality(data,ending,snapshot,initial,weights,encoder,case["operation"],reference,fixed)
        npz(unit/"trajectory.npz",**data)
        write_json(unit/"ending.json",ending)
        write_json(unit/"metrics.json",metrics)
        write_json(unit/"references.json",{"input_links":plan["input_links"][case["anchor_id"]],
                   "fixed_input_unit":plan["fixed_links"][case["id"]],
                   "matched_sham_unit":None if sham is None else sham.relative_to(root).as_posix(),
                   "matched_sham_sha256":None if sham is None else sha256(sham/"completion.json"),
                   "environment_advanced":True,"future_reference_consumed_by_kernel":False})
        write_json(unit/"runtime.json",{"elapsed_seconds":time.perf_counter()-started})
        seal(unit)
    except Exception:
        write_json(unit/"failure.json",{"at_utc":now(),"traceback":traceback.format_exc()})
        raise
    return unit
