"""Final read-only source, derived-table, figure and report checks."""

import csv
import json
from pathlib import Path
import re
import shutil
import struct

from snn_mechanism_study.experiments.e1_m1.common import read_json,sha256,verify_unit,new_unit,seal,now
from snn_mechanism_study.experiments.e3_a_boundary.storage import verify_run
from .detail import ROOT,SOURCE

DETAIL=ROOT/"detail/attempt_d10b5771c42942f2903a75fac686a5b7"
FIGURES=ROOT/"figures/attempt_c23b1749411b4a43bd88d258ca678852"


def main():
    checks=[]
    def require(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(dict(check=name,passed=True))
    verify_unit(ROOT);verify_unit(DETAIL)
    d=read_json(ROOT/"derived.json");r=d["main_grid"];s=read_json(ROOT/"summary.json")
    for name,expected in d.items():
        with (ROOT/"tables"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:actual=list(csv.DictReader(f))
        def enc(v):return json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else "" if v is None else str(v)
        require("CSV equals sealed JSON: "+name,actual==[{k:enc(row.get(k)) for k in actual[0]} for row in expected] if expected else not actual)
    require("Paired baseline accounting",sum(x["baseline_cap"] for x in r)==1116 and sum(x["extra_failure"] for x in r)==454 and sum(x["strict_preserved"] for x in r)==662)
    require("Background failure retained",sum(not x["baseline_cap"] for x in r)==36 and sum(x["lost_steps"]<0 for x in r)==8)
    require("Complete duration patterns",s["duration_patterns"]==dict(SSF=272,SFF=76,SSS=14,FFF=10))
    require("Coverage patterns",s["coverage_patterns"]==dict(SSS=214,FFF=138,SFF=20))
    require("No observed nonmonotonic curves",s["duration_nonmonotone"]==s["coverage_nonmonotone"]==0)
    require("Full-input recovery after release",all(x["fixed_recovery_window"]==x["duration"]+1 for x in r))
    require("Delayed strict failures",sum(x["extra_failure"] and x["earlier_after_op"] for x in r)==180)
    require("D100 misses later strict failures",sum(x["extra_failure"] and x["D100"]==0 for x in r)==72)
    require("Changed actions with retained task",sum(x["closed_action_changed"] and x["strict_preserved"] for x in r)==394)
    require("Same first counts across duration",all(p["same_first_counts"] and p["same_first_delta"] for p in d["duration_pairs"]))
    require("Duration induced 348 safe-to-failure pairs",sum(p["only_b_failed"] for p in d["duration_pairs"])==348)
    require("Direction-sensitive 98 pairs",sum(p["only_a_failed"] or p["only_b_failed"] for p in d["direction_pairs"])==98)
    detail=read_json(DETAIL/"summary.json")
    for x in detail["exact_comparisons"]:
        require("Exact saved behavior: "+x["comparison"],x["n"]==x["behavior_exact"] and x["output_counts_exact"]==x["first_counts_exact"]==0)
    require("Matched state groups",len(d["state_counterexamples"])==46)
    weakest=detail["weakest_failure"]
    require("Single-window counterexample",weakest["counts_first"]==[17,17] and weakest["baseline_counts_first"]==[17,18] and weakest["remaining_steps"]==62 and weakest["reference_steps"]==401)
    ex=read_json(DETAIL/"examples.json")
    state=read_json(ROOT/"examples.json")["same_counts_different_state"]
    a,b=[ex[state[k]]["row"] for k in ("safe","hurt")]
    require("Matched first counts, different outcomes",a["counts_first"]==b["counts_first"]==[15,18] and (a["remaining_steps"],b["remaining_steps"])==(241,15))
    require("Strong-reference action prefix verified",all(p["first10_actions_equal"] for p in d["interface_pairs"]))
    manifest=read_json(FIGURES/"figure_manifest.json")
    for name,item in manifest["exports"].items():
        if not name.endswith((".png",".pdf")):continue
        path=FIGURES/name
        require("Figure digest: "+name,sha256(path)==item["sha256"])
        if name.endswith(".png"):
            with path.open("rb") as f:header=f.read(24)
            size=list(struct.unpack(">II",header[16:24]))
            require("PNG dimensions: "+name,header[:8]==b"\x89PNG\r\n\x1a\n" and size==item["pixels"] and min(size)>=1000)
    require("Four figure pairs",sum(name.endswith(".png") for name in manifest["exports"])==4 and sum(name.endswith(".pdf") for name in manifest["exports"])==4)
    require("Visual review saved",(FIGURES/"visual_review_zh.md").is_file())
    report=ROOT/"interpretation_zh.md"
    links=re.findall(r"\]\((E:/[^)]+)\)",report.read_text(encoding="utf-8"))
    require("Report local references exist",len(links)>=10 and all(Path(link).is_file() for link in links))
    plan=verify_run(SOURCE)
    require("Original complete source unchanged",len(plan["cases"])==2688)
    if not (FIGURES/"completion.json").exists():seal(FIGURES)
    verify_unit(FIGURES)
    interpretation=new_unit(ROOT/"interpretation")
    shutil.copy2(report,interpretation/"interpretation_zh.md")
    seal(interpretation)
    unit=new_unit(ROOT/"delivery_validation")
    shutil.copy2(__file__,unit/"verify.py")
    result=dict(checked_at_utc=now(),all_passed=True,checks=checks,n_checks=len(checks),
        original_run_unchanged=True,no_new_simulation=True,
        analysis_receipt_sha256=sha256(ROOT/"completion.json"),detail_receipt_sha256=sha256(DETAIL/"completion.json"),
        figures_receipt_sha256=sha256(FIGURES/"completion.json"),
        report_sha256=sha256(report),report_archive=interpretation.relative_to(ROOT).as_posix(),
        original_branch_count=len(plan["cases"]))
    (unit/"verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    seal(unit)
    print(json.dumps(dict(n_checks=len(checks),all_passed=True,validation=str(unit)),ensure_ascii=False),flush=True)


if __name__=="__main__":main()
