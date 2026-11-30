"""Single-writer batch scheduling around the verified trajectory executor."""

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import unittest
from uuid import uuid4

from . import run_full_responses as runner
from .checks import compare_results
from .full_io import PROJECT, STUDY, inside, load_result, read_json, run_lock, sha256, verify_completion, write_json


SPEC = STUDY / "protocols/E0_M1_batch_spec_v1_20261022.json"
PROTOCOL = STUDY / "protocols/E0_M1_batch_execution_v2_20261022.md"


class QualityBlocked(RuntimeError):
    pass


class AnalysisFailed(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def expand_batches(plan, spec, development=False):
    owners, covered, batches = {}, set(), []
    for definition in spec["batches"]:
        if definition["kind"] != "computation":
            continue
        selected = [g for g in plan["groups"] if all(
            g["group"][key] == value for key,value in definition["group_filter"].items())]
        required = list(dict.fromkeys(tid for g in selected for tid in g["branches"].values()))
        owned = []
        for tid in required:
            if tid not in owners:
                owners[tid] = definition["id"]
                owned.append(tid)
            elif owners[tid] not in definition["depends_on"]:
                raise ValueError("Undeclared cross-batch dependency")
        group_ids = [g["id"] for g in selected]
        if covered.intersection(group_ids):
            raise ValueError("Group assigned to multiple batches")
        covered.update(group_ids)
        counts = {"groups": len(selected), "branch_records": sum(len(g["branches"]) for g in selected),
                  "required_unique_trajectories": len(required), "new_executions": len(owned),
                  "reused_unique_trajectories": len(required)-len(owned)}
        if not development and any(definition[key] != value for key,value in counts.items()):
            raise ValueError("Frozen batch counts changed: " + definition["id"])
        batches.append({**definition, **counts, "group_ids": group_ids,
                        "required_ids": required, "owned_ids": owned})
    if covered != {g["id"] for g in plan["groups"]} or set(owners) != set(plan["trajectories"]):
        raise ValueError("Batch coverage is incomplete")
    return batches


def event(root, kind, **details):
    record = {"at_utc": now(), "event": kind, **details}
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
        stream.flush()
        os.fsync(stream.fileno())


def create_campaign(date, development=False, output_root=None):
    root, plan, manifest = runner.new_run("smoke" if development else "full", date,
                                          output_root or STUDY / "results")
    spec = read_json(SPEC)
    if sha256(spec["source_plan"]) != spec["source_plan_sha256"]:
        raise ValueError("Reference plan changed")
    if not development and sha256(root / "plan.json") != spec["source_plan_sha256"]:
        raise ValueError("Scientific plan differs from approved plan")
    config = {"schema": "E0-M1-batch-execution-v2", "development": development,
              "batches": expand_batches(plan,spec,development),
              "spec_sha256": sha256(SPEC), "plan_sha256": manifest["plan_sha256"],
              "free_disk_bytes_minimum": spec["execution"]["free_disk_bytes_minimum"]}
    write_json(root / "campaign.json", config)
    for source in (SPEC, PROTOCOL, STUDY / "protocols/E0_M1_batched_launch_plan_zh.md"):
        relative = source.relative_to(PROJECT)
        target = root / "execution_sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source,target)
        manifest["source_sha256"][relative.as_posix()] = sha256(source)
    manifest.update(execution_backend=config["schema"], campaign_sha256=sha256(root / "campaign.json"),
                    status="created")
    write_json(root / "manifest.json",manifest)
    write_json(root / "campaign_state.json", {"status":"created", "current_batch":None,
        "batches":{b["id"]:{"status":"pending"} for b in config["batches"]},
        "acknowledged_requests":[], "sessions":[], "reused_at_recovery":0})
    (root / "control_requests").mkdir()
    (root / "logs").mkdir()
    (root / "launches").mkdir()
    progress(root,config,read_json(root / "campaign_state.json"))
    event(root,"campaign_created",development=development,trajectories=len(plan["trajectories"]))
    return root


def progress(root,config,campaign):
    plan, state = read_json(root / "plan.json"), read_json(root / "state.json")
    good = {tid for tid,item in state["trajectories"].items() if item["quality_passed"]}
    groups = sum(all(tid in good for tid in g["branches"].values()) for g in plan["groups"])
    value = {"updated_at_utc":now(),"status":campaign["status"],"current_batch":campaign["current_batch"],
             "current_trajectory":campaign.get("current_trajectory"),
             "validated_trajectories":len(good),"planned_trajectories":len(plan["trajectories"]),
             "complete_comparisons":groups,"planned_comparisons":len(plan["groups"]),
             "batches":campaign["batches"],"process":campaign.get("process"),
             "remaining_trajectories":len(plan["trajectories"])-len(good)}
    write_json(root / "progress.json",value)
    write_json(root / "campaign_state.json",campaign)
    lines=["# M1 E0 批次进度","",f"状态：{value['status']}；当前阶段：{value['current_batch']}。",
           f"轨迹：{len(good)}/{len(plan['trajectories'])}；完整比较组：{groups}/{len(plan['groups'])}。","",
           "| 批次 | 状态 | 新增轨迹计划 | 报告 |","| --- | --- | --- | --- |"]
    for batch in config["batches"]:
        item=campaign["batches"][batch["id"]]
        report=item.get("report")
        link=f"[中文报告]({(root/report/'report_zh.md').as_posix()})" if report else "待生成"
        lines.append(f"| {batch['id']} {batch['name_zh']} | {item['status']} | {len(batch['owned_ids'])} | {link} |")
    if campaign.get("final_report"):
        lines += ["",f"[中文总报告]({(root/campaign['final_report']/'report_zh.md').as_posix()})"]
    if campaign.get("error"):
        lines += ["","错误记录见 campaign_state.json 和日志；原始尝试保留。"]
    (root / "progress_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def recover_records(root,plan):
    state=read_json(root / "state.json")
    if not set(state["trajectories"]) <= set(plan["trajectories"]):
        raise QualityBlocked("Unknown trajectory in ledger")
    recovered=0
    for tid,item in plan["trajectories"].items():
        known=state["trajectories"].get(tid)
        if known:
            verify_completion(root,known)
        parent=root / "trajectories" / tid
        candidates=[]
        for marker in sorted(parent.glob("attempt_*/completion.json")) if parent.exists() else []:
            entry={"path":marker.parent.relative_to(root).as_posix(),"completion_sha256":sha256(marker)}
            folder, completion=verify_completion(root,entry)
            saved=read_json(folder / "input_spec.json")
            checks=read_json(folder / "checks.json")
            if (completion["trajectory_id"] != tid or completion["content_sha256"] != item["content_sha256"]
                or completion.get("execution_plan_sha256") != sha256(root / "plan.json")
                or saved != item):
                raise QualityBlocked("Attempt identity mismatch: "+str(folder))
            if not completion["quality_passed"] or not checks["quality_passed"]:
                raise QualityBlocked("Prior quality failure needs review: "+str(folder))
            entry["quality_passed"]=True
            candidates.append((completion["finished_at_utc"],folder,entry))
        if not candidates:
            if known:
                raise QualityBlocked("Ledger references a missing completion")
            continue
        candidates.sort(key=lambda x:(x[0],str(x[1])))
        baseline=load_result(candidates[0][1] / "measured.npz")
        for _,folder,_ in candidates[1:]:
            if not compare_results(baseline,load_result(folder / "measured.npz"),atol=0)["passed"]:
                raise QualityBlocked("Completed attempts disagree: "+tid)
        chosen=candidates[0][2]
        if known and known != chosen:
            event(root,"duplicate_completion_reconciled",trajectory=tid,previous=known,selected=chosen)
        if not known:
            recovered+=1
        state["trajectories"][tid]=chosen
    write_json(root / "state.json",state)
    return recovered


def request_pause(root,after_batch=False,after_completed=None):
    root=Path(root).resolve()
    manifest=read_json(root / "manifest.json")
    if after_completed is not None and manifest["mode"] != "smoke":
        raise ValueError("Threshold pause is a development test only")
    request={"id":uuid4().hex,"created_at_utc":now(),"mode":"batch" if after_batch else "trajectory",
             "after_completed":after_completed}
    write_json(root / "control_requests" / (request["id"]+".json"),request)
    return request


def pause_requested(root,campaign,at_batch_end=False):
    completed=len(read_json(root / "state.json")["trajectories"])
    for file in sorted((root / "control_requests").glob("*.json")):
        request=read_json(file)
        if request["id"] in campaign["acknowledged_requests"]:
            continue
        if request["mode"] == "batch" and not at_batch_end:
            continue
        if request["after_completed"] is not None and completed < request["after_completed"]:
            continue
        campaign["acknowledged_requests"].append(request["id"])
        event(root,"pause_acknowledged",request=request["id"],completed=completed)
        return True
    return False


def verify_campaign(root):
    manifest=read_json(root / "manifest.json")
    runner.check_sources(root,manifest)
    if sha256(root / "plan.json") != manifest["plan_sha256"] or sha256(root / "campaign.json") != manifest["campaign_sha256"]:
        raise QualityBlocked("Campaign plan integrity mismatch")
    if manifest["python"] != sys.version or manifest["numpy"] != runner.np.__version__:
        raise QualityBlocked("Numerical environment changed")
    plan, config=read_json(root / "plan.json"),read_json(root / "campaign.json")
    if config["batches"] != expand_batches(plan,read_json(SPEC),config["development"]):
        raise QualityBlocked("Batch ownership differs from frozen specification")
    return manifest, plan, config


def preflight(root):
    base=runner.preflight(root)
    from . import test_batch_campaign
    log=io.StringIO()
    result=unittest.TextTestRunner(stream=log,verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(test_batch_campaign))
    folder=root / base["path"]
    (folder / "batch_unit_tests.txt").write_text(log.getvalue(),encoding="utf-8")
    combined={**base,"batch_unit_tests":result.testsRun,"batch_tests_passed":result.wasSuccessful(),
              "passed":base["passed"] and result.wasSuccessful()}
    write_json(folder / "campaign_gate.json",combined)
    if not combined["passed"]:
        raise QualityBlocked("Startup tests failed; no full trajectories executed")
    return combined


def analyze_batch(root,batch):
    from .analyze_full_responses import analyze
    try:
        output,summary=analyze(root,group_ids=batch["group_ids"],
                               stage_label=f"{batch['id']} 批次结果：{len(batch['group_ids'])}组")
        if summary["analyzed_groups"] != len(batch["group_ids"]) or summary["sham_quality_failures"]:
            raise ValueError("Batch analysis coverage or sham check failed")
        return output,summary
    except Exception as error:
        raise AnalysisFailed(str(error)) from error


def verify_analysis(root,relative):
    folder=inside(root,relative)
    for file,digest in read_json(folder / "artifact_sha256.json").items():
        if sha256(inside(folder,file)) != digest:
            raise AnalysisFailed("Completed analysis changed: "+relative)


def worker(root):
    from .campaign_process import process_identity
    root=Path(root).resolve()
    with run_lock(root):
        manifest,plan,config=verify_campaign(root)
        campaign=read_json(root / "campaign_state.json")
        campaign.update(status="running",current_batch="B0",error=None,process=process_identity(os.getpid()))
        campaign["sessions"].append({"started_at_utc":now(),"process":campaign["process"],"argv":sys.argv})
        manifest["status"]="running"
        write_json(root / "manifest.json",manifest)
        progress(root,config,campaign)
        event(root,"worker_started",process=campaign["process"])
        try:
            manifest["preflight"]=preflight(root)
            if shutil.disk_usage(root).free < config["free_disk_bytes_minimum"]:
                raise QualityBlocked("Insufficient free disk space")
            campaign["reused_at_recovery"]+=recover_records(root,plan)
            for batch in config["batches"]:
                campaign["current_batch"]=batch["id"]
                entry=campaign["batches"][batch["id"]]
                runner.check_sources(root,manifest)
                state=read_json(root / "state.json")
                for tid in batch["required_ids"]:
                    if tid not in batch["owned_ids"] and tid not in state["trajectories"]:
                        raise QualityBlocked("Required earlier control is missing")
                if entry["status"] == "completed":
                    if batch["group_ids"]:
                        verify_analysis(root,entry["report"])
                    event(root,"completed_batch_reused",batch=batch["id"])
                    progress(root,config,campaign)
                    if pause_requested(root,campaign,at_batch_end=True):
                        campaign["status"]="paused"
                        break
                    continue
                entry["status"]="running"
                entry.setdefault("started_at_utc",now())
                event(root,"batch_started",batch=batch["id"])
                progress(root,config,campaign)
                for tid in batch["owned_ids"]:
                    if pause_requested(root,campaign):
                        campaign["status"]="paused"
                        break
                    if tid in state["trajectories"]:
                        verify_completion(root,state["trajectories"][tid])
                        continue
                    if shutil.disk_usage(root).free < config["free_disk_bytes_minimum"]:
                        raise QualityBlocked("Insufficient free disk space")
                    campaign["current_trajectory"]=tid
                    progress(root,config,campaign)
                    result,checks=runner.execute_trajectory(root,plan["trajectories"][tid])
                    state["trajectories"][tid]=result
                    write_json(root / "state.json",state)
                    event(root,"trajectory_completed",batch=batch["id"],trajectory=tid,
                          quality=checks["quality_passed"],prediction=checks["prediction"]["passed"])
                    progress(root,config,campaign)
                    if not checks["quality_passed"]:
                        raise QualityBlocked("Trajectory quality failed: "+tid)
                if campaign["status"] == "paused":
                    entry["status"]="paused"
                    break
                campaign["current_trajectory"]=None
                entry["status"]="analyzing"
                progress(root,config,campaign)
                if batch["group_ids"]:
                    output,summary=analyze_batch(root,batch)
                    entry.update(report=output.relative_to(root).as_posix(),summary=summary)
                entry.update(status="completed",finished_at_utc=now())
                event(root,"batch_completed",batch=batch["id"])
                progress(root,config,campaign)
                if pause_requested(root,campaign,at_batch_end=True):
                    campaign["status"]="paused"
                    break
            if campaign["status"] != "paused":
                campaign["current_batch"]="B8"
                progress(root,config,campaign)
                from .analyze_full_responses import analyze
                try:
                    output,summary=analyze(root)
                except Exception as error:
                    raise AnalysisFailed(str(error)) from error
                if summary["sham_quality_failures"]:
                    raise QualityBlocked("Final sham comparison failed")
                if not config["development"] and not summary["full_experiment_completed"]:
                    raise AnalysisFailed("Final coverage is incomplete")
                campaign.update(final_report=output.relative_to(root).as_posix(),summary=summary,
                    status="development_completed" if config["development"] else
                    "completed_with_prediction_deviations" if summary["prediction_deviation_unique_trajectories"] else "completed")
                manifest.update(analysis_directory=campaign["final_report"],summary=summary)
            runner.check_sources(root,manifest)
        except KeyboardInterrupt:
            campaign.update(status="interrupted",error="Keyboard interrupt; completed records retained")
        except QualityBlocked:
            campaign.update(status="quality_blocked",error=traceback.format_exc())
        except AnalysisFailed:
            campaign.update(status="analysis_failed",error=traceback.format_exc())
        except Exception:
            campaign.update(status="failed",error=traceback.format_exc())
        campaign["current_trajectory"]=None
        campaign["sessions"][-1].update(finished_at_utc=now(),status=campaign["status"])
        manifest.update(status=campaign["status"],finished_at_utc=now())
        write_json(root / "manifest.json",manifest)
        progress(root,config,campaign)
        event(root,"worker_finished",status=campaign["status"],error=campaign.get("error"))
        return 0 if campaign["status"] in ("paused","completed","completed_with_prediction_deviations","development_completed") else 1
