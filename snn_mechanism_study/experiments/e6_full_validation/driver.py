"""One hidden coordinator; bounded single-process numeric batches."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from ..e0_m1.full_io import run_lock
from .storage import PROJECT, read, sha, write_json, complete, receipt, now, count, space, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    with run_lock(guard):
        verify(root)
        def stage(command, phase, limit=None, kind=None):
            space(root)
            args = [sys.executable, "-m", "snn_mechanism_study.experiments.e6_full_validation.run", command,
                    "--root", str(root), "--phase", phase]
            if limit is not None:
                args += ["--limit", str(limit)]
            if kind is not None:
                args += ["--kind", kind]
            write_json(root / "driver_state.json", {"status": "running", "stage": command, "phase": phase,
                "pid": os.getpid(), "updated_utc": now()})
            subprocess.run(args, cwd=PROJECT, check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        def forecasts(phase):
            s = root / phase
            if complete(s / "checkpoints/predictions") is None:
                n = count(s, "predictions")
                if n < 6:
                    stage("predict", phase, 6 - n)
                stage("checkpoint", phase)
            stage("startup-check", phase)
            while count(s, "predictions") < 1728:
                stage("predict", phase, 6)
            stage("predict", phase)
            if phase == "holdout":
                while count(s, "repeats") < 6:
                    stage("repeats", phase, 2)
                stage("repeats", phase)
        try:
            if complete(root / "delivery"):
                write_json(root / "driver_state.json", {"status": "already_completed", "pid": os.getpid(), "updated_utc": now()})
                return
            if complete(root / "regression/delivery") is None:
                forecasts("regression")
                while complete(root / "regression/delivery") is None:
                    stage("analyze", "regression", 4)
            regression = complete(root / "regression/delivery")
            verdict = read(regression / "verdicts.json")
            if verdict["primary_status"] != "passed":
                write_json(root / "driver_state.json", {"status": "stopped_on_regression_gate", "primary_status": verdict["primary_status"],
                    "pid": os.getpid(), "updated_utc": now(), "holdout_released": False})
                (root / "running_zh.md").write_text("# E6.6 已停止于回归门槛\n\n回归主模型判定：" + verdict["primary_status"] +
                    "。未见条件尚未运行；不自动换模型或调整规则。详见regression/interpretation_zh.md。\n", encoding="utf-8")
                return
            if complete(root / "holdout/delivery") is None:
                while complete(root / "holdout/anchor_gate") is None:
                    stage("originals", "holdout", 2)
                forecasts("holdout")
                s = root / "holdout"
                if complete(s / "checkpoints/truth") is None:
                    n = count(s, "truth")
                    if n < 4:
                        stage("truth", "holdout", 4 - n)
                    stage("checkpoint", "holdout", kind="truth")
                while count(s, "truth") < 576:
                    stage("truth", "holdout", 8)
                stage("truth", "holdout")
                while complete(s / "delivery") is None:
                    stage("analyze", "holdout", 4)
            stage("verify", "holdout")
            refs = {phase: receipt(complete(root / phase / "delivery"), root) for phase in ("regression", "holdout")}
            outcomes = {phase: read(complete(root / phase / "delivery") / "verdicts.json")["primary_status"] for phase in refs}
            from .storage import save_unit
            save_unit(root / "delivery", {"verification.json": {"passed": True, "phases": refs, "primary_statuses": outcomes,
                "formal_predictions": 3456, "repeat_predictions": 6, "new_truth": 576,
                "original_preparation_episodes": 32, "new_training": 0, "created_utc": now()}})
            (root / "interpretation_zh.md").write_text("# E6.6 两阶段完成\n\n完整回归：" + outcomes["regression"] +
                "；未见边集与新起点：" + outcomes["holdout"] +
                "。主模型始终为memory_rebuild。\n\n两阶段分别见regression/interpretation_zh.md和holdout/interpretation_zh.md；旧条件回归不计独立验证，未见条件仍来自8个已见母网。共3456正式预测、6重复、576新真值及32准备回合，无新训练。\n", encoding="utf-8")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(), "primary_statuses": outcomes,
                "finished_utc": now(), "delivery_sha256": sha(complete(root / "delivery") / "completion.json")})
        except Exception as exc:
            write_json(root / "driver_failure.json", {"error": repr(exc), "created_utc": now()})
            write_json(root / "driver_state.json", {"status": "stopped_on_error", "pid": os.getpid(), "updated_utc": now()})
            raise


if __name__ == "__main__":
    main()
