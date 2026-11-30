"""Single hidden coordinator; release measurement only after calibration review."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from .storage import PROJECT, complete, read, write_json, save_unit, receipt, now, count, space, verify, sha
from ..e0_m1.full_io import run_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    with run_lock(guard):
        verify(root)
        def stage(command, phase, limit=None):
            space(root)
            args = [sys.executable, "-m", "snn_mechanism_study.experiments.e3c_output_cross.run", command,
                    "--root", str(root), "--phase", phase]
            if limit is not None:
                args += ["--limit", str(limit)]
            write_json(root / "driver_state.json", {"status": "running", "phase": phase, "stage": command,
                "pid": os.getpid(), "updated_utc": now()})
            subprocess.run(args, cwd=PROJECT, check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            if complete(root / "delivery"):
                return
            for phase, planned in (("calibration", 80), ("measurement", 2080)):
                s = root / phase
                if complete(s / "delivery") is None:
                    if complete(s / "checkpoint") is None:
                        n = count(s, "branches")
                        if n < 8:
                            stage("work", phase, 8 - n)
                        stage("checkpoint", phase)
                    while count(s, "branches") < planned:
                        stage("work", phase, 16)
                    stage("work", phase)
                    while complete(s / "delivery") is None:
                        stage("review", phase, 16)
                verdict = read(complete(s / "delivery") / "verification.json")
                if phase == "calibration" and not verdict["calibration_passed"]:
                    write_json(root / "driver_state.json", {"status": "stopped_on_calibration_gate", "measurement_released": False,
                        "pid": os.getpid(), "updated_utc": now()})
                    return
            stage("verify", "measurement")
            refs = {p: receipt(complete(root / p / "delivery"), root) for p in ("calibration", "measurement")}
            d = save_unit(root / "delivery", {"verification.json": {"passed": True, "phases": refs,
                "total_branches": 2160, "new_training": 0, "created_utc": now()}})
            (root / "completion_zh.md").write_text("# E3-C 双轨交叉先导全部完成\n\n80条校准和2080条正式分支保存、重读核验及交叉分析完成。四网均为开发样本，无新训练。\n\n详见measurement/interpretation_zh.md、conditions.csv及analysis下逐条件与跨结构匹配表。输出匹配不足、未观察撤除后恢复、背景失败及改善均保留。\n", encoding="utf-8")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(), "finished_utc": now(),
                "delivery_sha256": sha(d / "completion.json")})
        except Exception as exc:
            write_json(root / "driver_failure.json", {"error": repr(exc), "created_utc": now()})
            write_json(root / "driver_state.json", {"status": "stopped_on_error", "pid": os.getpid(), "updated_utc": now()})
            raise


if __name__ == "__main__":
    main()
