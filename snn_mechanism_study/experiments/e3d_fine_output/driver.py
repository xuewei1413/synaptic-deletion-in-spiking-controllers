"""One hidden coordinator, one bounded worker at a time, no login task."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from .storage import PROJECT, read, complete, save_unit, receipt, write_json, now, sha, count, space, verify, plan
from ..e0_m1.full_io import run_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    guard = root / "orchestration"
    guard.mkdir(exist_ok=True)
    with run_lock(guard):
        verify(root)
        if complete(root / "delivery"):
            return
        def stage(command, phase, limit=None):
            space(root)
            args = [sys.executable, "-m", "snn_mechanism_study.experiments.e3d_fine_output.run", command, "--root", str(root), "--phase", phase]
            if limit is not None:
                args += ["--limit", str(limit)]
            write_json(root / "driver_state.json", {"status": "running", "phase": phase, "stage": command,
                "pid": os.getpid(), "updated_utc": now()})
            subprocess.run(args, cwd=PROJECT, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            for phase in ("calibration", "scan", "closed"):
                p = plan(root, phase)
                s = root / phase
                if complete(s / "delivery"):
                    continue
                if complete(s / "checkpoint") is None:
                    n = count(s, "branches")
                    if n < 8:
                        stage("work", phase, 8 - n)
                    stage("checkpoint", phase)
                batch = 256 if phase == "scan" else 16
                while count(s, "branches") < len(p["cases"]):
                    stage("work", phase, batch)
                stage("work", phase)
                while complete(s / "delivery") is None:
                    stage("review", phase, batch)
            stage("verify", "closed")
            d = save_unit(root / "delivery", {"verification.json": {"passed": True, "new_training": 0,
                "phases": {p: receipt(complete(root / p / "delivery"), root) for p in ("calibration", "scan", "closed")},
                "selection": receipt(complete(root / "selection"), root), "created_utc": now()}})
            (root / "completion_zh.md").write_text("# E3-D 输出临界邻域细测全部完成\n\n80条完整模型校准、10320条固定输入双输出细扫和封存选择的完整闭环记录及逐条独立审核全部完成，无新训练。详见scan/interpretation_zh.md、closed/interpretation_zh.md及各自conditions.csv。动作临界点、背景失败与行为失败边界分开判读。\n", encoding="utf-8")
            write_json(root / "driver_state.json", {"status": "completed", "pid": os.getpid(), "finished_utc": now(), "delivery_sha256": sha(d / "completion.json")})
        except Exception as exc:
            write_json(root / "driver_failure.json", {"error": repr(exc), "created_utc": now()})
            write_json(root / "driver_state.json", {"status": "stopped_on_error", "pid": os.getpid(), "updated_utc": now()})
            raise


if __name__ == "__main__":
    main()
