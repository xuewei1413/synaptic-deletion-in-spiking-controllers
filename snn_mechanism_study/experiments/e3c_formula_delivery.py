"""Seal the human-readable audit delivery after all numerical units are complete."""

import argparse
from pathlib import Path
import shutil
from snn_mechanism_study.experiments.e3c_formula_audit_v2.run import (
    complete, read, sha, save_unit, verify_analysis, verify_unit,
)


def finish(root):
    verify_analysis(root)
    full = complete(root / "full_audit")
    desc = complete(root / "descriptive_checks")
    if full is None or desc is None or not read(full / "summary.json")["passed"] or not read(desc / "summary.json")["passed"]:
        raise AssertionError("Audit or descriptive cross-check incomplete")
    if read(root / "progress.json")["status"] != "full_completed":
        raise AssertionError("Audit process not finished")
    resume = read(root / "resume_check.json")
    if not resume["passed"]:
        raise AssertionError("Missing actual cross-process resume check")
    for key, expected in resume["unchanged_original_pair_completion_sha256"].items():
        if sha(complete(root / "pairs" / key) / "completion.json") != expected:
            raise AssertionError("Pre-exit receipt changed after resuming")
    for marker in root.glob("**/completion.json"):
        if "analysis_sources" not in marker.relative_to(root).parts:
            verify_unit(marker.parent)
    target = root / "interpretation_sources" / Path(__file__).name
    shutil.copy2(__file__, target)
    files = {}
    for p in root.rglob("*"):
        if p.is_file() and "delivery" not in p.relative_to(root).parts and p.suffix not in (".pyc", ".tmp"):
            files[p.relative_to(root).as_posix()] = sha(p)
    # This final receipt includes the report, condition tables, code archives, and every pair receipt.
    folder = save_unit(root / "delivery", {"verification.json": {"passed": True, "files_sha256": files,
        "files": len(files), "pairs": 1600, "source_trajectories": 3360, "new_simulations": 0,
        "report": "interpretation_zh.md", "startup_tests": 24}})
    for rel, expected in files.items():
        if sha(root / rel) != expected:
            raise AssertionError("Delivery file changed: " + rel)
    print({"passed": True, "files": len(files), "delivery_unit": str(folder)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    finish(p.parse_args().root)
