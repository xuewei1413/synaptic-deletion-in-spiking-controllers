"""Seal analysis outputs without touching original simulation or audit files."""

import argparse
from datetime import datetime, timezone
import io
from pathlib import Path
import shutil
import unittest

import numpy as np
import pandas as pd

from .analyze import PROJECT, read_json, save_json, sha
from . import test_analysis


def finalize(root, verify_only=False):
    receipt = root / "analysis_completion.json"
    if receipt.exists():
        for name, expected in read_json(receipt)["files_sha256"].items():
            if sha(root / name) != expected:
                raise ValueError("Sealed analysis output changed: " + name)
        print({"passed": True, "sealed_files_verified": len(read_json(receipt)["files_sha256"])})
        return
    if verify_only:
        raise FileNotFoundError("Analysis is not sealed")
    manifest = read_json(root / "manifest.json")
    for relative, expected in manifest["input_sha256"].items():
        if sha(PROJECT / relative) != expected:
            raise ValueError("Original analysis input changed")
    for name, expected in manifest["code_sha256"].items():
        if sha(root / "execution_sources" / name) != expected:
            raise ValueError("Initial analysis source snapshot changed")
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_analysis)
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    (root / "test_results.txt").write_text(stream.getvalue(), encoding="utf-8")
    rows = pd.read_csv(root / "paired_analysis_rows.csv")
    totals = read_json(root / "summary.json")
    if len(rows) != totals["conditions"] or int(rows["damage"].sum()) != totals["damage"]:
        raise AssertionError("Headline counts differ")
    if len(rows) != 1600 or int(rows["network_seed"].nunique()) != 4:
        raise AssertionError("Replication unit changed")
    if totals["damage"] + totals["zero_damage"] + totals["improvement"] != 1600:
        raise AssertionError("Outcome categories incomplete")
    for folder in (root / "figures",):
        raster = read_json(folder / "raster_checks.json")
        if not raster["passed"] or len(raster["outputs"]) != 2:
            raise AssertionError("Final figure export incomplete")
    shutil.copy2(Path(__file__), root / "interpretation_sources" / Path(__file__).name)
    files = {path.relative_to(root).as_posix(): sha(path) for path in sorted(root.rglob("*")) if path.is_file() and path != receipt}
    save_json(receipt, {"schema": "E2-paired-analysis-completion-v1", "passed": True,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(), "unit_tests": result.testsRun,
        "conditions": len(rows), "mother_networks": 4, "new_simulations": 0, "new_predictors": 0,
        "original_inputs_unchanged": True, "files_sha256": files})
    print({"passed": True, "unit_tests": result.testsRun, "sealed_files": len(files), "report": str(root / "interpretation_zh.md")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    finalize(args.directory, args.verify_only)
