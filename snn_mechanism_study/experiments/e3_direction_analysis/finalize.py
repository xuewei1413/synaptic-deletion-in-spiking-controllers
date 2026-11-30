"""Archive analysis sources and seal outputs after tests and visual review."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

from .analyze import PROJECT, SOURCE, PROTOCOL, read_json, save_json, sha


def source_check(root):
    checks = read_json(root / "independent_checks.json")
    assert checks["passed"]
    for path, expected in checks["read_source_sha256"].items():
        assert sha(PROJECT / path) == expected, path
    p = read_json(root / "provenance.json")
    assert sha(SOURCE / "manifest.json") == p["manifest_sha256"]
    state = read_json(SOURCE / "progress.json")
    assert sha(SOURCE / state["audit"] / "completion.json") == p["audit_completion_sha256"]
    assert sha(SOURCE / state["analysis"] / "completion.json") == p["analysis_completion_sha256"]
    return checks


def seal(root):
    marker = root / "analysis_completion.json"
    if marker.exists():
        raise FileExistsError("Analysis already sealed; use --verify")
    checks = source_check(root)
    result = subprocess.run([sys.executable, "-m", "unittest",
                             "snn_mechanism_study.experiments.e3_direction_analysis.test_analysis", "-v"],
                            cwd=PROJECT, capture_output=True, text=True)
    (root / "unit_tests.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Analysis unit tests failed")
    assert "Ran 8 tests" in result.stderr and "OK" in result.stderr
    archive = root / "analysis_sources/final"
    archive.mkdir()
    source_files = sorted(p for p in Path(__file__).parent.iterdir() if p.suffix in (".py", ".cjs", ".md"))
    source_files += [PROTOCOL, Path(__file__).parents[1] / "e2_pair_analysis/analyze.py",
                     Path(__file__).parents[1] / "e2_pair_analysis/figures.py"]
    current_hashes = {}
    for path in source_files:
        relative = path.relative_to(PROJECT)
        destination = archive / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        current_hashes[relative.as_posix()] = sha(path)
        assert sha(destination) == sha(path)
    for folder in ("figures", "figures_v2"):
        assert (root / folder / "raster_checks.json").exists()
    save_json(root / "visual_review.json", {
        "method": "Both PNG versions directly inspected with view_image at native output dimensions",
        "final_directory": "figures_v2", "data_or_bin_changes": False,
        "changes": ["Separated panel C axis label and annotations", "Separated four amplitude labels"],
        "checked": ["nonblank", "Chinese glyphs", "panel and table labels", "no text overlap",
                    "1024 grid cells and 2 count-change cells retained", "source tables and SVG descriptions retained"],
        "journal_compliance_claim": False})
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
    save_json(marker, {"passed": True, "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                      "files": files, "current_analysis_source_sha256": current_hashes,
                      "unit_tests_passed": 8, "independent_closed_branches": checks["closed_loop_branches_checked"],
                      "independent_environment_steps": checks["closed_loop_steps_checked"],
                      "new_simulations": 0, "new_training": 0, "predictors_fitted": 0})
    print({"sealed": True, "files": len(files), "receipt_sha256": sha(marker)}, flush=True)


def verify(root):
    marker = read_json(root / "analysis_completion.json")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert actual == set(marker["files"]) | {"analysis_completion.json"}
    for relative, expected in marker["files"].items():
        assert sha(root / relative) == expected, relative
    for relative, expected in marker["current_analysis_source_sha256"].items():
        assert sha(PROJECT / relative) == expected, relative
    source_check(root)
    print({"verified": True, "files": len(marker["files"]),
           "receipt_sha256": sha(root / "analysis_completion.json")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else seal)(args.directory.resolve())
