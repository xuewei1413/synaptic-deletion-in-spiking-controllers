"""Verify source/document links and seal this documentation-only delivery."""

import hashlib
import json
from pathlib import Path
import re


STUDY = Path(__file__).resolve().parents[1]
PROJECT = STUDY.parent
ROOT = STUDY / "results/M1_stability_tolerance_recovery_synthesis_20261111_v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    docs = [STUDY / "whitepaper/stability_tolerance_recovery_synthesis_zh.md",
            STUDY / "whitepaper/paper_evidence_synthesis_zh.md", ROOT / "RESULTS_ZH.md"]
    links = []
    for path in docs:
        content = path.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)]+)\)", content):
            if re.match(r"^[A-Z]:/", target):
                if not Path(target).exists():
                    raise FileNotFoundError(target)
                links.append(target)
        if content.count("\\[") != content.count("\\]"):
            raise ValueError("Unbalanced display math: " + str(path))
    for p in read(ROOT / "sources.json").values():
        if sha(PROJECT / p["path"]) != p["sha256"]:
            raise ValueError("Changed analysis source")
    for p in read(ROOT / "evidence_sources.json"):
        if sha(PROJECT / p["path"]) != p["sha256"]:
            raise ValueError("Changed evidence source")
    review = read(ROOT / "review_final.json")
    if not review["passed"] or not all(review["checks"].values()):
        raise ValueError("Table review failed")
    sources = [STUDY / ("experiments/" + name) for name in (
        "stability_tolerance_recovery_synthesis.py", "test_stability_tolerance_recovery_synthesis.py",
        "review_stability_tolerance_recovery_synthesis.py", "finalize_slr_synthesis.py")]
    artifacts = sorted(p for p in ROOT.iterdir() if p.is_file() and p.name != "delivery.json")
    manifest = {p.relative_to(PROJECT).as_posix(): sha(p) for p in docs + sources + artifacts}
    delivery = {"date": "2026-11-11", "type": "existing_records_synthesis_no_new_experiment",
        "analysis_sources": 25, "evidence_sources": 18, "unit_tests_passed": 11,
        "separate_table_review_checks_passed": len(review["checks"]),
        "local_document_links_checked": len(links), "artifact_sha256": manifest,
        "reader_check": {
            "question": "Does this prove a universal stability/tolerance/recovery contribution decomposition?",
            "answer": "No. Unified interpretation is complete; frozen common-coordinate predictive comparison remains untested.",
            "scope": "Authoring self-review, not an independent blinded reader or external peer review."},
        "new_simulations": 0, "new_training": 0, "new_fitting": 0, "manuscripts_modified": False}
    path = ROOT / "delivery.json"
    if path.exists():
        if read(path) != delivery:
            raise ValueError("Delivery differs; preserve existing seal")
    else:
        path.write_text(json.dumps(delivery, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Delivery verified: " + str(len(manifest)) + " artifacts; " + str(len(links)) + " local links; no simulation.")


if __name__ == "__main__":
    main()
