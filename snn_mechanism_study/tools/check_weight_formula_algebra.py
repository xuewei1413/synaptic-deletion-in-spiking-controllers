"""Check finite algebraic identities only; never import or run an SNN."""

from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/plans/_checks/2026-11-18-weight-formula"
FILES = [
    "whitepaper/prediction_formula_v1_zh.md",
    "whitepaper/prediction_formula_supplement_v2_zh.md",
    "docs/reports/2026-11-17_SNN结构鲁棒性与泛化机制_详细实验报告.md",
    "experiments/e5e_automatic_protection_model.py",
    "experiments/e5e_boundary_protection_model.py",
    "experiments/e5_predictive_correction/model.py",
    "experiments/e6_long_memory/model.py",
    "experiments/e6_risk_retention/model.py",
    "experiments/e7_unseen_intervention/model.py",
]
DOCS = [
    "whitepaper/prediction_formula_weights_v3_zh.md",
    "docs/plans/2026-11-18-weight-extension-design.md",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshots():
    return {name: digest(ROOT / name) for name in FILES}


def mv(matrix, vector):
    return [sum((a * b for a, b in zip(row, vector)), F(0)) for row in matrix]


def add(*vectors):
    return [sum(items, F(0)) for items in zip(*vectors)]


def neg(vector):
    return [-v for v in vector]


def subtract(a, b):
    return add(a, neg(b))


def scale(value, vector):
    return [value * x for x in vector]


def partition(w0, delta_g, deletion):
    edited, removed, strength = [], [], []
    for row0, rowg, rowd in zip(w0, delta_g, deletion):
        edited_row, removed_row, strength_row = [], [], []
        for weight, dg, deleted in zip(row0, rowg, rowd):
            assert deleted in (0, 1)
            assert not deleted or weight != 0
            assert weight != 0 or dg == 0
            sign = (weight > 0) - (weight < 0)
            assert weight == 0 or abs(weight) + dg > 0
            e = deleted * weight
            h = (1 - deleted) * sign * dg
            edited_row.append(weight - e + h)
            removed_row.append(e)
            strength_row.append(h)
        edited.append(edited_row)
        removed.append(removed_row)
        strength.append(strength_row)
    return edited, removed, strength


def main():
    before = snapshots()
    w0 = [[F(3, 5), F(-3, 5)], [F(3, 5), F(0)]]
    zero = [[F(0), F(0)], [F(0), F(0)]]
    fixtures = [
        ("unchanged", zero, [[0, 0], [0, 0]]),
        ("excitation_weakened", [[F(-3, 20), F(0)], [F(0), F(0)]], [[0, 0], [0, 0]]),
        ("inhibition_weakened", [[F(0), F(-3, 20)], [F(0), F(0)]], [[0, 0], [0, 0]]),
        ("deleted_changed_edge", [[F(-3, 20), F(0)], [F(0), F(0)]], [[1, 0], [0, 0]]),
        ("mixed", [[F(1, 5), F(-1, 10)], [F(-1, 4), F(0)]], [[0, 1], [0, 0]]),
        ("all_existing_deleted", [[F(-1, 10), F(1, 10)], [F(1, 5), F(0)]], [[1, 1], [1, 0]]),
    ]
    v0, v1 = [F(-1, 5), F(1, 10)], [F(1, 10), F(-3, 10)]
    db, dq = [F(-1, 10), F(3, 10)], [F(1, 20), F(-1, 10)]
    history = scale(F(4, 5), subtract(v1, v0))
    event_cases = 0
    for _, dg, d in fixtures:
        w1, e, h = partition(w0, dg, d)
        for s0, s1 in product(product((0, 1), repeat=2), repeat=2):
            ds = subtract(s1, s0)
            direct = add(history, mv(w1, s1), neg(mv(w0, s0)), db, dq)
            formula5 = add(history, neg(mv(e, s0)), mv(h, s0), mv(w1, ds), db, dq)
            formula6 = add(history, mv(w0, ds), neg(mv(e, s1)), mv(h, s1), db, dq)
            assert direct == formula5 == formula6
            old_net = [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(w0, w1)]
            old_form = add(history, neg(mv(old_net, s0)), mv(w1, ds), db, dq)
            assert old_form == formula5
            event_cases += 1

    reset_cases = 0
    for u0, u1, s0, s1 in product([F(-4, 5), F(0), F(1, 5), F(2, 5), F(4, 5)],
                                  [F(-4, 5), F(0), F(1, 5), F(2, 5), F(4, 5)],
                                  (0, 1), (0, 1)):
        direct = (1 - s1) * u1 - (1 - s0) * u0
        formula8 = (1 - s1) * (u1 - u0) - (s1 - s0) * u0
        assert direct == formula8
        reset_cases += 1

    assert F(9, 20) - F(3, 5) == F(-3, 20)
    assert F(-9, 20) - F(-3, 5) == F(3, 20)
    assert F(0) * F(-3, 20) == 0
    edited, removed, strength = partition(w0, fixtures[3][1], fixtures[3][2])
    assert edited[0][0] == 0 and removed[0][0] == F(3, 5) and strength[0][0] == 0
    assert -removed[0][0] + F(-3, 20) != edited[0][0] - w0[0][0]
    assert F(3, 5) != F(9, 20), "A changed spike must propagate with the edited weight."

    link_count = 0
    for name in DOCS:
        content = (ROOT / name).read_text(encoding="utf-8")
        assert content.count("\\[") == content.count("\\]")
        for target in re.findall(r"\]\(([^)]+)\)", content):
            if target.startswith("E:/"):
                assert Path(target).exists(), target
                link_count += 1
    assert snapshots() == before
    result = {
        "scope": "exact rational algebra with manually specified vectors, not a network rollout",
        "matrix_event_cases": event_cases, "reset_cases": reset_cases,
        "scalar_sentinels": 6, "local_links_checked": link_count,
        "new_snn_rollouts": 0, "new_environment_resets_or_steps": 0,
        "new_training": 0, "old_sources_preserved": True,
        "old_sources_sha256": before,
        "new_documents_sha256": {name: digest(ROOT / name) for name in DOCS},
        "status": "algebra_and_document_checks_passed",
        "prospective_weight_validation": "not_started",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "algebra_check.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("sha256")}, ensure_ascii=True))


if __name__ == "__main__":
    main()
