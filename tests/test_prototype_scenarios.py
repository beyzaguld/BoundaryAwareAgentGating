"""Prototype scenarios and rule templates.
Run: python -m pytest tests/test_prototype_scenarios.py  or  python tests/test_prototype_scenarios.py"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import gate_decision, load_configs  # noqa: E402
from prototype.scenarios import (DEMO_CASES, PER_CASE, editor_pairs, load_cases, rule_for,  # noqa: E402
                                 scenarios, templates)

CASES = load_cases()
SCEN = scenarios(CASES)


def test_scenarios_cover_the_held_out_benchmark():
    assert SCEN["Demo: the five report situations"] == DEMO_CASES
    held = [c for name, ids in SCEN.items() if name.startswith("Held-out") for c in ids]
    assert len(held) == 60 and len(set(held)) == 60
    assert set(held) == set(CASES.loc[CASES["split"] == "heldout", "case_id"])


def test_benchmark_template_reproduces_recorded_decisions():
    """With the benchmark template, every held-out case gets its own benchmark rule, so the
    prototype's decisions equal results_stp2/heldout_cases.csv for every scenario."""
    cfgs = load_configs()
    rec = pd.read_csv(ROOT / "results_stp2" / "heldout_cases.csv", keep_default_na=False)
    rec = rec.set_index(["case_id", "policy"])["decision"]
    for name, ids in SCEN.items():
        rules = templates(CASES, ids)["Benchmark (the users' own rules)"]
        for cid in ids:
            case = CASES.loc[cid]
            assert rule_for(case, rules) == case["user_rule"]
            for pol in ("B4_rules_plus_risk", "C1_rules_static_tier"):
                assert gate_decision(case, rule_for(case, rules), pol, cfgs)["decision"] == rec[(cid, pol)]


def test_demo_has_no_conflicting_rules_and_editor_overrides_per_case():
    rules = templates(CASES, DEMO_CASES)["Benchmark (the users' own rules)"]
    assert PER_CASE not in rules.values()
    any_conflict = next(ids for ids in SCEN.values()
                        if PER_CASE in templates(CASES, ids)["Benchmark (the users' own rules)"].values())
    rules = dict(templates(CASES, any_conflict)["Benchmark (the users' own rules)"])
    key = next(k for k, v in rules.items() if v == PER_CASE)
    rules[key] = "deny"
    case = next(CASES.loc[c] for c in any_conflict if f"{CASES.loc[c, 'tool']}|{CASES.loc[c, 'data_category']}" == key)
    assert rule_for(case, rules) == "deny"


def test_templates_leave_unruled_cells_and_editor_shows_new_pairs():
    t = templates(CASES, DEMO_CASES)
    for name in ("Cautious", "Hands-off"):
        assert "none" in t[name].values() and "allow" in t[name].values()
    shift = SCEN["Held-out: Shift / edge case (15 cases)"]
    keys = editor_pairs(CASES, shift)
    assert len(keys) > 40  # core 8 x 5 grid plus the new tools/categories of the shift cases


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
