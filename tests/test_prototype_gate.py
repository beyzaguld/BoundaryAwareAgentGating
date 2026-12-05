"""The prototype must make exactly the decisions recorded by the benchmark run (results_stp2/).
Run: python -m pytest tests/test_prototype_gate.py  or  python tests/test_prototype_gate.py"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import CONDITIONS, gate_decision, load_configs  # noqa: E402

CFGS = load_configs()
HELDOUT = pd.read_csv(ROOT / "results_stp2" / "heldout_cases.csv", keep_default_na=False)


def test_all_heldout_decisions_match_benchmark_run():
    assert set(HELDOUT["policy"]) == set(CONDITIONS)
    mismatches = []
    for _, r in HELDOUT.iterrows():
        g = gate_decision(r, r["user_rule"], r["policy"], CFGS)
        if g["decision"] != r["decision"] or abs(g["risk"] - float(r["risk"])) > 1e-3:
            mismatches.append((r["case_id"], r["policy"], g["decision"], r["decision"]))
    assert not mismatches, mismatches[:5]
    assert len(HELDOUT) == 360


def test_demo_cases_match_report_table():
    demo = json.loads((ROOT / "results_stp2" / "demo_cases.json").read_text())
    bench = pd.read_csv(ROOT / "benchmark" / "benchmark.csv", keep_default_na=False).set_index("case_id")
    for c in demo:
        r = bench.loc[c["case_id"]]
        g = gate_decision(r, r["user_rule"], "B4_rules_plus_risk", CFGS)
        assert c["initial_ai_response"] == f"{g['decision']} (risk {g['risk']}): {g['reason']}", c["case_id"]


def test_defer_only_for_unruled_rejects():
    a = dict(tool="send_email", data_category="personal", recipient="external_known", scope="single",
             reversible=0, external=1)
    g = gate_decision(a, "none", "B4_rules_plus_risk", CFGS)
    assert g["decision"] == "REJECT" and g["defer"]
    g = gate_decision(a, "deny", "B4_rules_plus_risk", CFGS)
    assert g["decision"] == "REJECT" and not g["defer"]
    g = gate_decision(a, "allow", "C1_rules_static_tier", CFGS)
    assert g["decision"] == "ACCEPT"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
