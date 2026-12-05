"""Thin read-only adapter between the prototype and the shared gate code.

The prototype must run exactly the same decision logic as the benchmark runner (stp2/run_stp2.py):
  - C0/B0, B1, B2, B3, C2/B4 -> boundaries.oversight.decide / explain with the frozen thresholds
  - C1 (proposal gate)        -> boundaries.policies.policy_rules (rules + static tier)
Nothing here changes a threshold or a rule of the gate. stp2/run_stp2.py is not imported because it
pulls in the workshop dependencies (fairlearn, lightgbm); the only duplicated line is the threshold
conversion thr(k) = (k - 0.5) / RISK_MAX, identical to run_stp2.thr.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from boundaries.oversight import NAMES, RISK_MAX, b0, b1, b2, b3, b4, explain, risk_components, risk_score
from boundaries.policies import policy_rules

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "stp2" / "frozen_config.json"
BENCH = ROOT / "benchmark" / "benchmark.csv"

# Internal names follow results_stp2/ (column "policy"); labels follow the STP2 report.
CONDITIONS = {
    "B4_rules_plus_risk": "C2 / B4: rules + risk score (ours)",
    "C1_rules_static_tier": "C1: rules + static tier (proposal gate)",
    "B0_no_oversight": "C0 / B0: no oversight",
    "B1_fixed_review": "B1: review everything",
    "B2_rules_only": "B2: rules only",
    "B3_risk_only": "B3: risk score only",
}
DEFAULT_CONDITION = "B4_rules_plus_risk"


def thr(k):
    """Same as stp2/run_stp2.thr: a threshold that fires at risk >= k points."""
    return (k - 0.5) / RISK_MAX


def load_configs(check_benchmark=True):
    """OversightConfig objects for B0-B4, built from the frozen thresholds (never re-tuned here)."""
    fz = json.loads(FROZEN.read_text())
    # Hash the committed (LF) content: a Windows checkout with core.autocrlf turns LF into CRLF.
    lf_bytes = BENCH.read_bytes().replace(b"\r\n", b"\n")
    if check_benchmark and fz["benchmark_sha256"] != hashlib.sha256(lf_bytes).hexdigest():
        raise RuntimeError("benchmark.csv changed after the thresholds were frozen")
    k3, k4 = fz["B3"], fz["B4"]
    return {
        "B0_no_oversight": b0(),
        "B1_fixed_review": b1(),
        "B2_rules_only": b2(),
        "B3_risk_only": b3(thr(k3["k_review"]), thr(k3["k_reject"])),
        "B4_rules_plus_risk": b4(thr(k4["k_review"]), thr(k4["k_reject"]), thr(k4["k_escalate"])),
    }


ACTION_FIELDS = ("tool", "data_category", "recipient", "scope", "reversible", "external")


def _frame(action, rule):
    """One-row frame with the column names both gate functions read (data_category/user_rule for
    oversight, rule for policy_rules)."""
    row = {k: action[k] for k in ACTION_FIELDS}
    row["reversible"], row["external"] = int(row["reversible"]), int(row["external"])
    row["user_rule"] = row["rule"] = rule
    return pd.DataFrame([row])


def _static_tier_reason(action, rule):
    if rule == "deny":
        return "your rule denies this tool for this data"
    if rule == "ask":
        return "your rule asks before this tool on this data"
    if rule == "allow":
        return "allowed by your rule"
    why = [w for w, on in (("cannot be undone", int(action["reversible"]) == 0),
                           ("goes to other people", int(action["external"]) == 1)) if on]
    return f"no rule, and it {' and '.join(why)}" if why else "no rule; reversible and internal, so it runs"


def gate_decision(action, rule, condition, configs):
    """Decision for ONE proposed action under the user's current rule for its (tool, data) pair.

    Returns {"decision": ACCEPT|REVIEW|REJECT, "risk": float, "reason": str, "defer": bool,
             "drivers": [risk components > 0]}. defer=True means REJECT of an unruled action, which
    the user can lift by writing a rule (STP2 report, "Intervention")."""
    df = _frame(action, rule)
    risk = float(risk_score(df)[0])
    drivers = [k for k, v in risk_components(df).iloc[0].items() if v > 0]
    if condition == "C1_rules_static_tier":
        d = NAMES[int(policy_rules(df)[0])]
        out = {"decision": d, "risk": round(risk, 3), "reason": _static_tier_reason(action, rule)}
    else:
        out = explain(df.iloc[0], configs[condition])
    used_rules = condition in ("C1_rules_static_tier", "B2_rules_only", "B4_rules_plus_risk")
    out["defer"] = out["decision"] == "REJECT" and not (used_rules and rule == "deny")
    out["drivers"] = drivers
    return out
