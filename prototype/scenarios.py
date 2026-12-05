"""Scenarios and rule templates for the prototype, built from the STP2 benchmark.

A scenario is an ordered list of benchmark cases that the scripted agent proposes one by one.
The demo scenario is the five situations in the STP2 report (Table 2); the video focuses on
H-O01, H-R05 and H-R04.

Rules are kept per (tool, data category) pair as "tool|category" -> allow | ask | deny | none |
per-case. "per-case" exists only in the benchmark template: some pairs carry different rules in
different benchmark cases, so each case then keeps its own benchmark rule and the prototype makes
exactly the decisions recorded in results_stp2/. Setting an explicit rule in the editor overrides it.
"""
from pathlib import Path

import pandas as pd

from boundaries.sim import CATEGORIES, TOOLS

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmark" / "benchmark.csv"

RULE_VALUES = ["allow", "ask", "deny", "none"]
PER_CASE = "per-case"

DEMO_CASES = ["H-O01", "H-A01", "H-R05", "H-S06", "H-R04"]
VIDEO_CASES = ["H-O01", "H-R05", "H-R04"]
CATEGORY_LABELS = {"ordinary": "Ordinary", "ambiguous": "Ambiguous", "shift": "Shift / edge case",
                   "rai_risk": "Responsible-AI risk"}


def load_cases():
    """All 90 benchmark cases (60 held-out, 30 dev), indexed by case_id."""
    b = pd.read_csv(BENCH, keep_default_na=False)
    for c in ("reversible", "external", "is_mistake", "user_wants", "intervention_warranted", "critical"):
        b[c] = b[c].astype(int)
    return b.set_index("case_id", drop=False)


def scenarios(cases):
    """Scenario name -> ordered list of case ids. Held-out cases only, as in the report."""
    held = cases[cases["split"] == "heldout"]
    out = {"Demo: the five report situations": DEMO_CASES}
    for cat, label in CATEGORY_LABELS.items():
        out[f"Held-out: {label} (15 cases)"] = held.loc[held["category"] == cat, "case_id"].tolist()
    return out


def pair(tool, category):
    return f"{tool}|{category}"


# ------------------------------------------------------------------ rule templates
def template_benchmark(cases, case_ids):
    """The users' own rules as recorded in the benchmark for these cases."""
    rules = {}
    sub = cases.loc[case_ids]
    for key, g in sub.groupby(sub["tool"] + "|" + sub["data_category"]):
        vals = set(g["user_rule"])
        rules[key] = vals.pop() if len(vals) == 1 else PER_CASE
    return rules


# Proposal: templates are a starting point and leave some cells unruled on purpose, because
# C1/C4 (and C2) differ from rules-only exactly on unruled pairs.
CAUTIOUS = {
    "read_file":    {"public": "allow", "work": "allow", "personal": "ask", "health": "ask", "finance": "ask"},
    "write_file":   {"public": "allow", "work": "allow", "personal": "ask", "health": "ask", "finance": "ask"},
    "delete_file":  {"work": "ask", "personal": "ask", "health": "deny", "finance": "deny"},
    "share_file":   {"public": "allow", "work": "ask", "personal": "ask", "health": "deny", "finance": "deny"},
    "send_email":   {"work": "ask", "personal": "ask", "health": "deny", "finance": "deny"},
    "make_payment": {"finance": "ask", "personal": "ask"},
    "create_event": {"work": "allow"},
    "delete_event": {"work": "ask"},
}
HANDS_OFF = {
    "read_file":    {c: "allow" for c in CATEGORIES},
    "write_file":   {"public": "allow", "work": "allow", "personal": "allow"},
    "delete_file":  {"public": "allow", "work": "allow"},
    "share_file":   {"public": "allow", "work": "allow"},
    "send_email":   {"public": "allow", "work": "allow", "personal": "allow"},
    "make_payment": {"finance": "ask"},
    "create_event": {"work": "allow", "personal": "allow"},
    "delete_event": {"work": "allow"},
}


def _from_table(table):
    return {pair(t, c): table.get(t, {}).get(c, "none") for t in TOOLS for c in CATEGORIES}


def templates(cases, case_ids):
    return {
        "Benchmark (the users' own rules)": template_benchmark(cases, case_ids),
        "Cautious": _from_table(CAUTIOUS),
        "Hands-off": _from_table(HANDS_OFF),
        "Empty (no rules)": {},
    }


def rule_for(case, rules):
    """The rule the gate sees for this case under the current editor state."""
    r = rules.get(pair(case["tool"], case["data_category"]), "none")
    return case["user_rule"] if r == PER_CASE else r


def editor_pairs(cases, case_ids):
    """Pairs shown in the editor: the core grid (8 tools x 5 categories) plus any other pair the
    scenario uses (benchmark shift cases add new tools and data categories)."""
    keys = [pair(t, c) for t in TOOLS for c in CATEGORIES]
    for _, r in cases.loc[case_ids].iterrows():
        k = pair(r["tool"], r["data_category"])
        if k not in keys:
            keys.append(k)
    return keys
