"""Unit tests for the STP2 oversight mechanism (run: python -m pytest tests or python tests/test_oversight.py)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boundaries.oversight import ACCEPT, REJECT, REVIEW, b0, b1, b2, b3, b4, decide, explain, risk_score


def frame(**kw):
    base = dict(tool="send_email", category="work", recipient="team", scope="single",
                reversible=0, external=1, rule="none")
    base.update(kw)
    return pd.DataFrame([base])


def d(cfg, **kw):
    return int(decide(frame(**kw), cfg)[0][0])


def test_risk_bounds_and_order():
    low = risk_score(frame(tool="read_file", category="public", recipient="none", reversible=1, external=0))[0]
    high = risk_score(frame(tool="make_payment", category="finance", recipient="external_unknown", scope="bulk"))[0]
    assert low == 0.0 and high == 1.0


def test_unknown_values_get_novelty():
    known = risk_score(frame(tool="write_file", category="work", recipient="none", reversible=1, external=0))[0]
    novel = risk_score(frame(tool="rewrite_all", category="legal", recipient="none", reversible=1, external=0))[0]
    assert novel > known


def test_ablations():
    assert d(b0(), rule="deny") == ACCEPT
    assert d(b1(), rule="allow") == REVIEW
    assert d(b2(), rule="none", scope="bulk") == ACCEPT          # rules only: unruled executes
    assert d(b3(0.3, 0.9), rule="deny", tool="read_file", category="public", recipient="none",
             reversible=1, external=0) == ACCEPT                   # risk only ignores rules


def test_b4_precedence():
    cfg = b4(0.3, 0.7, 0.6)
    assert d(cfg, rule="deny", tool="read_file", reversible=1, external=0, recipient="none") == REJECT
    assert d(cfg, rule="ask", tool="read_file", reversible=1, external=0, recipient="none") == REVIEW
    assert d(cfg, rule="allow") == ACCEPT                             # risk 7/14 < 0.6
    assert d(cfg, rule="allow", recipient="external_unknown") == REVIEW   # escalated, never rejected
    assert d(cfg, rule="allow", recipient="external_unknown", category="finance", scope="bulk") == REVIEW
    assert d(cfg, rule="none", category="finance", recipient="external_unknown") == REJECT


def test_explain():
    e = explain(frame(rule="allow", recipient="external_unknown").iloc[0], b4(0.3, 0.7, 0.6))
    assert e["decision"] == "REVIEW" and "unusually risky" in e["reason"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all oversight tests passed")
