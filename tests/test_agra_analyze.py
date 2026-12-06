"""AGRA (Çağrı): analysis script, run on the simulated pilot logs.
Run: python -m pytest tests/test_agra_analyze.py  or  python tests/test_agra_analyze.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agra_cagri import analyze as A  # noqa: E402

SIM_LOGS = ROOT / "agra_cagri" / "pilot_data" / "sim" / "logs"


def test_holm_matches_hand_computation():
    assert np.allclose(A.holm(np.array([0.01, 0.04])), [0.02, 0.04])
    assert np.allclose(A.holm(np.array([0.03, 0.02])), [0.04, 0.04])


def test_paired_test_on_known_numbers():
    a = pd.Series([0.5, 0.5, 0.6, 0.7])
    b = pd.Series([0.6, 0.7, 0.6, 0.9])
    r = A.paired_test(a, b)
    d = b - a
    assert np.isclose(r["diff"], d.mean()) and np.isclose(r["effect"], d.mean() / d.std(ddof=1))
    assert r["ci_low"] < r["diff"] < r["ci_high"] and r["df"] == 3


def test_confidence_mapping():
    assert np.isclose(A.conf_to_p(1), 1 / 3) and np.isclose(A.conf_to_p(5), 1.0)


def test_interpretation_rules():
    base = {"hypothesis": "H1", "p_holm": 0.01, "diff": -0.15, "ci_low": -0.25, "ci_high": -0.05}
    assert A.interpret(base) == "positive"
    assert A.interpret({**base, "diff": -0.02, "ci_low": -0.06, "ci_high": 0.02, "p_holm": 0.4}) == "negative"
    assert A.interpret({**base, "diff": -0.08, "ci_low": -0.30, "ci_high": 0.14, "p_holm": 0.4}) == "inconclusive"
    h2 = {"hypothesis": "H2", "p_holm": 0.01, "diff": 0.20, "ci_low": 0.08, "ci_high": 0.32}
    assert A.interpret(h2) == "positive"
    assert A.interpret({**h2, "diff": 0.05, "p_holm": 0.03, "ci_low": 0.01, "ci_high": 0.09}) == "negative"


def test_exclusions_drop_incomplete_blocks():
    blocks = pd.DataFrame({"participant": ["P1"] * 3 + ["P2"] * 3, "gate": ["B1", "C1", "C2"] * 2,
                           "proposals_done": [12, 12, 12, 12, 7, 12], "items_answered": [6, 6, 6, 6, 6, 6]})
    b, rep = A.exclusions(blocks)
    assert b["complete"].tolist() == [True, True, True, True, False, True]
    assert rep.set_index("participant")["in_H1"].to_dict() == {"P1": True, "P2": False}
    assert rep.set_index("participant")["in_H2"].to_dict() == {"P1": True, "P2": True}


def test_pipeline_runs_on_the_simulated_pilot():
    with tempfile.TemporaryDirectory() as tmp:
        blocks, res, expl = A.main(SIM_LOGS, tmp, "test")
        out = Path(tmp)
        for f in ("block_outcomes.csv", "exclusions.csv", "confirmatory.csv", "exploratory.json", "table_confirmatory.tex",
                  "table_descriptives.tex", "fig_outcomes.pdf"):
            assert (out / f).exists(), f
    assert len(blocks) == 72 and set(blocks["gate"]) == {"B1", "C1", "C2"}
    assert blocks["recovered"].between(0, 1).all() and (blocks["mistakes"] == 3).all()
    assert (blocks.loc[blocks["undo"] == "no_undo", "undone"] == 0).all()
    assert (blocks.loc[blocks["gate"] == "B1", "ask_baseline"] == 1).all()
    assert list(res["hypothesis"]) == ["H1", "H2"] and (res["p_holm"] >= res["p"]).all()
    assert set(res["interpretation"]) <= {"positive", "negative", "inconclusive"}
    assert blocks["complete"].all()
    assert "error" not in expl["h1_glmm_c2_logodds"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
