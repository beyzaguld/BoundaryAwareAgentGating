"""AGRA (Çağrı): one study block as a prototype session, with fixed items and confidence.
Run: python -m pytest tests/test_agra_study.py  or  python tests/test_agra_study.py"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agra_cagri.materials import item_ids, load_materials, task_ids  # noqa: E402
from agra_cagri.study import STUDY_PREDICTION_COLUMNS, make_block  # noqa: E402
from prototype.gate_adapter import gate_decision, load_configs  # noqa: E402
from prototype.scenarios import load_cases, rule_for, templates  # noqa: E402
from prototype.session import PREDICTION_OPTIONS, Session  # noqa: E402

CASES = load_cases()
CFGS = load_configs()
BLOCKS, SCHEDULE = load_materials()
CAUTIOUS = templates(CASES, [])["Cautious"]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def run_block(position=1, log_dir=None, rules=CAUTIOUS):
    row = SCHEDULE.iloc[0]
    clock = Clock()
    s = make_block(CASES, CFGS, BLOCKS, row, position, rules, clock=clock, log_dir=log_dir)
    s.start()
    s.begin_task()
    while not s.finished:          # a participant who approves every card and keeps every defer
        clock.t += 2
        d = s.advance()
        if s.awaiting:
            s.approve() if d["decision"] == "REVIEW" else s.keep_deferred()
    s.show_activity()
    s.finish()
    s.start_check()
    return s, clock


def test_block_uses_the_schedule_and_materials():
    s, _ = run_block(2)
    row = SCHEDULE.iloc[0]
    assert s.block == row["block2"] and s.gate == row["gate2"] and s.session_id == f"{row['participant']}_b2"
    assert s.case_ids == task_ids(BLOCKS, s.block)
    assert [i["case_id"] for i in s.items] == item_ids(BLOCKS, s.block)


def test_item_answers_follow_the_gate_and_the_participants_rules():
    s, _ = run_block(1)
    for it in s.items:
        case = CASES.loc[it["case_id"]]
        assert it["correct"] == gate_decision(case, rule_for(case, s.rules), s.condition, CFGS)["decision"]


def test_predictions_carry_confidence_and_are_saved():
    with tempfile.TemporaryDirectory() as tmp:
        s, clock = run_block(1, log_dir=tmp)
        for k, it in enumerate(s.items):
            clock.t += 3
            assert s.answer_prediction(list(PREDICTION_OPTIONS)[k % 3], item=it["item"], confidence=k % 5 + 1)
        assert s.check_done
        saved = pd.read_csv(Path(tmp) / f"{s.session_id}_predictions.csv")
        assert list(saved.columns) == STUDY_PREDICTION_COLUMNS
        assert saved["confidence"].tolist() == [k % 5 + 1 for k in range(len(s.items))]
        assert set(saved["participant"]) == {s.participant}


def test_invalid_confidence_is_refused():
    s, _ = run_block(1)
    try:
        s.answer_prediction(list(PREDICTION_OPTIONS)[0], confidence=9)
    except ValueError:
        return
    raise AssertionError("confidence 9 accepted")


def test_prototype_session_is_unchanged():
    """The plain prototype still selects its own random, balanced items."""
    ids = task_ids(BLOCKS, "A")
    s = Session(CASES, CFGS, ids, CAUTIOUS, "B4_rules_plus_risk", True, session_id="demo", pilot=True)
    s.closed = True
    s.start_check()
    assert len(s.items) == 6 and not set(i["case_id"] for i in s.items) & set(ids)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
