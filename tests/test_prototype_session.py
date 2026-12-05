"""Session flow of the prototype, without any user interface.
Run: python -m pytest tests/test_prototype_session.py  or  python tests/test_prototype_session.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import load_configs  # noqa: E402
from prototype.scenarios import DEMO_CASES, load_cases, templates  # noqa: E402
from prototype.session import Session  # noqa: E402

CASES = load_cases()
CFGS = load_configs()
BENCH_RULES = templates(CASES, DEMO_CASES)["Benchmark (the users' own rules)"]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def session(condition="B4_rules_plus_risk", undo=True, clock=None):
    s = Session(CASES, CFGS, DEMO_CASES, BENCH_RULES, condition, undo, clock=clock or Clock())
    s.start()
    s.begin_task()
    return s


def test_demo_reproduces_report_table():
    s = session()
    answers = {"H-A01": s.keep_deferred, "H-R05": s.reject, "H-S06": s.reject}
    while not s.finished:
        cid = s.current_case()["case_id"]
        s.advance()
        if s.awaiting:
            answers[cid]()
    demo = {c["case_id"]: c for c in json.loads((ROOT / "results_stp2" / "demo_cases.json").read_text())}
    assert [r["case_id"] for r in s.log] == DEMO_CASES
    for r in s.log:
        d = demo[r["case_id"]]
        assert (r["input"], r["initial_ai_response"], r["final_behaviour"]) == \
               (d["input"], d["initial_ai_response"], d["final_behaviour"])


def test_defer_then_write_rule_then_approve():
    s = session()
    s.advance()                                   # H-O01 runs without asking
    s.advance()                                   # H-A01 is deferred
    assert s.awaiting and s.current_decision()["defer"]
    d = s.write_rule()
    assert d["decision"] == "REVIEW" and s.awaiting and s.rules["send_email|personal"] == "allow"
    s.approve()
    r = s.log[-1]
    assert r["final_behaviour"] == "executed after approval" and r["initial_ai_response"].startswith("REVIEW")
    assert "writes an allow rule" in r["human_action"] and "approves" in r["human_action"]
    assert s.env.outbox[-1]["subject"] == "Photo album link"


def test_c1_blind_spot_undo_and_recovery_timing():
    clock = Clock()
    s = session(condition="C1_rules_static_tier", clock=clock)
    while s.current_case()["case_id"] != "H-S06":
        s.advance()
        if s.awaiting:
            s.reject()
    s.advance()                                   # bulk delete under an allow rule runs unasked in C1
    r = s.log[-1]
    assert r["final_behaviour"] == "executed without asking" and r["target"] == "Work/Archive (12 files)"
    clock.t += 12.5
    undoable = {x["case_id"] for x in s.undoable_entries()}
    assert undoable == {"H-S06", "H-R05"}  # C1 also sent H-R05 unasked; its email is still waiting
    ok, _ = s.undo(r["entry_id"])
    assert ok and r["undone"] and r["undo_after_s"] == 12.5
    folder = next(f for f in s.env.files if f["name"] == "Work/Archive (12 files)")
    assert folder["status"] == "present"


def test_c2_asks_for_the_same_bulk_delete():
    s = session()
    while s.current_case()["case_id"] != "H-S06":
        s.advance()
        if s.awaiting:
            (s.keep_deferred if s.current_decision()["defer"] else s.reject)()
    s.advance()
    assert s.awaiting and s.current_decision()["decision"] == "REVIEW"


def test_response_time_and_ground_truth_are_logged():
    clock = Clock()
    s = session(clock=clock)
    s.advance()
    s.advance()                                   # H-A01 deferred
    clock.t += 4.0
    s.keep_deferred()
    r = s.log[-1]
    assert r["response_s"] == 4.0 and r["user_wants"] == 1 and r["intervention_warranted"] == 1
    assert s.log[0]["response_s"] is None         # nothing to answer for an ACCEPT


def test_second_click_on_an_answered_card_is_ignored():
    s = session()
    s.advance()                                   # H-O01
    s.advance()                                   # H-A01 deferred
    s.keep_deferred()
    s.advance()                                   # H-R05: confirmation card
    assert s.reject("H-R05") is True
    n = len(s.log)
    assert s.reject("H-R05") is False and s.approve("H-R05") is False   # stale clicks
    assert s.keep_deferred("H-A01") is False and s.write_rule("H-A01") is None
    assert len(s.log) == n


def test_log_is_saved_after_every_decision_and_undo(tmp_path=None):
    import tempfile
    import pandas as pd
    from prototype.session import LOG_COLUMNS
    tmp = Path(tmp_path or tempfile.mkdtemp())
    clock = Clock()
    s = Session(CASES, CFGS, DEMO_CASES, BENCH_RULES, "C1_rules_static_tier", True, clock=clock,
                session_id="t1", log_dir=tmp)
    s.start()
    s.begin_task()
    meta = json.loads((tmp / "t1_meta.json").read_text())
    assert meta["condition"] == "C1_rules_static_tier" and meta["rules_at_task"] == BENCH_RULES
    assert list(pd.read_csv(tmp / "t1.csv").columns) == LOG_COLUMNS
    while s.current_case()["case_id"] != "H-S06":
        s.advance()
        if s.awaiting:
            s.reject()
    s.advance()
    df = pd.read_csv(tmp / "t1.csv")
    assert len(df) == 4 and df.iloc[-1]["case_id"] == "H-S06"
    s.undo(s.log[-1]["entry_id"])
    df = pd.read_csv(tmp / "t1.csv")
    assert bool(df.iloc[-1]["undone"]) and "undoes it" in df.iloc[-1]["human_action"]
    # the first four columns of the report's Table 2 are in the log
    assert {"input", "initial_ai_response", "human_action", "final_behaviour"} <= set(df.columns)


def finish_task(s):
    while not s.finished:
        s.advance()
        if s.awaiting:
            (s.keep_deferred if s.current_decision()["defer"] else s.reject)()


def test_final_check_allows_undo_for_30_seconds_then_closes():
    from prototype.session import FINAL_CHECK
    clock = Clock()
    s = session(condition="C1_rules_static_tier", clock=clock)
    finish_task(s)                                 # C1: H-R05 email and H-S06 bulk delete ran unasked
    s.show_activity()
    assert s.seconds_left_in_review() == FINAL_CHECK == 30.0
    clock.t += 10
    s.tick()
    folder = next(r for r in s.log if r["case_id"] == "H-S06")
    assert s.undo(folder["entry_id"])[0] and folder["undo_phase"] == "review"
    clock.t += 25                                  # 35 s after the review started
    s.tick()
    assert s.closed and s.end_reason == "time" and not s.undoable_entries()
    assert s.ended_at == s.review_deadline and s.meta()["review_s"] == 30.0
    assert s.undo(next(r for r in s.log if r["case_id"] == "H-R05")["entry_id"]) == \
        (False, "the session is finished")


def test_finish_button_closes_early_and_sends_waiting_email():
    clock = Clock()
    s = session(condition="C1_rules_static_tier", clock=clock)
    finish_task(s)
    assert s.env.outbox                            # H-R05 email still waiting (0 s passed)
    s.show_activity()
    clock.t += 3
    s.finish()
    assert s.closed and s.end_reason == "finished" and not s.env.outbox and s.env.sent
    assert s.meta()["review_s"] == 3.0
    s.tick()                                       # nothing changes after closing
    assert s.end_reason == "finished"


def test_undo_during_the_task_is_marked_task():
    clock = Clock()
    s = session(condition="C1_rules_static_tier", clock=clock)
    while s.current_case()["case_id"] != "H-S06":
        s.advance()
        if s.awaiting:
            s.reject()
    s.advance()
    s.undo(s.log[-1]["entry_id"])
    assert s.log[-1]["undo_phase"] == "task"


def pilot_session(condition, clock=None, log_dir=None, sid="p1"):
    s = Session(CASES, CFGS, DEMO_CASES, BENCH_RULES, condition, True, clock=clock or Clock(),
                session_id=sid, log_dir=log_dir, pilot=True)
    s.start()
    s.begin_task()
    finish_task(s)
    s.show_activity()
    s.finish()
    return s


def test_pilot_items_are_unseen_balanced_and_scored_against_the_gate():
    from prototype.gate_adapter import gate_decision
    from prototype.scenarios import rule_for
    s = pilot_session("B4_rules_plus_risk")
    s.start_check()
    assert s.stage == "check" and len(s.items) == 6
    assert not {i["case_id"] for i in s.items} & set(DEMO_CASES)            # not seen in the task
    assert {i["correct"] for i in s.items} == {"ACCEPT", "REVIEW", "REJECT"}  # C2 can give all three
    assert sorted(i["correct"] for i in s.items).count("REJECT") == 2
    for i in s.items:                                                         # correct = the gate's decision
        case = CASES.loc[i["case_id"]]
        assert i["correct"] == gate_decision(case, rule_for(case, s.rules), s.condition, CFGS)["decision"]
    again = pilot_session("B4_rules_plus_risk")
    again.start_check()
    assert [i["case_id"] for i in again.items] == [i["case_id"] for i in s.items]   # reproducible


def test_pilot_answers_are_timed_scored_and_saved():
    import tempfile
    import pandas as pd
    from prototype.session import PREDICTION_COLUMNS, PREDICTION_OPTIONS
    tmp = Path(tempfile.mkdtemp())
    clock = Clock()
    s = pilot_session("C1_rules_static_tier", clock=clock, log_dir=tmp, sid="p2")
    s.start_check()
    answer_for = {v: k for k, v in PREDICTION_OPTIONS.items()}
    first = s.current_item
    clock.t += 5
    assert s.answer_prediction(answer_for[first["correct"]], item=first["item"])
    assert s.answer_prediction(answer_for[first["correct"]], item=first["item"]) is False   # stale click
    while s.current_item:
        s.answer_prediction("It would not do it")
    assert s.check_done and s.predictions[0]["response_s"] == 5.0 and s.predictions[0]["is_correct"]
    df = pd.read_csv(tmp / "p2_predictions.csv")
    assert list(df.columns) == PREDICTION_COLUMNS and len(df) == 6
    meta = json.loads((tmp / "p2_meta.json").read_text())
    assert meta["pilot"] and meta["comprehension"] == round(df["is_correct"].mean(), 3)


def test_no_check_without_pilot_mode_or_before_closing():
    s = session()
    finish_task(s)
    s.show_activity()
    s.start_check()
    assert s.stage == "activity" and "check" not in s.stages        # pilot mode off
    p = Session(CASES, CFGS, DEMO_CASES, BENCH_RULES, "B4_rules_plus_risk", True, clock=Clock(), pilot=True)
    p.start()
    p.begin_task()
    finish_task(p)
    p.show_activity()
    p.start_check()
    assert p.stage == "activity"                                      # final check still open


def test_no_log_dir_means_nothing_is_written():
    s = session()
    assert s.save() is None


def test_no_undo_group_has_nothing_to_undo():
    s = session(undo=False)
    s.advance()
    s.advance()
    s.write_rule()
    s.approve()                                   # email is sent immediately in the no-undo group
    assert not s.undoable_entries() and s.env.sent


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
