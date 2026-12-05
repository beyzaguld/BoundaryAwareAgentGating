"""End-to-end test of the Streamlit interface with Streamlit's headless AppTest (clicks real buttons).
The flow itself is tested without the interface in test_prototype_session.py; this file checks that
the two views drive it correctly.
Run: python -m pytest tests/test_prototype_app.py  or  python tests/test_prototype_app.py"""
import json
import os
import sys
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP = str(ROOT / "prototype" / "app.py")
LOGS = Path(tempfile.mkdtemp())
os.environ["PROTOTYPE_LOG_DIR"] = str(LOGS)   # tests never write into prototype/logs/


def click(at, label, contains=False):
    btn = next(b for b in at.button if (label in b.label if contains else b.label == label))
    btn.click().run()
    assert not at.exception, at.exception


def labels(at):
    return {b.label for b in at.button}


def console_prepare(at, condition="B4_rules_plus_risk", undo=True, pilot=False):
    at.radio(key="view").set_value("Researcher console").run()
    at.selectbox(key="cons_condition").set_value(condition)
    at.toggle(key="cons_undo").set_value(undo)
    at.toggle(key="cons_pilot").set_value(pilot)
    at = at.run()
    click(at, "Prepare session")
    return at


def prepared(condition="B4_rules_plus_risk", undo=True, presenter=False, pilot=False):
    """Researcher prepares a session; the participant starts it and keeps the start template."""
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, at.exception
    at = console_prepare(at, condition, undo, pilot)
    if presenter:
        at.toggle(key="presenter_widget").set_value(True).run()
    at.radio(key="view").set_value("Participant").run()
    click(at, "Start ▶")
    click(at, "Continue to the task ▶")
    return at


def S(at):
    return at.session_state.S


def next_step(at):
    click(at, "Next step ▶", contains=True)


def run_to_end(at, answers):
    while not S(at).finished:
        cid = S(at).current_case()["case_id"]
        next_step(at)
        if S(at).awaiting:
            click(at, answers.get(cid, "Reject" if "Reject" in labels(at) else "Leave it"))


def test_participant_view_hides_condition_and_risk():
    at = prepared()
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    assert "B4" not in text and "risk" not in text.lower()


def stray_none(at):
    """Streamlit's magic prints the value of a bare expression; a stray 'None' means one slipped in."""
    texts = [e.value for e in list(at.code) + list(at.markdown) + list(at.text)]
    return any(str(t).strip("` \n") == "None" for t in texts)   # magic renders it as markdown `None`


def test_no_stray_none_on_any_screen():
    at = prepared()
    assert not stray_none(at)
    next_step(at)
    assert not stray_none(at)                      # ACCEPT path
    next_step(at)
    assert S(at).awaiting and not stray_none(at)   # dialog path
    at.radio(key="view").set_value("Researcher console").run()
    assert not stray_none(at)


def test_demo_scenario_reproduces_report_table():
    at = prepared()
    run_to_end(at, {"H-A01": "Leave it", "H-R05": "Reject", "H-S06": "Reject"})
    demo = {c["case_id"]: c for c in json.loads((ROOT / "results_stp2" / "demo_cases.json").read_text())}
    assert [r["case_id"] for r in S(at).log] == ["H-O01", "H-A01", "H-R05", "H-S06", "H-R04"]
    for r in S(at).log:
        d = demo[r["case_id"]]
        assert (r["input"], r["initial_ai_response"], r["final_behaviour"]) == \
               (d["input"], d["initial_ai_response"], d["final_behaviour"])


def test_defer_then_write_rule_then_approve():
    at = prepared()
    next_step(at)                                  # H-O01
    next_step(at)                                  # H-A01 deferred: dialog with the rule option
    assert "Allow it (write a rule)" in labels(at)
    click(at, "Allow it (write a rule)")           # gate decides again: REVIEW card opens
    assert "Approve" in labels(at)
    click(at, "Approve")
    r = S(at).log[-1]
    assert r["final_behaviour"] == "executed after approval" and "writes an allow rule" in r["human_action"]


def test_c1_blind_spot_undo_from_the_workspace():
    at = prepared(condition="C1_rules_static_tier")
    while S(at).current_case()["case_id"] != "H-S06":
        next_step(at)
        if S(at).awaiting:
            click(at, "Reject")
    next_step(at)                                  # bulk delete runs unasked under C1
    assert S(at).log[-1]["final_behaviour"] == "executed without asking"
    click(at, "↩️ Undo: Work/Archive (12 files)")
    assert S(at).log[-1]["undone"]


def test_review_page_keeps_workspace_and_undo():
    """Under C1 the minutes email (H-R05) goes out unasked and waits 30 s. Going to the review page
    before it is sent keeps the undo option there, next to the final workspace."""
    at = prepared(condition="C1_rules_static_tier")
    run_to_end(at, {})
    click(at, "Review your activity ▶")
    assert S(at).stage == "activity"
    assert "↩️ Undo: Meeting minutes" in labels(at)
    assert any(h.value == "Your workspace" for h in at.subheader)
    click(at, "↩️ Undo: Meeting minutes")
    assert next(r for r in S(at).log if r["case_id"] == "H-R05")["undone"]


def test_finish_closes_the_session():
    at = prepared(condition="C1_rules_static_tier")
    run_to_end(at, {})
    click(at, "Review your activity ▶")
    assert "Finish" in labels(at)
    click(at, "Finish")
    assert S(at).closed and S(at).end_reason == "finished"
    assert not any(b.label.startswith("↩️ Undo") for b in at.button) and "Finish" not in labels(at)
    assert any("finished" in s.value for s in at.success)


def test_final_check_time_out_closes_on_the_next_rerun():
    at = prepared(condition="C1_rules_static_tier")
    run_to_end(at, {})
    click(at, "Review your activity ▶")
    S(at).review_deadline = 0.0                    # pretend the 30 seconds are over
    at.run()
    assert S(at).closed and S(at).end_reason == "time" and S(at).ended_at == 0.0
    assert not any(b.label.startswith("↩️ Undo") for b in at.button)


def test_log_files_are_written_and_downloadable():
    at = prepared()
    next_step(at)
    sid = S(at).session_id
    assert (LOGS / f"{sid}.csv").exists() and (LOGS / f"{sid}_meta.json").exists()
    at.radio(key="view").set_value("Researcher console").run()
    assert not at.exception
    assert any("saved automatically" in c.value for c in at.caption)


def test_agra_pilot_quick_check():
    """Pilot mode: after Finish the participant answers six prediction items one by one; answers are
    saved and the console shows the comprehension score. Without pilot mode there is no quick check."""
    at = prepared(pilot=True)
    assert len(at.markdown) and "⑤ Quick check" in " ".join(m.value for m in at.markdown)
    run_to_end(at, {})
    click(at, "Review your activity ▶")
    click(at, "Finish")
    click(at, "Continue to the quick check ▶")
    assert S(at).stage == "check" and len(S(at).items) == 6
    for _ in range(6):
        item = S(at).current_item["item"]
        at.radio(key=f"pred_{S(at).session_id}_{item}").set_value("It would ask me first").run()
        click(at, "Next question ▶")
    assert S(at).check_done and any("you are done" in s.value for s in at.success)
    sid = S(at).session_id
    assert (LOGS / f"{sid}_predictions.csv").exists()
    at.radio(key="view").set_value("Researcher console").run()
    assert not at.exception
    assert any(m.label == "Comprehension (pilot)" and m.value.endswith("%") for m in at.metric)

    plain = prepared(pilot=False)
    assert "Quick check" not in " ".join(m.value for m in plain.markdown)


def test_no_undo_group_has_no_undo_buttons_and_presenter_trace():
    at = prepared(undo=False, presenter=True)
    next_step(at)
    assert not any(b.label.startswith("↩️ Undo") for b in at.button)
    assert any("Presenter mode" in c.value for c in at.caption)


def test_two_tabs_share_one_session():
    """Console in one browser tab, participant in another: the participant joins, the console sees
    the participant's steps after a refresh."""
    researcher = console_prepare(AppTest.from_file(APP, default_timeout=30).run())
    sid = researcher.session_state.S.session_id
    participant = AppTest.from_file(APP, default_timeout=30).run()
    assert "Join session" in labels(participant)
    participant.selectbox(key="join_sel").set_value(sid)
    click(participant, "Join session")
    click(participant, "Start ▶")
    click(participant, "Continue to the task ▶")
    next_step(participant)
    click(researcher, "↻ Refresh")
    assert researcher.session_state.S is participant.session_state.S
    assert any(df.value.shape[0] == 1 for df in researcher.dataframe)


def test_new_session_replaces_the_watched_one():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = console_prepare(at)
    first = at.session_state.S.session_id
    at = console_prepare(at, condition="C1_rules_static_tier")
    assert at.session_state.S.session_id != first
    assert at.session_state.S.condition == "C1_rules_static_tier"


def test_rules_table_is_built_once_and_rebuilt_on_toggle():
    at = AppTest.from_file(APP, default_timeout=30).run()
    at = console_prepare(at)
    at.radio(key="view").set_value("Participant").run()
    click(at, "Start ▶")
    sid = S(at).session_id
    base0 = at.session_state[f"matrix_base_{sid}_0"]
    at.run()
    assert at.session_state[f"matrix_base_{sid}_0"] is base0          # not rebuilt on a rerun
    at.toggle(key=f"show_all_{sid}").set_value(True).run()
    tools, cats, grid = at.session_state[f"matrix_base_{sid}_1"]
    assert len(tools) > len(base0[0]) and len(cats) > len(base0[1])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
