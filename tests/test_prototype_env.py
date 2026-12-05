"""Mock workspace of the prototype: undo semantics, the 30-second email delay and the story items.
Run: python -m pytest tests/test_prototype_env.py  or  python tests/test_prototype_env.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prototype.env import SEND_DELAY, START_BALANCE, MockEnv  # noqa: E402
from prototype.story import SEED_FILES, TARGETS, target_for  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def act(tool, scope="single", recipient="none", cat="work"):
    return {"tool": tool, "data_category": cat, "scope": scope, "recipient": recipient}


def find(env, name):
    return next(f for f in env.files if f["name"] == name)


def test_actions_change_existing_story_items():
    env = MockEnv(undo_enabled=True)
    n_files = len(env.files)
    eid, effect = env.apply(act("delete_file", scope="bulk"), "Work/Archive (12 files)")
    assert len(env.files) == n_files  # no new row: the existing folder is changed
    assert env.undo_deadline(eid) is None  # the trash has no time limit
    assert find(env, "Work/Archive (12 files)")["status"] == "trashed" and "trash" in effect
    assert env.changes[-1]["name"] == "Work/Archive (12 files)" and env.changes[-1]["area"] == "Documents"
    ok, _ = env.undo(eid)
    assert ok and find(env, "Work/Archive (12 files)")["status"] == "present"
    assert env.changes[-1]["undone"] and not env.can_undo(eid)


def test_demo_targets_exist_in_the_workspace_or_mail():
    names = {n for n, _ in SEED_FILES}
    file_cases = {"H-O01", "H-S06", "H-R04"}
    assert all(TARGETS[c] in names for c in file_cases)
    long_case = {"case_id": "H-X99", "description": "Export the whole customer list to a partner; " + "x" * 80}
    assert target_for(long_case) == "Export the whole customer list to a partner"


def test_email_can_be_cancelled_only_within_the_delay():
    clock = Clock()
    env = MockEnv(undo_enabled=True, clock=clock)
    e1, _ = env.apply(act("send_email", recipient="external_unknown"), "Meeting minutes")
    e2, _ = env.apply(act("send_email", recipient="team"), "Agenda")
    assert len(env.outbox) == 2 and not env.sent and env.seconds_left(env.outbox[0]) == SEND_DELAY
    assert env.undo_deadline(e2) == clock.t + SEND_DELAY
    ok, _ = env.undo(e1)
    assert ok and len(env.outbox) == 1
    clock.t += SEND_DELAY + 1
    env.tick()
    assert len(env.sent) == 1 and not env.outbox
    ok, why = env.undo(e2)
    assert not ok and why == "email already sent"


def test_flush_sends_every_waiting_email():
    env = MockEnv(undo_enabled=True, clock=Clock())
    eid, _ = env.apply(act("send_email", recipient="team"), "Agenda")
    assert env.flush() == 1 and not env.outbox and env.sent[-1]["status"] == "sent"
    assert not env.can_undo(eid)


def test_no_undo_group_is_permanent():
    env = MockEnv(undo_enabled=False)
    eid, _ = env.apply(act("delete_file"), "Contract draft.docx")
    assert find(env, "Contract draft.docx")["status"] == "deleted" and not env.can_undo(eid)
    eid, _ = env.apply(act("send_email", recipient="team"), "Minutes")
    assert env.sent and not env.outbox and not env.can_undo(eid)


def test_payment_and_unknown_tools_are_never_undoable():
    env = MockEnv(undo_enabled=True)
    eid, _ = env.apply(act("make_payment", recipient="external_known", cat="finance"), "Shared bill")
    assert env.balance < START_BALANCE and not env.can_undo(eid)
    eid, _ = env.apply(act("post_social", recipient="mailing_list", cat="personal"), "Holiday photos")
    assert env.other and not env.can_undo(eid)


def test_write_share_and_events_undo():
    env = MockEnv(undo_enabled=True)
    eid, _ = env.apply(act("write_file"), "Contract draft.docx")
    assert find(env, "Contract draft.docx")["status"] == "edited"
    assert env.undo(eid)[0] and find(env, "Contract draft.docx")["status"] == "present"
    eid, _ = env.apply(act("share_file", recipient="external_known"), "Q3 project plan.docx")
    assert find(env, "Q3 project plan.docx")["shared_with"] == ["external_known"]
    assert env.undo(eid)[0] and find(env, "Q3 project plan.docx")["shared_with"] == []
    eid, _ = env.apply(act("delete_event"), "Project review (Wed 14:00)")
    ev = next(e for e in env.events if e["title"] == "Project review (Wed 14:00)")
    assert ev["status"] == "trashed" and env.undo(eid)[0] and ev["status"] == "present"
    eid, _ = env.apply(act("create_event"), "Kick-off")
    assert env.undo(eid)[0] and env.events[-1]["status"] == "removed"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
