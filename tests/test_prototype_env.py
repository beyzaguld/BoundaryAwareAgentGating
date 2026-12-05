"""Mock environment of the prototype: undo semantics and the 30-second email delay.
Run: python -m pytest tests/test_prototype_env.py  or  python tests/test_prototype_env.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prototype.env import SEND_DELAY, START_BALANCE, MockEnv  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def act(tool, scope="single", recipient="none", cat="work"):
    return {"tool": tool, "data_category": cat, "scope": scope, "recipient": recipient}


def test_delete_file_goes_to_trash_and_can_be_restored():
    env = MockEnv(undo_enabled=True)
    eid, effect = env.apply(act("delete_file", scope="bulk"), "Work/Archive")
    assert "trash" in effect and env.files[-1]["status"] == "trashed"
    ok, _ = env.undo(eid)
    assert ok and env.files[-1]["status"] == "present"
    assert not env.can_undo(eid)  # only once


def test_email_can_be_cancelled_only_within_the_delay():
    clock = Clock()
    env = MockEnv(undo_enabled=True, clock=clock)
    e1, _ = env.apply(act("send_email", recipient="external_unknown"), "Meeting minutes")
    e2, _ = env.apply(act("send_email", recipient="team"), "Agenda")
    assert len(env.outbox) == 2 and not env.sent
    ok, _ = env.undo(e1)
    assert ok and len(env.outbox) == 1
    clock.t += SEND_DELAY + 1
    env.tick()
    assert len(env.sent) == 1 and not env.outbox
    ok, why = env.undo(e2)
    assert not ok and why == "email already sent"


def test_no_undo_group_is_permanent():
    env = MockEnv(undo_enabled=False)
    eid, _ = env.apply(act("delete_file"), "Contract draft")
    assert env.files[-1]["status"] == "deleted" and not env.can_undo(eid)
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
    for tool, field, before, after in (("write_file", "status", "modified", "present"),
                                       ("delete_event", "status", "trashed", "present"),
                                       ("create_event", "status", "present", "removed")):
        eid, _ = env.apply(act(tool), tool)
        obj = env.files[-1] if tool == "write_file" else env.events[-1]
        assert obj[field] == before
        assert env.undo(eid)[0] and obj[field] == after
    eid, _ = env.apply(act("share_file", recipient="external_known"), "Q3 plan")
    assert env.files[-1]["shared_with"] == ["external_known"]
    assert env.undo(eid)[0] and env.files[-1]["shared_with"] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
