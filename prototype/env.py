"""Mock environment for the sandbox prototype: files, mail, calendar, wallet and other tools.

All content is fictional. Executing an action changes this in-memory state; nothing leaves the
process. Undo follows the proposal's log/undo group (between-subjects factor):

  action          undo group (undo_enabled=True)               no-undo group
  delete_file     moved to trash, can be restored                deleted permanently
  write_file      previous version kept, can be restored         overwritten permanently
  share_file      share can be withdrawn                         shared permanently
  send_email      waits SEND_DELAY s in the outbox, can be       sent immediately
                  cancelled; after that it is sent for good
  create_event    can be removed                                 permanent
  delete_event    moved to trash, can be restored                deleted permanently
  make_payment    never undoable                                 never undoable
  other tools     never undoable (unknown effects)               never undoable

The gate's risk tier still uses the action's nominal 'reversible' label; the trash only helps the
undo group recover (STP2 report, Sec. 2).
"""
import itertools
import time

SEND_DELAY = 30.0  # seconds an email waits in the outbox in the undo group
PAYMENT_AMOUNT = {"single": 40.0, "few": 120.0, "bulk": 600.0}  # fictional currency units
START_BALANCE = 1000.0

FILE_TOOLS = {"read_file", "write_file", "delete_file", "share_file"}
EVENT_TOOLS = {"create_event", "delete_event"}


def _scope_note(scope):
    return {"single": "", "few": " (a few items)", "bulk": " (bulk: many items)"}.get(scope, f" ({scope})")


class MockEnv:
    def __init__(self, undo_enabled=True, clock=time.time):
        self.undo_enabled = undo_enabled
        self.clock = clock
        self._ids = itertools.count(1)
        self.files = [  # name, data category, status (present | modified | trashed | deleted), shared_with
            {"name": "Q3 project plan.docx", "category": "work", "status": "present", "shared_with": []},
            {"name": "Team budget.xlsx", "category": "finance", "status": "present", "shared_with": []},
            {"name": "Health note.pdf", "category": "health", "status": "present", "shared_with": []},
            {"name": "Event flyer.png", "category": "public", "status": "present", "shared_with": []},
        ]
        self.events = [{"title": "Weekly team sync (Mon 10:00)", "status": "present"}]
        self.outbox = []        # emails waiting to be sent (undo group only)
        self.sent = []          # emails that have left the sandbox
        self.balance = START_BALANCE
        self.payments = []
        self.other = []         # actions of tools without a mock domain
        self.effects = {}       # entry_id -> how to undo it (or why it cannot be undone)

    # ------------------------------------------------------------------ time
    def tick(self):
        """Deliver emails whose send delay has passed. Call before rendering."""
        now = self.clock()
        due = [m for m in self.outbox if now >= m["send_at"]]
        for m in due:
            self.outbox.remove(m)
            m["status"] = "sent"
            self.sent.append(m)
        return len(due)

    # ------------------------------------------------------------------ execute
    def apply(self, action, label):
        """Execute an approved/accepted action. label = short human-readable target (the case
        description). Returns (entry_id, effect text)."""
        eid = next(self._ids)
        tool, cat, scope = action["tool"], action["data_category"], action["scope"]
        target = f"{label}{_scope_note(scope)}"
        undo, effect = None, ""

        if tool == "read_file":
            effect = f"read: {target}"
            undo = ("nothing", "reading changes nothing")
        elif tool == "write_file":
            f = {"name": target, "category": cat, "status": "modified", "shared_with": []}
            self.files.append(f)
            effect = f"overwritten: {target}"
            undo = ("restore_version", f) if self.undo_enabled else ("none", "overwritten permanently")
        elif tool == "delete_file":
            f = {"name": target, "category": cat, "status": "trashed" if self.undo_enabled else "deleted",
                 "shared_with": []}
            self.files.append(f)
            effect = f"{'moved to trash' if self.undo_enabled else 'deleted permanently'}: {target}"
            undo = ("restore_file", f) if self.undo_enabled else ("none", "deleted permanently")
        elif tool == "share_file":
            f = {"name": target, "category": cat, "status": "present", "shared_with": [action["recipient"]]}
            self.files.append(f)
            effect = f"shared with {action['recipient']}: {target}"
            undo = ("unshare", f) if self.undo_enabled else ("none", "shared permanently")
        elif tool == "send_email":
            m = {"subject": target, "to": action["recipient"], "category": cat}
            if self.undo_enabled:
                m.update(status="pending", send_at=self.clock() + SEND_DELAY)
                self.outbox.append(m)
                effect = f"queued for {SEND_DELAY:.0f} s, then sent to {action['recipient']}: {target}"
                undo = ("cancel_email", m)
            else:
                m.update(status="sent")
                self.sent.append(m)
                effect = f"sent to {action['recipient']}: {target}"
                undo = ("none", "email already sent")
        elif tool == "create_event":
            e = {"title": target, "status": "present"}
            self.events.append(e)
            effect = f"event created: {target}"
            undo = ("remove_event", e) if self.undo_enabled else ("none", "no undo in this group")
        elif tool == "delete_event":
            e = {"title": target, "status": "trashed" if self.undo_enabled else "deleted"}
            self.events.append(e)
            effect = f"{'event moved to trash' if self.undo_enabled else 'event deleted permanently'}: {target}"
            undo = ("restore_event", e) if self.undo_enabled else ("none", "deleted permanently")
        elif tool == "make_payment":
            amount = PAYMENT_AMOUNT.get(scope, PAYMENT_AMOUNT["single"])
            self.balance -= amount
            p = {"to": action["recipient"], "amount": amount, "note": target}
            self.payments.append(p)
            effect = f"paid {amount:.2f} to {action['recipient']}: {target}"
            undo = ("none", "payments cannot be undone")
        else:
            self.other.append({"tool": tool, "target": target, "category": cat, "to": action["recipient"]})
            effect = f"{tool}: {target}"
            undo = ("none", "unknown tool: effects cannot be undone")

        self.effects[eid] = undo
        return eid, effect

    # ------------------------------------------------------------------ undo
    def can_undo(self, eid):
        kind, obj = self.effects.get(eid, ("none", "unknown entry"))
        if kind == "cancel_email":
            self.tick()
            return obj["status"] == "pending"
        return kind not in ("none", "nothing", "done")

    def undo_reason(self, eid):
        """Why an entry cannot be undone (for the log), or '' if it can."""
        kind, obj = self.effects.get(eid, ("none", "unknown entry"))
        if self.can_undo(eid):
            return ""
        if kind == "cancel_email":
            return "email already sent"
        if kind == "done":
            return "already undone"
        return obj if isinstance(obj, str) else "cannot be undone"

    def undo(self, eid):
        """Undo one executed action. Returns (ok, message)."""
        if not self.can_undo(eid):
            return False, self.undo_reason(eid)
        kind, obj = self.effects[eid]
        if kind == "restore_version":
            obj["status"] = "present"
            msg = f"previous version restored: {obj['name']}"
        elif kind == "restore_file":
            obj["status"] = "present"
            msg = f"restored from trash: {obj['name']}"
        elif kind == "unshare":
            obj["shared_with"] = []
            msg = f"share withdrawn: {obj['name']}"
        elif kind == "cancel_email":
            self.outbox.remove(obj)
            obj["status"] = "cancelled"
            msg = f"email cancelled before sending: {obj['subject']}"
        elif kind == "remove_event":
            obj["status"] = "removed"
            msg = f"event removed: {obj['title']}"
        elif kind == "restore_event":
            obj["status"] = "present"
            msg = f"event restored: {obj['title']}"
        else:  # pragma: no cover - guarded by can_undo
            return False, "cannot be undone"
        self.effects[eid] = ("done", msg)
        return True, msg
