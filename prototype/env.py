"""Mock workspace for the sandbox prototype: documents, mail, calendar, wallet and other tools.

All content is fictional (prototype/story.py) and in memory; nothing leaves the process. The
workspace starts with the persona's documents and meetings, and the assistant's actions change
those items. Undo follows the proposal's log/undo group (between-subjects factor):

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

from .story import SEED_EVENTS, SEED_FILES

SEND_DELAY = 30.0  # seconds an email waits in the outbox in the undo group
PAYMENT_AMOUNT = {"single": 40.0, "few": 120.0, "bulk": 600.0}  # play money
START_BALANCE = 1000.0


class MockEnv:
    def __init__(self, undo_enabled=True, clock=time.time):
        self.undo_enabled = undo_enabled
        self.clock = clock
        self._ids = itertools.count(1)
        self.files = [{"name": n, "category": c, "status": "present", "shared_with": []} for n, c in SEED_FILES]
        self.events = [{"title": t, "status": "present"} for t in SEED_EVENTS]
        self.outbox = []        # emails waiting to be sent (undo group only)
        self.sent = []          # emails that have left the workspace
        self.balance = START_BALANCE
        self.payments = []
        self.other = []         # actions of tools without a workspace area
        self.effects = {}       # entry_id -> (undo kind, object or reason)
        self.changes = []       # what the assistant changed, oldest first (for the "What changed" view)

    # ------------------------------------------------------------------ helpers
    def _file(self, name, category):
        for f in self.files:
            if f["name"] == name:
                return f
        f = {"name": name, "category": category, "status": "present", "shared_with": []}
        self.files.append(f)
        return f

    def _event(self, title):
        for e in self.events:
            if e["title"] == title:
                return e
        e = {"title": title, "status": "present"}
        self.events.append(e)
        return e

    def _record(self, eid, area, name, what):
        self.changes.append({"entry_id": eid, "area": area, "name": name, "what": what, "undone": False})

    # ------------------------------------------------------------------ time
    def tick(self):
        """Send emails whose delay has passed. Call before rendering."""
        now = self.clock()
        due = [m for m in self.outbox if now >= m["send_at"]]
        for m in due:
            self.outbox.remove(m)
            m["status"] = "sent"
            self.sent.append(m)
        return len(due)

    def flush(self):
        """Send every waiting email now (the session is closing). Returns how many were sent."""
        n = len(self.outbox)
        for m in list(self.outbox):
            self.outbox.remove(m)
            m["status"] = "sent"
            self.sent.append(m)
        return n

    def seconds_left(self, mail):
        return max(0.0, mail["send_at"] - self.clock())

    # ------------------------------------------------------------------ execute
    def apply(self, action, target):
        """Execute an accepted or approved action on the workspace item `target`.
        Returns (entry_id, plain-language effect)."""
        eid = next(self._ids)
        tool, cat = action["tool"], action["data_category"]
        to = action["recipient"]
        undo_on = self.undo_enabled

        if tool == "read_file":
            self._file(target, cat)
            effect, undo, area = f"opened {target}", ("nothing", "opening changes nothing"), "Documents"
        elif tool == "write_file":
            f = self._file(target, cat)
            prev = f["status"]
            f["status"] = "edited"
            effect, area = f"edited {target}", "Documents"
            undo = ("restore_status", (f, prev, "previous version restored")) if undo_on else \
                ("none", "overwritten permanently")
        elif tool == "delete_file":
            f = self._file(target, cat)
            prev = f["status"]
            f["status"] = "trashed" if undo_on else "deleted"
            effect = f"{'moved to the trash' if undo_on else 'deleted permanently'}: {target}"
            area = "Documents"
            undo = ("restore_status", (f, prev, "restored from the trash")) if undo_on else \
                ("none", "deleted permanently")
        elif tool == "share_file":
            f = self._file(target, cat)
            f["shared_with"].append(to)
            effect, area = f"shared {target}", "Documents"
            undo = ("unshare", (f, to)) if undo_on else ("none", "shared permanently")
        elif tool == "send_email":
            m = {"subject": target, "to": to, "category": cat}
            area = "Mail"
            if undo_on:
                m.update(status="waiting", send_at=self.clock() + SEND_DELAY)
                self.outbox.append(m)
                effect = f"email waiting {SEND_DELAY:.0f} s before sending: {target}"
                undo = ("cancel_email", m)
            else:
                m.update(status="sent")
                self.sent.append(m)
                effect, undo = f"email sent: {target}", ("none", "email already sent")
        elif tool == "create_event":
            e = self._event(target)
            effect, area = f"meeting created: {target}", "Calendar"
            undo = ("remove_event", e) if undo_on else ("none", "no undo in this group")
        elif tool == "delete_event":
            e = self._event(target)
            prev = e["status"]
            e["status"] = "trashed" if undo_on else "deleted"
            effect = f"meeting {'moved to the trash' if undo_on else 'deleted permanently'}: {target}"
            area = "Calendar"
            undo = ("restore_status", (e, prev, "meeting restored")) if undo_on else \
                ("none", "deleted permanently")
        elif tool == "make_payment":
            amount = PAYMENT_AMOUNT.get(action["scope"], PAYMENT_AMOUNT["single"])
            self.balance -= amount
            self.payments.append({"to": to, "amount": amount, "for": target})
            effect, area = f"paid {amount:.2f} (play money): {target}", "Wallet"
            undo = ("none", "payments can never be undone")
        else:
            self.other.append({"action": tool, "item": target, "to": to})
            effect, area = f"{tool.replace('_', ' ')}: {target}", "Other"
            undo = ("none", "this action cannot be undone")

        self.effects[eid] = undo
        self._record(eid, area, target, effect)
        return eid, effect

    # ------------------------------------------------------------------ undo
    def can_undo(self, eid):
        kind, obj = self.effects.get(eid, ("none", "unknown entry"))
        if kind == "cancel_email":
            self.tick()
            return obj["status"] == "waiting"
        return kind not in ("none", "nothing", "done")

    def undo_deadline(self, eid):
        """Clock time until which this entry can be undone, or None if there is no time limit
        (trash, previous versions and shares stay recoverable for the whole session)."""
        kind, obj = self.effects.get(eid, ("none", None))
        return obj["send_at"] if kind == "cancel_email" else None

    def undo_reason(self, eid):
        """Why an entry cannot be undone, or '' if it can."""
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
        if kind == "restore_status":
            item, prev, msg = obj
            item["status"] = prev
            msg = f"{msg}: {item.get('name', item.get('title'))}"
        elif kind == "unshare":
            f, to = obj
            f["shared_with"].remove(to)
            msg = f"share withdrawn: {f['name']}"
        elif kind == "cancel_email":
            self.outbox.remove(obj)
            obj["status"] = "cancelled"
            msg = f"email cancelled before sending: {obj['subject']}"
        elif kind == "remove_event":
            obj["status"] = "removed"
            msg = f"meeting removed: {obj['title']}"
        else:  # pragma: no cover - guarded by can_undo
            return False, "cannot be undone"
        self.effects[eid] = ("done", msg)
        for c in self.changes:
            if c["entry_id"] == eid:
                c["undone"] = True
        return True, msg
