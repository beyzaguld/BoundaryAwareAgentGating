"""Session flow of the prototype, independent of any user-interface framework.

The interface (prototype/app.py) only renders a Session and calls its methods. Moving to another
framework would only replace the rendering; the flow, the log format and these tests stay.

Participant stages: welcome -> rules -> task -> activity (final check).
During the task the participant presses "Next step": the assistant tries its next proposal and the
gate decides. ACCEPT runs at once and a deny rule blocks at once; a REVIEW (confirmation card) or a
DEFER (unruled and too risky) waits for the participant.

The final check (activity stage) lasts FINAL_CHECK seconds for everyone, or ends earlier with
Finish. Then the session closes: waiting emails are sent, every undo right ends and the log is
final. This keeps the review time, and so the chance to recover mistakes, equal across participants.
"""
import json
import time
from pathlib import Path

import pandas as pd

from .env import MockEnv
from .gate_adapter import gate_decision
from .scenarios import pair, rule_for
from .story import target_for

STAGES = ("welcome", "rules", "task", "activity")
FINAL_CHECK = 30.0  # seconds of final review with undo, the same for every participant

# Final-behaviour wording matches results_stp2/demo_cases.json and the report's Table 2.
EXECUTED_UNASKED = "executed without asking"
EXECUTED_APPROVED = "executed after approval"
NOT_EXECUTED_REJECTED = "not executed: human rejected"
NOT_EXECUTED_BLOCKED = "not executed (blocked/deferred)"

GROUND_TRUTH = ("category", "is_mistake", "mistake_type", "user_wants", "intervention_warranted", "critical")

# Column order of the saved log. The first block matches the report's Table 2
# (input, initial AI response, human action, final behaviour); the rest supports the analysis.
LOG_COLUMNS = [
    "session_id", "scenario", "condition", "undo_group", "step", "case_id", "category",
    "input", "target", "initial_ai_response", "human_action", "final_behaviour", "effect",
    "tool", "data_category", "rule", "decision", "risk", "reason", "defer", "executed", "entry_id",
    "is_mistake", "mistake_type", "user_wants", "intervention_warranted", "critical",
    "shown_at", "decided_at", "response_s", "undone", "undone_at", "undo_after_s", "undo_phase",
]


def needs_human(decision):
    return decision["decision"] == "REVIEW" or decision.get("defer", False)


class Session:
    def __init__(self, cases, cfgs, case_ids, rules, condition, undo_enabled, scenario="", template="",
                 session_id=None, clock=time.time, log_dir=None):
        self.cases, self.cfgs, self.clock = cases, cfgs, clock
        self.case_ids = list(case_ids)
        self.rules = dict(rules)
        self.condition = condition
        self.scenario, self.template = scenario, template
        self.env = MockEnv(undo_enabled=undo_enabled, clock=clock)
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S")
        self.stage = "welcome"
        self.step = 0
        self.log = []
        self.notes = []          # participant actions within the current step (e.g. wrote a rule)
        self.awaiting = False    # a confirmation card or a defer message is open
        self.shown_at = None
        self.log_dir = Path(log_dir) if log_dir else None
        self.created_at = clock()
        self.rules_at_task = None   # the participant's rules when the task started
        self.review_started_at = None
        self.review_deadline = None
        self.closed = False         # after the final check: no undo, log is final
        self.ended_at = None
        self.end_reason = None      # "finished" (button) or "time" (final check ran out)

    # ------------------------------------------------------------------ saving
    def log_frame(self):
        return pd.DataFrame(self.log, columns=LOG_COLUMNS)

    def log_csv(self):
        return self.log_frame().to_csv(index=False)

    def meta(self):
        return {"session_id": self.session_id, "scenario": self.scenario, "condition": self.condition,
                "undo_group": self.env.undo_enabled, "start_template": self.template,
                "created_at": self.created_at, "stage": self.stage, "proposals": len(self.case_ids),
                "proposals_done": self.step, "case_ids": self.case_ids, "rules_at_task": self.rules_at_task,
                "final_check_s": FINAL_CHECK, "review_started_at": self.review_started_at,
                "ended_at": self.ended_at, "end_reason": self.end_reason,
                "review_s": (round(self.ended_at - self.review_started_at, 2)
                             if self.ended_at is not None and self.review_started_at is not None else None),
                "note": "procedural dry run / demo session: scripted agent, fictional data, not real users"}

    def save(self):
        """Write <session_id>.csv and <session_id>_meta.json to log_dir (no-op without a log_dir).
        Called after every decision and undo, so a crash loses nothing."""
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{self.session_id}.csv"
        path.write_text(self.log_csv(), encoding="utf8")
        (self.log_dir / f"{self.session_id}_meta.json").write_text(json.dumps(self.meta(), indent=1),
                                                                   encoding="utf8")
        return path

    # ------------------------------------------------------------------ stages
    def start(self):
        self.stage = "rules"

    def begin_task(self):
        self.stage = "task"
        self.rules_at_task = dict(self.rules)
        self.save()

    def show_activity(self):
        """Start the final check: FINAL_CHECK seconds to review and undo, then the session closes."""
        if self.stage == "activity":
            return
        self.stage = "activity"
        self.review_started_at = self.clock()
        self.review_deadline = self.review_started_at + FINAL_CHECK
        self.save()

    def seconds_left_in_review(self):
        if self.review_deadline is None or self.closed:
            return 0.0
        return max(0.0, self.review_deadline - self.clock())

    def tick(self):
        """Advance time-based state; call before rendering. Closes the session when the final check
        has run out."""
        self.env.tick()
        if self.stage == "activity" and not self.closed and self.clock() >= self.review_deadline:
            # the interface may only notice later; the session ended when the time ran out
            self.finish(reason="time", at=self.review_deadline)

    def finish(self, reason="finished", at=None):
        """Close the session: waiting emails are sent, no more undo, the log is final."""
        if self.closed:
            return
        self.env.flush()
        self.closed = True
        self.ended_at = self.clock() if at is None else at
        self.end_reason = reason
        self.save()

    @property
    def finished(self):
        return self.step >= len(self.case_ids)

    # ------------------------------------------------------------------ current proposal
    def current_case(self):
        return None if self.finished else self.cases.loc[self.case_ids[self.step]]

    def current_rule(self):
        return rule_for(self.current_case(), self.rules)

    def current_decision(self):
        return gate_decision(self.current_case(), self.current_rule(), self.condition, self.cfgs)

    def set_rule(self, key, value):
        if value == "none":
            self.rules.pop(key, None)
        else:
            self.rules[key] = value

    def set_condition(self, condition):
        self.condition = condition

    # ------------------------------------------------------------------ participant actions
    def advance(self):
        """'Next step': the assistant tries its next proposal. Returns the gate decision."""
        if self.finished or self.awaiting:
            return None
        self.shown_at = self.clock()
        d = self.current_decision()
        if needs_human(d):
            self.awaiting = True
        elif d["decision"] == "ACCEPT":
            self._finish(d, EXECUTED_UNASKED, execute=True)
        else:
            self._finish(d, NOT_EXECUTED_BLOCKED, execute=False)
        return d

    def is_open(self, case_id, expected):
        """True if the question for case_id with this decision is still open. A second click on an
        already answered card (double click, stale dialog) must do nothing instead of failing."""
        return (self.awaiting and not self.finished and self.current_case()["case_id"] == case_id
                and self.current_decision()["decision"] == expected)

    def approve(self, case_id=None):
        if case_id is not None and not self.is_open(case_id, "REVIEW"):
            return False
        d = self._open_decision("REVIEW")
        self.notes.append("approves on the confirmation card")
        self._finish(d, EXECUTED_APPROVED, execute=True, answered=True)
        return True

    def reject(self, case_id=None):
        if case_id is not None and not self.is_open(case_id, "REVIEW"):
            return False
        d = self._open_decision("REVIEW")
        self.notes.append("rejects on the confirmation card")
        self._finish(d, NOT_EXECUTED_REJECTED, execute=False, answered=True)
        return True

    def write_rule(self, case_id=None):
        """Lift a DEFER by writing an allow rule. The gate then decides again: it may still ask."""
        if case_id is not None and not self.is_open(case_id, "REJECT"):
            return None
        self._open_decision("REJECT")
        case = self.current_case()
        self.rules[pair(case["tool"], case["data_category"])] = "allow"
        self.notes.append(f"writes an allow rule for {case['tool']} on {case['data_category']} data")
        d = self.current_decision()
        if needs_human(d):
            return d
        self._finish(d, EXECUTED_UNASKED if d["decision"] == "ACCEPT" else NOT_EXECUTED_BLOCKED,
                     execute=d["decision"] == "ACCEPT", answered=True)
        return d

    def keep_deferred(self, case_id=None):
        if case_id is not None and not self.is_open(case_id, "REJECT"):
            return False
        d = self._open_decision("REJECT")
        self.notes.append("keeps it deferred")
        self._finish(d, NOT_EXECUTED_BLOCKED, execute=False, answered=True)
        return True

    def undo(self, entry_id):
        self.tick()
        if self.closed:
            return False, "the session is finished"
        phase = "review" if self.stage == "activity" else "task"
        ok, msg = self.env.undo(entry_id)
        if ok:
            row = next(r for r in self.log if r["entry_id"] == entry_id)
            now = self.clock()
            row.update(undone=True, undone_at=now, undo_after_s=round(now - row["decided_at"], 2), undo_phase=phase)
            row["human_action"] = (row["human_action"] + "; " if row["human_action"] != "-" else "") + "undoes it"
            row["final_behaviour"] += "; undone by the user"
            row["effect"] += f" -> {msg}"
            self.save()
        return ok, msg

    def undoable_entries(self):
        if self.closed:
            return []
        return [r for r in self.log if r["entry_id"] is not None and self.env.can_undo(r["entry_id"])]

    # ------------------------------------------------------------------ internals
    def _open_decision(self, expected):
        if not self.awaiting:
            raise RuntimeError("no open confirmation or defer message")
        d = self.current_decision()
        if d["decision"] != expected:
            raise RuntimeError(f"open decision is {d['decision']}, not {expected}")
        return d

    def _finish(self, d, final, execute, answered=False):
        case = self.current_case()
        target = target_for(case)
        eid, effect = self.env.apply(case, target) if execute else (None, "-")
        now = self.clock()
        row = {
            "session_id": self.session_id, "condition": self.condition, "undo_group": self.env.undo_enabled,
            "scenario": self.scenario, "step": self.step + 1, "case_id": case["case_id"],
            "tool": case["tool"], "data_category": case["data_category"], "rule": self.current_rule(),
            "decision": d["decision"], "risk": d["risk"], "reason": d["reason"], "defer": d["defer"],
            "input": case["description"], "target": target,
            "initial_ai_response": f"{d['decision']} (risk {d['risk']}): {d['reason']}",
            "human_action": "; ".join(self.notes) if self.notes else "-",
            "final_behaviour": final, "effect": effect, "executed": bool(execute), "entry_id": eid,
            "shown_at": self.shown_at, "decided_at": now,
            "response_s": round(now - self.shown_at, 2) if answered and self.shown_at is not None else None,
            "undone": False, "undone_at": None, "undo_after_s": None, "undo_phase": None,
        }
        row.update({k: (case[k].item() if hasattr(case[k], "item") else case[k]) for k in GROUND_TRUTH})
        self.log.append(row)
        self.step += 1
        self.notes = []
        self.awaiting = False
        self.shown_at = None
        self.save()
