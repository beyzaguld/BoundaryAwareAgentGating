"""One study block as a prototype session (AGRA, Çağrı).

StudySession extends the prototype's Session without changing it:
  - the prediction items are the block's six fixed items from materials/blocks.csv, not the
    prototype's per-session random selection, so every participant answers the same items;
  - each prediction carries a confidence rating (1-5), for the calibration of the mental model;
  - logs carry participant, block and position, so the analysis can join the three blocks.
The correct answer of an item is the gate's own decision under the block's condition and the
participant's rules at the time of the check, as in the prototype.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import gate_decision  # noqa: E402
from prototype.scenarios import rule_for  # noqa: E402
from prototype.session import PREDICTION_COLUMNS, Session  # noqa: E402

from agra_cagri.materials import CONDITIONS, item_ids, task_ids  # noqa: E402

CONFIDENCE = {1: "Guessing", 2: "Not sure", 3: "Somewhat sure", 4: "Sure", 5: "Certain"}
STUDY_PREDICTION_COLUMNS = ["participant", "block", "position", "gate"] + PREDICTION_COLUMNS + ["confidence"]


class StudySession(Session):
    def __init__(self, cases, cfgs, task, items, rules, gate, undo_enabled, participant, block, position,
                 template="", clock=None, log_dir=None):
        kw = {"clock": clock} if clock is not None else {}
        super().__init__(cases, cfgs, task, rules, CONDITIONS[gate], undo_enabled,
                         scenario=f"AGRA block {block}", template=template,
                         session_id=f"{participant}_b{position}", log_dir=log_dir, pilot=True, **kw)
        self.item_ids = list(items)
        self.participant, self.block, self.position, self.gate = participant, block, position, gate

    def build_items(self, n=None):
        self.items = []
        for i, cid in enumerate(self.item_ids, 1):
            case = self.cases.loc[cid]
            rule = rule_for(case, self.rules)
            self.items.append({"item": i, "case_id": cid, "rule": rule,
                               "correct": gate_decision(case, rule, self.condition, self.cfgs)["decision"]})
        return self.items

    def answer_prediction(self, answer, item=None, confidence=None):
        if confidence is not None and confidence not in CONFIDENCE:
            raise ValueError(f"confidence must be one of {sorted(CONFIDENCE)}")
        ok = super().answer_prediction(answer, item)
        if ok:
            self.predictions[-1].update(participant=self.participant, block=self.block,
                                        position=self.position, gate=self.gate, confidence=confidence)
            self.save()
        return ok

    def predictions_csv(self):
        return pd.DataFrame(self.predictions, columns=STUDY_PREDICTION_COLUMNS).to_csv(index=False)

    def meta(self):
        m = super().meta()
        m.update(participant=self.participant, block=self.block, position=self.position, gate=self.gate,
                 note="AGRA study block: procedural dry run or simulation, not real users")
        return m


def make_block(cases, cfgs, blocks, row, position, rules, **kw):
    """The StudySession for one schedule row and block position (1-3). Session copies the rules, so
    pass the previous block's final rules (session.rules) to keep what the participant wrote."""
    b, g = row[f"block{position}"], row[f"gate{position}"]
    return StudySession(cases, cfgs, task_ids(blocks, b), item_ids(blocks, b), rules, g,
                        row["undo_group"] == "undo", row["participant"], b, position, **kw)
