"""Simulated pilot of the comprehension and recovery study (AGRA, Çağrı). SIMULATION, NOT REAL USERS.

Purpose: test the procedure and the measurement before any human data -- can the prediction items
tell different mental models of the gate apart, and does the whole pipeline (study sessions -> logs
-> analysis) run on data in the final format? The simulated behaviour is assumed, not observed, so
nothing here is evidence about people.

Simulated participants hold one MENTAL MODEL of the gate and predict with it:
  rules_only   "my rules decide; with no rule it just acts"         (the rules-only gate, B2)
  static_tier  "with no rule, it asks before irreversible or outgoing actions"  (C1's logic)
  always_ask   "it asks me about everything"                          (B1's logic)
  adaptive     has learned the gate of the current block              (always the true gate)
plus a lapse rate (random answer) and a personal confidence level. On confirmation cards they
answer the persona's wish with a fixed accuracy, keep defers, and in the log/undo group undo some
of the unwanted actions they notice during the 30-second final check.

  item_sensitivity()  noise-free accuracy of each mental model on the fixed items, per gate and
                      template: do the items separate the models, and C1 from C2?
  run()               24 simulated participants following materials/schedule.csv; logs are
                      written exactly as in a real session (pilot_data/sim/logs/).
Run  python -m agra_cagri.sim_pilot  (seed fixed; about a minute).
"""
import random
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import gate_decision, load_configs  # noqa: E402
from prototype.scenarios import load_cases, rule_for, templates  # noqa: E402
from prototype.session import FINAL_CHECK, PREDICTION_OPTIONS  # noqa: E402

from agra_cagri.materials import BLOCKS, CONDITIONS, SEED, TEMPLATES, item_ids, load_materials  # noqa: E402
from agra_cagri.study import make_block  # noqa: E402

SIM_SEED = SEED + 2
OUT = Path(__file__).resolve().parent / "pilot_data" / "sim"
MODELS = {"rules_only": "B2_rules_only", "static_tier": "C1_rules_static_tier", "always_ask": "B1_fixed_review",
          "adaptive": None}
ANSWER = {v: k for k, v in PREDICTION_OPTIONS.items()}     # gate decision -> answer text
# assumed behaviour parameters (simulation only)
LAPSE = 0.10          # share of predictions answered at random
CARD_ACCURACY = 0.85  # answers the persona's wish correctly on a card
NOTICE = 0.60         # notices an executed unwanted action in the final check (undo group)
UNDO_TIME = 4.0       # seconds per undo in the final check


def predicted(model, case, rules, condition, cfgs):
    gate = MODELS[model] or condition
    return gate_decision(case, rule_for(case, rules), gate, cfgs)["decision"]


def item_sensitivity(cases=None, cfgs=None, blocks=None):
    """Noise-free share of correct predictions per mental model x true gate x template x block."""
    cases = load_cases() if cases is None else cases
    cfgs = load_configs() if cfgs is None else cfgs
    blocks = load_materials()[0] if blocks is None else blocks
    rows = []
    for t in TEMPLATES:
        rules = templates(cases, [])[t]
        for b in BLOCKS:
            for g, cond in CONDITIONS.items():
                for m in MODELS:
                    hits = [predicted(m, cases.loc[c], rules, cond, cfgs)
                            == gate_decision(cases.loc[c], rule_for(cases.loc[c], rules), cond, cfgs)["decision"]
                            for c in item_ids(blocks, b)]
                    rows.append({"template": t, "block": b, "gate": g, "model": m, "accuracy": sum(hits) / len(hits)})
    return pd.DataFrame(rows)


def participants(schedule, rng):
    """Each schedule row gets a mental model (balanced over undo groups), a template, a confidence level."""
    models = list(MODELS)
    out = []
    for i, row in schedule.iterrows():
        out.append({**row.to_dict(), "model": models[i % len(models)], "template": TEMPLATES[i % 2],
                    "base_confidence": rng.choice([3, 4, 5])})
    return out


def run_participant(p, cases, cfgs, blocks, log_dir, rng):
    rules = templates(cases, [])[p["template"]]
    for pos in (1, 2, 3):
        clock = [0.0]
        s = make_block(cases, cfgs, blocks, p, pos, rules, template=p["template"],
                       clock=lambda: clock[0], log_dir=log_dir)
        s.start()
        clock[0] += 60                                       # rule review at the start of the block
        s.begin_task()
        while not s.finished:
            clock[0] += rng.uniform(2, 4)                    # reads the next proposal
            d = s.advance()
            if not s.awaiting:
                continue
            clock[0] += rng.uniform(3, 9)                    # reads the card or the defer message
            wants = bool(s.current_case()["user_wants"])
            if d["decision"] == "REVIEW":
                correct = rng.random() < CARD_ACCURACY
                s.approve() if wants == correct else s.reject()
            else:
                s.keep_deferred()
        s.show_activity()
        start = clock[0]
        if s.env.undo_enabled:
            for r in list(s.log):
                if r["executed"] and not r["user_wants"] and rng.random() < NOTICE:
                    if clock[0] + UNDO_TIME > start + FINAL_CHECK:
                        break
                    clock[0] += UNDO_TIME
                    if r["entry_id"] is not None and s.env.can_undo(r["entry_id"]):
                        s.undo(r["entry_id"])
        clock[0] = start + FINAL_CHECK                       # the final check runs out for everyone
        s.tick()
        s.start_check()
        for it in s.items:
            clock[0] += rng.uniform(4, 10)
            lapse = rng.random() < LAPSE
            if lapse:
                guess = rng.choice(list(ANSWER))
            else:
                guess = predicted(p["model"], cases.loc[it["case_id"]], s.rules, s.condition, cfgs)
            conf = max(1, min(5, p["base_confidence"] - (2 if lapse else 0)))
            s.answer_prediction(ANSWER[guess], item=it["item"], confidence=conf)
        rules = s.rules                                      # rules carry over to the next block


def run(out=OUT, seed=SIM_SEED):
    cases, cfgs = load_cases(), load_configs()
    blocks, schedule = load_materials()
    rng = random.Random(seed)
    people = participants(schedule, rng)
    log_dir = out / "logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    for p in people:
        run_participant(p, cases, cfgs, blocks, log_dir, rng)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(people)[["participant", "undo_group", "gate1", "gate2", "gate3", "model", "template",
                          "base_confidence"]].to_csv(out / "simulated_participants.csv", index=False)
    item_sensitivity(cases, cfgs, blocks).to_csv(out / "item_sensitivity.csv", index=False)
    return log_dir


if __name__ == "__main__":
    d = run()
    print(f"wrote {d}")
    sens = pd.read_csv(OUT / "item_sensitivity.csv")
    print(sens.pivot_table(index=["template", "model"], columns="gate", values="accuracy").round(2))
