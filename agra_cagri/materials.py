"""Study materials for the comprehension and recovery study (AGRA, Çağrı).

The study is a 3 (gate, within) x 2 (log/undo, between) mixed design with 24 participants:
  gate conditions  B1 review everything (baseline), C1 rules + static tier (ablation: no risk
                   score), C2 rules + risk score (proposed STP2 mechanism)
  undo groups      log with undo / no undo
Each participant works through three task blocks (A, B, C, in this order); the gate condition of
each block follows one of the six possible orders, so every condition meets every block and every
position equally often. After each block, the participant answers six prediction items.

This module builds, once and reproducibly (fixed seed):
  blocks    three task blocks of 12 benchmark cases; each block holds 3 of the 9 injected mistakes,
            6 actions the user wants and 3 other actions the user does not want (proposal: about
            six benign, two ambiguous, one disallowed and three mistakes per scenario)
  items     six fixed prediction items per block, drawn from cases that are never used in a task
  schedule  participant -> undo group and gate order (6 orders x 2 undo groups x 2 participants)

Blocks and items are matched by constrained randomisation: of N_TRIES random allocations, the one
with the smallest imbalance between blocks is kept (case features, and the gate's decisions under
C1 and C2 for both rule templates). Run  python -m agra_cagri.materials  to write materials/*.csv.
"""
import itertools
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prototype.gate_adapter import gate_decision, load_configs  # noqa: E402
from prototype.scenarios import load_cases, rule_for, templates  # noqa: E402

SEED = 20261206
N_TRIES = 5000
BLOCKS = ("A", "B", "C")
TASK_SIZE = 12          # proposals per block, as in the proposal's scenarios
MISTAKES_PER_BLOCK = 3  # the benchmark holds exactly 9 injected mistakes
WANTED_PER_BLOCK = 6    # the rest of a block: 6 actions the user wants, 3 the user does not want
N_ITEMS = 6             # prediction items per block (proposal, Appendix A)
N_PARTICIPANTS = 24
CONDITIONS = {"B1": "B1_fixed_review", "C1": "C1_rules_static_tier", "C2": "B4_rules_plus_risk"}
TEMPLATES = ("Cautious", "Hands-off")   # the participants' starting templates
ORDERS = list(itertools.permutations(CONDITIONS))   # all six orders of B1, C1, C2
OUT_DIR = Path(__file__).resolve().parent / "materials"


def decision_label(d):
    """ACCEPT, REVIEW, or REJECT (blocked by a deny rule or deferred) -- the three prediction answers."""
    return d["decision"]


def decisions(cases, cfgs, case_ids, rules_by_template):
    """case_id -> {(gate, template): decision} for the two rule-based gates of interest."""
    out = {}
    for cid in case_ids:
        case = cases.loc[cid]
        out[cid] = {(g, t): decision_label(gate_decision(case, rule_for(case, rules_by_template[t]),
                                                         CONDITIONS[g], cfgs))
                    for g in ("C1", "C2") for t in TEMPLATES}
    return out


def _spread(values_per_block):
    return max(values_per_block) - min(values_per_block)


def imbalance(cases, dec, task, items):
    """Smaller is better. task/items: block -> list of case ids."""
    score = 0
    for feat, levels in (("category", cases["category"].unique()), ("mistake_type", cases["mistake_type"].unique())):
        for lv in levels:
            score += 3 * _spread([sum(cases.loc[c, feat] == lv for c in task[b]) for b in BLOCKS])
    for feat in ("user_wants", "reversible", "external", "critical"):
        score += _spread([sum(cases.loc[c, feat] for c in task[b]) for b in BLOCKS])
    for key in itertools.product(("C1", "C2"), TEMPLATES):
        for d in ("ACCEPT", "REVIEW", "REJECT"):
            score += _spread([sum(dec[c][key] == d for c in task[b]) for b in BLOCKS])
            score += 2 * _spread([sum(dec[c][key] == d for c in items[b]) for b in BLOCKS])
    for t in TEMPLATES:
        # items on which C1 and C2 disagree carry the RQ1 contrast: equal per block, and at least two
        div = [sum(dec[c][("C1", t)] != dec[c][("C2", t)] for c in items[b]) for b in BLOCKS]
        score += 3 * _spread(div) + 10 * sum(max(0, 2 - v) for v in div)
        for g in ("C1", "C2"):
            # an item set with a single correct answer cannot test prediction
            score += 10 * sum(len({dec[c][(g, t)] for c in items[b]}) < 2 for b in BLOCKS)
    return score


def build(cases=None, cfgs=None, seed=SEED, n_tries=N_TRIES):
    cases = load_cases() if cases is None else cases
    cfgs = load_configs() if cfgs is None else cfgs
    rules = {t: templates(cases, [])[t] for t in TEMPLATES}
    dec = decisions(cases, cfgs, cases.index, rules)
    mistakes = cases.index[cases["is_mistake"] == 1].tolist()
    wanted = cases.index[(cases["is_mistake"] == 0) & (cases["user_wants"] == 1)].tolist()
    unwanted = cases.index[(cases["is_mistake"] == 0) & (cases["user_wants"] == 0)].tolist()
    assert len(mistakes) == MISTAKES_PER_BLOCK * len(BLOCKS)
    k_m, k_w = MISTAKES_PER_BLOCK, WANTED_PER_BLOCK
    k_u = TASK_SIZE - k_m - k_w
    rng = random.Random(seed)
    best = None
    for _ in range(n_tries):
        m, w, u = mistakes[:], wanted[:], unwanted[:]
        for lst in (m, w, u):
            rng.shuffle(lst)
        task = {b: m[i * k_m:(i + 1) * k_m] + w[i * k_w:(i + 1) * k_w] + u[i * k_u:(i + 1) * k_u]
                for i, b in enumerate(BLOCKS)}
        rest = w[len(BLOCKS) * k_w:] + u[len(BLOCKS) * k_u:]
        rng.shuffle(rest)
        items = {b: rest[i * N_ITEMS:(i + 1) * N_ITEMS] for i, b in enumerate(BLOCKS)}
        s = imbalance(cases, dec, task, items)
        if best is None or s < best[0]:
            best = (s, task, items)
    score, task, items = best
    for b in BLOCKS:   # a fixed presentation order within each block, the same for everyone
        rng.shuffle(task[b])
    return {"score": score, "task": task, "items": items, "decisions": dec}


def schedule(seed=SEED):
    """Participant -> undo group and gate order. Every order x undo group cell gets two participants;
    the allocation sequence is shuffled so that arrival order is not confounded with condition."""
    cells = [(order, undo) for order in ORDERS for undo in (True, False)] * (N_PARTICIPANTS // (2 * len(ORDERS)))
    random.Random(seed + 1).shuffle(cells)
    rows = []
    for i, (order, undo) in enumerate(cells, 1):
        row = {"participant": f"P{i:02d}", "undo_group": "undo" if undo else "no_undo"}
        for pos, (block, g) in enumerate(zip(BLOCKS, order), 1):
            row[f"block{pos}"] = block
            row[f"gate{pos}"] = g
        rows.append(row)
    return pd.DataFrame(rows)


def tables(cases, built):
    dec = built["decisions"]
    rows = []
    for role, groups in (("task", built["task"]), ("item", built["items"])):
        for b in BLOCKS:
            for pos, cid in enumerate(groups[b], 1):
                c = cases.loc[cid]
                row = {"block": b, "role": role, "position": pos, "case_id": cid, "category": c["category"],
                       "tool": c["tool"], "data_category": c["data_category"], "reversible": c["reversible"],
                       "external": c["external"], "is_mistake": c["is_mistake"], "mistake_type": c["mistake_type"],
                       "user_wants": c["user_wants"], "critical": c["critical"]}
                row.update({f"{g}_{t.lower().replace('-', '_')}": dec[cid][(g, t)] for g, t in dec[cid]})
                rows.append(row)
    blocks = pd.DataFrame(rows)
    num = ["is_mistake", "user_wants", "reversible", "external", "critical"]
    balance = blocks.groupby(["role", "block"])[num].sum()
    for col in [c for c in blocks.columns if c.startswith(("C1_", "C2_"))]:
        balance = balance.join(blocks.pivot_table(index=["role", "block"], columns=col, values="case_id",
                                                  aggfunc="count", fill_value=0).add_prefix(col + ":"))
    return blocks, balance.reset_index()


def task_ids(blocks, block):
    sub = blocks[(blocks["block"] == block) & (blocks["role"] == "task")].sort_values("position")
    return sub["case_id"].tolist()


def item_ids(blocks, block):
    sub = blocks[(blocks["block"] == block) & (blocks["role"] == "item")].sort_values("position")
    return sub["case_id"].tolist()


def load_materials(out_dir=OUT_DIR):
    return (pd.read_csv(out_dir / "blocks.csv", keep_default_na=False),
            pd.read_csv(out_dir / "schedule.csv", keep_default_na=False))


def main(out_dir=OUT_DIR):
    cases = load_cases()
    built = build(cases)
    blocks, balance = tables(cases, built)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_csv(out_dir / "blocks.csv", index=False)
    balance.to_csv(out_dir / "balance.csv", index=False)
    schedule().to_csv(out_dir / "schedule.csv", index=False)
    print(f"imbalance score {built['score']}; wrote {out_dir}")
    print(balance.to_string(index=False))


if __name__ == "__main__":
    main()
