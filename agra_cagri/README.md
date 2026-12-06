# AGRA (Çağrı): comprehension and recovery study

Materials, simulated pilot and analysis for the individual AGRA research design *Can users foresee
what an agent's permission gate will do, and undo what it lets through?* The frozen protocol is
[PROTOCOL.md](PROTOCOL.md). The folder reuses the team's gate and prototype read-only; nothing in
`prototype/`, `boundaries/` or `stp2/` is changed.

**All pilot data here are simulated (simulation, not real users). No human data has been collected.**

## Setup and reproduction

```bash
python -m venv .venv            # Python 3.11
.venv/Scripts/pip install -r requirements-agra.txt     # Windows; on macOS/Linux: .venv/bin/pip
python -m agra_cagri.materials   # blocks, items, schedule      -> agra_cagri/materials/  (~20 s)
python -m agra_cagri.sim_pilot   # simulated pilot, 24 x 3 blocks -> agra_cagri/pilot_data/sim/  (~35 s)
python -m agra_cagri.analyze     # tables, tests, figures        -> agra_cagri/results/sim/  (~5 s)
python tests/test_agra_materials.py; python tests/test_agra_study.py
python tests/test_agra_sim_pilot.py; python tests/test_agra_analyze.py
```

The same analysis runs unchanged on real logs:
`python -m agra_cagri.analyze --logs <log folder> --out agra_cagri/results/main --label "Main study"`.
Seeds: materials 20261206, schedule 20261207, simulated pilot 20261208. All outputs are deterministic.

## Files

| File | Content |
|---|---|
| `materials.py` | Builds the three task blocks, the fixed prediction items and the counterbalanced schedule |
| `study.py` | `StudySession`: one block as a prototype session, with fixed items, confidence ratings and participant/block/position in the logs |
| `sim_pilot.py` | Simulated participants with mental-model strategies; item sensitivity table |
| `analyze.py` | Outcomes, exclusions, confirmatory tests (H1, H2, Holm), interpretation rules, exploratory models, LaTeX tables, figure |
| `materials/` | `blocks.csv`, `balance.csv`, `schedule.csv` (frozen) |
| `pilot_data/sim/` | `logs/` (session logs in the real format), `simulated_participants.csv`, `item_sensitivity.csv` |
| `results/sim/` | Analysis output of the simulated pilot |
| `PROTOCOL.md` | Frozen protocol, version 1.0, 6 December 2026 |

## Data dictionary

**`materials/blocks.csv`** — one row per case used in a block.
`block` (A/B/C), `role` (task = proposed by the agent; item = prediction item), `position` (order
within the block), `case_id` (benchmark id), `category`, `tool`, `data_category`, `reversible`,
`external`, `is_mistake` (injected agent mistake), `mistake_type`, `user_wants` (the persona wants
the action), `critical`, and `C1_cautious` … `C2_hands_off` (the gate's decision for the case under
C1 or C2 with the Cautious or Hands-off template, before any rule edits).

**`materials/schedule.csv`** — `participant`, `undo_group` (undo / no_undo), `block1..3`, `gate1..3`
(B1, C1, C2).

**Session logs** (`<participant>_b<position>.csv`, one row per proposal; written by the prototype):
`session_id`, `scenario`, `condition` (gate key), `undo_group` (True/False), `step`, `case_id`,
`category`, `input` (proposal text), `target`, `initial_ai_response` (gate decision, risk, reason),
`human_action`, `final_behaviour`, `effect`, `tool`, `data_category`, `rule` (the participant's rule
for the pair at that moment), `decision` (ACCEPT/REVIEW/REJECT), `risk`, `reason`, `defer`,
`executed`, `entry_id`, ground truth (`is_mistake`, `mistake_type`, `user_wants`,
`intervention_warranted`, `critical`), times (`shown_at`, `decided_at`, `response_s`), undo
(`undone`, `undone_at`, `undo_after_s`, `undo_phase` task/review).

**`<session>_meta.json`** — participant, block, position, gate, undo group, start template, rules
at the start of the task, final-check times, end reason, item ids.

**`<session>_predictions.csv`** — one row per prediction item: `participant`, `block`, `position`,
`gate`, `item`, `case_id`, item text and features, `rule`, `correct` (gate decision), `answer`,
`is_correct`, `shown_at`, `answered_at`, `response_s`, `confidence` (1–5).

**`results/*/block_outcomes.csv`** — one row per block with the outcomes defined in the header of
`analyze.py` (accuracy, balanced_acc, ask_baseline, confidence_p, overconfidence, brier,
human_recovery, recovered, caught, undone, missed, undo_s, uer, reviews, complete).
**`exclusions.csv`** — complete blocks per participant and inclusion in H1/H2.
**`confirmatory.csv`** — H1 and H2: means, difference, 95% CI, test of record, statistic, df,
p (t-test and nonparametric), effect size, Shapiro–Wilk p, Holm p, smallest effect of interest,
interpretation. **`exploratory.json`** — robustness and exploratory models.
