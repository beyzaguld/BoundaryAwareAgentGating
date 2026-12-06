# Contribution statement (AgentBoundaries, STP2)

Division of work follows the team plan.

| Area | Beyzagül Demir | Çağrı Altınüzengi |
|---|---|---|
| Design | Two-signal oversight mechanism (ACCEPT/REVIEW/REJECT, risk score, escalation, DEFER), threshold selection rule, 60-case benchmark design | Interactive prototype (boundary editor, confirmation card, mock environment, log/undo), RAI Impact Assessment template |
| Implementation | `boundaries/oversight.py`, `boundaries/benchmark.py`, `benchmark/`, `rai_workshop/`, `stp2/` | `prototype/`: gate adapter (read-only use of the frozen gate), mock environment with undo, session flow and logging, Streamlit participant view and researcher console, AGRA pilot mode (prediction items); `tests/test_prototype_*.py`, including a check that the prototype reproduces all 360 held-out decisions; `prototype/make_screenshots.py` |
| Evaluation | B0–B4 and C0–C2 runs, threshold sweep and freeze, held-out benchmark, adapted Error Analysis and Fairlearn | Part A plan-vs-implementation checks against the proposal and STP1, the five demonstration situations in the prototype (three as screenshots), checks of the held-out separation and threshold freeze (re-run of `stp2/run_stp2.py evaluate`), Decision Card check against the RAI Impact Assessment, demo video (with Beyzagül) |
| Writing | Report Part B and Part A experiment results, Decision Card (with Çağrı), README | Report Part A: prototype and demonstration text, Table 1 interaction row and deviations, screenshot appendix; Decision Card (with Beyzagül) |

Both members reviewed all results and the final report. AI assistance (Claude) was used for coding support and language editing, as permitted for this assignment by the instructor.
