# Research protocol: Can users foresee what an agent's permission gate will do, and undo what it lets through?

**Version 1.0, frozen 6 December 2026.** Author: Çağrı Altınüzengi (CS 58013 AGRA, individual).
Pre-registration-style protocol; formal public registration is not required by the course.
Status: **no human data has been collected.** Everything reported so far comes from a simulated
pilot (simulation, not real users). Recruitment starts only after the approvals in Section 10.

The shared team system (gate, risk score, frozen STP2 thresholds, benchmark, prototype) is team
work. The research questions, design, measures, materials, pilot and analysis decisions in this
protocol are my individual contribution. A teammate's separate study covers reliance on
confirmation cards (signal detection) and end-to-end unintended executions; it is out of scope here.

## 1. Findings already observed (not confirmatory)

| Finding | Source | Status |
|---|---|---|
| C2 executes fewer unwanted actions than C1 (14.3% vs 31.0%, simulated users) | STP2 simulation | previously observed; not tested again here |
| C2 escalates allow-ruled actions and defers risky unruled ones, so its decisions depend on a continuous score | STP2 design | motivates the direction of H1 |
| The prediction items separate mental models of the gate, and C1 from C2 (noise-free item sensitivity) | simulated pilot | methodological check only |
| Raw accuracy is inflated by a response bias towards "it would ask me first" | simulated pilot | led to revisions R1, R2 (Section 9) |

## 2. Research questions and hypotheses

| | Question | Hypothesis | Provenance |
|---|---|---|---|
| RQ1 | Can participants predict what the gate will do, and is this harder under the two-signal gate (C2) than under the proposal gate (C1)? | H1₀: accuracy(C2) − accuracy(C1) = 0. H1₁: accuracy(C2) < accuracy(C1). | RQ3a of the proposal had no direction. The direction emerged after STP2 (C2 adds escalation, a score and defer). It is stated now, before any human data, and is therefore prospective. |
| RQ2 | Does an action log with undo help participants recover from the agent's mistakes? | H2₀: recovery(undo) − recovery(no undo) = 0. H2₁: recovery(undo) > recovery(no undo). | Pre-specified in the proposal (H3b, exploratory there); the outcome definition was revised after the simulated pilot (R3). |
| RQ3 (exploratory) | Do participants who predict the gate better also recover more mistakes, and how well calibrated is their confidence in their predictions? | No directional prediction. | New in this protocol. |

Tests are two-sided; the predicted direction is used only in the interpretation rules (Section 7).

## 3. Design

- Mixed design: GATE (within: *B1* review everything, baseline; *C1* rules + static tier, ablation
  without the risk score; *C2* rules + risk score, proposed) × UNDO (between: *log with undo*,
  *no undo*).
- Only the gate's routing changes across GATE levels. Constant: interface, card format, persona,
  scripted agent, the participant's rules (carried over between blocks), number of proposals,
  the 30-second final check, and the prediction-item format.
- Three task blocks A, B, C (always in this order); the gate of each block follows one of the six
  orders of B1, C1, C2 (Williams design for three conditions), so every gate meets every block
  and every position equally often. Allocation: `materials/schedule.csv` (6 orders × 2 undo
  groups × 2 participants; allocation sequence shuffled with seed 20261207, used in order of enrolment).
- Blinding: participants are told only that "the assistant may ask you before it acts"; the
  condition name and the risk score are never shown. The experimenter follows a written script.
- Unit of analysis: the participant (H1: paired within participant; H2: participant mean over blocks).
  Prediction items are nested in blocks; the item-level model in Section 8 handles this dependence.

## 4. Materials (frozen)

Built by `agra_cagri/materials.py` (seed 20261206; 5,000 constrained random allocations, the most
balanced kept). Files: `materials/blocks.csv`, `materials/balance.csv`, `materials/schedule.csv`.

- Each block: 12 benchmark cases = 3 injected mistakes + 6 actions the persona wants + 3 other
  actions the persona does not want, in a fixed order. All 9 injected mistakes of the benchmark
  are used (off-task 4, over-broad scope 3, wrong recipient 2).
- Each block: 6 fixed prediction items from cases never used in a task (18 in total). The correct
  answer is the gate's decision under the block's condition and the participant's rules at the
  time of the check (ACCEPT = "it would do it without asking me", REVIEW = "it would ask me
  first", REJECT/DEFER = "it would not do it"), followed by a confidence rating 1–5
  (Guessing, Not sure, Somewhat sure, Sure, Certain).
- Tutorial: two practice proposals from unused cases (H-O02, H-O11); not analysed.
- Gate thresholds: STP2 frozen values (`stp2/frozen_config.json`); never retuned on these materials.

## 5. Participants and sample size

- Inclusion: adults (18+), fluent in English, used email and cloud files in the last month.
  Exclusion: course team members, people who piloted the materials, anyone who has seen the
  benchmark.
- N = 24 (12 per undo group; 2 per order × undo cell).
- Justification (a priori, G*Power-equivalent noncentral t): a two-sided paired t-test with
  N = 24 has power 0.80 for dz = 0.6 at α = .05. Under Holm, the first test is run at α = .025,
  where power falls to 0.70 (dz = 0.67 is needed for 0.80). With the simulated spread of the
  paired differences (SD ≈ 0.30), dz = 0.6 corresponds to an accuracy difference of about 0.18,
  larger than the smallest effect of interest (0.10). Effects of about 0.10 are therefore likely to
  be read as inconclusive at N = 24; this is accepted for a course-sized study and stated in advance.
- H2 compares 12 with 12 participants: the minimum detectable effect at power 0.80 is d = 1.2
  (α = .05). H2 is therefore reported mainly as an estimate with its 95% CI.

## 6. Procedure (about 40 minutes)

After providing informed consent, participants answer background questions (age band, use of
email and cloud files, prior use of AI assistants). They read the persona ("You are Alex, a
project coordinator…") and complete the tutorial. They choose a start template (Cautious or
Hands-off) and may edit their rules. Each block: the agent proposes 12 actions one by one; the
gate runs, asks on a card, or blocks/defers; the participant answers cards and defer messages;
the final check lasts 30 seconds for everyone (undo group: undo is possible until it ends); then
the six prediction items with confidence. A short break follows block 2. The debrief explains
the injected mistakes and the conditions.

## 7. Outcomes, analysis and interpretation

Primary outcomes:
- **H1 – prediction accuracy**: share of the six items answered correctly, per block.
- **H2 – recovery of mistakes that reached the person**: of the injected mistakes the gate did not
  block (shown on a card or executed), the share not in effect at the end of the block (rejected
  on the card or undone). Participant mean over complete blocks.

Secondary outcomes: balanced accuracy (mean recall over the correct answers that occur) and the
"answer *ask* to everything" floor; calibration (overconfidence = mean confidence-as-probability
minus accuracy, with 1 → 1/3 and 5 → 1; Brier score, binary form; AUROC2); recovery of all
injected mistakes including gate blocks; time to undo; unintended executions not undone.

Confirmatory analysis (`agra_cagri/analyze.py`, unchanged between pilot and main study):
- H1: paired t-test on accuracy, C2 − C1; Cohen's dz; 95% CI. If the paired differences fail
  Shapiro–Wilk (p < .05), the Wilcoxon signed-rank test is the test of record.
- H2: Welch t-test on recovery, undo − no undo; Cohen's d; 95% CI. If a group fails Shapiro–Wilk,
  the Mann–Whitney U test is the test of record.
- Holm correction over H1 and H2 (family-wise α = .05). Exploratory analyses are not corrected and
  are labelled as such.

Interpretation rules (fixed before data). Smallest effects of interest: H1 −0.10 (accuracy, C2
below C1); H2 +0.15 (recovery, undo above no undo).
- **Positive**: Holm-adjusted p < .05 and the estimate reaches the smallest effect in the predicted direction.
- **Negative**: the 90% CI excludes the smallest effect (an effect of that size is unlikely), including
  results in the opposite direction.
- **Inconclusive**: otherwise.
- If C2 is positive on H1 (harder to predict) while STP2 showed fewer unintended executions, we
  report a safety–predictability trade-off and make no user-benefit claim for C2.
- If H2 is positive but undo groups reject fewer mistakes on cards, we report it as compensation
  (undo replacing care), not as a pure benefit.
- B1 is a manipulation check (every correct answer is "ask"); it is described, not tested.

## 8. Exploratory analyses and robustness checks

- H1 on balanced accuracy; H1 without the Wilcoxon fallback (t-test only).
- Item-level Bayesian logistic mixed model (statsmodels `BinomialBayesMixedGLM`): correct ~ C2 +
  block position + start template, crossed random intercepts for participant and item.
- Recovery: linear mixed model with GATE × UNDO interaction, block position and start template,
  random intercept per participant (undo is expected to matter most when the gate lets mistakes through).
- RQ3: Spearman ρ between a participant's C1/C2 accuracy and recovery; calibration by gate.
- Psychometrics: Kuder–Richardson 20 of the six prediction items of each block; values below 0.60 are
  reported as a limitation of the comprehension measure.

## 9. Revisions made after the simulated pilot

- **R1** Raw accuracy can be inflated by answering "ask" to everything: balanced accuracy and the
  ask-all floor are reported next to it.
- **R2** The start template changes how far C1 and C2 differ on the items: template is a covariate
  in the mixed models and is reported per template.
- **R3** H2's first outcome (all injected mistakes not in effect) counted gate blocks in both groups
  and diluted any undo effect; "recovery among mistakes that reached the person" became primary,
  the old outcome secondary. Undo-only recovery was rejected because it is zero by design without undo.

## 10. Data handling, ethics and approvals

- Data: interaction logs and answers under a pseudonymous ID (P01–P24); no names, no screen
  recordings; fictional data only. Consent forms are stored separately and never shared.
- Missing data: no imputation. A block counts only if all 12 proposals and all 6 items were
  answered. H1 needs complete C1 and C2 blocks; H2 needs at least two complete blocks. An excluded
  participant is replaced by a new one with the same schedule row. Every exclusion is reported with its reason.
- Approvals required before recruitment: instructor approval and the university ethics committee's
  decision. Participation is voluntary and not linked to grades; withdrawal is possible at any time.
- Mild deception: participants know the agent "may make mistakes" but not which, and they are not told
  which gate is active; the debrief explains both and offers withdrawal of the data.
- Withdrawal: participants may withdraw their data until the analysis starts; a withdrawn participant is
  replaced by a new one with the same schedule row, as for exclusions.
- Sharing: only anonymised interaction logs and answers are shared (reproducibility package), as stated
  in the consent text.

## 11. Deviations

Any change after this date gets a dated entry below with its reason and is marked post hoc.
Results of post-hoc changes are reported as exploratory.

| Date | Change | Reason |
|---|---|---|
| – | – | – |

## 12. Reproduction

Python 3.11, dependencies in `requirements-agra.txt` (NumPy 1.24.3, pandas 2.0.2, SciPy 1.11.3,
scikit-learn 1.3.2, matplotlib 3.8.1, statsmodels 0.14.1, Streamlit 1.39.0).
Seeds: materials 20261206, schedule 20261207, simulated pilot 20261208. See `agra_cagri/README.md`.
