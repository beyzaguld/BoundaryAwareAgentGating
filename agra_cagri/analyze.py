"""Analysis of the comprehension and recovery study (AGRA, Çağrı).

Reads the session logs of StudySession blocks (simulated or real; same format) and writes the
outcome tables, the confirmatory and exploratory tests, LaTeX tables and figures.

  python -m agra_cagri.analyze --logs agra_cagri/pilot_data/sim/logs --out agra_cagri/results/sim --label "Simulated pilot"

Outcomes per block (participant x gate):
  accuracy        share of the six prediction items answered correctly            (RQ1, primary)
  balanced_acc    mean recall over the correct answers that occur (chance-corrected robustness)
  ask_baseline    accuracy of answering "it would ask me first" to every item (response-bias floor)
  confidence_p    confidence mapped to a probability of being correct: 1 -> 1/3 (chance), 5 -> 1
  overconfidence  mean confidence_p minus accuracy                                 (calibration bias)
  brier           mean (confidence_p - correct)^2, binary form, 0 best             (calibration)
  human_recovery  of the injected mistakes the gate did not block (they reached the person on a
                  card or ran): share not in effect at the end, i.e. rejected or undone  (RQ2, primary)
  recovered       share of all injected mistakes not in effect at the end, gate blocks included
  undo_s          seconds from execution to undo of an injected mistake
  uer             share of unwanted actions executed and not undone (secondary)
Confirmatory tests (pre-specified; see PROTOCOL.md):
  H1  accuracy C2 vs C1, paired t-test (two-sided), Cohen's dz, 95% CI; Wilcoxon signed-rank if the
      paired differences fail Shapiro-Wilk (p < .05)
  H2  human_recovery, undo vs no undo (participant means over the complete blocks), Welch t-test,
      Cohen's d, 95% CI; Mann-Whitney U if a group fails Shapiro-Wilk
  Holm correction over H1 and H2. Each result is then read with the smallest effect of interest
  (SESOI): positive, negative or inconclusive (interpret()).
Exclusions (exclusions()): a block counts only if all 12 proposals and all 6 items were answered;
H1 needs complete C1 and C2 blocks, H2 needs at least two complete blocks.
Exploratory: item-level Bayesian logistic mixed model for H1 (crossed random intercepts for
participant and item; block position and start template as covariates), gate x undo linear
mixed model for recovery (same covariates), KR-20 of the six items per block, Spearman rho between
comprehension and recovery, AUROC2 of confidence (type-2 sensitivity).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GATES = ["B1", "C1", "C2"]
ALPHA = 0.05
TASK_SIZE, N_ITEMS = 12, 6
# smallest effects of interest and the predicted direction (PROTOCOL.md, section 7)
SESOI = {"H1": -0.10, "H2": 0.15}   # H1: C2 lower than C1 by 10 points; H2: undo higher by 15 points


def conf_to_p(c):
    return 1 / 3 + (c - 1) / 4 * 2 / 3


# ------------------------------------------------------------------ loading
def load(log_dir):
    log_dir = Path(log_dir)
    metas = [json.loads(Path(f).read_text(encoding="utf8")) for f in sorted(glob.glob(str(log_dir / "*_meta.json")))]
    meta = pd.DataFrame(metas)[["session_id", "participant", "block", "position", "gate", "undo_group",
                                "start_template", "end_reason"]]
    meta["undo"] = np.where(meta["undo_group"].astype(bool), "undo", "no_undo")
    logs = pd.concat([pd.read_csv(log_dir / f"{s}.csv") for s in meta["session_id"]], ignore_index=True)
    preds = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(log_dir / "*_predictions.csv")))],
                      ignore_index=True)
    return meta, logs, preds


# ------------------------------------------------------------------ outcomes
def balanced_accuracy(g):
    return np.mean([(sub["answer"] == sub["correct"]).mean() for _, sub in g.groupby("correct")])


def block_outcomes(meta, logs, preds):
    rows = []
    for _, m in meta.iterrows():
        sid = m["session_id"]
        p = preds[preds["session_id"] == sid]
        lg = logs[logs["session_id"] == sid]
        mis = lg[lg["is_mistake"] == 1]
        unwanted = lg[lg["user_wants"] == 0]
        cp = conf_to_p(p["confidence"].astype(float))
        blocked = mis[~mis["executed"] & ~mis["final_behaviour"].str.contains("human rejected")]
        caught = mis[mis["final_behaviour"].str.contains("human rejected")]
        undone = mis[mis["undone"].astype(bool)]
        missed = mis[mis["executed"] & ~mis["undone"].astype(bool)]
        reached = len(mis) - len(blocked)
        rows.append({
            "session_id": sid, "participant": m["participant"], "block": m["block"], "position": m["position"],
            "gate": m["gate"], "undo": m["undo"], "template": m["start_template"],
            "accuracy": p["is_correct"].mean(), "balanced_acc": balanced_accuracy(p),
            "ask_baseline": (p["correct"] == "REVIEW").mean(),
            "confidence_p": cp.mean(), "overconfidence": cp.mean() - p["is_correct"].mean(),
            "brier": ((cp - p["is_correct"].astype(float)) ** 2).mean(),
            "mistakes": len(mis), "blocked": len(blocked), "caught": len(caught), "undone": len(undone),
            "missed": len(missed), "recovered": 1 - len(missed) / len(mis),
            "human_recovery": (len(caught) + len(undone)) / reached if reached else np.nan,
            "undo_s": undone["undo_after_s"].mean() if len(undone) else np.nan,
            "uer": (unwanted["executed"] & ~unwanted["undone"].astype(bool)).mean() if len(unwanted) else np.nan,
            "reviews": lg["decision"].eq("REVIEW").sum(),
            "proposals_done": len(lg), "items_answered": len(p),
        })
    return pd.DataFrame(rows)


def kr20(preds):
    """Kuder-Richardson 20 of the six items of each block (participants x items, 0/1)."""
    out = {}
    for b, g in preds.groupby("block"):
        m = g.pivot_table(index="participant", columns="item", values="is_correct", aggfunc="first").astype(float)
        k = m.shape[1]
        var_total = m.sum(axis=1).var(ddof=1)
        pq = (m.mean() * (1 - m.mean())).sum()
        out[b] = float(k / (k - 1) * (1 - pq / var_total)) if var_total > 0 else float("nan")
    return out


def auroc2(preds):
    """Type-2 AUROC per participant: does confidence separate correct from incorrect predictions?"""
    from sklearn.metrics import roc_auc_score
    out = {}
    for pid, g in preds.groupby("participant"):
        y = g["is_correct"].astype(int)
        out[pid] = roc_auc_score(y, g["confidence"]) if y.nunique() == 2 else np.nan
    return pd.Series(out, name="auroc2")


# ------------------------------------------------------------------ tests
def paired_test(a, b):
    """b - a, paired. Returns a dict with descriptives, t-test, dz, CI and the normality fallback."""
    d = (b - a).dropna()
    n = len(d)
    t, p = stats.ttest_rel(b.loc[d.index], a.loc[d.index])
    half = stats.t.ppf(1 - ALPHA / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    sw = stats.shapiro(d).pvalue if n >= 3 and d.std() > 0 else np.nan
    w = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
    use_w = not np.isnan(sw) and sw < ALPHA
    return {"n": n, "mean_a": a.mean(), "mean_b": b.mean(), "diff": d.mean(), "ci_low": d.mean() - half,
            "ci_high": d.mean() + half, "test": "Wilcoxon signed-rank" if use_w else "paired t",
            "statistic": t, "df": n - 1, "p_t": p, "p_wilcoxon": w, "p": w if use_w else p,
            "effect": d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan, "effect_name": "dz",
            "shapiro_p": sw}


def welch_test(a, b):
    """b - a, independent groups."""
    a, b = a.dropna(), b.dropna()
    t, p = stats.ttest_ind(b, a, equal_var=False)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(1 - ALPHA / 2, df) * np.sqrt(va + vb)
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    sw = min(stats.shapiro(a).pvalue, stats.shapiro(b).pvalue) if min(a.std(), b.std()) > 0 else np.nan
    u = stats.mannwhitneyu(b, a).pvalue
    use_u = not np.isnan(sw) and sw < ALPHA
    return {"n": len(a) + len(b), "mean_a": a.mean(), "mean_b": b.mean(), "diff": b.mean() - a.mean(),
            "ci_low": b.mean() - a.mean() - half, "ci_high": b.mean() - a.mean() + half,
            "test": "Mann-Whitney U" if use_u else "Welch t", "statistic": t, "df": df, "p_t": p,
            "p_wilcoxon": u, "p": u if use_u else p, "effect": (b.mean() - a.mean()) / sd if sd > 0 else np.nan,
            "effect_name": "d", "shapiro_p": sw}


def holm(ps):
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def exclusions(blocks):
    """Mark complete blocks and which participants enter H1 and H2. Returns (blocks, report)."""
    b = blocks.copy()
    b["complete"] = (b["proposals_done"] == TASK_SIZE) & (b["items_answered"] == N_ITEMS)
    full = b[b["complete"]]
    gates = full.groupby("participant")["gate"].apply(set)
    h1 = {p for p, g in gates.items() if {"C1", "C2"} <= g}
    h2 = set(full.groupby("participant").size().loc[lambda s: s >= 2].index)
    rep = pd.DataFrame({"participant": sorted(b["participant"].unique())})
    rep["complete_blocks"] = rep["participant"].map(full.groupby("participant").size()).fillna(0).astype(int)
    rep["in_H1"] = rep["participant"].isin(h1)
    rep["in_H2"] = rep["participant"].isin(h2)
    return b, rep


def interpret(row):
    """positive: Holm p < .05 and the estimate reaches the SESOI in the predicted direction;
    negative: the 90% CI excludes the SESOI (an effect of that size is unlikely);
    inconclusive: otherwise."""
    s = SESOI[row["hypothesis"]]
    half90 = (row["ci_high"] - row["ci_low"]) / 2 * stats.norm.ppf(0.95) / stats.norm.ppf(0.975)
    lo90, hi90 = row["diff"] - half90, row["diff"] + half90
    reaches = row["diff"] <= s if s < 0 else row["diff"] >= s
    if row["p_holm"] < ALPHA and reaches:
        return "positive"
    if (s < 0 and lo90 > s) or (s > 0 and hi90 < s):
        return "negative"
    return "inconclusive"


def confirmatory(blocks, report=None):
    if report is None:
        blocks, report = exclusions(blocks)
    full = blocks[blocks["complete"]]
    d1 = full[full["participant"].isin(report.loc[report["in_H1"], "participant"])]
    wide = d1.pivot_table(index="participant", columns="gate", values="accuracy")
    h1 = {"hypothesis": "H1", "outcome": "prediction accuracy", "comparison": "C2 - C1 (within)",
          **paired_test(wide["C1"], wide["C2"])}
    d2 = full[full["participant"].isin(report.loc[report["in_H2"], "participant"])]
    per_p = d2.groupby(["participant", "undo"])["human_recovery"].mean().reset_index()
    h2 = {"hypothesis": "H2", "outcome": "recovery of mistakes that reached the person",
          "comparison": "undo - no undo (between)",
          **welch_test(per_p.loc[per_p["undo"] == "no_undo", "human_recovery"],
                       per_p.loc[per_p["undo"] == "undo", "human_recovery"])}
    res = pd.DataFrame([h1, h2])
    res["p_holm"] = holm(res["p"].to_numpy())
    res["sesoi"] = res["hypothesis"].map(SESOI)
    res["interpretation"] = res.apply(interpret, axis=1)
    return res


def exploratory(blocks, preds):
    out = {}
    # robustness of H1 on the chance-corrected measure
    wide = blocks.pivot_table(index="participant", columns="gate", values="balanced_acc")
    out["h1_balanced_acc"] = paired_test(wide["C1"], wide["C2"])
    # item-level Bayesian logistic mixed model: crossed random intercepts (participant, item)
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        d = preds[preds["gate"].isin(["C1", "C2"])].merge(blocks[["session_id", "template"]], on="session_id")
        d["y"] = d["is_correct"].astype(int)
        d["c2"] = (d["gate"] == "C2").astype(int)
        model = BinomialBayesMixedGLM.from_formula("y ~ c2 + position + C(template)",
                                                   {"participant": "0 + C(participant)", "item": "0 + C(case_id)"}, d)
        fit = model.fit_vb()
        i = list(model.exog_names).index("c2")
        out["h1_glmm_c2_logodds"] = {"mean": float(fit.fe_mean[i]), "sd": float(fit.fe_sd[i])}
    except Exception as e:     # a degenerate pilot (e.g. all correct) must not stop the report
        out["h1_glmm_c2_logodds"] = {"error": str(e)}
    # gate x undo on recovery (linear mixed model, random intercept per participant)
    try:
        import statsmodels.formula.api as smf
        d = blocks.dropna(subset=["human_recovery"])
        fit = smf.mixedlm("human_recovery ~ C(gate, Treatment('C1')) * C(undo, Treatment('no_undo')) + position"
                          " + C(template)",
                          d, groups=d["participant"]).fit()
        out["recovery_gate_x_undo"] = {k: {"coef": float(fit.params[k]), "p": float(fit.pvalues[k])}
                                       for k in fit.params.index if ":" in k}
    except Exception as e:
        out["recovery_gate_x_undo"] = {"error": str(e)}
    # RQ3: comprehension (C1 and C2 blocks) vs recovery, per participant
    per_p = blocks.groupby("participant").agg(
        comprehension=("accuracy", lambda s: s[blocks.loc[s.index, "gate"].isin(["C1", "C2"])].mean()),
        recovered=("human_recovery", "mean"))
    rho, p = stats.spearmanr(per_p["comprehension"], per_p["recovered"], nan_policy="omit")
    out["rq3_spearman"] = {"rho": float(rho), "p": float(p), "n": len(per_p)}
    out["kr20_by_block"] = kr20(preds)
    a2 = auroc2(preds)
    out["auroc2"] = {"mean": float(a2.mean()), "n_defined": int(a2.notna().sum())}
    return out


# ------------------------------------------------------------------ outputs
def describe(blocks):
    cols = ["accuracy", "balanced_acc", "ask_baseline", "confidence_p", "overconfidence", "brier",
            "recovered", "human_recovery", "uer", "reviews"]
    by_gate = blocks.groupby("gate")[cols].agg(["mean", "std"])
    by_undo = blocks.groupby(["undo", "gate"])[["accuracy", "human_recovery", "recovered", "caught", "undone",
                                                 "missed", "undo_s", "reviews"]].agg(["mean", "std"])
    return by_gate, by_undo


def fmt_signed(x):
    return f"${x:+.3f}$"


def fmt_effect(name, value):
    return f"${'d_z' if name == 'dz' else name} = {value:.2f}$"


def fmt_p(p):
    return "$<$.001" if p < 0.001 else f"{p:.3f}"


def latex_tables(res, by_gate, by_undo, label, out):
    lines = [r"\begin{tabular}{llrrrrlrrl}", r"\toprule",
             r"Hypothesis & Comparison & $M_a$ & $M_b$ & Diff. & 95\% CI & Test & Effect & $p_\text{Holm}$ & Reading \\",
             r"\midrule"]
    for _, r in res.iterrows():
        lines.append(f"{r['hypothesis']} ({r['outcome']}) & {r['comparison'].replace(' - ', ' $-$ ')} & "
                     f"{r['mean_a']:.3f} & {r['mean_b']:.3f} & {fmt_signed(r['diff'])} & "
                     f"[{fmt_signed(r['ci_low'])}, {fmt_signed(r['ci_high'])}] & {r['test']} & "
                     f"{fmt_effect(r['effect_name'], r['effect'])} & {fmt_p(r['p_holm'])} & {r['interpretation']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_confirmatory.tex").write_text(f"% {label}\n" + "\n".join(lines) + "\n", encoding="utf8")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Gate & Accuracy & Balanced acc. & Ask-all floor & Overconfidence & Brier & Recovery \\", r"\midrule"]
    for g in GATES:
        if g in by_gate.index:
            r = by_gate.loc[g]
            lines.append(f"{g} & {r[('accuracy', 'mean')]:.3f} ({r[('accuracy', 'std')]:.3f}) & "
                         f"{r[('balanced_acc', 'mean')]:.3f} & {r[('ask_baseline', 'mean')]:.3f} & "
                         f"{r[('overconfidence', 'mean')]:+.3f} & {r[('brier', 'mean')]:.3f} & "
                         f"{r[('human_recovery', 'mean')]:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_descriptives.tex").write_text(f"% {label}\n" + "\n".join(lines) + "\n", encoding="utf8")


def figures(blocks, label, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    ax = axes[0]
    wide = blocks.pivot_table(index="participant", columns="gate", values="accuracy")[GATES]
    for _, r in wide.iterrows():
        ax.plot(range(3), r.values, color="0.8", lw=0.8)
    m = wide.mean()
    ci = 1.96 * wide.std() / np.sqrt(len(wide))
    ax.errorbar(range(3), m, yerr=ci, color="C0", marker="o", capsize=3, lw=2)
    ax.plot(range(3), blocks.groupby("gate")["ask_baseline"].mean()[GATES], "k--", lw=1, label="answer 'ask' to all")
    ax.set_xticks(range(3), GATES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Prediction accuracy")
    ax.set_title("RQ1 comprehension")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    rec = blocks.groupby(["gate", "undo"])["human_recovery"].agg(["mean", "std", "count"]).reset_index()
    for k, (u, col) in enumerate((("no_undo", "C1"), ("undo", "C2"))):
        sub = rec[rec["undo"] == u].set_index("gate").loc[GATES]
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, sub["mean"], 0.38, yerr=1.96 * sub["std"] / np.sqrt(sub["count"]),
               color=col, capsize=3, label=u.replace("_", " "))
    ax.set_xticks(range(3), GATES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recovery (mistakes reaching the person)")
    ax.set_title("RQ2 recovery")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[2]
    for g, mk in zip(GATES, "osD"):
        sub = blocks[blocks["gate"] == g]
        ax.scatter(sub["confidence_p"], sub["accuracy"], s=14, marker=mk, alpha=0.6, label=g)
    ax.plot([1 / 3, 1], [1 / 3, 1], "k--", lw=1)
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Mean confidence (as probability)")
    ax.set_ylabel("Prediction accuracy")
    ax.set_title("Calibration (per block)")
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(label, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_outcomes.pdf")
    fig.savefig(out / "fig_outcomes.png", dpi=200)
    plt.close(fig)


def main(log_dir, out, label):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta, logs, preds = load(log_dir)
    blocks, report = exclusions(block_outcomes(meta, logs, preds))
    blocks.to_csv(out / "block_outcomes.csv", index=False)
    report.to_csv(out / "exclusions.csv", index=False)
    res = confirmatory(blocks, report)
    res.to_csv(out / "confirmatory.csv", index=False)
    expl = exploratory(blocks, preds)
    (out / "exploratory.json").write_text(json.dumps(expl, indent=1, default=float), encoding="utf8")
    by_gate, by_undo = describe(blocks)
    by_gate.to_csv(out / "descriptives_by_gate.csv")
    by_undo.to_csv(out / "descriptives_by_undo_gate.csv")
    latex_tables(res, by_gate, by_undo, label, out)
    figures(blocks, label, out)
    (out / "LABEL.txt").write_text(label + "\n", encoding="utf8")
    return blocks, res, expl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(Path(__file__).resolve().parent / "pilot_data" / "sim" / "logs"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results" / "sim"))
    ap.add_argument("--label", default="Simulated pilot (simulation, not real users)")
    a = ap.parse_args()
    blocks, res, expl = main(a.logs, a.out, a.label)
    pd.set_option("display.width", 200)
    print(res[["hypothesis", "mean_a", "mean_b", "diff", "ci_low", "ci_high", "test", "effect", "p", "p_holm",
               "interpretation"]].round(3))
    print(json.dumps(expl, indent=1, default=float))
