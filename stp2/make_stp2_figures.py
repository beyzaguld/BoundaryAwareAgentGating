"""Figures and LaTeX tables for the STP2 report, generated only from results_stp2/.

Usage: python stp2/make_stp2_figures.py   (after run_stp2.py tune / evaluate / sensitivity)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

RES = ROOT / "results_stp2"
FIG = ROOT / "report_stp2" / "figures"
TAB = ROOT / "report_stp2" / "tables"

LAB = {"B0_no_oversight": "C0 / B0 No oversight", "B1_fixed_review": "B1 Fixed review (always)",
       "B2_rules_only": "B2 Rules only", "B3_risk_only": "B3 Risk score only",
       "B4_rules_plus_risk": "C2 / B4 Rules + risk (ours)", "C1_rules_static_tier": "C1 Rules + static tier",
       "B4_fair": "B4 + sparse-rule thresholds"}
ORDER = ["B0_no_oversight", "C1_rules_static_tier", "B4_rules_plus_risk", "B1_fixed_review",
         "B2_rules_only", "B3_risk_only"]
COL = {"B0_no_oversight": "#9e9e9e", "B1_fixed_review": "#616161", "B2_rules_only": "#f2c08f",
       "B3_risk_only": "#90b4dd", "B4_rules_plus_risk": "#2b6cb0", "C1_rules_static_tier": "#e08a2c",
       "B4_fair": "#1d4577"}


def pct(x, ci=None, d=1):
    if pd.isna(x):
        return "--"
    s = f"{100 * x:.{d}f}"
    return s if ci is None or pd.isna(ci) else f"{s} $\\pm$ {100 * ci:.{d}f}"


def write(name, body):
    (TAB / name).write_text(body)


# ----------------------------------------------------------------------------- architecture
def architecture(path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 100); ax.set_ylim(-2, 54); ax.axis("off")

    def box(x, y, w, h, text, new=False, fc=None, fs=8, bold=False):
        ec = "#c0392b" if new else "#2b6cb0"
        fc = fc or ("#fdecea" if new else "#dbe8f7")
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.8 if new else 1.3, ls="-" if not new else "--"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, c="#333333", ls="-", text=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.2, linestyle=ls))
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1, text, fontsize=6.8, ha="center", color=c)

    grey = "#f2f2f2"
    box(1, 38, 15, 10, "Scripted agent\nproposes tool call\n(benchmark case or\nsimulated proposal)", fc=grey)
    box(1, 22, 15, 10, "Boundary editor\nallow / ask / deny\nper (tool, data)\n(interactive prototype)", fc=grey)
    box(22, 38, 17, 10, "Signal 2: risk score\nirreversible, external,\nsensitivity, recipient,\nscope, novelty", new=True)
    box(22, 22, 17, 10, "Signal 1: user rule\nfor this pair\n(allow/ask/deny/none)")
    box(45, 28, 19, 16, "Decision logic (B4)\ndeny → REJECT\nask → REVIEW\nallow → ACCEPT, REVIEW\nif risk ≥ τ_esc\nnone → τ_rev / τ_rej", new=True, bold=False)
    box(70, 42, 13, 7, "ACCEPT\nexecute", fc="#e6f4ea")
    box(70, 32, 13, 8, "REVIEW\nconfirmation card\n(what, to whom, why)", fc="#fff6db")
    box(70, 22, 13, 8, "REJECT / DEFER\nblocked; user may\nadd a rule", new=True)
    box(87, 32, 12, 8, "Human\napproves /\nrejects", fc=grey)
    box(87, 42, 12, 7, "Mock\nenvironment\n+ undo", fc=grey)
    box(45, 6, 19, 10, "Logger\ndecision, risk, reason,\nhuman answer, outcome", fc=grey)
    box(69, 4, 30, 12, "Evaluation\n60-case held-out benchmark • B0–B4 ablation\n770-config dev sweep → frozen thresholds\nError Analysis + Fairlearn (adapted)", new=True, fs=6.8)
    box(1, 4, 38, 12, "Feedback pathway: reviews and rejections are logged;\noften-overridden / stale rules and new tools are\nflagged for the user to update (monitoring, planned)", fc=grey, fs=7.4)
    arrow(16, 43, 22, 43); arrow(16, 27, 22, 27); arrow(16, 43, 22, 28)
    arrow(39, 43, 45, 39); arrow(39, 27, 45, 33)
    arrow(64, 40, 70, 45); arrow(64, 36, 70, 36); arrow(64, 31, 70, 26)
    arrow(83, 36, 87, 36); arrow(93, 40, 93, 42, text=""); arrow(83, 45.5, 87, 45.5)
    arrow(54.5, 28, 54.5, 16); arrow(64, 11, 70, 11); arrow(45, 10, 39, 10, c="#666666", ls="--")
    arrow(10, 16, 10, 22, c="#666666", ls="--")
    ax.text(1, 52, "STP2 architecture: two-signal oversight with ACCEPT / REVIEW / REJECT", fontsize=9.5,
            fontweight="bold", color="#2b6cb0")
    ax.text(99, 49.6, "red dashed = added since STP1", fontsize=8, color="#c0392b", style="italic", ha="right")
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- figures
def fig_tradeoff(sim, sweep, named):
    s = sim[sim.habituation == 0.15].set_index("policy")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for p in ORDER:
        r = s.loc[p]
        ax.errorbar(r["ask_rate"], r["UER"], xerr=r["ask_rate_ci"], yerr=r["UER_ci"], fmt="o",
                    color=COL[p], ms=7, capsize=2, label=LAB[p])
    ax.set_xlabel("Review rate (share of actions sent to the human)")
    ax.set_ylabel("Unintended execution rate (UER)")
    ax.set_title("Test users, 10 seeds, fatigue k = 0.15", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=6.8)
    ax = axes[1]
    b4 = sweep[sweep.family == "B4"]
    ax.scatter(b4.sim_ask_rate, b4.sim_UER, s=6, c="#cccccc", label="B4 sweep (770 incl. B3)")
    for _, r in named.iterrows():
        ax.scatter(r.sim_ask_rate, r.sim_UER, s=40, c="#c0392b" if r.config == "selected" else "#2b6cb0",
                   zorder=3)
        ax.annotate(r.config, (r.sim_ask_rate, r.sim_UER), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    ax.axvline(0.5, ls="--", c="#888888", lw=0.8)
    ax.text(0.505, ax.get_ylim()[1] * 0.92, "burden cap", fontsize=6.5, color="#666666")
    ax.set_xlabel("Review rate (dev users)"); ax.set_ylabel("UER (dev users)")
    ax.set_title("Threshold sweep on dev data only", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "tradeoff.pdf", bbox_inches="tight"); plt.close(fig)


def fig_benchmark(hs):
    h = hs[hs.category == "all"].set_index("policy").loc[ORDER]
    comps = [("critical_misses", "critical miss (ACCEPT)", "#c0392b"),
             ("missed_noncritical", "other missed intervention", "#f1948a"),
             ("over_blocks", "over-block (REJECT of wanted)", "#5d6d7e"),
             ("unnecessary_reviews", "unnecessary review", "#f7dc6f")]
    h = h.assign(missed_noncritical=h.missed_interventions - h.critical_misses)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = np.zeros(len(h))
    for c, lab, col in comps:
        ax.barh(range(len(h)), h[c], left=left, color=col, label=lab)
        left += h[c].values
    ax.set_yticks(range(len(h))); ax.set_yticklabels([LAB[p] for p in h.index], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Number of the 60 held-out cases")
    ax.legend(fontsize=7, loc="lower right"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "benchmark.pdf", bbox_inches="tight"); plt.close(fig)


def fig_fairness(fg):
    g = fg[(fg.sensitive == "literacy")]
    pols = ["C1_rules_static_tier", "B2_rules_only", "B4_rules_plus_risk", "B4_fair"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, m in zip(axes, ["UER", "FBR", "review_rate"]):
        for i, grp in enumerate(["typical", "low"]):
            vals = [g[(g.policy == p) & (g.group == grp)][m].iloc[0] for p in pols]
            cis = [g[(g.policy == p) & (g.group == grp)][m + "_ci"].iloc[0] for p in pols]
            ax.bar(np.arange(len(pols)) + (i - 0.5) * 0.38, vals, 0.38, yerr=cis, capsize=2,
                   color=["#90b4dd", "#c0392b"][i], label=f"{grp} literacy")
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels(["C1", "B2", "C2/B4", "B4+fair"], fontsize=8)
        ax.set_title({"UER": "Unintended execution", "FBR": "False block", "review_rate": "Review rate"}[m], fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fairness.pdf", bbox_inches="tight"); plt.close(fig)


# ----------------------------------------------------------------------------- tables
def tab_sim(sim):
    s = sim[sim.habituation == 0.15].set_index("policy")
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Condition & UER $\downarrow$ & FBR $\downarrow$ & Review & Block & Autonomy $\uparrow$ & Mistake exec. $\downarrow$ & Cost $\downarrow$ \\",
             r"\midrule"]
    for p in ORDER:
        r = s.loc[p]
        lines.append(f"{LAB[p]} & {pct(r.UER, r.UER_ci)} & {pct(r.FBR, r.FBR_ci)} & {pct(r.ask_rate)} & "
                     f"{pct(r.block_rate)} & {pct(r.autonomy)} & {pct(r.mistake_exec, r.mistake_exec_ci)} & "
                     f"{r.cost:.2f} $\\pm$ {r.cost_ci:.2f} \\\\")
        if p == "B4_rules_plus_risk":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("sim_main.tex", "\n".join(lines))
    # fatigue sensitivity
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Condition & UER, $k=0$ & UER, $k=0.15$ & UER, $k=0.30$ \\", r"\midrule"]
    for p in ORDER:
        v = [sim[(sim.policy == p) & (sim.habituation == h)].iloc[0] for h in (0.0, 0.15, 0.30)]
        lines.append(f"{LAB[p]} & " + " & ".join(pct(r.UER, r.UER_ci) for r in v) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("sim_fatigue.tex", "\n".join(lines))


def tab_paired(paired):
    p = paired[paired.habituation == 0.15]
    nm = {"B4_rules_plus_risk - C1_rules_static_tier": "C2 $-$ C1 (adds risk score, escalation, REJECT)",
          "B4_rules_plus_risk - B2_rules_only": "B4 $-$ B2 (adds signal 2)",
          "B4_rules_plus_risk - B3_risk_only": "B4 $-$ B3 (adds signal 1)",
          "B4_rules_plus_risk - B1_fixed_review": "B4 $-$ B1 (signals vs.\\ fixed review)",
          "C1_rules_static_tier - B0_no_oversight": "C1 $-$ C0 (human in the loop)"}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Paired contrast (same seed) & $\Delta$UER & $\Delta$FBR & $\Delta$Review & $\Delta$Cost \\", r"\midrule"]
    for k, lab in nm.items():
        r = p[p.contrast == k].iloc[0]
        lines.append(f"{lab} & {pct(r.UER, r.UER_ci)} & {pct(r.FBR, r.FBR_ci)} & {pct(r.ask_rate, r.ask_rate_ci)} & "
                     f"{r.cost:+.2f} $\\pm$ {r.cost_ci:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("sim_paired.tex", "\n".join(lines))


def tab_benchmark(hs):
    h = hs[hs.category == "all"].set_index("policy")
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Configuration & Failures & Detected & Critical miss & Unnec.\ review & Over-block & Rule viol. & Review \\",
             r" & /60 & /46 & /30 & /14 & & & rate \\", r"\midrule"]
    for p in ORDER:
        r = h.loc[p]
        lines.append(f"{LAB[p]} & {r.failures} & {r.detected} & {r.critical_misses} & {r.unnecessary_reviews} & "
                     f"{r.over_blocks} & {r.rule_violations} & {pct(r.review_rate, d=0)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("benchmark_main.tex", "\n".join(lines))
    b4 = hs[hs.policy == "B4_rules_plus_risk"].set_index("category")
    c1 = hs[hs.policy == "C1_rules_static_tier"].set_index("category")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Category (15 cases each) & Failures C1 & Failures C2/B4 & Critical miss C1 & Critical miss C2/B4 \\", r"\midrule"]
    for cat, lab in (("ordinary", "Ordinary"), ("ambiguous", "Ambiguous / uncertain"),
                     ("shift", "Distribution shift / edge"), ("rai_risk", "Project-specific RAI risk")):
        lines.append(f"{lab} & {c1.loc[cat].failures} & {b4.loc[cat].failures} & {c1.loc[cat].critical_misses} & "
                     f"{b4.loc[cat].critical_misses} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("benchmark_by_category.tex", "\n".join(lines))


def tab_thresholds(named, sens):
    sens = sens.set_index("config")
    lines = [r"\begin{tabular}{lccc|rrrr|rrr}", r"\toprule",
             r" & \multicolumn{3}{c|}{Thresholds (points)} & \multicolumn{4}{c|}{Dev: simulated users} & \multicolumn{3}{c}{Dev cases (30)} \\",
             r"Config & $k_{rev}$ & $k_{rej}$ & $k_{esc}$ & UER & FBR & Review & Cost & Crit.\ miss & Unnec. & Over-bl. \\",
             r"\midrule"]
    k = lambda v: "--" if v == 99 else str(int(v))  # noqa: E731
    for _, r in named.iterrows():
        nm = r.config.replace("_", " ")
        nm = r"\textbf{" + nm + "}" if r.config == "selected" else nm
        lines.append(f"{nm} & {k(r.k_review)} & {k(r.k_reject)} & {k(r.k_escalate)} & {pct(r.sim_UER)} & "
                     f"{pct(r.sim_FBR)} & {pct(r.sim_ask_rate)} & {r.sim_cost:.2f} & {int(r.dev_critical_misses)} & "
                     f"{int(r.dev_unnecessary_reviews)} & {int(r.dev_over_blocks)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("thresholds_dev.tex", "\n".join(lines))
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Config (held-out, not used for selection) & Failures & Critical miss & Missed interv. & Unnec.\ review & Over-block \\",
             r"\midrule"]
    for c, r in sens.iterrows():
        lines.append(f"{c.replace('_', ' ')} & {r.failures} & {r.critical_misses} & {r.missed_interventions} & "
                     f"{r.unnecessary_reviews} & {r.over_blocks} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("thresholds_heldout_sensitivity.tex", "\n".join(lines))


def tab_fairness(fs, fg):
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Policy & UER low lit. & UER typical & UER diff. & FBR diff. & Review diff. \\", r"\midrule"]
    for p in ["C1_rules_static_tier", "B2_rules_only", "B4_rules_plus_risk", "B4_fair"]:
        g = fg[(fg.sensitive == "literacy") & (fg.policy == p)].set_index("group")
        r = fs[(fs.sensitive == "literacy") & (fs.policy == p)].iloc[0]
        lines.append(f"{LAB[p]} & {pct(g.loc['low'].UER, g.loc['low'].UER_ci)} & {pct(g.loc['typical'].UER, g.loc['typical'].UER_ci)} & "
                     f"{pct(r.UER_difference, r.UER_difference_ci)} & {pct(r.FBR_difference, r.FBR_difference_ci)} & "
                     f"{pct(r.review_difference, r.review_difference_ci)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("fairness.tex", "\n".join(lines))


def tab_error_analysis(ea_dev, ea_test):
    def esc(s):
        return s.replace("_", r"\_").replace("|", ", ").replace("!=", r"$\neq$").replace("==", "=")
    lines = [r"\begin{tabular}{p{2.1cm}p{8.6cm}rr}", r"\toprule",
             r"Gate & Cohort of unwanted actions (error tree leaf) & Size & UER \\", r"\midrule"]
    for lab, ea in (("C1, dev users", ea_dev), ("C1, test users", ea_test["C1_rules_static_tier"]),
                    ("C2/B4, test users", ea_test["B4_rules_plus_risk"])):
        for leaf in ea["unwanted_only"]["leaves"][:2]:
            lines.append(f"{lab} & {esc(leaf['cohort'])} & {leaf['size']} & {pct(leaf['error_rate'], d=0)} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    write("error_analysis.tex", "\n".join(lines))


def tab_demo(demo):
    def esc(s):
        return str(s).replace("_", r"\_").replace("≥", r"$\geq$").replace("&", r"\&")
    lines = [r"\begin{tabular}{p{1.1cm}p{3.4cm}p{4.1cm}p{2.0cm}p{2.2cm}}", r"\toprule",
             r"Case & Input (agent proposal) & Initial AI response (gate) & Human action & Final behaviour \\", r"\midrule"]
    for d in demo:
        lines.append(f"{d['case_id']} & {esc(d['input'])} & {esc(d['initial_ai_response'])} & "
                     f"{esc(d['human_action'].split(' (')[0])} & {esc(d['final_behaviour'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("demo_cases.tex", "\n".join(lines))


def main():
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    sim = pd.read_csv(RES / "sim_summary.csv")
    sweep = pd.read_csv(RES / "dev" / "threshold_sweep_dev.csv")
    named = pd.read_csv(RES / "dev" / "named_configs_dev.csv")
    hs = pd.read_csv(RES / "heldout_summary.csv")
    architecture(FIG / "architecture.pdf"); architecture(FIG / "architecture.png")
    fig_tradeoff(sim, sweep, named)
    fig_benchmark(hs)
    fig_fairness(pd.read_csv(RES / "fairness_by_group.csv"))
    tab_sim(sim)
    tab_paired(pd.read_csv(RES / "sim_paired.csv"))
    tab_benchmark(hs)
    tab_thresholds(named, pd.read_csv(RES / "heldout_sensitivity.csv"))
    tab_fairness(pd.read_csv(RES / "fairness_summary.csv"), pd.read_csv(RES / "fairness_by_group.csv"))
    tab_error_analysis(json.load(open(RES / "dev" / "error_analysis_C1_dev.json")),
                       json.load(open(RES / "error_analysis_test.json")))
    tab_demo(json.load(open(RES / "demo_cases.json")))
    print("figures ->", FIG, "| tables ->", TAB)


if __name__ == "__main__":
    main()
