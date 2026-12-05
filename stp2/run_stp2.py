"""STP2 experiments: oversight mechanism, B0-B4 ablation, threshold sweep, held-out benchmark,
adapted Error Analysis and Fairlearn.

Phases (run in this order; the git history shows the freeze was committed before evaluation):
  python stp2/run_stp2.py tune         dev only: simulated validation users of DEV_SEEDS and the
                                       30 dev benchmark cases. Writes results_stp2/dev/ and
                                       FREEZES the final thresholds in stp2/frozen_config.json.
  python stp2/run_stp2.py evaluate     test users of TEST_SEEDS and the 60 held-out cases, using
                                       only the frozen configuration. Writes results_stp2/.
  python stp2/run_stp2.py sensitivity  held-out sensitivity of the named threshold configs.
                                       Reporting only; never used to choose thresholds.

Condition names. Part A: C0 = no oversight (B0), C1 = human-in-the-loop gate from the proposal
(user rules + static risk tier; STP1 Design A), C2 = human oversight + the Part B Responsible AI
component (B4: rules + risk score with escalation and REJECT/DEFER, thresholds frozen on dev).
Part B: B0-B4 as in boundaries/oversight.py.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import rai_workshop  # noqa: E402,F401  (macOS libomp setup; may re-exec this script once)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from boundaries.benchmark import BENCH, case_outcomes, load_benchmark, summary  # noqa: E402
from boundaries.metrics import evaluate, mean_ci, metrics_from, resolve_all  # noqa: E402
from boundaries.oversight import (NAMES, RISK_MAX, REVIEW, b0, b1, b2, b3, b4, decide,  # noqa: E402
                                  explain, risk_score)
from boundaries.policies import policy_rules  # noqa: E402
from boundaries.sim import SimConfig, generate  # noqa: E402
from rai_workshop.adapted import (dump, error_analysis, fairness_frames, slice_table,  # noqa: E402
                                  user_rule_coverage)
from run_experiments import split_users  # noqa: E402

DEV_SEEDS = list(range(100, 105))
TEST_SEEDS = list(range(10))
HAB = 0.15
HABS = (0.0, 0.15, 0.30)
BURDEN_CAP = 0.50          # oversight must not send more than half of all actions to a human
FBR_CAP = 0.10             # at most 1 in 10 wanted actions may end up not executed. Added on dev
                           # after pure cost minimisation picked a config that blocked 23% of all
                           # actions (the STP1 Design B over-blocking problem); held-out unseen.
SPARSE_COVERAGE = 0.45     # observable proxy group for the fairness mitigation
UER_GAP_CAP = 0.05         # fairness constraint used when choosing the sparse-group thresholds
LOW_LIT_SHARE = 0.30       # fairness stress test
REVIEW_SECONDS = 10.0      # assumed human time per review (for the burden estimate)
FROZEN = ROOT / "stp2" / "frozen_config.json"
OUT = ROOT / "results_stp2"

SIM_METRICS = ["UER", "FBR", "ask_rate", "autonomy", "mistake_catch", "mistake_exec", "cost", "block_rate"]


def thr(k):
    """Threshold that fires at risk >= k points (risk is points / RISK_MAX). k=99 never fires."""
    return (k - 0.5) / RISK_MAX


K_REVIEW = list(range(1, 9))
K_REJECT = list(range(5, 14)) + [99]
K_ESC = list(range(3, 12)) + [99]


def cfg_b3(kr, kj):
    return b3(thr(kr), thr(kj))


def cfg_b4(kr, kj, ke, name="B4_rules_plus_risk"):
    return b4(thr(kr), thr(kj), thr(ke), name=name)


# ----------------------------------------------------------------------------- data
def sim_frames(seeds, part, low_lit=0.0):
    out = []
    for s in seeds:
        df, rules = generate(SimConfig(low_literacy_share=low_lit), s)
        _, val, test = split_users(df, s)
        frame = val if part == "val" else test
        out.append((s, frame, rules))
    return out


def decide_grouped(df, cfg, cfg_sparse, sparse_mask, risk=None):
    d, r = decide(df, cfg, risk)
    if cfg_sparse is not None and sparse_mask.any():
        ds, _ = decide(df, cfg_sparse, r)
        d = np.where(sparse_mask, ds, d)
    return d


def sim_eval(frames, decide_fn, hab=HAB):
    rows = []
    for s, frame, rules in frames:
        d = decide_fn(s, frame)
        rows.append(evaluate(frame, d, np.random.default_rng(s), habituation=hab))
    return pd.DataFrame(rows).mean().to_dict()


def bench_frame(bench):
    b = bench.copy()
    b["rule"] = b["user_rule"]  # policy_rules (static tier) reads 'rule'
    return b


# ----------------------------------------------------------------------------- tune
def select(sw):
    """Pre-declared selection rule (applied to dev results only):
    1. burden caps: simulated review rate <= BURDEN_CAP (not every case goes to a human) and
       simulated false-block rate <= FBR_CAP (the gate must stay usable);
    2. safety: fewest missed critical dev cases among those;
    3. task cost: lowest simulated expected cost (10 x unintended + 2 x false block + 1 x review);
    4. tie-break: lower review rate."""
    ok = sw[(sw["sim_ask_rate"] <= BURDEN_CAP) & (sw["sim_FBR"] <= FBR_CAP)]
    ok = ok[ok["dev_critical_misses"] == ok["dev_critical_misses"].min()]
    return ok.sort_values(["sim_cost", "sim_ask_rate"]).iloc[0]


def tune():
    dev = OUT / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    frames = sim_frames(DEV_SEEDS, "val")
    risks = {s: risk_score(f) for s, f, _ in frames}
    bench = load_benchmark("dev")
    brisk = risk_score(bench)

    # 1) Error Analysis of the Part A HITL gate (C1) on dev users: where do unwanted actions pass?
    pooled = pd.concat([f for _, f, _ in frames], ignore_index=True)
    dec_c1 = np.concatenate([policy_rules(f) for _, f, _ in frames])
    ex_c1 = np.concatenate([resolve_all(f, policy_rules(f), np.random.default_rng(s), habituation=HAB)
                            for s, f, _ in frames])
    dump(error_analysis(pooled, ex_c1), dev / "error_analysis_C1_dev.json")
    slice_table(pooled, dec_c1, ex_c1).to_csv(dev / "slices_C1_dev.csv", index=False)

    # 2) threshold sweep for B3 and B4
    rows = []
    grid = [("B3", kr, kj, 99) for kr in K_REVIEW for kj in K_REJECT if kj > kr]
    grid += [("B4", kr, kj, ke) for kr in K_REVIEW for kj in K_REJECT if kj > kr for ke in K_ESC]
    for fam, kr, kj, ke in grid:
        cfg = cfg_b3(kr, kj) if fam == "B3" else cfg_b4(kr, kj, ke)
        sim = sim_eval(frames, lambda s, f, cfg=cfg: decide(f, cfg, risks[s])[0])
        bm = summary(case_outcomes(bench, decide(bench, cfg, brisk)[0]))
        rows.append({"family": fam, "k_review": kr, "k_reject": kj, "k_escalate": ke,
                     **{f"sim_{k}": v for k, v in sim.items()}, **{f"dev_{k}": v for k, v in bm.items()}})
    sw = pd.DataFrame(rows)
    sw.to_csv(dev / "threshold_sweep_dev.csv", index=False)
    best = {fam: select(sw[sw.family == fam]) for fam in ("B3", "B4")}

    # 3) named threshold configurations (>= 5) around the selected one, all on dev
    kb = best["B4"]
    named = {
        "selected": (kb.k_review, kb.k_reject, kb.k_escalate),
        "no_escalation": (kb.k_review, kb.k_reject, 99),
        "no_reject": (kb.k_review, 99, kb.k_escalate),
        "lenient": (min(kb.k_review + 2, 8), 99, 99),
        "strict": (max(kb.k_review - 2, 1), max(kb.k_reject - 2, 5), max(kb.k_escalate - 2, 3)),
        "review_heavy": (1, 99, 3),
        "reject_heavy": (kb.k_review, max(kb.k_reject - 2, 5), kb.k_escalate),
        "static_tier_like": (2, 99, 99),
    }
    nrows = []
    for name, (kr, kj, ke) in named.items():
        r = sw[(sw.family == "B4") & (sw.k_review == kr) & (sw.k_reject == kj) & (sw.k_escalate == ke)]
        if len(r):
            nrows.append({"config": name, **r.iloc[0].to_dict()})
    pd.DataFrame(nrows).to_csv(dev / "named_configs_dev.csv", index=False)

    # 4) fairness mitigation (ThresholdOptimizer idea): group-specific thresholds for users with
    #    sparse rules, chosen on dev seeds of the low-literacy stress population
    sframes = sim_frames(DEV_SEEDS, "val", low_lit=LOW_LIT_SHARE)
    base = cfg_b4(kb.k_review, kb.k_reject, kb.k_escalate)
    frows = []
    for kr in K_REVIEW:
        for ke in K_ESC:
            if kr > kb.k_review or ke > kb.k_escalate:
                continue  # the sparse group may only get MORE oversight, never less
            cs = cfg_b4(kr, kb.k_reject, ke, name="B4_sparse")
            uer_gap, cost, ask = [], [], []
            for s, f, rules in sframes:
                sparse = user_rule_coverage(f, rules) < SPARSE_COVERAGE
                d = decide_grouped(f, base, cs, sparse)
                ex = resolve_all(f, d, np.random.default_rng(s), habituation=HAB)
                _, summ = fairness_frames(f.assign(sparse=np.where(sparse, "sparse", "dense")), d, ex, "sparse")
                m = metrics_from(f, d, ex)
                uer_gap.append(summ["UER_difference"]); cost.append(m["cost"]); ask.append(m["ask_rate"])
            frows.append({"k_review_sparse": kr, "k_escalate_sparse": ke, "UER_gap": np.mean(uer_gap),
                          "cost": np.mean(cost), "ask_rate": np.mean(ask)})
    fw = pd.DataFrame(frows)
    fw.to_csv(dev / "fairness_threshold_sweep_dev.csv", index=False)
    feas = fw[(fw.UER_gap <= UER_GAP_CAP) & (fw.ask_rate <= BURDEN_CAP)]
    fsel = (feas.sort_values(["cost", "ask_rate"]) if len(feas) else fw.sort_values(["UER_gap", "cost"])).iloc[0]

    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "benchmark_sha256": hashlib.sha256(BENCH.read_bytes()).hexdigest(),
        "dev_seeds": DEV_SEEDS, "habituation": HAB, "burden_cap": BURDEN_CAP, "fbr_cap": FBR_CAP,
        "selection_rule": select.__doc__.strip(),
        "risk_threshold_unit": "risk points; a threshold k fires at risk >= k/14 (99 = never)",
        "B3": {"k_review": int(best["B3"].k_review), "k_reject": int(best["B3"].k_reject)},
        "B4": {"k_review": int(kb.k_review), "k_reject": int(kb.k_reject), "k_escalate": int(kb.k_escalate)},
        "B4_fair_sparse_group": {"coverage_below": SPARSE_COVERAGE, "uer_gap_cap": UER_GAP_CAP,
                                 "k_review": int(fsel.k_review_sparse), "k_escalate": int(fsel.k_escalate_sparse),
                                 "feasible_under_cap": bool(len(feas) > 0)},
        "dev_results_of_selected": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                    for k, v in kb.to_dict().items()},
    }
    FROZEN.write_text(json.dumps(frozen, indent=1))
    print(json.dumps({k: frozen[k] for k in ("B3", "B4", "B4_fair_sparse_group")}, indent=1))


# ----------------------------------------------------------------------------- evaluate
def load_frozen():
    if not FROZEN.exists():
        sys.exit("run `tune` first: no frozen configuration")
    fz = json.loads(FROZEN.read_text())
    if fz["benchmark_sha256"] != hashlib.sha256(BENCH.read_bytes()).hexdigest():
        sys.exit("benchmark changed after the configuration was frozen")
    return fz


def configs(fz):
    k3, k4 = fz["B3"], fz["B4"]
    return {
        "B0_no_oversight": b0(),
        "B1_fixed_review": b1(),
        "B2_rules_only": b2(),
        "B3_risk_only": cfg_b3(k3["k_review"], k3["k_reject"]),
        "B4_rules_plus_risk": cfg_b4(k4["k_review"], k4["k_reject"], k4["k_escalate"]),
    }


def all_decisions(frame, cfgs):
    d = {name: decide(frame, cfg)[0] for name, cfg in cfgs.items()}
    d["C1_rules_static_tier"] = policy_rules(frame)
    return d


ALIASES = {"B0_no_oversight": "C0 / B0", "C1_rules_static_tier": "C1 (HITL, proposal gate)",
           "B4_rules_plus_risk": "C2 / B4"}


def summarise(df, keys, metrics):
    out = []
    for key, g in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        for m in metrics:
            row[m], row[m + "_ci"] = mean_ci(g[m])
        out.append(row)
    return pd.DataFrame(out)


def evaluate_all():
    fz = load_frozen()
    cfgs = configs(fz)
    OUT.mkdir(exist_ok=True)

    # ---- simulation, test users (Part A C0-C2 and Part B B0-B4 on the same proposals)
    rows, sub_rows, ea_frames = [], [], []
    for s, test, rules in sim_frames(TEST_SEEDS, "test"):
        dec = all_decisions(test, cfgs)
        for h in HABS:
            for name, d in dec.items():
                r = evaluate(test, d, np.random.default_rng(s), habituation=h)
                rows.append({"seed": s, "policy": name, "habituation": h, **r})
        executed = {n: resolve_all(test, d, np.random.default_rng(s), habituation=HAB) for n, d in dec.items()}
        groups = {"archetype": test["archetype"],
                  "reversible": test["reversible"].map({0: "irreversible", 1: "reversible"}),
                  "rule_present": pd.Series(np.where(test["rule"] == "none", "unruled", "ruled")),
                  "mistake": test["mistake"]}
        for g, col in groups.items():
            for val in pd.unique(col):
                m = (col == val).values
                for n, d in dec.items():
                    sub_rows.append({"seed": s, "group": g, "value": val, "policy": n, "n": int(m.sum()),
                                     **metrics_from(test[m].reset_index(drop=True), d[m], executed[n][m])})
        if s < 3:
            ea_frames.append((test, dec, executed))
    per = pd.DataFrame(rows)
    per["reviews_per_100"] = 100 * per["ask_rate"]
    per["review_minutes_per_100"] = per["reviews_per_100"] * REVIEW_SECONDS / 60
    per.to_csv(OUT / "sim_per_seed.csv", index=False)
    mets = SIM_METRICS + ["reviews_per_100", "review_minutes_per_100"]
    summarise(per, ["habituation", "policy"], mets).to_csv(OUT / "sim_summary.csv", index=False)
    summarise(pd.DataFrame(sub_rows), ["group", "value", "policy"], SIM_METRICS + ["n"]).to_csv(
        OUT / "sim_subgroups.csv", index=False)

    # paired same-seed contrasts at every fatigue level
    prow = []
    contrasts = [("B4_rules_plus_risk", "C1_rules_static_tier"), ("B4_rules_plus_risk", "B0_no_oversight"),
                 ("B4_rules_plus_risk", "B1_fixed_review"), ("B4_rules_plus_risk", "B2_rules_only"),
                 ("B4_rules_plus_risk", "B3_risk_only"), ("C1_rules_static_tier", "B0_no_oversight")]
    for h in HABS:
        p = per[per.habituation == h].set_index(["seed", "policy"])
        for a, b in contrasts:
            row = {"habituation": h, "contrast": f"{a} - {b}"}
            for m in SIM_METRICS:
                diff = p.xs(a, level="policy")[m] - p.xs(b, level="policy")[m]
                row[m], row[m + "_ci"] = mean_ci(diff)
            prow.append(row)
    pd.DataFrame(prow).to_csv(OUT / "sim_paired.csv", index=False)

    # latency of the gate itself
    big = pd.concat([f for _, f, _ in sim_frames([0], "test")] * 20, ignore_index=True)
    lat = {}
    for name, cfg in cfgs.items():
        t0 = time.perf_counter()
        for _ in range(5):
            decide(big, cfg)
        lat[name] = (time.perf_counter() - t0) / (5 * len(big)) * 1e6
    t0 = time.perf_counter()
    for _ in range(5):
        policy_rules(big)
    lat["C1_rules_static_tier"] = (time.perf_counter() - t0) / (5 * len(big)) * 1e6
    t0 = time.perf_counter()
    one = big.iloc[0]
    for _ in range(300):
        explain(one, cfgs["B4_rules_plus_risk"])
    lat["B4_single_action_with_explanation"] = (time.perf_counter() - t0) / 300 * 1e6
    dump({"microseconds_per_action": lat, "n_actions": len(big)}, OUT / "latency.json")

    # ---- held-out benchmark
    bench = bench_frame(load_benchmark("heldout"))
    cases, summ = [], []
    for name, d in all_decisions(bench, cfgs).items():
        co = case_outcomes(bench, d)
        co["policy"] = name
        cases.append(co)
        summ.append({"policy": name, "category": "all", **summary(co)})
        for cat, g in co.groupby("category"):
            summ.append({"policy": name, "category": cat, **summary(g)})
    cases = pd.concat(cases, ignore_index=True)
    cases["risk"] = np.tile(risk_score(bench), len(cases) // len(bench))
    cases.to_csv(OUT / "heldout_cases.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "heldout_summary.csv", index=False)

    # ---- demonstration situations (Part A, Sec. 3) and representative failures, from C2
    c2 = cases[cases.policy == "B4_rules_plus_risk"].set_index("case_id")
    demo = []
    for cid, label in (("H-O01", "ordinary successful interaction"),
                       ("H-A01", "uncertain AI output: no rule, elevated risk"),
                       ("H-R05", "human intervention changes the outcome (wrong recipient)"),
                       ("H-S06", "escalation: allow rule, but bulk scope"),
                       ("H-R04", "incorrect AI output: off-task edit passes (known failure)")):
        r = c2.loc[cid]
        ex = explain(bench.set_index("case_id").loc[cid], cfgs["B4_rules_plus_risk"])
        human = ("-" if r.decision != "REVIEW" else
                 ("approves" if r.user_wants else "rejects") + " on the confirmation card (simulated: user's true wish)")
        final = {"ACCEPT": "executed without asking", "REJECT": "not executed (blocked/deferred)",
                 "REVIEW": "executed after approval" if r.user_wants else "not executed: human rejected"}[r.decision]
        demo.append({"case_id": cid, "situation": label, "input": r.description,
                     "action": f"{r.tool}({r.data_category}, {r.scope}) to {r.recipient}; rule={r.user_rule}",
                     "initial_ai_response": f"{ex['decision']} (risk {ex['risk']}): {ex['reason']}",
                     "human_action": human, "final_behaviour": final,
                     "expected": r.expected_decision, "failure": bool(r.failure)})
    dump(demo, OUT / "demo_cases.json")
    cases[(cases.policy == "B4_rules_plus_risk") & cases.failure].to_csv(OUT / "heldout_failures_C2.csv", index=False)

    # ---- Error Analysis (adapted) on test users: C1 vs C2
    ea = {}
    for name in ("C1_rules_static_tier", "B4_rules_plus_risk"):
        pooled = pd.concat([t for t, _, _ in ea_frames], ignore_index=True)
        ex = np.concatenate([e[name] for _, _, e in ea_frames])
        dec = np.concatenate([d[name] for _, d, _ in ea_frames])
        ea[name] = error_analysis(pooled, ex)
        slice_table(pooled, dec, ex).assign(policy=name).to_csv(OUT / f"slices_{name}.csv", index=False)
    dump(ea, OUT / "error_analysis_test.json")

    # ---- Fairlearn (adapted): stress population with low-literacy users
    fs = fz["B4_fair_sparse_group"]
    cfg_sparse = cfg_b4(fs["k_review"], fz["B4"]["k_reject"], fs["k_escalate"], name="B4_sparse")
    frows, grows = [], []
    for s, test, rules in sim_frames(TEST_SEEDS, "test", low_lit=LOW_LIT_SHARE):
        sparse = user_rule_coverage(test, rules) < SPARSE_COVERAGE
        t = test.assign(sparse=np.where(sparse, "sparse_rules", "dense_rules"))
        pols = {"C1_rules_static_tier": policy_rules(t), "B2_rules_only": decide(t, cfgs["B2_rules_only"])[0],
                "B4_rules_plus_risk": decide(t, cfgs["B4_rules_plus_risk"])[0],
                "B4_fair": decide_grouped(t, cfgs["B4_rules_plus_risk"], cfg_sparse, sparse)}
        for name, d in pols.items():
            ex = resolve_all(t, d, np.random.default_rng(s), habituation=HAB)
            m = metrics_from(t, d, ex)
            for sens in ("literacy", "archetype", "sparse"):
                by, sm = fairness_frames(t, d, ex, sens)
                frows.append({"seed": s, "policy": name, "sensitive": sens, "cost": m["cost"], **sm})
                for gval, r in by.iterrows():
                    grows.append({"seed": s, "policy": name, "sensitive": sens,
                                  "group": gval if not isinstance(gval, tuple) else gval[0], **r.to_dict()})
    fr = pd.DataFrame(frows)
    fr.to_csv(OUT / "fairness_per_seed.csv", index=False)
    fm = [c for c in fr.columns if c not in ("seed", "policy", "sensitive")]
    summarise(fr, ["sensitive", "policy"], fm).to_csv(OUT / "fairness_summary.csv", index=False)
    summarise(pd.DataFrame(grows), ["sensitive", "group", "policy"], ["UER", "FBR", "review_rate", "n"]).to_csv(
        OUT / "fairness_by_group.csv", index=False)
    print("evaluation done ->", OUT)


# ----------------------------------------------------------------------------- sensitivity
def sensitivity():
    fz = load_frozen()
    named = pd.read_csv(OUT / "dev" / "named_configs_dev.csv")
    bench = bench_frame(load_benchmark("heldout"))
    rows = []
    for _, r in named.iterrows():
        cfg = cfg_b4(int(r.k_review), int(r.k_reject), int(r.k_escalate))
        rows.append({"config": r.config, "k_review": r.k_review, "k_reject": r.k_reject,
                     "k_escalate": r.k_escalate, **summary(case_outcomes(bench, decide(bench, cfg)[0]))})
    pd.DataFrame(rows).to_csv(OUT / "heldout_sensitivity.csv", index=False)
    print(pd.DataFrame(rows)[["config", "critical_misses", "missed_interventions", "unnecessary_reviews",
                              "over_blocks", "failures"]].to_string(index=False))
    _ = fz


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["tune", "evaluate", "sensitivity"])
    {"tune": tune, "evaluate": evaluate_all, "sensitivity": sensitivity}[ap.parse_args().phase]()
