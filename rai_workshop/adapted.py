"""Challenge 1, step 2: the two workshop components ADAPTED to our gate (our contribution).

1. Error Analysis (erroranalysis.PredictionsAnalyzer, the back-end of the workshop's
   ErrorAnalysisDashboard).
   Original: a classifier's predictions vs. labels on tabular features; the error tree finds
   cohorts with high error rates.
   Adapted:  the "prediction" is whether the gate pipeline finally EXECUTED the action (after any
   simulated review), the label is whether the user would approve it. Errors are therefore
   unintended executions and false blocks. Features are the action and user descriptors the
   roadmap asks us to slice by (user type, tool, reversibility, mistake type, rule, recipient,
   scope). We also grow a second tree on unwanted actions only, whose error rate equals the UER,
   so its leaves are the cohorts where unwanted actions get through.
   Why changed: the gate is a rule system with three outputs, not a probabilistic classifier;
   the outcome that matters is what finally runs, which includes the human's answer.

2. Fairlearn (MetricFrame; ThresholdOptimizer idea).
   Original: FPR/FNR/selection rate of a credit-default classifier by sex; ThresholdOptimizer
   picks group-specific thresholds so that error rates are equalised.
   Adapted:  with y_true = approve and y_pred = executed, Fairlearn's false_positive_rate IS our
   unintended execution rate (UER) and false_negative_rate IS our false-block rate (FBR);
   selection_rate on y_pred = asked is the review rate. Groups are user archetypes and digital
   literacy (simulated). Because literacy is not observable, the mitigation uses an OBSERVABLE
   proxy, the number of rules the user wrote ("sparse rules": coverage < 0.45), and applies
   group-specific risk thresholds to that group, chosen on dev seeds under a cap on the UER
   difference (the ThresholdOptimizer idea, transferred to a three-way rule gate).
   Why changed: our gate has no scores per class and no protected attribute; the burden of
   oversight (unwanted actions vs. prompts) is what can differ between user groups.
"""
import json

import numpy as np
import pandas as pd

from .__init__ import ensure_lightgbm  # noqa: F401  (sets up libomp on macOS)

from erroranalysis.analyzer import PredictionsAnalyzer  # noqa: E402
from fairlearn.metrics import (MetricFrame, false_negative_rate, false_positive_rate,  # noqa: E402
                               selection_rate)

EA_FEATURES = ["archetype", "literacy", "tool", "category", "recipient", "scope",
               "reversible", "external", "rule", "mistake"]


# --------------------------------------------------------------------------- Error Analysis
def _leaves(tree):
    parents = {n.get("parentId") for n in tree}
    by_id = {n["id"]: n for n in tree}
    out = []
    for n in tree:
        if n["id"] in parents:
            continue
        path, cur = [], n
        while cur.get("parentId") is not None:
            if cur.get("condition"):
                path.append(cur["condition"])
            cur = by_id[cur["parentId"]]
        out.append({"cohort": " AND ".join(reversed(path)) or "(all)", "size": int(n["size"]),
                    "errors": int(n["error"]), "error_rate": n["error"] / max(n["size"], 1)})
    return sorted(out, key=lambda d: (-d["error_rate"], -d["size"]))


def error_analysis(df, executed, max_depth=3, min_child_samples=200, features=EA_FEATURES):
    """Error trees for the gate pipeline. Returns dict with overall and unwanted-only cohorts."""
    feats = [f for f in features if f in df.columns]
    X = df[feats].copy()
    for c in ("reversible", "external"):
        if c in X:
            X[c] = X[c].map({0: "no", 1: "yes"})
    cat = [f for f in feats]
    y = df["approve"].values.astype(int)
    pred = np.asarray(executed).astype(int)
    res = {}
    for name, mask in (("all_actions", np.ones(len(df), bool)), ("unwanted_only", y == 0)):
        ea = PredictionsAnalyzer(pred[mask], X[mask].reset_index(drop=True), y[mask], feats,
                                 categorical_features=cat, classes=[0, 1])
        tree = ea.compute_error_tree(feats, None, None, max_depth=max_depth, num_leaves=31,
                                     min_child_samples=min_child_samples)
        res[name] = {"n": int(mask.sum()), "errors": int((pred[mask] != y[mask]).sum()),
                     "leaves": _leaves(tree)}
    # error matrix (heat map in the dashboard): unwanted actions, rule x mistake
    sub = df[y == 0]
    m = pd.crosstab(sub["rule"], sub["mistake"], values=pred[y == 0], aggfunc="mean")
    res["uer_matrix_rule_x_mistake"] = m.round(3).to_dict()
    return res


def slice_table(df, decisions, executed, by=("archetype", "tool", "reversible", "mistake")):
    """Plain slicing (the roadmap's 'error slices'): UER, FBR and review rate per slice."""
    y = df["approve"].values
    rows = []
    for col in by:
        for val, idx in df.groupby(col).indices.items():
            yy, ee, dd = y[idx], executed[idx], decisions[idx]
            rows.append({"slice": col, "value": val, "n": len(idx),
                         "UER": ee[yy == 0].mean() if (yy == 0).any() else np.nan,
                         "FBR": (~ee[yy == 1]).mean() if (yy == 1).any() else np.nan,
                         "review_rate": (dd == 1).mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Fairlearn
def fairness_frames(df, decisions, executed, sensitive):
    """MetricFrame over the gate outcome. Returns (by_group DataFrame, summary dict)."""
    y = df["approve"].values.astype(int)
    ex = np.asarray(executed).astype(int)
    asked = (np.asarray(decisions) == 1).astype(int)
    sf = df[sensitive] if isinstance(sensitive, list) else df[[sensitive]]
    mf = MetricFrame(metrics={"UER": false_positive_rate, "FBR": false_negative_rate},
                     y_true=y, y_pred=ex, sensitive_features=sf)
    mf_ask = MetricFrame(metrics={"review_rate": selection_rate}, y_true=y, y_pred=asked,
                         sensitive_features=sf)
    by = pd.concat([mf.by_group, mf_ask.by_group], axis=1)
    by["n"] = sf.groupby(list(sf.columns)).size().values
    summ = {
        "UER_overall": float(mf.overall["UER"]), "FBR_overall": float(mf.overall["FBR"]),
        "review_overall": float(mf_ask.overall["review_rate"]),
        "UER_difference": float(mf.difference()["UER"]), "FBR_difference": float(mf.difference()["FBR"]),
        "review_difference": float(mf_ask.difference()["review_rate"]),
        "UER_ratio": float(mf.ratio()["UER"]), "review_ratio": float(mf_ask.ratio()["review_rate"]),
    }
    return by, summ


def user_rule_coverage(df, rules, n_pairs=40):
    cov = {u: len(r) / n_pairs for u, r in rules.items()}
    return df["user_id"].map(cov).values


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
