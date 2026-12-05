"""Challenge 1, step 1: reproduce the core of the two workshop components on their ORIGINAL data.

Source: microsoft/responsible-ai-workshop, commit aaee7e20b3146a115a16e67704de078e21e70fb0
        nongen-ai-tooling-tutorials/hands-on-tutorials/understand_rai_tools.ipynb (CC BY 4.0;
        unmodified copy in rai_workshop/original/).

What is reproduced (code in the marked blocks follows the notebook; changes are noted):
  A. Fairlearn section: UCI credit-card default data, synthetic biased LIMIT_BAL feature,
     LightGBM model, fairness metrics (MetricFrame etc.), ThresholdOptimizer and GridSearch
     mitigation under equalized odds.
     Changes: FairnessDashboard (Jupyter widget) replaced by printed/saved tables;
     GridSearch grid_size 50 -> 20 to keep the run short; plot saved instead of shown.
  B. Error Analysis section: wine data, SVC, error tree and error matrix.
     Changes: ErrorAnalysisDashboard (widget) replaced by erroranalysis.PredictionsAnalyzer,
     the same back-end the dashboard calls, so the tree is computed and saved as JSON/text.
     The MimicExplainer/explanation step is skipped (interpret-community is not needed for
     the error tree; it only adds feature importances to the dashboard).

Usage: python rai_workshop/reproduce_original.py [--out results_stp2/rai_original]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _env import ensure_lightgbm  # noqa: E402

ensure_lightgbm()

import lightgbm as lgb  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from erroranalysis.analyzer import PredictionsAnalyzer  # noqa: E402
from fairlearn.metrics import (MetricFrame, demographic_parity_difference,  # noqa: E402
                               demographic_parity_ratio, equalized_odds_difference,
                               false_negative_rate, false_negative_rate_difference,
                               false_positive_rate, false_positive_rate_difference,
                               selection_rate)
from fairlearn.postprocessing import ThresholdOptimizer  # noqa: E402
from fairlearn.reductions import EqualizedOdds, GridSearch  # noqa: E402
from sklearn import svm  # noqa: E402
from sklearn.datasets import load_wine  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

DATA_URL = ("http://archive.ics.uci.edu/ml/machine-learning-databases/00350/"
            "default%20of%20credit%20card%20clients.xls")


# ----------------------------------------------------------------------------- [workshop code]
def get_metrics_df(models_dict, y_true, group):
    metrics_dict = {
        "Overall selection rate": (lambda x: selection_rate(y_true, x), True),
        "Demographic parity difference": (
            lambda x: demographic_parity_difference(y_true, x, sensitive_features=group), True),
        "Demographic parity ratio": (
            lambda x: demographic_parity_ratio(y_true, x, sensitive_features=group), True),
        "Overall balanced error rate": (lambda x: 1 - balanced_accuracy_score(y_true, x), True),
        "Balanced error rate difference": (
            lambda x: MetricFrame(metrics=balanced_accuracy_score, y_true=y_true, y_pred=x,
                                  sensitive_features=group).difference(method="between_groups"), True),
        "False positive rate difference": (
            lambda x: false_positive_rate_difference(y_true, x, sensitive_features=group), True),
        "False negative rate difference": (
            lambda x: false_negative_rate_difference(y_true, x, sensitive_features=group), True),
        "Equalized odds difference": (
            lambda x: equalized_odds_difference(y_true, x, sensitive_features=group), True),
        "Overall AUC": (lambda x: roc_auc_score(y_true, x), False),
        "AUC difference": (
            lambda x: MetricFrame(metrics=roc_auc_score, y_true=y_true, y_pred=x,
                                  sensitive_features=group).difference(method="between_groups"), False),
    }
    df_dict = {}
    for metric_name, (metric_func, use_preds) in metrics_dict.items():
        df_dict[metric_name] = [metric_func(preds) if use_preds else metric_func(scores)
                                for _, (preds, scores) in models_dict.items()]
    return pd.DataFrame.from_dict(df_dict, orient="index", columns=models_dict.keys())


def fairlearn_section(out):
    dataset = pd.read_excel(io=DATA_URL, header=1).drop(columns=["ID"]).rename(columns={"PAY_0": "PAY_1"})
    A = dataset["SEX"]
    A_str = A.map({2: "female", 1: "male"})
    Y = dataset["default payment next month"]
    for col in ["EDUCATION", "MARRIAGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        dataset[col] = dataset[col].astype("category")
    # biased synthetic feature: informative for female clients only
    np.random.seed(12345)
    dataset["LIMIT_BAL"] = Y + np.random.normal(scale=0.5, size=dataset.shape[0])
    dataset.loc[A == 1, "LIMIT_BAL"] = np.random.normal(scale=0.5, size=dataset[A == 1].shape[0])

    (df_train, df_test, Y_train, Y_test, A_train, A_test, A_str_train, A_str_test) = train_test_split(
        dataset.drop(columns=["SEX", "default payment next month"]), Y, A, A_str,
        test_size=0.3, random_state=12345, stratify=Y)

    model = lgb.LGBMClassifier(objective="binary", metric="auc", learning_rate=0.03,
                               num_leaves=10, max_depth=3, verbose=-1)
    model.fit(df_train, Y_train)
    test_scores = model.predict_proba(df_test)[:, 1]
    test_preds = (test_scores >= np.mean(Y_train)) * 1
    models = {"Unmitigated": (test_preds, test_scores)}

    # per-group error rates (what the FairnessDashboard shows)
    mf = MetricFrame(metrics={"FPR": false_positive_rate, "FNR": false_negative_rate,
                              "selection_rate": selection_rate},
                     y_true=Y_test, y_pred=test_preds, sensitive_features=A_str_test)
    mf.by_group.to_csv(out / "fairlearn_by_group_unmitigated.csv")

    # ThresholdOptimizer on a class-balanced training sample
    post = ThresholdOptimizer(estimator=model, constraints="equalized_odds", prefit=True,
                              predict_method="predict_proba")
    idx1 = df_train[Y_train == 1].index
    bal = idx1.union(Y_train[Y_train == 0].sample(n=idx1.size, random_state=1234).index)
    post.fit(df_train.loc[bal], Y_train.loc[bal], sensitive_features=A_train.loc[bal])
    post_preds = post.predict(df_test, sensitive_features=A_test, random_state=12345)
    models["ThresholdOptimizer"] = (post_preds, post_preds)

    # GridSearch (grid_size reduced from 50 to 20)
    sweep = GridSearch(model, constraints=EqualizedOdds(), grid_size=20, grid_limit=3)
    sweep.fit(df_train.loc[bal], Y_train.loc[bal], sensitive_features=A_train.loc[bal])
    preds = [p.predict(df_test) for p in sweep.predictors_]
    scores = [p.predict_proba(df_test)[:, 1] for p in sweep.predictors_]
    eod = [equalized_odds_difference(Y_test, p, sensitive_features=A_str_test) for p in preds]
    bacc = [balanced_accuracy_score(Y_test, p) for p in preds]
    res = pd.DataFrame({"accuracy": bacc, "disparity": eod})
    nd = [r.accuracy >= res["accuracy"][res["disparity"] <= r.disparity].max() for r in res.itertuples()]
    for i in range(len(preds)):
        if nd[i] and eod[i] < 0.1:
            models[f"GridSearch_{i}"] = (preds[i], scores[i])
    table = get_metrics_df(models, Y_test, A_str_test)
    table.to_csv(out / "fairlearn_metrics.csv")

    plt.figure(figsize=(5, 3.5))
    plt.scatter(np.asarray(bacc)[nd], np.asarray(eod)[nd], label="GridSearch (non-dominated)")
    plt.scatter(balanced_accuracy_score(Y_test, test_preds),
                equalized_odds_difference(Y_test, test_preds, sensitive_features=A_str_test), label="Unmitigated")
    plt.scatter(balanced_accuracy_score(Y_test, post_preds),
                equalized_odds_difference(Y_test, post_preds, sensitive_features=A_str_test), label="ThresholdOptimizer")
    plt.xlabel("Balanced accuracy"); plt.ylabel("Equalized odds difference"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(out / "fairlearn_tradeoff.pdf"); plt.close()
    return table


def error_analysis_section(out):
    wine = load_wine()
    X, y = wine["data"], wine["target"]
    feature_names = list(wine["feature_names"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=0)
    clf = svm.SVC(gamma=0.001, C=100.0, probability=True, random_state=0)
    model = clf.fit(X_train, y_train)
    pred = model.predict(X_test)
    n_err = int((pred != y_test).sum())
    # same back-end as ErrorAnalysisDashboard(dataset=X_test, true_y=y_test, pred_y=predictions)
    ea = PredictionsAnalyzer(pred, pd.DataFrame(X_test, columns=feature_names), y_test,
                             feature_names, categorical_features=[], classes=list(range(3)))
    tree = ea.compute_error_tree(feature_names, None, None, max_depth=3, num_leaves=31, min_child_samples=10)
    json.dump(tree, open(out / "error_tree_wine.json", "w"), indent=1, default=str)
    root_split = next((n for n in tree if n.get("parentId") is None), tree[0])
    return n_err, len(y_test), tree, root_split


def describe_tree(tree, k=5):
    leaves = [n for n in tree if not any(m.get("parentId") == n["id"] for m in tree)]
    leaves.sort(key=lambda n: (-n["error"] / max(n["size"], 1), -n["size"]))
    lines = []
    for n in leaves[:k]:
        path, cur = [], n
        by_id = {m["id"]: m for m in tree}
        while cur.get("parentId") is not None:
            path.append(cur.get("condition") or "")
            cur = by_id[cur["parentId"]]
        lines.append(f"{' AND '.join(reversed([p for p in path if p])) or '(all)'}: "
                     f"{int(n['error'])}/{int(n['size'])} errors")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_stp2/rai_original")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    table = fairlearn_section(out)
    log.append("== Fairlearn (credit-card default, biased LIMIT_BAL)\n" + table.round(3).to_string())
    n_err, n, tree, _ = error_analysis_section(out)
    log.append(f"== Error Analysis (wine, SVC): {n_err} errors on {n} test cases")
    log += describe_tree(tree)
    (out / "reproduction_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
