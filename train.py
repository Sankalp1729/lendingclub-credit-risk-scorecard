import argparse
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from xgboost import XGBClassifier

from model_artifact import write_manifest
from scorecard import FEATURES, NUMERIC, WeightOfEvidence

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SEED = 42
LGD = .50
LOSS_LIMIT = .06


def load_loans():
    columns = FEATURES + ["issue_d", "loan_status"]
    with zipfile.ZipFile(ROOT / "data" / "LoanStats3a.zip") as archive:
        name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        with archive.open(name) as stream:
            data = pd.read_csv(stream, skiprows=1, usecols=columns, low_memory=False)
    data = data.loc[data.loan_status.isin(["Fully Paid", "Charged Off"])].copy()
    data["issued"] = pd.to_datetime(data.issue_d, format="%b-%Y")
    data["default"] = (data.loan_status == "Charged Off").astype(int)
    for feature in NUMERIC:
        data[feature] = pd.to_numeric(
            data[feature].astype(str).str.strip().str.replace(r"%| months", "", regex=True),
            errors="coerce",
        )
    return data.sort_values("issued", kind="stable").reset_index(drop=True)


def metrics(target, predicted):
    auc = roc_auc_score(target, predicted)
    fpr, tpr, _ = roc_curve(target, predicted)
    return {"auc": auc, "ks": float(max(tpr - fpr)), "gini": 2 * auc - 1,
            "brier": brier_score_loss(target, predicted)}


def psi(reference, observed):
    cuts = np.unique(np.quantile(reference, np.arange(.1, 1, .1)))
    edges = [-np.inf, *cuts, np.inf]
    counts = [np.histogram(sample, edges)[0] for sample in (reference, observed)]
    base, recent, contributions = psi_contributions(*counts)
    return float(contributions.sum()), pd.DataFrame({
        "lower_bound": edges[:-1], "upper_bound": edges[1:],
        "development_share": base, "holdout_share": recent,
    })


def psi_contributions(reference, observed, pseudocount=.5):
    base, recent = [np.asarray(count, dtype=float) + pseudocount for count in (reference, observed)]
    base /= base.sum()
    recent /= recent.sum()
    return base, recent, (recent - base) * np.log(recent / base)


def loan_policy(amount, probability, target, cutoff, *, lgd=LGD):
    approved = probability <= cutoff if cutoff is not None else np.zeros(len(probability), dtype=bool)
    principal = amount[approved].sum()
    return {
        "cutoff": float(cutoff) if cutoff is not None else None,
        "approval_rate": float(approved.mean()),
        "approved_principal_share": float(principal / amount.sum()),
        "expected_loss_rate": float(lgd * (probability[approved] * amount[approved]).sum() / principal)
        if principal else None,
        "realized_loss_proxy_rate": float(lgd * (target[approved] * amount[approved]).sum() / principal)
        if principal else None,
    }


def track(rows, training_count):
    import mlflow

    mlflow.set_tracking_uri((OUT / "mlruns").as_uri())
    mlflow.set_experiment("lendingclub-temporal-scorecard")
    for name, results in rows.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"seed": SEED, "development_rows": training_count, "dataset": "LoanStats3a"})
            mlflow.log_metrics(results)


def fit_scorecards(train, *, seed=SEED, monotonic=False, quantiles=None):
    # Limit the experiment to approval-selection bias with known holdout labels.
    burden = train.loan_amnt.div(train.annual_inc.clip(lower=1000)).fillna(.25)
    approval_probability = expit(2.4 - .075 * train.dti.fillna(16) - 2 * burden)
    approved = np.random.default_rng(seed).random(len(train)) < approval_probability
    accepted = train[approved]
    rejected = train[~approved]
    options = {} if quantiles is None else {"quantiles": quantiles}
    woe = WeightOfEvidence().fit(accepted, accepted.default, monotonic=monotonic, **options)
    features = woe.transform(accepted)
    baseline = LogisticRegression(max_iter=1000).fit(features, accepted.default)
    rejected_features = woe.transform(rejected)
    inferred = np.clip(baseline.predict_proba(rejected_features)[:, 1] * 1.25, .001, .999)
    # Fuzzy parceling represents each inferred label as two weighted outcomes.
    expanded = pd.concat([features, rejected_features, rejected_features], ignore_index=True)
    labels = np.r_[accepted.default, np.ones(len(rejected)), np.zeros(len(rejected))]
    weights = np.r_[np.ones(len(accepted)), .35 * inferred, .35 * (1 - inferred)]
    scorecard = LogisticRegression(max_iter=1000).fit(expanded, labels, sample_weight=weights)
    return woe, baseline, scorecard, accepted


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the LendingClub scorecard.")
    parser.add_argument("--skip-mlflow", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = load_loans()
    validation_date, test_date = data.issued.quantile([.65, .82], interpolation="nearest")
    train = data[data.issued < validation_date]
    validation = data[(data.issued >= validation_date) & (data.issued < test_date)]
    test = data[data.issued >= test_date]
    woe, baseline, scorecard, accepted = fit_scorecards(train)
    features = woe.transform(accepted)
    benchmark = XGBClassifier(n_estimators=240, max_depth=3, learning_rate=.04,
                              min_child_weight=15, random_state=SEED, n_jobs=3)
    benchmark.fit(features, accepted.default)
    test_features = woe.transform(test)
    test_scores = scorecard.predict_proba(test_features)[:, 1]
    comparison = {
        name: metrics(test.default, model.predict_proba(test_features)[:, 1])
        for name, model in {"accepted_only": baseline, "fuzzy_parceling": scorecard,
                            "xgboost_accepted_only": benchmark}.items()
    }
    reference_scores = scorecard.predict_proba(woe.transform(train))[:, 1]
    score_psi, drift = psi(reference_scores, test_scores)
    val_probability = scorecard.predict_proba(woe.transform(validation))[:, 1]
    frontier = pd.DataFrame([loan_policy(validation.loan_amnt, val_probability, validation.default, cut)
                             for cut in np.r_[0, np.quantile(val_probability, np.linspace(.05, 1, 96))]])
    feasible = frontier[frontier.expected_loss_rate.le(LOSS_LIMIT)]
    cutoff = float(feasible.loc[feasible.approved_principal_share.idxmax(), "cutoff"]) if len(feasible) else 0.
    import shap

    shap_values = shap.TreeExplainer(benchmark).shap_values(test_features.iloc[:1000])
    importance = pd.Series(np.abs(shap_values).mean(axis=0), index=FEATURES, name="mean_abs_shap")
    importance.sort_values(ascending=False).to_csv(OUT / "shap_importance.csv")
    drift.to_csv(OUT / "psi_bins.csv", index=False)
    frontier.to_csv(OUT / "validation_approval_frontier.csv", index=False)
    if not args.skip_mlflow:
        track(comparison, len(train))
    results = {"dataset": "LendingClub LoanStats3a", "eligible_loans": len(data),
               "development_loans": len(train), "validation_loans": len(validation), "holdout_loans": len(test),
               "validation_start": validation_date.strftime("%Y-%m"),
               "holdout_start": test_date.strftime("%Y-%m"), "holdout_end": test.issued.max().strftime("%Y-%m"),
               "simulated_rejects_training": len(train) - len(accepted), "holdout_default_rate": float(test.default.mean()),
               "holdout": comparison, "score_psi": score_psi, "loss_given_default": LGD,
               "validation_loss_limit": LOSS_LIMIT,
               "holdout_policy": loan_policy(test.loan_amnt, test_scores, test.default, cutoff),
               "mlflow_tracked": not args.skip_mlflow}
    joblib.dump({"woe": woe, "model": scorecard, "cutoff": cutoff}, OUT / "scorecard.joblib")
    write_manifest(OUT / "scorecard.joblib")
    example = json.loads(test[FEATURES].iloc[[0]].to_json(orient="records"))[0]
    (OUT / "example.json").write_text(json.dumps(example, indent=2), encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
