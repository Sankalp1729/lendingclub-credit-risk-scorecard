"""Scorecard audits and validation-frozen loss-policy diagnostics."""

from collections import Counter

import numpy as np
import pandas as pd

from scorecard import FEATURES, MONOTONE_TOLERANCE, NUMERIC, base_contribution, point_contributions
from train import metrics, psi_contributions

DISCRIMINATION = ("auc", "ks", "gini")
COEFFICIENT_ZERO = 1e-10


def scorecard_tables(woe, model):
    iv, coefficients, audit = [], [], []
    points = [{"row_kind": "base", "feature": "intercept", "bin": "neutral WOE on all features",
               "default_log_odds_coefficient": float(model.intercept_[0]),
               "points_contribution": base_contribution(model.intercept_[0])}]
    for feature, coefficient in zip(FEATURES, model.coef_[0], strict=True):
        stats = woe.bin_stats[feature]
        iv.append({"feature": feature, "information_value": float(((stats.good_share - stats.bad_share) * stats.woe).sum()),
                   "fitted_bins": len(stats)})
        sign = "near_zero" if abs(coefficient) <= COEFFICIENT_ZERO else ("negative" if coefficient < 0 else "positive")
        coefficients.append({"feature": feature, "default_log_odds_coefficient": float(coefficient),
                             "observed_sign": sign, "expected_non_positive": sign != "positive"})
        if feature in NUMERIC:
            detail = woe.audit[feature]
            ordered = stats.loc[stats.index >= 0, "woe"].sort_index().to_numpy()
            direction = 1 if detail["direction"] == "ascending" else -1
            audit.append({"feature": feature, **detail, "separate_missing_bin": -1 in stats.index,
                          "monotonic": bool((direction * np.diff(ordered) >= -MONOTONE_TOLERANCE).all())})
        for key, row in stats.iterrows():
            points.append({"row_kind": "fitted_bin", "feature": feature, "bin": woe.bin_labels(feature, key),
                           "accepted_development_count": int(row["count"]),
                           "accepted_development_defaults": int(row["defaults"]),
                           "woe_good_over_bad": float(row.woe), "default_log_odds_coefficient": float(coefficient),
                           "points_contribution": float(point_contributions(row.woe, coefficient))})
        points.append({"row_kind": "fallback", "feature": feature,
                       "bin": "unseen category or unobserved missing value" if feature not in NUMERIC else "unobserved missing value",
                       "woe_good_over_bad": 0., "default_log_odds_coefficient": float(coefficient),
                       "points_contribution": 0.})
    return {"information-value.csv": pd.DataFrame(iv).sort_values("information_value", ascending=False),
            "coefficients.csv": pd.DataFrame(coefficients), "monotonic-woe.csv": pd.DataFrame(audit),
            "scorecard_points.csv": pd.DataFrame(points)}


def per_feature_psi(woe, development, holdout, pseudocount):
    summary, bins = [], []
    for feature in FEATURES:
        ref = Counter(woe.bin_membership(development, feature))
        obs = Counter(woe.bin_membership(holdout, feature))
        keys = [*woe.weights[feature]]
        if None in ref or None in obs:
            keys.append(None)
        base, recent, contributions = psi_contributions([ref[k] for k in keys], [obs[k] for k in keys], pseudocount)
        summary.append({"feature": feature, "psi": float(contributions.sum()),
                        "development_neutral_fallback_count": ref[None], "holdout_neutral_fallback_count": obs[None]})
        for k, a, b, contribution in zip(keys, base, recent, contributions, strict=True):
            bins.append({"feature": feature, "bin": "neutral fallback" if k is None else woe.bin_labels(feature, k),
                         "development_count": ref[k], "holdout_count": obs[k], "development_share": a,
                         "holdout_share": b, "psi_contribution": contribution})
    return pd.DataFrame(summary).sort_values("psi", ascending=False), pd.DataFrame(bins)


def validation_frontier(amount, probability):
    """Construct one cumulative row per observed validation PD, including every exact tie."""
    amount, probability = np.asarray(amount, dtype=float), np.asarray(probability, dtype=float)
    if (not len(amount) or amount.shape != probability.shape or not np.isfinite(amount).all()
            or (amount <= 0).any() or not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()):
        raise ValueError("Expected aligned, finite PDs and positive validation principal.")
    order = np.argsort(probability, kind="stable")
    scores, principal = probability[order], amount[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    cumulative = np.cumsum(principal)[ends]
    return pd.DataFrame({"cutoff": scores[ends], "approved_loans": ends + 1, "approved_principal": cumulative,
                         "principal_weighted_pd": np.cumsum(principal * scores)[ends] / cumulative})


def select_cutoff(frontier, budget, lgd):
    feasible = frontier.loc[frontier.principal_weighted_pd * lgd <= budget]
    return None if feasible.empty else float(feasible.iloc[-1].cutoff)


def reliability(target, probability, bin_count):
    target, probability = np.asarray(target, dtype=float), np.asarray(probability, dtype=float)
    edges = np.linspace(0., 1., bin_count + 1)
    assigned = np.minimum(np.searchsorted(edges, probability, side="right") - 1, bin_count - 1)
    rows, means, frequencies = [], np.zeros(bin_count), np.zeros(bin_count)
    weights = np.bincount(assigned, minlength=bin_count) / len(target)
    for i, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        selected = assigned == i
        count = int(selected.sum())
        if count:
            means[i], frequencies[i] = probability[selected].mean(), target[selected].mean()
        rows.append({"pd_lower": left, "pd_upper": right, "loans": count, "defaults": int(target[selected].sum()),
                     "mean_predicted_pd": means[i] if count else None, "observed_default_rate": frequencies[i] if count else None})
    prevalence = float(target.mean())
    raw = float(np.mean((target - probability) ** 2))
    grouped = float(np.mean((target - means[assigned]) ** 2))
    return pd.DataFrame(rows), {
        "observed_default_rate": prevalence, "mean_predicted_pd": float(probability.mean()),
        "raw_brier": raw, "grouped_brier": grouped, "reliability": float(weights @ (means - frequencies) ** 2),
        "resolution": float(weights @ (frequencies - prevalence) ** 2),
        "uncertainty": prevalence * (1 - prevalence), "raw_minus_grouped": raw - grouped,
    }


def month_metrics(month, actual, probability):
    month = np.asarray(month)
    rows = []
    for vintage in np.unique(month):
        selected = month == vintage
        target, score = actual[selected], probability[selected]
        discrimination = metrics(target, score) if len(np.unique(target)) == 2 else {key: None for key in DISCRIMINATION}
        rows.append({"issue_month": vintage, "loans": len(target), "defaults": int(target.sum()),
                     "default_rate": target.mean(), **{key: discrimination[key] for key in DISCRIMINATION}})
    return pd.DataFrame(rows)


def bootstrap_metrics(month, actual, probability, config):
    month = np.asarray(month)
    blocks = [np.flatnonzero(month == vintage) for vintage in np.unique(month)]
    rng = np.random.default_rng(config["seed"])
    rows = []
    for _ in range(config["draws"]):
        sample = np.concatenate([rng.choice(block, size=len(block), replace=True) for block in blocks])
        estimate = metrics(actual[sample], probability[sample])
        rows.append({key: estimate[key] for key in DISCRIMINATION})
    draws = pd.DataFrame(rows)
    alpha = (1 - config["confidence"]) / 2
    quantiles = draws.quantile([alpha, 1 - alpha])
    return {key: {"lower": float(quantiles[key].iloc[0]), "upper": float(quantiles[key].iloc[1])}
            for key in DISCRIMINATION}, draws
