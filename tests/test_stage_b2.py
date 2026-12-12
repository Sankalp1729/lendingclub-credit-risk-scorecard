from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.special import expit

import api
from scorecard import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    WeightOfEvidence,
    adverse_reasons,
    base_contribution,
    point_contributions,
    score_points,
)
from stage_b2_metrics import (
    bootstrap_metrics,
    per_feature_psi,
    reliability,
    select_cutoff,
    validation_frontier,
)
from train import loan_policy, psi


def synthetic_features():
    values = [1, 1, 2, 2, 3, 3, 4, 4, np.nan, np.nan]
    labels = pd.Series([0, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    data = pd.DataFrame({feature: values for feature in NUMERIC})
    for feature in CATEGORICAL:
        data[feature] = ["low", "low", "high", "high", "high", "high", "high", "high", None, None]
    return data, labels


def test_monotone_merge_preserves_missing_counts_and_handles_unseen_levels():
    data, labels = synthetic_features()
    woe = WeightOfEvidence().fit(data, labels, monotonic=True, quantiles=(.25, .50, .75))
    feature = "annual_inc"
    stats = woe.bin_stats[feature]
    assert woe.audit[feature]["direction"] == "descending"
    assert woe.audit[feature]["final_ordered_bins"] < woe.audit[feature]["initial_ordered_bins"]
    assert np.all(np.diff(stats.loc[stats.index >= 0, "woe"]) <= 1e-12)
    assert stats["count"].sum() == len(data)
    assert stats.loc[-1, "count"] == 2
    assert stats.loc[-1, "defaults"] == 1
    scored = data.iloc[[0]].assign(annual_inc=np.nan, home_ownership="never seen", purpose=None)
    actual = woe.transform(scored).iloc[0]
    assert actual[feature] == woe.weights[feature][-1]
    assert actual["home_ownership"] == 0
    assert actual["purpose"] == woe.weights["purpose"]["<missing>"]


def test_unobserved_missing_and_constant_numeric_are_neutral():
    data, labels = synthetic_features()
    data["term"], data["purpose"] = 36, "known"
    woe = WeightOfEvidence().fit(data, labels, monotonic=True)
    assert woe.edges["term"] == [-np.inf, np.inf]
    scored = woe.transform(data.iloc[[0]].assign(term=np.inf, purpose=None)).iloc[0]
    assert scored["term"] == scored["purpose"] == 0


def test_psi_matches_identical_distributions_and_reports_neutral_fallback():
    data, labels = synthetic_features()
    woe = WeightOfEvidence().fit(data, labels, monotonic=True)
    reference = np.arange(50)
    assert psi(reference, reference)[0] == pytest.approx(0)
    assert psi(reference, reference + 100)[0] > 0
    summary, bins = per_feature_psi(woe, data, data.assign(home_ownership="unseen"), .5)
    row = summary.set_index("feature").loc["home_ownership"]
    assert row["psi"] > 0
    assert row["holdout_neutral_fallback_count"] == len(data)
    assert summary.set_index("feature").loc["term", "psi"] == pytest.approx(0)
    assert np.allclose(bins.groupby("feature").holdout_share.sum(), 1)


def test_cutoff_maximizes_validation_principal_without_splitting_ties():
    amount = np.array([1., 9., 90., 100.])
    score = np.array([.01, .10, .10, .60])
    flag = np.array([0, 0, 1, 0])
    frontier = validation_frontier(amount, score)
    assert frontier.approved_loans.tolist() == [1, 3, 4]
    assert select_cutoff(frontier, .04, .50) == .01
    cutoff = select_cutoff(frontier, .05, .50)
    assert cutoff == .10
    assert loan_policy(amount, score, flag, cutoff, lgd=.50)["approved_principal_share"] == .50
    reject = select_cutoff(frontier, .001, .50)
    assert reject is None
    assert loan_policy(amount, score, flag, reject)["realized_loss_proxy_rate"] is None


def test_points_scale_and_neutral_base_explain_unrounded_score():
    assert score_points(1 / 21) == 600
    assert score_points(1 / 41) == 650
    intercept = .25
    woe, coefficients = np.array([.2, .7]), np.array([-1.25, -.50])
    raw_score = base_contribution(intercept) + point_contributions(woe, coefficients).sum()
    assert score_points(expit(intercept + woe @ coefficients)) == round(raw_score)


def test_score_endpoint_preserves_fields_and_returns_ranked_negative_reasons(monkeypatch):
    def transformed(frame):
        return pd.DataFrame([[1.] * len(FEATURES)], columns=FEATURES)

    def predict(values):
        probability = expit(values.to_numpy() @ coefficients)
        return np.column_stack((1 - probability, probability))

    coefficients = np.array([.5, -.75, 2., .5, 1., *([0.] * (len(FEATURES) - 5))])
    artifact = {"woe": SimpleNamespace(transform=transformed),
                "model": SimpleNamespace(coef_=coefficients[None, :], predict_proba=predict), "cutoff": .20}
    monkeypatch.setattr(api, "bundle", lambda: artifact)
    with TestClient(api.app) as client:
        response = client.post("/score", json={"loan_amnt": 9500})
    assert response.status_code == 200
    actual = response.json()
    assert actual["probability_of_default"] == pytest.approx(expit(coefficients.sum()))
    assert actual["score"] == score_points(actual["probability_of_default"])
    assert actual["approved_in_demo"] is False
    assert [row["code"] for row in actual["reason_codes"]] == ["DTI", "INQ_LAST_6MTHS", "LOAN_AMNT"]
    assert adverse_reasons(["x", "y"], [0, 1]) == []


def test_grouped_brier_decomposition_closes_and_includes_boundary_forecasts():
    target = np.array([0, 1, 0, 1, 1])
    probability = np.array([0., .19, .51, .75, 1.])
    bins, audit = reliability(target, probability, 2)
    assert bins.loans.tolist() == [2, 3]
    assert audit["grouped_brier"] == pytest.approx(audit["reliability"] - audit["resolution"] + audit["uncertainty"])
    assert audit["raw_brier"] == pytest.approx(audit["grouped_brier"] + audit["raw_minus_grouped"])


def test_month_stratified_bootstrap_is_reproducible_and_gini_is_auc_transform():
    actual = np.tile([0, 1], 24)
    score = np.linspace(.03, .99, len(actual))
    month = np.repeat(["2011-09", "2011-10"], 24)
    config = {"draws": 20, "seed": 73042, "confidence": .95}
    bounds, draws = bootstrap_metrics(month, actual, score, config)
    again, repeated = bootstrap_metrics(month, actual, score, config)
    assert bounds == again
    pd.testing.assert_frame_equal(draws, repeated)
    assert np.allclose(draws.gini, 2 * draws.auc - 1)
