import numpy as np
import pandas as pd

NUMERIC = ["loan_amnt", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
           "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "term"]
CATEGORICAL = ["home_ownership", "verification_status", "purpose", "emp_length"]
FEATURES = NUMERIC + CATEGORICAL
QUANTILES = (.1, .2, .4, .6, .8, .9)
WOE_PSEUDOCOUNT = .5
MONOTONE_TOLERANCE = 1e-12
BASE_POINTS = 600
BASE_ODDS = 20
POINTS_TO_DOUBLE = 50
POINTS_FACTOR = POINTS_TO_DOUBLE / np.log(2)


def numeric(values):
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def monotone_edges(values, default, edges):
    present = values.notna()
    raw, outcomes = values[present], default[present]
    correlation = (raw.corr(outcomes, method="spearman")
                   if raw.nunique() >= 2 and outcomes.nunique() >= 2 else 0.)
    direction = -1 if correlation > 0 else 1
    codes = pd.cut(raw, edges, labels=False).to_numpy(dtype=int)
    n = len(edges) - 1
    count = np.bincount(codes, minlength=n).tolist()
    bad = np.bincount(codes, weights=outcomes, minlength=n).tolist()

    def merge(left):
        count[left] += count.pop(left + 1)
        bad[left] += bad.pop(left + 1)
        edges.pop(left + 1)

    while len(count) > 1 and 0 in count:
        merge(max(0, count.index(0) - 1))
    while len(count) > 1:
        local = np.log((np.asarray(count) - bad + WOE_PSEUDOCOUNT) / (np.asarray(bad) + WOE_PSEUDOCOUNT))
        violations = np.flatnonzero(direction * np.diff(local) < -MONOTONE_TOLERANCE)
        if not len(violations):
            break
        merge(int(violations[0]))
    return edges, ("ascending" if direction == 1 else "descending"), float(correlation)


def score_points(probability):
    odds = (1 - probability) / max(probability, 1e-12)
    return int(round(BASE_POINTS + POINTS_TO_DOUBLE * np.log2(max(odds, 1e-12) / BASE_ODDS)))


def base_contribution(intercept):
    return float(BASE_POINTS - POINTS_FACTOR * (np.log(BASE_ODDS) + intercept))


def point_contributions(woe, coefficients):
    return -POINTS_FACTOR * woe * coefficients


def adverse_reasons(features, contributions):
    """Return up to three score drivers relative to the neutral WOE baseline."""
    negative = [(feature, float(value)) for feature, value in zip(features, contributions, strict=True) if value < 0]
    negative.sort(key=lambda item: item[1])
    return [{"code": feature.upper(), "feature": feature, "points_contribution": value}
            for feature, value in negative[:3]]


class WeightOfEvidence:
    """Learn smoothed log good-to-bad ratios within each development bin."""

    def _bins(self, data, feature):
        if feature in NUMERIC:
            return pd.cut(numeric(data[feature]), self.edges[feature], labels=False).fillna(-1)
        return data[feature].fillna("<missing>").astype(str)

    def bin_labels(self, feature, key):
        if feature not in NUMERIC:
            return str(key)
        if key == -1:
            return "<missing>"
        lower, upper = self.edges[feature][int(key):int(key) + 2]
        return f"({float(lower)}, {float(upper)}]"

    def bin_membership(self, data, feature):
        bins = self._bins(data, feature)
        return bins.astype(object).where(bins.isin(self.weights[feature]), None)

    def fit(self, data, default, *, monotonic=False, quantiles=QUANTILES):
        self.edges = {}
        self.weights = {}
        self.bin_stats = {}
        self.audit = {}
        for feature in FEATURES:
            if feature in NUMERIC:
                values = numeric(data[feature])
                cuts = values.quantile(list(quantiles)).dropna()
                edges = [-np.inf, *sorted(set(cuts)), np.inf]
                if monotonic:
                    initial = len(edges) - 1
                    edges, direction, correlation = monotone_edges(values, default, edges)
                    self.audit[feature] = {"direction": direction, "spearman_with_default": correlation,
                                           "initial_ordered_bins": initial, "final_ordered_bins": len(edges) - 1}
                self.edges[feature] = edges
            counts = default.groupby(self._bins(data, feature)).agg(["count", "sum"])
            bad = counts["sum"] + WOE_PSEUDOCOUNT
            good = counts["count"] - counts["sum"] + WOE_PSEUDOCOUNT
            stats = pd.DataFrame({"count": counts["count"], "defaults": counts["sum"],
                                  "good_share": good / good.sum(), "bad_share": bad / bad.sum()})
            stats["woe"] = np.log(stats.good_share / stats.bad_share)
            self.bin_stats[feature] = stats
            self.weights[feature] = stats.woe.to_dict()
        return self

    def transform(self, data):
        return pd.DataFrame({
            feature: self._bins(data, feature).map(self.weights[feature]).fillna(0.0)
            for feature in FEATURES
        }, index=data.index)
