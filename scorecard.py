import numpy as np
import pandas as pd

NUMERIC = ["loan_amnt", "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
           "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "term"]
CATEGORICAL = ["home_ownership", "verification_status", "purpose", "emp_length"]
FEATURES = NUMERIC + CATEGORICAL


class WeightOfEvidence:
    """Learn smoothed log good-to-bad ratios within each development bin."""

    def _bins(self, data, feature):
        if feature in NUMERIC:
            values = pd.to_numeric(data[feature], errors="coerce")
            return pd.cut(values, self.edges[feature], labels=False).fillna(-1)
        return data[feature].fillna("<missing>").astype(str)

    def fit(self, data, default):
        self.edges = {}
        self.weights = {}
        for feature in FEATURES:
            if feature in NUMERIC:
                quantiles = data[feature].quantile([.1, .2, .4, .6, .8, .9]).dropna()
                self.edges[feature] = [-np.inf, *sorted(set(quantiles)), np.inf]
            counts = default.groupby(self._bins(data, feature)).agg(["count", "sum"])
            bad = counts["sum"] + .5
            good = counts["count"] - counts["sum"] + .5
            self.weights[feature] = np.log((good / good.sum()) / (bad / bad.sum())).to_dict()
        return self

    def transform(self, data):
        return pd.DataFrame({
            feature: self._bins(data, feature).map(self.weights[feature]).fillna(0.0)
            for feature in FEATURES
        }, index=data.index)
