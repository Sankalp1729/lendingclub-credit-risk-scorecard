"""Train and score the Stage A synthetic credit fixture locally."""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api import app
from model_artifact import write_manifest
from scorecard import CATEGORICAL, NUMERIC, WeightOfEvidence

SEED = 42
ROWS = 1200


def smoke(output):
    rng = np.random.default_rng(SEED)
    data = pd.DataFrame({name: rng.integers(1, 50, ROWS) for name in NUMERIC})
    data["loan_amnt"] = rng.integers(1000, 25000, ROWS)
    data["annual_inc"] = rng.integers(25000, 140000, ROWS)
    data["term"] = rng.choice([36, 60], ROWS)
    for name in CATEGORICAL:
        data[name] = rng.choice(["group_a", "group_b", "group_c"], ROWS)
    labels = (rng.random(ROWS) < (.05 + data.dti / 100)).astype(int)
    development, validation = data.iloc[:960], data.iloc[960:]
    woe = WeightOfEvidence().fit(development, labels.iloc[:960])
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(woe.transform(development), labels.iloc[:960])
    output.mkdir(parents=True)
    path = output / "scorecard.joblib"
    joblib.dump({"woe": woe, "model": model, "cutoff": .50, "model_basis": "synthetic_fixture"}, path)
    checksum = write_manifest(path)
    os.environ["CREDIT_MODEL_ARTIFACT"] = str(path.resolve())
    with TestClient(app) as client:
        client.get("/health").raise_for_status()
        result = client.post("/score", json=json.loads(validation.iloc[0].to_json()))
        result.raise_for_status()
        assert 0 <= result.json()["probability_of_default"] <= 1
    print(json.dumps({"data_basis": "synthetic smoke fixture", "seed": SEED, "rows": len(data),
                      "train_rows": len(development), "api_score": "pass", "model_sha256": checksum}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    smoke(parser.parse_args().output)
