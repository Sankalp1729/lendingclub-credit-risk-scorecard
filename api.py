from os import environ
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_artifact import ModelIntegrityError, load_model
from scorecard import FEATURES

app = FastAPI(title="Credit Risk Scorecard", version="1.0")


class Loan(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={"examples": [{"loan_amnt": 9500, "annual_inc": 65000, "dti": 14.5, "term": 36}]},
    )
    loan_amnt: float = Field(gt=0)
    annual_inc: float | None = Field(default=None, ge=0)
    dti: float | None = Field(default=None, ge=0)
    delinq_2yrs: float | None = Field(default=None, ge=0)
    inq_last_6mths: float | None = Field(default=None, ge=0)
    open_acc: float | None = Field(default=None, ge=0)
    pub_rec: float | None = Field(default=None, ge=0)
    revol_bal: float | None = Field(default=None, ge=0)
    revol_util: float | None = Field(default=None, ge=0)
    total_acc: float | None = Field(default=None, ge=0)
    term: int | None = Field(default=None, gt=0)
    home_ownership: str | None = None
    verification_status: str | None = None
    purpose: str | None = None
    emp_length: str | None = None


def bundle():
    path = Path(environ.get("CREDIT_MODEL_ARTIFACT", "artifacts/scorecard.joblib"))
    try:
        return load_model(Path(__file__).resolve().parent / path)
    except ModelIntegrityError as error:
        raise HTTPException(503, "The scorecard model failed integrity verification.") from error


@app.get("/health")
def health():
    bundle()
    return {"status": "ok"}


@app.post("/score")
def score(loan: Loan):
    artifact = bundle()
    values = artifact["woe"].transform(pd.DataFrame([loan.model_dump()], columns=FEATURES))
    probability = float(artifact["model"].predict_proba(values)[0, 1])
    # 600 points at good:bad odds of 20:1 and 50 points to double those odds.
    odds = (1 - probability) / max(probability, 1e-12)
    points = round(600 + 50 * np.log2(max(odds, 1e-12) / 20))
    return {"probability_of_default": probability, "score": int(points),
            "approved_in_demo": probability <= artifact["cutoff"]}


@app.get("/", include_in_schema=False)
def browser_tester():
    from fastapi.responses import RedirectResponse

    return RedirectResponse("/docs")
