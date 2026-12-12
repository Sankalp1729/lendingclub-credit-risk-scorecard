from os import environ
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_artifact import ModelIntegrityError, load_model
from scorecard import FEATURES, adverse_reasons, point_contributions, score_points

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


class ReasonCode(BaseModel):
    code: str
    feature: str
    points_contribution: float


class ScoreResult(BaseModel):
    probability_of_default: float
    score: int
    approved_in_demo: bool
    reason_codes: list[ReasonCode]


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


@app.post("/score", response_model=ScoreResult)
def score(loan: Loan):
    artifact = bundle()
    values = artifact["woe"].transform(pd.DataFrame([loan.model_dump()], columns=FEATURES))
    model = artifact["model"]
    probability = float(model.predict_proba(values)[0, 1])
    contributions = point_contributions(values.iloc[0].to_numpy(), model.coef_[0])
    cutoff = artifact["cutoff"]
    return {"probability_of_default": probability, "score": score_points(probability),
            "approved_in_demo": cutoff is not None and probability <= cutoff,
            "reason_codes": adverse_reasons(FEATURES, contributions)}


@app.get("/", include_in_schema=False)
def browser_tester():
    from fastapi.responses import RedirectResponse

    return RedirectResponse("/docs")
