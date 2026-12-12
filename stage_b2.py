"""Fit and audit the preregistered retrospective LendingClub Stage B2 scorecard."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from fetch_data import checksum
from model_artifact import write_manifest
from scorecard import NUMERIC, WOE_PSEUDOCOUNT
from stage_b2_metrics import (
    bootstrap_metrics,
    month_metrics,
    per_feature_psi,
    reliability,
    scorecard_tables,
    select_cutoff,
    validation_frontier,
)
from train import ROOT, fit_scorecards, load_loans, loan_policy, metrics, psi

PROTOCOL = "protocols/stage-b2-v2.json"
LOCK = "requirements-lock.txt"
SOURCES = "data-sources.json"
ARCHIVE = "LoanStats3a.zip"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def save(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, frame):
    frame.to_csv(path, index=False, mode="x", lineterminator="\n")


def provenance(protocol_bytes, protocol, sources):
    if git("status", "--porcelain"):
        raise ValueError("Commit the protocol and implementation before running Stage B2.")
    protocol_commit = git("log", "-1", "--format=%H", "--", PROTOCOL).decode().strip()
    if not protocol_commit or git("show", f"{protocol_commit}:{PROTOCOL}") != protocol_bytes:
        raise ValueError("The runtime protocol differs from the committed freeze.")
    archive = ROOT / "data" / ARCHIVE
    if checksum(archive) != sources[ARCHIVE]["sha256"]:
        raise ValueError("LoanStats3a differs from the pinned dataset. Run python fetch_data.py.")
    if protocol["woe"]["pseudocount_per_class_per_fitted_bin"] != WOE_PSEUDOCOUNT:
        raise ValueError("The model WOE smoothing differs from the frozen protocol.")
    return {
        "dataset": "LendingClub LoanStats3a", "study_status": "retrospective",
        "command": [Path(sys.executable).name, *sys.orig_argv[1:]],
        "git_commit": git("rev-parse", "HEAD").decode().strip(), "started_at_utc": utc_now(),
        "protocol": {"path": PROTOCOL, "commit": protocol_commit,
                     "sha256": hashlib.sha256(protocol_bytes).hexdigest()},
        "input": {"archive": ARCHIVE, **sources[ARCHIVE], "manifest_sha256": checksum(ROOT / SOURCES)},
        "seeds": {"development_mask": protocol["model"]["seed"], "bootstrap": protocol["bootstrap"]["seed"]},
        "environment": {"python": sys.version, "platform": platform.platform(), "lock": LOCK,
                        "lock_sha256": checksum(ROOT / LOCK),
                        "packages": {name: metadata.version(name) for name in
                                     ("numpy", "pandas", "scipy", "scikit-learn", "joblib")}},
    }


def split_loans(data, config):
    val_start, test_start = pd.Timestamp(config["validation_start"]), pd.Timestamp(config["holdout_start"])
    test_stop = pd.Timestamp(config["holdout_end"]) + pd.offsets.MonthBegin()
    development = data.loc[data.issued < val_start]
    validation = data.loc[data.issued.ge(val_start) & data.issued.lt(test_start)]
    holdout = data.loc[data.issued.ge(test_start) & data.issued.lt(test_stop)]
    counts = dict(zip(("development", "validation", "holdout"), map(len, (development, validation, holdout)), strict=True))
    if counts != config["expected_counts"] or sum(counts.values()) != len(data):
        raise ValueError(f"Pinned temporal cohorts differ from the registered split: {counts}")
    return development, validation, holdout


def freeze_development(run, development, validation, protocol):
    woe, baseline, model, accepted = fit_scorecards(development, seed=protocol["model"]["seed"], monotonic=True,
                                                    quantiles=protocol["woe"]["initial_quantiles"])
    tables = scorecard_tables(woe, model)
    if len(tables["monotonic-woe.csv"]) != len(NUMERIC) or not tables["monotonic-woe.csv"].monotonic.all():
        raise ValueError("Numeric WOE monotonicity failed before holdout evaluation.")
    for filename, table in tables.items():
        write_csv(run / filename, table)
    validation_pd = model.predict_proba(woe.transform(validation))[:, 1]
    frontier = validation_frontier(validation.loan_amnt, validation_pd)
    write_csv(run / "validation-frontier.csv", frontier)
    decision = protocol["decision"]
    grid = []
    for lgd in decision["lgd_values"]:
        for budget in decision["loss_budgets"]:
            cutoff = select_cutoff(frontier, budget, lgd)
            grid.append({"assumed_lgd": lgd, "validation_expected_loss_budget": budget,
                         "validation": loan_policy(validation.loan_amnt, validation_pd, validation.default,
                                                   cutoff, lgd=lgd)})
    primary = next(row for row in grid if (row["assumed_lgd"], row["validation_expected_loss_budget"]) ==
                   (decision["primary_lgd"], decision["primary_budget"]))
    model_path = run / "scorecard.joblib"
    joblib.dump({"woe": woe, "model": model, "cutoff": primary["validation"]["cutoff"],
                 "model_basis": "historical_funded_loans_simulated_fuzzy_parceling"}, model_path)
    model_hash = write_manifest(model_path)
    freeze = {"frozen_at_utc": utc_now(), "accepted_development": len(accepted),
              "simulated_rejects_development": len(development) - len(accepted),
              "model_sha256": model_hash, "validation_frontier_sha256": checksum(run / "validation-frontier.csv"),
              "development_diagnostic_sha256": {name: checksum(run / name) for name in tables},
              "primary_policy": primary, "validation_selected_policies": grid}
    save(run / "validation-freeze.json", freeze)
    return woe, baseline, model, tables, freeze


def evaluate_holdout(run, development, holdout, woe, baseline, model, freeze, protocol):
    reference_pd = model.predict_proba(woe.transform(development))[:, 1]
    features = woe.transform(holdout)
    holdout_pd, baseline_pd = model.predict_proba(features)[:, 1], baseline.predict_proba(features)[:, 1]
    actual = holdout.default.to_numpy()
    month = holdout.issued.dt.strftime("%Y-%m").to_numpy()
    discrimination = {"fuzzy_parceling": metrics(actual, holdout_pd), "accepted_only": metrics(actual, baseline_pd)}
    intervals, draws = bootstrap_metrics(month, actual, holdout_pd, protocol["bootstrap"])
    monthly = month_metrics(month, actual, holdout_pd)
    calibration, brier = reliability(actual, holdout_pd, protocol["calibration"]["bins"])
    drift, features_drift = per_feature_psi(woe, development, holdout, protocol["stability"]["psi_pseudocount"])
    score_psi, score_bins = psi(reference_pd, holdout_pd)

    for filename, table in {"bootstrap-draws.csv": draws, "monthly-stability.csv": monthly,
                            "calibration-reliability.csv": calibration, "feature-psi.csv": drift,
                            "feature-psi-bins.csv": features_drift, "score-psi-bins.csv": score_bins}.items():
        write_csv(run / filename, table)
    sensitivity = []
    for row in freeze["validation_selected_policies"]:
        lgd, cutoff = row["assumed_lgd"], row["validation"]["cutoff"]
        holdout_result = loan_policy(holdout.loan_amnt, holdout_pd, holdout.default, cutoff, lgd=lgd)
        sensitivity.append({**row, "holdout": holdout_result})
    write_csv(run / "loss-policy-sweep.csv", pd.json_normalize(sensitivity, sep="_"))
    decision = protocol["decision"]
    primary = next(row for row in sensitivity if (row["assumed_lgd"], row["validation_expected_loss_budget"]) ==
                   (decision["primary_lgd"], decision["primary_budget"]))
    return {"model_comparison": discrimination, "fuzzy_minus_accepted_auc":
            discrimination["fuzzy_parceling"]["auc"] - discrimination["accepted_only"]["auc"],
            "fuzzy_bootstrap_95_percent": intervals, "calibration": brier, "score_psi": score_psi,
            "feature_psi": drift.to_dict(orient="records"), "monthly_stability": monthly.to_dict(orient="records"),
            "expected_loss_primary": primary, "loss_policy_sensitivity": sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New append-only result directory inside runtime/.")
    args = parser.parse_args()
    run = args.output.resolve()
    if not run.is_relative_to((ROOT / "runtime").resolve()) or run == (ROOT / "runtime").resolve():
        parser.error("Use a new output directory inside runtime/.")
    protocol_bytes = (ROOT / PROTOCOL).read_bytes()
    protocol = json.loads(protocol_bytes)
    sources = json.loads((ROOT / SOURCES).read_bytes())
    record = provenance(protocol_bytes, protocol, sources)
    run.mkdir(parents=True, exist_ok=False)
    save(run / "run-start.json", record)
    development, validation, holdout = split_loans(load_loans(), protocol["split"])
    woe, baseline, model, tables, freeze = freeze_development(run, development, validation, protocol)
    save(run / "holdout-evaluation-start.json", {"started_at_utc": utc_now(), "status": "retrospective",
                                                "validation_freeze_sha256": checksum(run / "validation-freeze.json")})
    print(f"Froze binning, models and {len(freeze['validation_selected_policies'])} policy scenarios. "
          "Evaluating the retrospective holdout.", flush=True)
    results = evaluate_holdout(run, development, holdout, woe, baseline, model, freeze, protocol)
    save(run / "metrics.json", {
        "provenance": record, "split": protocol["split"],
        "accepted_development": freeze["accepted_development"],
        "simulated_rejects_development": freeze["simulated_rejects_development"],
        "development_information_value": tables["information-value.csv"].to_dict(orient="records"),
        "coefficient_sign_audit": tables["coefficients.csv"].to_dict(orient="records"),
        "monotonic_woe_audit": tables["monotonic-woe.csv"].to_dict(orient="records"), **results,
    })
    files = sorted(path for path in run.iterdir() if path.suffix in {".json", ".csv", ".sha256"})
    save(run / "run.json", {**record, "finished_at_utc": utc_now(), "holdout_evaluations": 1,
                           "evidence_sha256": {path.name: checksum(path) for path in files}})
    print(f"Finished Stage B2. Evidence in {run.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
