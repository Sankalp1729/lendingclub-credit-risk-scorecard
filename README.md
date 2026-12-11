# Credit Risk Scorecard with Reject Inference

A weight-of-evidence logistic scorecard with an XGBoost benchmark, TreeSHAP explanations, score monitoring, experiment tracking and a FastAPI endpoint.

## Data and evaluation

The [Chicago Booth LendingClub archive](https://github.com/ChicagoBoothML/DATA___LendingClub/blob/master/LoanStats3a.csv.zip) supplies 37,178 funded loans whose final status was Fully Paid or Charged Off. The latest 7,691 loans, from September through December 2011, form the temporal holdout. The model uses application information. Grade, interest rate and later payments are excluded.

To study selection bias, an underwriting rule masks 6,133 development outcomes. Fuzzy parceling assigns weighted positive and negative labels to those simulated rejects using the accepted-model probabilities and a 1.25 risk multiplier. The holdout uses observed outcomes from funded loans. The simulation cannot validate predictions for actual rejected applicants.

Simulated reject inference provided no holdout AUC lift. Accepted-only AUC was 0.7234121, compared with 0.7234091 for fuzzy parceling.

| Model | Holdout ROC AUC | KS | Gini | Brier score |
| --- | ---: | ---: | ---: | ---: |
| WOE logistic, accepted-only | 0.7234 | 0.3314 | 0.4468 | 0.12955 |
| WOE logistic, fuzzy parceling | 0.7234 | 0.3315 | 0.4468 | 0.12916 |
| XGBoost on WOE features | 0.7214 | 0.3269 | 0.4427 | 0.12991 |

Score PSI was 0.0225 between development and the holdout. The largest validation approval share within a 6% expected-loss budget, computed with fixed 50% loss given default (LGD), set a probability cut-off of 0.2435. On holdout, this approved 82.8% of applications and 74.4% of principal. Expected loss was 6.09% of approved principal at fixed 50% LGD. Realised charge-offs valued at fixed 50% LGD yield a 6.40% loss proxy.

## Run

```powershell
python -m pip install -r requirements.txt
python fetch_data.py
python train.py
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [FastAPI Swagger UI](http://127.0.0.1:8000/docs). In another PowerShell window, run the sample below.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/score -Method Post -ContentType application/json -InFile artifacts/example.json
```

The Dockerfile packages the trained model and API. Build with `docker build -t credit-scorecard .` and run with `docker run --rm -p 127.0.0.1:8000:8000 credit-scorecard`. The API was exercised locally through its ASGI interface. Docker execution requires a Docker installation.

## Evidence

- [Full metrics](artifacts/metrics.json)
- TreeSHAP feature importance after a training run in `artifacts/shap_importance.csv`
- Drift bins after a training run in `artifacts/psi_bins.csv`
- Validation approval frontier after a training run in `artifacts/validation_approval_frontier.csv`
- [Approval-frontier and score-drift charts](artifacts/results.png)
- `artifacts/mlruns/` holds the three MLflow experiment records.

## Standalone checkout

The data fetcher restores and verifies the benchmark inputs before training. The aggregate JSON and chart are saved evaluations. The interview bundle includes ignored fitted artifacts for demos. A fresh checkout uses the training command above to create its own artifacts.

## AI assistance

Codex assisted with code and documentation. Results come from saved local experiments. GitHub workflow files are configuration.
