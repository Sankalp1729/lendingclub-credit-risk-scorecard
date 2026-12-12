# LendingClub Credit Risk Scorecard

## Problem

Fit a weight-of-evidence (WOE) logistic scorecard from application variables and evaluate its risk estimates and simulated approval decisions. The Chicago Booth archive supplies funded loans with a final status of Fully Paid or Charged Off. Charge-off is the default proxy. The retrospective holdout contains 7,691 loans issued from September to December 2011. [LoanStats3a source archive](https://github.com/ChicagoBoothML/DATA___LendingClub/blob/master/LoanStats3a.csv.zip)

## Decision

For each loss budget and assumed loss given default (LGD), choose the cutoff that approves the most validation principal within the expected-loss budget. The search considers every distinct validation PD and keeps tied scores together. Apply the cutoff to the holdout as set. Expected loss is `LGD × principal-weighted PD` on approved loans. The realised loss proxy substitutes the charge-off flag for PD.

At the primary 6% validation budget and 50% LGD, the cutoff was **0.24146**. It approved **82.00% of holdout loans** and **72.90% of holdout principal**. The holdout expected loss was **6.06%**, and the realised loss proxy was **6.18%** of approved principal.

| Assumed LGD at 6% validation budget | Validation cutoff | Holdout loans approved | Holdout principal approved | Holdout expected loss | Holdout realised loss proxy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40% | 0.34567 | 93.84% | 90.20% | 6.14% | 6.57% |
| **50%** | **0.24146** | **82.00%** | **72.90%** | **6.06%** | **6.18%** |
| 60% | 0.18094 | 70.97% | 60.75% | 6.22% | 6.28% |

The full sensitivity table covers validation budgets from 4% to 8% and LGDs from 40% to 60%. Each scenario has its own validation-selected cutoff. [Loss policy sensitivity](reports/stage-b2-2026-12-11/loss-policy-sweep.csv)

## Results

| Model on the retrospective holdout | ROC AUC | KS | Gini | Brier |
| --- | ---: | ---: | ---: | ---: |
| Monotone WOE logistic, accepted-only | 0.72519 | 0.33808 | 0.45039 | 0.12924 |
| Monotone WOE logistic, fuzzy parceling | 0.72522 | 0.33553 | 0.45045 | 0.12885 |
| Fuzzy parceling, 95% bootstrap interval | 0.711–0.740 | 0.314–0.369 | 0.422–0.481 | — |

The 2,000 bootstrap draws resample loans within each issue month and preserve month sizes. The intervals are conditional on the fitted model and observed months. The historical Phase 3 fuzzy model had AUC 0.72341 and a 0.24355 cutoff. Stage B2 uses monotone bins and a search over distinct validation scores. [Stage B2 report](reports/stage-b2-2026-12-11/summary.json) · [Historical Phase 3 metrics](artifacts/metrics.json)

### Bins, points and reasons

The development acceptance simulation masks 6,133 funded-loan outcomes. The numeric bins start at development quantiles and merge adjacent violations in the direction set by the accepted-development Spearman sign. Observed missing values retain a separate bin. Categorical levels retain learned WOE, and unseen levels fall back to zero. All 11 ordered numeric features passed the monotonicity check. All 15 fitted coefficients had the expected negative sign with good-over-bad WOE. Term had the highest development IV at 0.174. [Frozen protocol](protocols/stage-b2-v2.json) · [Information value](reports/stage-b2-2026-12-11/information-value.csv) · [Monotonicity](reports/stage-b2-2026-12-11/monotonic-woe.csv) · [Coefficient signs](reports/stage-b2-2026-12-11/coefficients.csv)

The API gives **600 points at 20:1 good-to-bad odds** and adds **50 points when those odds double**. It sums the intercept contribution and each bin's unrounded contribution, then rounds the total for display. `POST /score` also returns up to three negative contributions, ranked relative to neutral WOE. An observed missing-value bin can contribute points. The response includes the existing PD, score and demo approval flag. [Points per bin](artifacts/scorecard_points.csv) · [Verified synthetic API request](reports/stage-b2-2026-12-11/api-demo.json)

### Calibration and stability

Mean predicted PD was **15.50%**, while observed charge-offs were **17.27%**. The three occupied bins above 60% predicted PD contained 9, 3 and 1 loans. The grouped Brier decomposition gives reliability 0.000966, resolution 0.013931 and uncertainty 0.142855. These sum with the stated signs to the grouped Brier score of 0.129889. The saved report includes the within-bin adjustment for the raw Brier score. [Reliability table](reports/stage-b2-2026-12-11/calibration-reliability.csv) · [Calibration chart](reports/stage-b2-2026-12-11/calibration.png) · [Scikit-learn calibration reference](https://scikit-learn.org/stable/modules/calibration.html)

| Holdout issue month | Loans | Charge-off rate | AUC | KS |
| --- | ---: | ---: | ---: | ---: |
| September 2011 | 1,853 | 15.87% | 0.727 | 0.334 |
| October 2011 | 1,884 | 15.92% | 0.702 | 0.316 |
| November 2011 | 2,007 | 16.39% | 0.751 | 0.400 |
| December 2011 | 1,947 | 20.80% | 0.715 | 0.330 |

Score PSI was 0.0249. The largest feature PSIs in the fixed scorecard bins were verification status (0.1394) and purpose (0.1177). [Monthly results](reports/stage-b2-2026-12-11/monthly-stability.csv) · [Feature PSI](reports/stage-b2-2026-12-11/feature-psi.csv)

## What did not work

Simulated fuzzy parceling changed holdout AUC by only **+0.00003** against accepted-only and had a lower KS. The primary policy exceeded the 6% expected-loss budget on holdout despite meeting it on validation. Aggregate PD also fell below the realised charge-off rate.

## Limitations

The archive covers funded loans that reached one of two final statuses. Fuzzy parceling represents simulated rejects. The temporal split uses issue dates, and final outcomes come from the historical archive snapshot without an as-of label-availability reconstruction. Policy results apply assumed LGD to original loan principal. The example reason codes describe the demo model's point calculation.

## Reproduce

Use Python 3.11.9 and run the benchmark from a clean checkout.

```powershell
python -m pip install --require-hashes -r requirements-lock.txt
python fetch_data.py
python stage_b2.py --output runtime/stage-b2-reproduction
```

Point the API at the model from that run and start the local server.

```powershell
$env:CREDIT_MODEL_ARTIFACT = 'runtime/stage-b2-reproduction/scorecard.joblib'
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open the [FastAPI Swagger UI](http://127.0.0.1:8000/docs) or use a second PowerShell window.

```powershell
$body = @{loan_amnt = 9500; annual_inc = 65000; dti = 14.5; term = 36} | ConvertTo-Json -Compress
Invoke-RestMethod http://127.0.0.1:8000/score -Method Post -ContentType application/json -Body $body
```

The Dockerfile trains and serves a synthetic fixture model. The plotting script reads checksummed evaluation files. Install `requirements-stage-b2-plots.txt` and run `python stage_b2_report.py --run runtime/stage-b2-reproduction --output runtime/stage-b2-plots` to regenerate the calibration chart.

## Evidence and data terms

- [Stage B2 report and provenance](reports/stage-b2-2026-12-11/summary.json) · [Report generation receipt](reports/stage-b2-2026-12-11/report-run.json)
- [Historical Phase 3 results](artifacts/metrics.json) · [Historical approval-frontier and score-drift charts](artifacts/results.png)
- [Stage B2 learning notes](docs/LEARN/stage-b2.md) · [Stage A smoke protocol](docs/STAGE-A-SMOKE.md)

See source for LoanStats3a terms. The Chicago Booth mirror gives no explicit dataset licence. MIT applies to this project's code. [Chicago Booth data mirror](https://github.com/ChicagoBoothML/DATA___LendingClub)

Joblib deserializes pickle. Use model files and SHA-256 manifests from a trusted local training run. The API verifies the model bytes before loading them.

## AI assistance

Codex assisted with the code, documentation and tests and executed the recorded Stage B2 run. Its saved evidence records the source commit, protocol digest, environment and seeds.
