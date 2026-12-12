# Stage B2 | Scorecard evidence and loan policy

## What changed

The scorecard learns bins on simulated accepted development loans. Adjacent numeric bins merge until their good-over-bad WOE respects the direction chosen on development. Missing values can keep their own fitted bin. A neutral unseen value contributes zero points. The API can explain the contributions that lowered a demo score.

Validation chooses each approval cutoff from the full set of observed PDs. Both the loss budget and assumed loss given default affect the cutoff. The historical holdout measures expected and realised proxy loss under the frozen cutoffs. Monthly metrics, feature PSI and the reliability table show changes that a pooled AUC can miss.

## Interview questions

1. **Why does a negative WOE coefficient make sense?** Good-over-bad WOE rises when an application bin has relatively more paid loans. The model predicts default log odds, so higher WOE normally lowers those odds. The point formula reverses log-odds direction, giving higher scores to lower estimated risk.
2. **Why can holdout expected loss exceed the validation budget?** The rule constrains the principal-weighted PD of approved validation loans. When the mix of scores or loan sizes changes in the holdout, the same cutoff can produce a different weighted PD. The realised loss proxy also depends on which loans charge off.
3. **What does the Brier decomposition tell you?** Reliability describes agreement between average PD and observed rates within bins. Resolution describes how far bin default rates differ from overall prevalence. Uncertainty describes outcome variance. The decomposition is exact for bin-mean forecasts, with an explicit adjustment to connect it to raw PDs.

## Break-it exercises

1. Score the synthetic request with an unseen employment category and predict what happens to its employment-length contribution.
2. Try allowing the validation cutoff search to split ties in the fixture. Compare its approved principal with what the API can actually approve using a single PD threshold.
3. Keep the 6% budget and increase LGD from 40% to 60%. Explain why the cutoff and approval rate change and check the saved sweep.

## Five-line whiteboard sketch

```text
Development loans → simulated acceptance → quantile and categorical bins
Adjacent merges → WOE, IV, logistic coefficients → points and reason codes
Validation scores + assumed LGD → principal-weighted loss → frozen cutoff grid
Retrospective holdout → AUC, KS, Gini, calibration, vintages and feature PSI
Frozen cutoffs → approval and loss-proxy sensitivity by scenario
```
