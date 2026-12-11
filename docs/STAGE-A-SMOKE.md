# Stage A smoke protocol

This fixture covers 1200 generated application rows. Seed 42. Fit the existing WOE transform and logistic classifier on the first 960 rows. The fixed 0.5 smoke cutoff exists for API exercise. Score an application from the last 240 through the verified artifact.

The run checks the production-shaped entry points on fixture inputs. Historical benchmark JSON stays archived and available for comparison. This smoke command uses no external training dataset.

```sh
python smoke_train.py --output runtime/stage-a-smoke
```
