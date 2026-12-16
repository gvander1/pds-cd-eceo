# Hyperparameter search — levir / sam_vitb (train on changed + unchanged)

Updated 2026-12-16 06:42, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.202, AUROC 0.890. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.156 | 4 | 0.197 | 1.85 (2.17) | 0.158 | 0.191 | 0.198 | 0.808 / 0.855 (0.864) | 0.231 / 0.281 (0.292) |
| trim20 | 0 | 0.178 | 27 | 0.203 | 2.11 (2.17) | 0.178 | 0.198 | 0.198 | 0.834 / 0.860 (0.864) | 0.267 / 0.295 (0.292) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.178 | 0.198 | 0.834 | 0.864 | 0.267 | 0.292 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.198 | 0.198 | 0.860 | 0.864 | 0.295 | 0.292 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.158 | 0.198 | 0.808 | 0.864 | 0.231 | 0.292 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.191 | 0.198 | 0.855 | 0.864 | 0.281 | 0.292 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
