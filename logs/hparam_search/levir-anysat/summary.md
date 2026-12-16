# Hyperparameter search — levir / anysat (train on changed + unchanged)

Updated 2026-12-16 00:41, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.137, AUROC 0.790. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.180 | 4 | 0.194 | 1.54 (1.30) | 0.194 | 0.216 | 0.148 | 0.862 / 0.859 (0.768) | 0.284 / 0.300 (0.218) |
| trim20 | 0 | 0.188 | 47 | 0.203 | 1.71 (1.30) | 0.215 | 0.220 | 0.148 | 0.873 / 0.875 (0.768) | 0.305 / 0.309 (0.218) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.215 | 0.148 | 0.873 | 0.768 | 0.305 | 0.218 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.220 | 0.148 | 0.875 | 0.768 | 0.309 | 0.218 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.194 | 0.148 | 0.862 | 0.768 | 0.284 | 0.218 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.216 | 0.148 | 0.859 | 0.768 | 0.300 | 0.218 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
