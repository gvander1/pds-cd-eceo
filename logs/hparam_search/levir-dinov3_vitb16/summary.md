# Hyperparameter search — levir / dinov3_vitb16 (train on changed + unchanged)

Updated 2026-12-15 22:06, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.260, AUROC 0.914. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.179 | 12 | 0.273 | 1.73 (2.18) | 0.158 | 0.243 | 0.259 | 0.769 / 0.877 (0.899) | 0.231 / 0.327 (0.366) |
| trim20 | 0 | 0.237 | 38 | 0.279 | 1.98 (2.18) | 0.214 | 0.243 | 0.259 | 0.810 / 0.850 (0.899) | 0.305 / 0.345 (0.366) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.214 | 0.259 | 0.810 | 0.899 | 0.305 | 0.366 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.243 | 0.259 | 0.850 | 0.899 | 0.345 | 0.366 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.158 | 0.259 | 0.769 | 0.899 | 0.231 | 0.366 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.243 | 0.259 | 0.877 | 0.899 | 0.327 | 0.366 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
