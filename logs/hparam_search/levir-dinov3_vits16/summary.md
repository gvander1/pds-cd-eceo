# Hyperparameter search — levir / dinov3_vits16 (train on changed + unchanged)

Updated 2026-12-15 21:14, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.182, AUROC 0.881. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.116 | 10 | 0.184 | 1.60 (2.02) | 0.129 | 0.185 | 0.198 | 0.751 / 0.848 (0.861) | 0.209 / 0.286 (0.298) |
| trim20 | 0 | 0.151 | 10 | 0.193 | 1.81 (2.02) | 0.172 | 0.201 | 0.198 | 0.791 / 0.858 (0.861) | 0.265 / 0.294 (0.298) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.172 | 0.198 | 0.791 | 0.861 | 0.265 | 0.298 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.201 | 0.198 | 0.858 | 0.861 | 0.294 | 0.298 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.129 | 0.198 | 0.751 | 0.861 | 0.209 | 0.298 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.185 | 0.198 | 0.848 | 0.861 | 0.286 | 0.298 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
