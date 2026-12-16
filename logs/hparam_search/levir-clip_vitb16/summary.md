# Hyperparameter search — levir / clip_vitb16 (train on changed + unchanged)

Updated 2026-12-15 22:58, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.091, AUROC 0.778. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.065 | 22 | 0.084 | 1.12 (1.26) | 0.068 | 0.090 | 0.105 | 0.607 / 0.708 (0.764) | 0.131 / 0.169 (0.194) |
| trim20 | 0 | 0.060 | 0 | 0.077 | 1.12 (1.26) | 0.065 | 0.090 | 0.105 | 0.608 / 0.728 (0.764) | 0.131 / 0.171 (0.194) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.065 | 0.105 | 0.608 | 0.764 | 0.131 | 0.194 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.090 | 0.105 | 0.728 | 0.764 | 0.171 | 0.194 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.068 | 0.105 | 0.607 | 0.764 | 0.131 | 0.194 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.090 | 0.105 | 0.708 | 0.764 | 0.169 | 0.194 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
