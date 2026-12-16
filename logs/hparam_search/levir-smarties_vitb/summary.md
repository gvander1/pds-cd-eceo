# Hyperparameter search — levir / smarties_vitb (train on changed + unchanged)

Updated 2026-12-15 23:43, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.074, AUROC 0.719. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.078 | 4 | 0.089 | 1.31 (1.30) | 0.098 | 0.116 | 0.096 | 0.728 / 0.777 (0.721) | 0.172 / 0.201 (0.165) |
| trim20 | 0 | 0.086 | 9 | 0.095 | 1.38 (1.30) | 0.108 | 0.127 | 0.096 | 0.761 / 0.791 (0.721) | 0.193 / 0.211 (0.165) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.108 | 0.096 | 0.761 | 0.721 | 0.193 | 0.165 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.127 | 0.096 | 0.791 | 0.721 | 0.211 | 0.165 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.098 | 0.096 | 0.728 | 0.721 | 0.172 | 0.165 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.116 | 0.096 | 0.777 | 0.721 | 0.201 | 0.165 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
