# Hyperparameter search — hiucd / anysat (train on changed + unchanged)

Updated 2026-12-15 15:55, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.098, AUROC 0.681. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.105 | 7 | 0.125 | 1.21 (1.26) | 0.152 | 0.208 | 0.162 | 0.715 / 0.770 (0.762) | 0.235 / 0.283 (0.243) |
| trim20 | 0 | 0.092 | 8 | 0.115 | 1.25 (1.26) | 0.135 | 0.188 | 0.162 | 0.711 / 0.774 (0.762) | 0.226 / 0.285 (0.243) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.135 | 0.162 | 0.711 | 0.762 | 0.226 | 0.243 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.188 | 0.162 | 0.774 | 0.762 | 0.285 | 0.243 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.152 | 0.162 | 0.715 | 0.762 | 0.235 | 0.243 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.208 | 0.162 | 0.770 | 0.762 | 0.283 | 0.243 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
