# Hyperparameter search — hiucd / sam_vitb (train on changed + unchanged)

Updated 2026-12-15 20:41, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.125, AUROC 0.738. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.130 | 22 | 0.141 | 1.42 (1.51) | 0.191 | 0.201 | 0.187 | 0.767 / 0.778 (0.786) | 0.284 / 0.298 (0.285) |
| trim20 | 0 | 0.120 | 8 | 0.133 | 1.48 (1.51) | 0.174 | 0.199 | 0.187 | 0.760 / 0.787 (0.786) | 0.272 / 0.299 (0.285) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.174 | 0.187 | 0.760 | 0.786 | 0.272 | 0.285 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.199 | 0.187 | 0.787 | 0.786 | 0.299 | 0.285 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.191 | 0.187 | 0.767 | 0.786 | 0.284 | 0.285 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.201 | 0.187 | 0.778 | 0.786 | 0.298 | 0.285 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
