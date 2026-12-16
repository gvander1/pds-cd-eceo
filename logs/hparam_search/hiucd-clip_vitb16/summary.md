# Hyperparameter search — hiucd / clip_vitb16 (train on changed + unchanged)

Updated 2026-12-15 13:27, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.106, AUROC 0.733. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.107 | 7 | 0.128 | 1.16 (1.21) | 0.164 | 0.216 | 0.170 | 0.791 / 0.831 (0.806) | 0.269 / 0.321 (0.285) |
| trim20 | 0 | 0.095 | 2 | 0.106 | 1.17 (1.21) | 0.141 | 0.172 | 0.170 | 0.773 / 0.807 (0.806) | 0.251 / 0.287 (0.285) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.141 | 0.170 | 0.773 | 0.806 | 0.251 | 0.285 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.172 | 0.170 | 0.807 | 0.806 | 0.287 | 0.285 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.164 | 0.170 | 0.791 | 0.806 | 0.269 | 0.285 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.216 | 0.170 | 0.831 | 0.806 | 0.321 | 0.285 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
