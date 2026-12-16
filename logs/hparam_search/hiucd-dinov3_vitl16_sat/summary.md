# Hyperparameter search — hiucd / dinov3_vitl16_sat (train on changed + unchanged)

Updated 2026-12-16 08:29, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.176, AUROC 0.784. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.189 | 22 | 0.218 | 1.39 (1.42) | 0.328 | 0.381 | 0.338 | 0.842 / 0.862 (0.856) | 0.335 / 0.406 (0.388) |
| trim20 | 0 | 0.198 | 32 | 0.217 | 1.48 (1.42) | 0.332 | 0.354 | 0.338 | 0.842 / 0.855 (0.856) | 0.357 / 0.388 (0.388) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.332 | 0.338 | 0.842 | 0.856 | 0.357 | 0.388 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.354 | 0.338 | 0.855 | 0.856 | 0.388 | 0.388 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.328 | 0.338 | 0.842 | 0.856 | 0.335 | 0.388 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.381 | 0.338 | 0.862 | 0.856 | 0.406 | 0.388 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
