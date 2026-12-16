# Hyperparameter search — hiucd / dinov3_vits16 (train on changed + unchanged)

Updated 2026-12-15 11:22, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.287, AUROC 0.889. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.252 | 11 | 0.285 | 1.60 (1.82) | 0.411 | 0.468 | 0.495 | 0.891 / 0.905 (0.907) | 0.437 / 0.491 (0.509) |
| trim20 | 0 | 0.290 | 50 | 0.302 | 1.77 (1.82) | 0.447 | 0.464 | 0.495 | 0.895 / 0.899 (0.907) | 0.460 / 0.478 (0.509) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.447 | 0.495 | 0.895 | 0.907 | 0.460 | 0.509 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.464 | 0.495 | 0.899 | 0.907 | 0.478 | 0.509 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.411 | 0.495 | 0.891 | 0.907 | 0.437 | 0.509 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.468 | 0.495 | 0.905 | 0.907 | 0.491 | 0.509 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
