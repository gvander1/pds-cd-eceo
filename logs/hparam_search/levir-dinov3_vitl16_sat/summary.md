# Hyperparameter search — levir / dinov3_vitl16_sat (train on changed + unchanged)

Updated 2026-12-16 09:59, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.340, AUROC 0.935. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.262 | 0 | 0.313 | 1.86 (1.94) | 0.267 | 0.310 | 0.328 | 0.886 / 0.922 (0.929) | 0.349 / 0.420 (0.435) |
| trim20 | 0 | 0.301 | 0 | 0.330 | 2.14 (1.94) | 0.296 | 0.320 | 0.328 | 0.910 / 0.927 (0.929) | 0.390 / 0.430 (0.435) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.296 | 0.328 | 0.910 | 0.929 | 0.390 | 0.435 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.320 | 0.328 | 0.927 | 0.929 | 0.430 | 0.435 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.267 | 0.328 | 0.886 | 0.929 | 0.349 | 0.435 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.310 | 0.328 | 0.922 | 0.929 | 0.420 | 0.435 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
