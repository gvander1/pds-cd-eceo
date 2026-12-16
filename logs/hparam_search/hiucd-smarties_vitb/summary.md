# Hyperparameter search — hiucd / smarties_vitb (train on changed + unchanged)

Updated 2026-12-15 14:35, 2 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.101, AUROC 0.709. Δ = model − raw.

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.114 | 46 | 0.121 | 1.39 (1.37) | 0.160 | 0.165 | 0.223 | 0.759 / 0.769 (0.814) | 0.244 / 0.255 (0.303) |
| trim20 | 0 | 0.109 | 29 | 0.115 | 1.44 (1.37) | 0.153 | 0.200 | 0.223 | 0.756 / 0.786 (0.814) | 0.241 / 0.277 (0.303) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.153 | 0.223 | 0.756 | 0.814 | 0.241 | 0.303 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.200 | 0.223 | 0.786 | 0.814 | 0.277 | 0.303 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.160 | 0.223 | 0.759 | 0.814 | 0.244 | 0.303 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.165 | 0.223 | 0.769 | 0.814 | 0.255 | 0.303 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
