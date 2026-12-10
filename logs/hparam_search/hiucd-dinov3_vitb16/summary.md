# Hyperparameter search — hiucd / dinov3_vitb16 (train on changed + unchanged)

Updated 2026-12-10 07:29, 30 runs. Score = val metric, mean of the last 5 epochs.

**Encoder alone (raw)**: val AP 0.336, AUROC 0.886. Δ = model − raw.

## Decisions

- Stage 0: seed noise (sd of val AP) = 0.003; single-run differences below 0.005 are noise.
- Stage 0: encoder_final_norm = **False** (AP 0.276 with vs 0.277 without)
- Stage 2: lr: socle value kept (best {'lr': 0.001}: +0.004 vs socle <= noise 0.005)
- Stage 2: pct_start: socle value kept (best {'pct_start': 0.3}: +0.002 vs socle <= noise 0.005)
- Stage 2: epochs: socle value kept (best {'epochs': 50}: -0.002 vs socle <= noise 0.005)
- Stage 2: layers: socle value kept (best {'n_encoder_layers': 1, 'n_decoder_layers': 3}: -0.002 vs socle <= noise 0.005)
- Stage 2: regularisation grid: dropout [0.0, 0.1], weight_decay [0.01, 0.05], augment [False, True]
- Stage 3: top 1 = 01-lr (lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0)
- Stage 3: top 2 = 04-pct_start (lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0)
- Stage 3: top 3 = 03-weight_decay (lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0)

## Stage 0 — socle, seed noise, encoder_final_norm

| run | config | AP | ΔAP | AUROC | ΔAUROC | seeds | AP > raw |
|---|---|---|---|---|---|---|---|
| socle-norm0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.277 ± 0.003 | -0.059 | 0.853 | -0.033 | 0,1,2 | 0/3 |
| socle-norm1 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=1 | 0.276 ± 0.003 | -0.061 | 0.851 | -0.035 | 0,1,2 | 0/3 |

## Stage 1 — one factor at a time (seed 0)

| run | config | AP | ΔAP | AUROC | ΔAUROC | seeds | AP > raw |
|---|---|---|---|---|---|---|---|
| 01-lr | lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.282 | -0.055 | 0.867 | -0.019 | 0 | 0/1 |
| 04-pct_start | lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.280 | -0.056 | 0.854 | -0.032 | 0 | 0/1 |
| 03-weight_decay | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.278 | -0.058 | 0.851 | -0.035 | 0 | 0/1 |
| 02-weight_decay | lr=0.0003 wd=0 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.278 | -0.058 | 0.851 | -0.035 | 0 | 0/1 |
| 11-dropout | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.1 aug=0 norm=0 | 0.278 | -0.059 | 0.852 | -0.034 | 0 | 0/1 |
| 05-epochs | lr=0.0003 wd=0.01 pct=0.1 ep=50 L=3/3 drop=0 aug=0 norm=0 | 0.276 | -0.060 | 0.871 | -0.015 | 0 | 0/1 |
| 13-augment | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=1 norm=0 | 0.276 | -0.060 | 0.859 | -0.028 | 0 | 0/1 |
| 10-layers | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=1/3 drop=0 aug=0 norm=0 | 0.276 | -0.061 | 0.850 | -0.036 | 0 | 0/1 |
| 00-lr | lr=0.0001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.275 | -0.061 | 0.863 | -0.023 | 0 | 0/1 |
| 07-layers | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=1/1 drop=0 aug=0 norm=0 | 0.274 | -0.062 | 0.847 | -0.039 | 0 | 0/1 |
| 12-dropout | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.2 aug=0 norm=0 | 0.274 | -0.063 | 0.853 | -0.033 | 0 | 0/1 |
| 06-epochs | lr=0.0003 wd=0.01 pct=0.1 ep=200 L=3/3 drop=0 aug=0 norm=0 | 0.273 | -0.064 | 0.838 | -0.048 | 0 | 0/1 |
| 08-layers | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=6/6 drop=0 aug=0 norm=0 | 0.271 | -0.065 | 0.870 | -0.016 | 0 | 0/1 |
| 09-layers | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/1 drop=0 aug=0 norm=0 | 0.268 | -0.068 | 0.848 | -0.039 | 0 | 0/1 |

## Stage 2 — combinations (seed 0)

| run | config | AP | ΔAP | AUROC | ΔAUROC | seeds | AP > raw |
|---|---|---|---|---|---|---|---|
| grid-drop0.1-wd0.05-aug0 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0.1 aug=0 norm=0 | 0.278 | -0.059 | 0.852 | -0.035 | 0 | 0/1 |
| grid-drop0-wd0.05-aug1 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=1 norm=0 | 0.276 | -0.060 | 0.859 | -0.028 | 0 | 0/1 |
| grid-drop0.1-wd0.01-aug1 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.1 aug=1 norm=0 | 0.274 | -0.062 | 0.857 | -0.029 | 0 | 0/1 |
| grid-drop0.1-wd0.05-aug1 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0.1 aug=1 norm=0 | 0.274 | -0.062 | 0.857 | -0.030 | 0 | 0/1 |

## Stage 3 — top configs over 3 seeds

| run | config | AP | ΔAP | AUROC | ΔAUROC | seeds | AP > raw |
|---|---|---|---|---|---|---|---|
| 01-lr | lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.281 ± 0.001 | -0.056 | 0.867 | -0.019 | 0,1,2 | 0/3 |
| 04-pct_start | lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.278 ± 0.003 | -0.059 | 0.854 | -0.032 | 0,1,2 | 0/3 |
| 03-weight_decay | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.278 ± 0.004 | -0.059 | 0.853 | -0.033 | 0,1,2 | 0/3 |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| socle-norm0: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.462 | 0.525 | 0.902 | 0.911 | 0.477 | 0.533 |
| socle-norm0: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 1 | 0.465 | 0.525 | 0.901 | 0.911 | 0.471 | 0.533 |
| socle-norm0: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 2 | 0.467 | 0.525 | 0.901 | 0.911 | 0.476 | 0.533 |
| 03-weight_decay: lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.462 | 0.525 | 0.902 | 0.911 | 0.477 | 0.533 |
| top3-03-weight_decay: lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 1 | 0.465 | 0.525 | 0.901 | 0.911 | 0.470 | 0.533 |
| top3-03-weight_decay: lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 2 | 0.468 | 0.525 | 0.901 | 0.911 | 0.474 | 0.533 |
| 04-pct_start: lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.460 | 0.525 | 0.901 | 0.911 | 0.474 | 0.533 |
| top2-04-pct_start: lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 1 | 0.463 | 0.525 | 0.900 | 0.911 | 0.467 | 0.533 |
| top2-04-pct_start: lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 2 | 0.467 | 0.525 | 0.900 | 0.911 | 0.471 | 0.533 |
| 01-lr: lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.468 | 0.525 | 0.905 | 0.911 | 0.483 | 0.533 |
| top1-01-lr: lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 1 | 0.469 | 0.525 | 0.903 | 0.911 | 0.476 | 0.533 |
| top1-01-lr: lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 2 | 0.465 | 0.525 | 0.903 | 0.911 | 0.473 | 0.533 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
