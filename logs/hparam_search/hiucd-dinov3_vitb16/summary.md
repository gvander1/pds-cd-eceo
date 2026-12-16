# Hyperparameter search — hiucd / dinov3_vitb16 (train on changed + unchanged)

Updated 2026-12-15 12:11, 56 runs. Score = val metric, mean of the last 5 epochs.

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
- Stage 4: top 1 lr = const-lr3e-3 (confirmed on seeds 1, 2 and tested)
- Stage 4: top 2 lr = const-lr3e-5 (confirmed on seeds 1, 2 and tested)
- Stage 5: lr used = const-lr3e-3 (best 3-seed mean of stage 4, val AP at the best epoch)
- Stage 5: top 1 depth = layers-6-6 (confirmed on seeds 1, 2 and tested)
- Stage 5: top 2 depth = layers-1-1 (confirmed on seeds 1, 2 and tested)
- Stage 6: best trim = trim20 (confirmed on seeds 1, 2 and tested)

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

## Stage 4 — constant lr, early stopping on val AP (checkpoint of the best epoch)

Val AP at the best epoch is optimistic (max over epochs of a noisy curve): judge on test.

| run | config | val AP best ep | ΔAP val | best epochs | test AP | ΔAP test | test AUROC | ΔAUROC test | test F1 | ΔF1 test |
|---|---|---|---|---|---|---|---|---|---|---|
| const-lr3e-5 | lr=3e-05 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.330 ± 0.003 | -0.006 | 0,0,0 | 0.516 | -0.009 | 0.910 | -0.001 | 0.527 | -0.006 |
| const-lr1e-4 | lr=0.0001 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.324 | -0.013 | 7 | - | - | - | - | - | - |
| const-lr3e-4 | lr=0.0003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.328 | -0.009 | 1 | - | - | - | - | - | - |
| const-lr1e-3 | lr=0.001 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.328 | -0.008 | 2 | - | - | - | - | - | - |
| const-lr3e-3 | lr=0.003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.336 ± 0.002 | +0.000 | 9,0,2 | 0.513 | -0.012 | 0.909 | -0.002 | 0.525 | -0.008 |

## Stage 5 — transformer depth, best stage-4 lr, early stopping on val AP

Val AP at the best epoch is optimistic (max over epochs of a noisy curve): judge on test.

| run | config | val AP best ep | ΔAP val | best epochs | test AP | ΔAP test | test AUROC | ΔAUROC test | test F1 | ΔF1 test |
|---|---|---|---|---|---|---|---|---|---|---|
| layers-3-3 | lr=0.003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0.336 ± 0.002 | +0.000 | 9,0,2 | 0.513 | -0.012 | 0.909 | -0.002 | 0.525 | -0.008 |
| layers-1-1 | lr=0.003 wd=0.01 pct=0.1 ep=40 L=1/1 drop=0 aug=0 norm=0 sched=constant | 0.342 ± 0.005 | +0.005 | 20,0,6 | 0.500 | -0.025 | 0.910 | -0.001 | 0.521 | -0.012 |
| layers-1-3 | lr=0.003 wd=0.01 pct=0.1 ep=40 L=1/3 drop=0 aug=0 norm=0 sched=constant | 0.328 | -0.008 | 24 | - | - | - | - | - | - |
| layers-6-6 | lr=0.003 wd=0.01 pct=0.1 ep=40 L=6/6 drop=0 aug=0 norm=0 sched=constant | 0.341 ± 0.005 | +0.005 | 7,0,2 | 0.522 | -0.003 | 0.910 | -0.001 | 0.532 | -0.001 |

## Stage 6 — trimmed loss and references (OneCycle lr 3e-4, 100 epochs, final model)

Contrast = loss changed / loss unchanged (val, last-5 mean): detection can improve only if it stays ABOVE the raw contrast. Stage-0 socle for comparison: contrast 1.61 (changed_loss.py), test AP 0.465.

| run | config | seeds | val AP | ΔAP | val AUROC | drop unch. | drop chg. | contrast (raw) | test AP | ΔAP test | test AUROC | ΔAUROC test | test F1 | ΔF1 test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trim10 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.1 | 0 | 0.300 | -0.036 | 0.861 | 25.6 % | 30.8 % | 1.71 (1.83) | - | - | - | - | - | - |
| trim20 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0,1,2 | 0.319 ± 0.004 | -0.017 | 0.873 | 24.8 % | 26.6 % | 1.79 (1.83) | 0.482 | -0.043 | 0.901 | -0.010 | 0.481 | -0.053 |
| trim30 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.3 | 0 | 0.317 | -0.019 | 0.878 | 22.1 % | 22.3 % | 1.83 (1.83) | - | - | - | - | - | - |
| ref-unchanged-only | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 UNCHANGED-ONLY | 0,1,2 | 0.387 ± 0.003 | +0.051 | 0.893 | 23.7 % | 23.5 % | 1.84 (1.83) | 0.506 | -0.019 | 0.909 | -0.002 | 0.513 | -0.020 |
| mlp-per-patch | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 arch=mlp | 0 | 0.290 | -0.046 | 0.860 | 32.6 % | 39.5 % | 1.65 (1.83) | 0.455 | -0.070 | 0.898 | -0.013 | 0.466 | -0.067 |

## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)

| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0 | 0.278 | 7 | 0.346 | 1.61 (1.83) | 0.462 | 0.521 | 0.525 | 0.902 / 0.913 (0.911) | 0.477 / 0.532 (0.533) |
| trim20 | 0 | 0.318 | 25 | 0.351 | 1.79 (1.83) | 0.479 | 0.508 | 0.525 | 0.901 / 0.907 (0.911) | 0.479 / 0.507 (0.533) |

## Test (threshold chosen on val)

| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |
|---|---|---|---|---|---|---|---|
| mlp-per-patch: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 arch=mlp | 0 | 0.455 | 0.525 | 0.898 | 0.911 | 0.466 | 0.533 |
| ref-unchanged-only: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 UNCHANGED-ONLY | 0 | 0.504 | 0.525 | 0.908 | 0.911 | 0.510 | 0.533 |
| ref-unchanged-only: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 UNCHANGED-ONLY | 1 | 0.503 | 0.525 | 0.909 | 0.911 | 0.514 | 0.533 |
| ref-unchanged-only: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 UNCHANGED-ONLY | 2 | 0.511 | 0.525 | 0.909 | 0.911 | 0.515 | 0.533 |
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.479 | 0.525 | 0.901 | 0.911 | 0.479 | 0.533 |
| trim20 (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 0 | 0.508 | 0.525 | 0.907 | 0.911 | 0.507 | 0.533 |
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 1 | 0.482 | 0.525 | 0.901 | 0.911 | 0.484 | 0.533 |
| trim20: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 trim=0.2 | 2 | 0.484 | 0.525 | 0.901 | 0.911 | 0.479 | 0.533 |
| base: lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.462 | 0.525 | 0.902 | 0.911 | 0.477 | 0.533 |
| base (best ep): lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0 | 0.521 | 0.525 | 0.913 | 0.911 | 0.532 | 0.533 |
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
| layers-1-1 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=1/1 drop=0 aug=0 norm=0 sched=constant | 0 | 0.512 | 0.525 | 0.912 | 0.911 | 0.529 | 0.533 |
| layers-1-1 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=1/1 drop=0 aug=0 norm=0 sched=constant | 1 | 0.512 | 0.525 | 0.909 | 0.911 | 0.527 | 0.533 |
| layers-1-1 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=1/1 drop=0 aug=0 norm=0 sched=constant | 2 | 0.475 | 0.525 | 0.908 | 0.911 | 0.507 | 0.533 |
| const-lr3e-3 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0 | 0.501 | 0.525 | 0.907 | 0.911 | 0.514 | 0.533 |
| const-lr3e-3 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 1 | 0.524 | 0.525 | 0.911 | 0.911 | 0.535 | 0.533 |
| const-lr3e-3 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 2 | 0.514 | 0.525 | 0.909 | 0.911 | 0.526 | 0.533 |
| layers-6-6 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=6/6 drop=0 aug=0 norm=0 sched=constant | 0 | 0.522 | 0.525 | 0.911 | 0.911 | 0.531 | 0.533 |
| layers-6-6 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=6/6 drop=0 aug=0 norm=0 sched=constant | 1 | 0.529 | 0.525 | 0.912 | 0.911 | 0.538 | 0.533 |
| layers-6-6 (best ep): lr=0.003 wd=0.01 pct=0.1 ep=40 L=6/6 drop=0 aug=0 norm=0 sched=constant | 2 | 0.515 | 0.525 | 0.909 | 0.911 | 0.527 | 0.533 |
| const-lr3e-5 (best ep): lr=3e-05 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 0 | 0.516 | 0.525 | 0.910 | 0.911 | 0.527 | 0.533 |
| const-lr3e-5 (best ep): lr=3e-05 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 1 | 0.516 | 0.525 | 0.910 | 0.911 | 0.526 | 0.533 |
| const-lr3e-5 (best ep): lr=3e-05 wd=0.01 pct=0.1 ep=40 L=3/3 drop=0 aug=0 norm=0 sched=constant | 2 | 0.517 | 0.525 | 0.910 | 0.911 | 0.527 | 0.533 |

Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.
