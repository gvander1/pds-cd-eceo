# Raw baseline under domain gaps on T2 — hiucd / dinov3_vitb16

| split | preset | AP | AUROC | loss unchanged (vs none) | loss changed | contrast |
|---|---|---|---|---|---|---|
| test | none | 0.5249 | 0.9110 | 0.0544 (+0%) | 0.1299 | 2.39 |
| test | colour_current | 0.5240 | 0.9107 | 0.0550 (+1%) | 0.1305 | 2.37 |
| test | colour_strong | 0.5135 | 0.9090 | 0.0568 (+4%) | 0.1310 | 2.31 |
| test | colour_very_strong | 0.4682 | 0.9014 | 0.0625 (+15%) | 0.1322 | 2.11 |
| test | blur1.5 | 0.5164 | 0.9105 | 0.0569 (+5%) | 0.1311 | 2.30 |
| test | blur3 | 0.4014 | 0.8753 | 0.0817 (+50%) | 0.1392 | 1.71 |
| test | haze0.3 | 0.5242 | 0.9105 | 0.0548 (+1%) | 0.1297 | 2.37 |
| test | misreg4 | 0.4450 | 0.8918 | 0.0672 (+23%) | 0.1337 | 1.99 |
| test | misreg8 | 0.2950 | 0.8618 | 0.0763 (+40%) | 0.1384 | 1.81 |
| test | noise0.05 | 0.4704 | 0.8984 | 0.0665 (+22%) | 0.1335 | 2.01 |
