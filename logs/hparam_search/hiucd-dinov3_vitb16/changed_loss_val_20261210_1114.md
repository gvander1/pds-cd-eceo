# Feature loss on changed vs unchanged val patches

2026-12-10 11:16. Unchanged patch = no changed pixel (225504 patches); changed patch = >= 50% changed pixels (13218 patches); mixed patches excluded.

**Raw (copy T1)**: unchanged 0.0660, changed 0.1210, contrast changed/unchanged 1.83.

Drop = how much the model lowers the loss vs raw. Wanted: large drop on unchanged, small drop on changed, contrast above raw.

| run | seed | config | loss unch. | drop unch. | loss chg. | drop chg. | contrast model | contrast raw |
|---|---|---|---|---|---|---|---|---|
| 00-lr | 0 | lr=0.0001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0508 | 23.1 % | 0.0825 | 31.8 % | 1.62 | 1.83 |
| 01-lr | 0 | lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0551 | 16.5 % | 0.0901 | 25.6 % | 1.63 | 1.83 |
| 02-weight_decay | 0 | lr=0.0003 wd=0 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0504 | 23.7 % | 0.0812 | 32.9 % | 1.61 | 1.83 |
| 03-weight_decay | 0 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0503 | 23.8 % | 0.0810 | 33.1 % | 1.61 | 1.83 |
| 04-pct_start | 0 | lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0499 | 24.5 % | 0.0806 | 33.4 % | 1.62 | 1.83 |
| 05-epochs | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=50 L=3/3 drop=0 aug=0 norm=0 | 0.0560 | 15.2 % | 0.0917 | 24.3 % | 1.64 | 1.83 |
| 06-epochs | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=200 L=3/3 drop=0 aug=0 norm=0 | 0.0471 | 28.7 % | 0.0758 | 37.3 % | 1.61 | 1.83 |
| 07-layers | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=1/1 drop=0 aug=0 norm=0 | 0.0454 | 31.2 % | 0.0734 | 39.3 % | 1.62 | 1.83 |
| 08-layers | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=6/6 drop=0 aug=0 norm=0 | 0.0579 | 12.3 % | 0.0951 | 21.4 % | 1.64 | 1.83 |
| 09-layers | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/1 drop=0 aug=0 norm=0 | 0.0457 | 30.7 % | 0.0734 | 39.3 % | 1.61 | 1.83 |
| 10-layers | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=1/3 drop=0 aug=0 norm=0 | 0.0484 | 26.7 % | 0.0781 | 35.5 % | 1.61 | 1.83 |
| 11-dropout | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.1 aug=0 norm=0 | 0.0509 | 23.0 % | 0.0820 | 32.3 % | 1.61 | 1.83 |
| 12-dropout | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.2 aug=0 norm=0 | 0.0521 | 21.1 % | 0.0835 | 31.0 % | 1.60 | 1.83 |
| 13-augment | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=1 norm=0 | 0.0514 | 22.1 % | 0.0825 | 31.8 % | 1.60 | 1.83 |
| grid-drop0-wd0.05-aug1 | 0 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=1 norm=0 | 0.0513 | 22.2 % | 0.0823 | 32.0 % | 1.60 | 1.83 |
| grid-drop0.1-wd0.01-aug1 | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0.1 aug=1 norm=0 | 0.0524 | 20.7 % | 0.0837 | 30.8 % | 1.60 | 1.83 |
| grid-drop0.1-wd0.05-aug0 | 0 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0.1 aug=0 norm=0 | 0.0508 | 23.1 % | 0.0818 | 32.4 % | 1.61 | 1.83 |
| grid-drop0.1-wd0.05-aug1 | 0 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0.1 aug=1 norm=0 | 0.0523 | 20.8 % | 0.0835 | 31.0 % | 1.60 | 1.83 |
| socle-norm0 | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0504 | 23.7 % | 0.0811 | 32.9 % | 1.61 | 1.83 |
| socle-norm0 | 1 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0505 | 23.6 % | 0.0809 | 33.1 % | 1.60 | 1.83 |
| socle-norm0 | 2 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0508 | 23.0 % | 0.0823 | 32.0 % | 1.62 | 1.83 |
| socle-norm1 | 0 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=1 | 0.0487 | 26.2 % | 0.0785 | 35.2 % | 1.61 | 1.83 |
| socle-norm1 | 1 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=1 | 0.0489 | 25.9 % | 0.0787 | 34.9 % | 1.61 | 1.83 |
| socle-norm1 | 2 | lr=0.0003 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=1 | 0.0490 | 25.7 % | 0.0794 | 34.4 % | 1.62 | 1.83 |
| top1-01-lr | 1 | lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0548 | 16.9 % | 0.0892 | 26.3 % | 1.63 | 1.83 |
| top1-01-lr | 2 | lr=0.001 wd=0.01 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0550 | 16.6 % | 0.0900 | 25.7 % | 1.63 | 1.83 |
| top2-04-pct_start | 1 | lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0497 | 24.7 % | 0.0799 | 34.0 % | 1.61 | 1.83 |
| top2-04-pct_start | 2 | lr=0.0003 wd=0.01 pct=0.3 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0498 | 24.6 % | 0.0805 | 33.4 % | 1.62 | 1.83 |
| top3-03-weight_decay | 1 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0504 | 23.7 % | 0.0808 | 33.3 % | 1.60 | 1.83 |
| top3-03-weight_decay | 2 | lr=0.0003 wd=0.05 pct=0.1 ep=100 L=3/3 drop=0 aug=0 norm=0 | 0.0507 | 23.2 % | 0.0822 | 32.1 % | 1.62 | 1.83 |
