"""Diagnostic: does removing the drift of EACH PAIR (no learning, no transformer) beat raw?

    python scripts/drift_norm_test.py --data hiucd --root /home/gaetane/data
    python scripts/drift_norm_test.py --data hiucd --root /home/gaetane/data --max_images 5   # quick check

Encoder DINOv3 ViT-B/16, crops as in evaluate.py (fixed 4x4 grid of 256x256 tiles, every pixel covered).
Four change scores, all = per-patch MSE upsampled to pixels (metrics.error_map), then AP / AUROC over all pixels:

  raw         ||y - x||^2                                  (encoder alone, = test/ap_raw of evaluate.py)
  global      x mapped to T2 with ONE per-channel scale+shift computed on the whole split
              -> removes the drift that is common to the dataset ("typical drift", no learning)
  per_image   x mapped to T2 with a per-channel scale+shift computed on THIS image only
              y_hat = (x - mean_x) / std_x * std_y + mean_y   (stats over the 16 tiles = 4096 patches)
              -> also removes the drift of this particular pair (light, haze, sensor)
  per_image_z both T1 and T2 standardised with their own image stats, score ||z(y) - z(x)||^2
              (same as per_image but every channel weighted equally)

Reading: per_image > raw and per_image > global  -> the error left on unchanged areas is mostly per-pair drift,
which a model that only sees T1 cannot predict. per_image ~ raw -> per-pair drift is not what limits raw.
No labels are used to compute any score: changes cover ~6 % of an image, so the image stats mostly reflect
unchanged areas. Labels are used only for the metrics, and for the F1 threshold (chosen on val, applied on test).

Memory: features are cached on the CPU in float16 (~5 GB of RAM for the full Hi-UCD test split).
"""
import argparse

import torch
from torch.utils.data import DataLoader

from pds_cd.datasets import HiUCD_Dataset, LEVIRCD_Dataset
from pds_cd.metrics import best_f1_threshold, error_map, scores_at_threshold, separability_torch
from pds_cd.model import DinoV3LEncoder

METHODS = ["raw", "global", "per_image", "per_image_z"]
EPS = 1e-6


def build(data, split, root, crop, max_images):
    if data == "hiucd":
        return HiUCD_Dataset(cropsize=crop, type=split, root=root, augment=False, everything=True,
                             eval_tiles=True, max_images=max_images)
    return LEVIRCD_Dataset(cropsize=crop, type=split, root=root, augment=False, max_images=max_images)


@torch.no_grad()
def encode(ds, enc, device):
    """One batch = the tiles of ONE image (tiles of an image are consecutive, see __getitem__ / divmod).
    Returns per image: x (k, C, g, g) and y on CPU float16, labels (k, H, W) uint8."""
    k = ds.tiles_per_image
    assert len(ds) % k == 0
    loader = DataLoader(ds, batch_size=k, shuffle=False, num_workers=4)
    xs, ys, cms = [], [], []
    for batch in loader:
        xs.append(enc(batch[0].to(device)).half().cpu())
        ys.append(enc(batch[1].to(device)).half().cpu())
        cms.append(batch[2].to(torch.uint8))
    return xs, ys, cms


def channel_stats(feats):
    """(N, C, g, g) -> per-channel mean, std over all patches, each (1, C, 1, 1)."""
    return feats.mean(dim=(0, 2, 3), keepdim=True), feats.std(dim=(0, 2, 3), keepdim=True) + EPS


def global_stats(feats, device):
    """Per-channel mean / std over the whole split, accumulated image by image (sum and sum of squares)."""
    s = sq = n = 0
    for f in feats:
        f = f.to(device).float()
        s = s + f.sum(dim=(0, 2, 3))
        sq = sq + (f ** 2).sum(dim=(0, 2, 3))
        n += f.shape[0] * f.shape[2] * f.shape[3]
    mean = s / n
    std = (sq / n - mean ** 2).clamp_min(0).sqrt() + EPS
    return mean.view(1, -1, 1, 1), std.view(1, -1, 1, 1)


@torch.no_grad()
def scores_for(method, xs, ys, cms, gstats, device):
    out_s, out_l = [], []
    for x, y, cm in zip(xs, ys, cms):
        x, y = x.to(device).float(), y.to(device).float()
        if method == "raw":
            pred, tgt = x, y
        elif method == "global":
            (mx, sx), (my, sy) = gstats
            pred, tgt = (x - mx) / sx * sy + my, y
        elif method == "per_image":
            (mx, sx), (my, sy) = channel_stats(x), channel_stats(y)
            pred, tgt = (x - mx) / sx * sy + my, y
        else:  # per_image_z
            (mx, sx), (my, sy) = channel_stats(x), channel_stats(y)
            pred, tgt = (x - mx) / sx, (y - my) / sy
        out_s.append(error_map(pred, tgt, size=cm.shape[-2:]).flatten())
        out_l.append(cm.flatten().to(device))
    return torch.cat(out_s), torch.cat(out_l)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["hiucd", "levir"], required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--max_images", type=int, default=None, help="first N images of each split (quick check)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = DinoV3LEncoder("dinov3_vitb16", input_size=args.crop).to(device).eval()

    # "global" = typical drift of the dataset, computed on TRAIN only (like what a trained model sees)
    ds = build(args.data, "train", args.root, args.crop, args.max_images)
    print(f"encoding train (global stats): {len(ds) // ds.tiles_per_image} images", flush=True)
    xs, ys, _ = encode(ds, enc, device)
    gstats = (global_stats(xs, device), global_stats(ys, device))
    del xs, ys

    feats = {}
    for split in ("val", "test"):
        ds = build(args.data, split, args.root, args.crop, args.max_images)
        print(f"encoding {split}: {len(ds) // ds.tiles_per_image} images x {ds.tiles_per_image} tiles", flush=True)
        xs, ys, cms = encode(ds, enc, device)
        feats[split] = (xs, ys, cms, gstats)
    rows = []
    for m in METHODS:
        s, l = scores_for(m, *feats["val"], device)
        val = separability_torch(s, l)
        thr, val_f1 = best_f1_threshold(s.cpu().numpy(), l.cpu().numpy())
        del s, l
        s, l = scores_for(m, *feats["test"], device)
        test = separability_torch(s, l)
        test_f1 = scores_at_threshold(s.cpu().numpy(), l.cpu().numpy(), thr)["f1"]
        del s, l
        torch.cuda.empty_cache()
        rows.append((m, val["ap"], val["auroc"], test["ap"], test["auroc"], test_f1))
        print(f"  done {m}", flush=True)

    print(f"\n{args.data}, dinov3_vitb16, crop {args.crop}  (F1 on test with the threshold chosen on val)")
    print(f"{'method':<12} {'val AP':>7} {'val AUROC':>9} {'test AP':>8} {'test AUROC':>10} {'test F1':>8}")
    for m, va, vr, ta, tr, tf in rows:
        print(f"{m:<12} {va:7.4f} {vr:9.4f} {ta:8.4f} {tr:10.4f} {tf:8.4f}")


if __name__ == "__main__":
    main()