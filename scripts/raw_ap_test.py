"""Pixel-level AP of the raw feature difference (no transformer) on the TEST split, DINOv3 ViT-B/16.

    python scripts/raw_ap_test.py --data hiucd --root /home/gaetane/data
    python scripts/raw_ap_test.py --data levir --root /home/gaetane/data/LEVIR-CD

Crops: the dataset classes of datasets.py, test split = fixed grid of non-overlapping 256x256 tiles covering every
pixel (Hi-UCD with eval_tiles=True; LEVIR test is always tiled). No augmentation.
Score: per-patch MSE between encoder(T1) and encoder(T2), upsampled bilinearly to the label pixels
(metrics.error_map, as the "raw" method of evaluate.py). AP over all test pixels (metrics.separability_torch).
Should match test/ap_raw of evaluate.py for dinov3_vitb16 with the same crop and data.
"""
import argparse

import torch
from torch.utils.data import DataLoader

from pds_cd.datasets import HiUCD_Dataset, LEVIRCD_Dataset
from pds_cd.metrics import error_map, separability_torch
from pds_cd.model import DinoV3LEncoder


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", choices=["hiucd", "levir"], required=True)
    p.add_argument("--root", required=True, help="dataset root (as `root` in configs/<data>.yaml)")
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_images", type=int, default=None, help="first N test images only (quick check)")
    args = p.parse_args()

    if args.data == "hiucd":
        ds = HiUCD_Dataset(cropsize=args.crop, type="test", root=args.root, augment=False, everything=True,
                           eval_tiles=True, max_images=args.max_images)
    else:
        ds = LEVIRCD_Dataset(cropsize=args.crop, type="test", root=args.root, augment=False,
                             max_images=args.max_images)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = DinoV3LEncoder("dinov3_vitb16", input_size=args.crop).to(device).eval()
    print(f"{args.data} test: {len(ds)} crops of {args.crop}x{args.crop} from {len(ds) // ds.tiles_per_image} "
          f"images, encoder dinov3_vitb16 ({enc.out_channels} x {enc.grid_size}x{enc.grid_size}), {device}")

    scores, labels = [], []
    with torch.no_grad():
        for batch in loader:
            im1, im2, cm = batch[0].to(device), batch[1].to(device), batch[2]   # cm: (B, H, W) in {0, 1}
            err = error_map(enc(im1), enc(im2), size=cm.shape[-2:])            # (B, H, W) per-pixel score
            scores.append(err.flatten())              # kept on the GPU (float32, as evaluate.py)
            labels.append(cm.flatten().to(device, torch.uint8))

    scores, labels = torch.cat(scores), torch.cat(labels)
    res = separability_torch(scores, labels)
    print(f"pixels {labels.numel():,}, changed {labels.float().mean().item():.2%}")
    print(f"AP {res['ap']:.4f}   AUROC {res['auroc']:.4f}   (random AP = changed fraction)")


if __name__ == "__main__":
    main()