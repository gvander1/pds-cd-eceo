"""Raw baseline (copy T1, no transformer) under several domain gaps applied to T2 only.

    python scripts/raw_shift.py --data hiucd --encoder dinov3_vitb16                  # val and test, all presets
    python scripts/raw_shift.py --data hiucd --encoder dinov3_vitb16 --splits val --presets none colour_strong blur3

For each preset: T2 is changed (T1 untouched), both dates go through the frozen encoder, and the raw error
||y - x||^2 is scored against the change labels, exactly like the "raw" line of evaluate.py (same crops / tiles,
eval_seed). Nothing is trained. Use it to pick a gap that really shows up in feature space BEFORE training:
a gap the encoder already ignores (loss on unchanged patches barely above "none") gives the transformer nothing
to correct.

Printed / saved per preset and split: AP, AUROC, raw loss on unchanged and changed patches, contrast
(changed / unchanged) and the increase of the unchanged loss vs "none". Results in logs/raw_shift/<data>-<encoder>.md/.csv

AP / AUROC are computed from fine score histograms (2^20 log-spaced bins, streamed on the GPU): no need to keep
every pixel in memory. Check: the "none" line must match test/ap_raw and val/ap_raw of your earlier runs
(Hi-UCD ViT-B: val 0.335, test 0.524-0.525).
"""
import argparse
import csv
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from pds_cd.config import ROOT, load_config
from pds_cd.datasets import build_dataset
from pds_cd.metrics import error_map, patch_counts, patch_loss_sums
from pds_cd.model import build_encoder, split_tiles
from pds_cd.utils import fixed_rng, get_device


# ---------------------------------------------------------------- domain gaps (batch of T2 images in [0, 1])

def colour(brightness, contrast, saturation, hue):
    def f(im):
        im = v2.functional.adjust_brightness(im, 1 + brightness)
        im = v2.functional.adjust_contrast(im, 1 + contrast)
        im = v2.functional.adjust_saturation(im, 1 + saturation)
        return v2.functional.adjust_hue(im, hue)
    return f


def blur(sigma):                     # loss of sharpness / resolution (other sensor, haze, defocus)
    k = 2 * math.ceil(3 * sigma) + 1
    return lambda im: v2.functional.gaussian_blur(im, kernel_size=[k, k], sigma=[sigma, sigma])


def haze(a, level=0.8):              # atmospheric veil: blend towards a light grey
    return lambda im: (1 - a) * im + a * level


def misregister(px):                 # T2 shifted by px pixels right and down (edge replicated), labels untouched
    def f(im):
        im = F.pad(im, (px, 0, px, 0), mode="replicate")
        return im[..., : im.shape[-2] - px, : im.shape[-1] - px]
    return f


def noise(sigma):                    # sensor noise, fixed seed so every run sees the same noise
    def f(im):
        g = torch.Generator(device=im.device).manual_seed(0)
        return (im + sigma * torch.randn(im.shape, generator=g, device=im.device)).clamp(0, 1)
    return f


PRESETS = {
    "none":               lambda im: im,
    "colour_current":     colour(0.1, 0.2, 0.0, 0.02),   # what was used in run c40b0843
    "colour_strong":      colour(0.3, 0.4, 0.2, 0.05),
    "colour_very_strong": colour(0.5, 0.6, 0.4, 0.10),
    "blur1.5":            blur(1.5),
    "blur3":              blur(3.0),
    "haze0.3":            haze(0.3),
    "misreg4":            misregister(4),    # quarter of a 16 px ViT patch
    "misreg8":            misregister(8),    # half a patch
    "noise0.05":          noise(0.05),
}


# ---------------------------------------------------------------- AP / AUROC from histograms

NBINS = 2 ** 20
LOG_MIN, LOG_MAX = -8.0, 2.0         # error range covered: 1e-8 .. 100 (clamped outside)


def to_bins(err):
    lg = torch.log10(err.clamp(min=1e-12))
    return ((lg - LOG_MIN) / (LOG_MAX - LOG_MIN) * NBINS).long().clamp_(0, NBINS - 1)


def ap_auroc(pos, neg):
    """pos / neg: counts per score bin (higher bin = higher score). Ties inside a bin are grouped, like sklearn
    groups equal scores."""
    tp = pos.flip(0).double().cumsum(0)           # thresholds from the highest score down
    fp = neg.flip(0).double().cumsum(0)
    P, N = tp[-1], fp[-1]
    precision = tp / (tp + fp).clamp(min=1)
    dtp = pos.flip(0).double()
    ap = float((dtp / P * precision).sum())
    tpr = torch.cat([tp.new_zeros(1), tp / P])
    fpr = torch.cat([fp.new_zeros(1), fp / N])
    auroc = float(torch.trapezoid(tpr, fpr))
    return ap, auroc


# ---------------------------------------------------------------- main

@torch.no_grad()
def raw_scores(cfg, split, shift, enc, device):
    ds = build_dataset({**cfg, "domain_shift": "none"}, split, augment=False)   # the gap is applied here, below
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=cfg["num_workers"])
    pos = torch.zeros(NBINS, dtype=torch.long, device=device)
    neg = torch.zeros(NBINS, dtype=torch.long, device=device)
    su = sc = nu = nc = 0.0
    with fixed_rng(cfg["eval_seed"]):             # same crops / tiles as evaluate.py
        for batch in loader:
            im1, im2 = batch[0].to(device), batch[1].to(device)
            x, y = enc(im1), enc(shift(im2))
            cm = split_tiles(batch[2].to(device), getattr(enc, "tiles", 1))
            frac = F.adaptive_avg_pool2d(cm.float().unsqueeze(1), y.shape[-2:])
            a, b = patch_loss_sums(x, y, frac)
            su, sc = su + a, sc + b
            a, b = patch_counts(frac)
            nu, nc = nu + a, nc + b
            bins = to_bins(error_map(x, y, cm.shape[-2:]).flatten())
            lab = cm.flatten().bool()
            pos += torch.bincount(bins[lab], minlength=NBINS)
            neg += torch.bincount(bins[~lab], minlength=NBINS)
    ap, auroc = ap_auroc(pos, neg)
    lu, lc = su / max(nu, 1), sc / max(nc, 1)
    return {"ap": ap, "auroc": auroc, "loss_unchanged": lu, "loss_changed": lc, "contrast": lc / max(lu, 1e-12)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    p.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS))
    args, rest = p.parse_known_args()
    cfg = load_config(rest)                       # --data / --encoder / any config override
    if "none" not in args.presets:
        args.presets = ["none"] + args.presets    # reference for the "increase" column
    device = get_device()
    enc = build_encoder(cfg, device).eval()

    rows = []
    for split in args.splits:
        ref = None
        for name in args.presets:
            r = raw_scores(cfg, split, PRESETS[name], enc, device)
            ref = r if name == "none" else ref
            r["unchanged_vs_none"] = r["loss_unchanged"] / max(ref["loss_unchanged"], 1e-12) - 1
            rows.append({"split": split, "preset": name, **r})
            print(f"{split:4s} {name:18s} AP {r['ap']:.4f}  AUROC {r['auroc']:.4f}  loss unch {r['loss_unchanged']:.4f} "
                  f"({r['unchanged_vs_none']:+.0%} vs none)  chg {r['loss_changed']:.4f}  contrast {r['contrast']:.2f}",
                  flush=True)

    out = ROOT / "logs" / "raw_shift"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{cfg['dataset']}-{cfg['encoder']}"
    with open(stem.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = [f"# Raw baseline under domain gaps on T2 — {cfg['dataset']} / {cfg['encoder']}", "",
         "| split | preset | AP | AUROC | loss unchanged (vs none) | loss changed | contrast |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['split']} | {r['preset']} | {r['ap']:.4f} | {r['auroc']:.4f} | {r['loss_unchanged']:.4f} "
          f"({r['unchanged_vs_none']:+.0%}) | {r['loss_changed']:.4f} | {r['contrast']:.2f} |" for r in rows]
    stem.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"written: {stem}.md / .csv")


if __name__ == "__main__":
    main()