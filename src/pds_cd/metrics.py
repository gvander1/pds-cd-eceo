"""Error maps, threshold selection and scores.

Two change signals are always computed side by side:
  "model" : err = MSE over channels between transformer(encoder(T1)) and encoder(T2)
  "raw"   : err = MSE over channels between encoder(T1) and encoder(T2)   (no transformer)
Per-patch errors (16x16 grid) are upsampled bilinearly to the label resolution.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torchmetrics.functional.classification import binary_auroc, binary_average_precision
from .model import split_tiles
METHODS = ("model", "raw")
CHANGED_FRAC = 0.5   # a patch counts as "changed" when >= 50 % of its pixels changed (mixed patches: neither)


def patch_loss_sums(pred, y, frac):
    """Per-patch feature MSE summed over unchanged patches (frac == 0) and changed patches (frac >= CHANGED_FRAC).
    pred, y: (B, C, h, w) features; frac: (B, 1, h, w) fraction of changed pixels per patch.
    Returns (sum_unchanged, sum_changed) as floats; the patch counts are frac-only, see patch_counts."""
    pe = ((pred - y) ** 2).mean(dim=1, keepdim=True)
    return (pe * (frac == 0)).sum().item(), (pe * (frac >= CHANGED_FRAC)).sum().item()


def patch_counts(frac):
    return (frac == 0).sum().item(), (frac >= CHANGED_FRAC).sum().item()


def error_map(pred, target, size):
    """(B, C, h, w) features -> (B, H, W) per-pixel error."""
    err = ((pred - target) ** 2).mean(dim=1, keepdim=True)
    return F.interpolate(err, size=size, mode="bilinear", align_corners=False).squeeze(1) #upsample to label resolution


@torch.no_grad()
def collect_errors(loader, enc, tr, device, max_pixels=None, seed=0, on_device=False):  #loader of one split (val or test), encoder,tr the trained transforme, max_pixels: if set keep only a random subsample of pixels at the end
    """Run the whole loader once. Returns
        {"model": float32 array, "raw": float32 array, "labels": uint8 array,
         "feat_loss_unchanged": float, "feat_loss_unchanged_raw": float}
    model / raw / labels: per-pixel errors and labels on ALL pixels (needed for AUROC, AP, F1).
    feat_loss_unchanged(_raw): mean feature MSE of x_hat (resp. x, copy T1) vs y, only over the patches
    with no changed pixel -> how well the model predicts "normal" T2.
    max_pixels: random subsample of pixels (same positions for both methods) to keep it fast.
    """
    enc.eval()

    def batches():
        for batch in loader:
            im1, im2 = batch[0].to(device), batch[1].to(device)
            cm = split_tiles(batch[2], getattr(enc, "tiles", 1))   # full-image encoders return one sample per tile
            yield enc(im1), enc(im2), cm
    return _errors_from_batches(batches(), tr, device, max_pixels, seed, on_device)


@torch.no_grad()
def encode_split(loader, enc, device):
    """Encoder features of a whole split, computed ONCE: list of (x, y, cm) per batch, kept on the CPU, cm already
    cut into tiles like the features. The encoder is frozen, so these never change during training; the per-epoch
    val then only runs the transformer (collect_errors_cached). Same batches and crops as collect_errors, as long
    as it is called under the same fixed_rng(eval_seed)."""
    enc.eval()
    out = []
    for batch in loader:
        x, y = enc(batch[0].to(device)), enc(batch[1].to(device))
        cm = split_tiles(batch[2], getattr(enc, "tiles", 1))
        out.append((x.cpu(), y.cpu(), cm.to(torch.uint8)))
    return out


@torch.no_grad()
def collect_errors_cached(feats, tr, device, max_pixels=None, seed=0, on_device=False):
    """collect_errors on features from encode_split: identical output, without running the encoder again."""
    batches = ((x.to(device, non_blocking=True), y.to(device, non_blocking=True), cm) for x, y, cm in feats)
    return _errors_from_batches(batches, tr, device, max_pixels, seed, on_device)


def _errors_from_batches(batches, tr, device, max_pixels, seed, on_device):
    """Shared core of collect_errors / collect_errors_cached. batches yields (x, y, cm): x, y features on device,
    cm the change map (CPU) cut like the features."""
    tr.eval()
    errs = {m: [] for m in METHODS}
    labels = []
    unch_sum, unch_n = {m: 0.0 for m in METHODS}, 0.0   # sum of per-patch MSE / number of unchanged patches
    chg_sum, chg_n = {m: 0.0 for m in METHODS}, 0.0     # same over changed patches (>= CHANGED_FRAC changed)
    for x, y, cm in batches:
        x_hat = tr(x)
        frac = F.adaptive_avg_pool2d(cm.to(device).float().unsqueeze(1), y.shape[-2:])   # (B, 1, h, w) changed fraction
        for m, pred in (("model", x_hat), ("raw", x)):
            su, sc = patch_loss_sums(pred, y, frac)
            unch_sum[m] += su
            chg_sum[m] += sc
            e = error_map(pred, y, cm.shape[-2:]).flatten()
            errs[m].append(e if on_device else e.cpu())
        nu, nc = patch_counts(frac)
        unch_n += nu
        chg_n += nc
        labels.append((cm.to(device) if on_device else cm).flatten().to(torch.uint8))

    if on_device:
        out = {m: torch.cat(v) for m, v in errs.items()}
        out["labels"] = torch.cat(labels)
    else:
        out = {m: torch.cat(v).numpy() for m, v in errs.items()}
        out["labels"] = torch.cat(labels).numpy()
    if not on_device and max_pixels is not None and out["labels"].size > max_pixels:
        idx = np.random.default_rng(seed).choice(out["labels"].size, max_pixels, replace=False)
        out = {k: v[idx] for k, v in out.items()}
    out["feat_loss_unchanged"] = unch_sum["model"] / max(unch_n, 1)
    out["feat_loss_unchanged_raw"] = unch_sum["raw"] / max(unch_n, 1)
    out["feat_loss_changed"] = chg_sum["model"] / max(chg_n, 1)       # x_hat vs y on changed patches: should stay HIGH
    out["feat_loss_changed_raw"] = chg_sum["raw"] / max(chg_n, 1)     # x vs y (copy T1), same patches
    return out #dic w 5 entries ["model", "raw", "labels", "feat_loss_unchanged", "feat_loss_unchanged_raw"]

def separability(scores, labels):
    """Threshold-free metrics."""
    return {"auroc": roc_auc_score(labels, scores), "ap": average_precision_score(labels, scores)}

def separability_torch(scores, labels):
    """Same as separability (identical values, checked against sklearn) but on torch tensors, on the GPU."""
    labels = labels.long()
    return {"auroc": binary_auroc(scores, labels).item(), "ap": binary_average_precision(scores, labels).item()}

def best_f1_threshold(scores, labels):
    precision, recall, thresholds = precision_recall_curve(labels, scores) #each distinct score is a threshold, precision and recall are computed at each threshold
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12) #F1 for every candidate threshold
    best = int(f1.argmax())
    return float(thresholds[best]), float(f1[best])


def scores_at_threshold(scores, labels, thr):
    pred = scores > thr
    gt = labels.astype(bool)
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall,
            "pred_pos_frac": float(pred.mean()), "true_pos_frac": float(gt.mean())}


def _thin(x, y, n=2000):
    """Keep only the curve points where x or y moves by >= 1/n (a curve on millions of pixels
    has millions of points: too heavy to plot, and invisible at figure resolution)."""
    key = np.floor(x * n).astype(np.int64) * (n + 1) + np.floor(y * n).astype(np.int64)
    keep = np.r_[True, key[1:] != key[:-1]]
    keep[-1] = True
    return x[keep], y[keep]


def pr_roc_curves(scores, labels):
    """PR and ROC curves for plotting (thinned). AUPRC = AP (step-wise area under the PR curve,
    sklearn average_precision_score), AUROC on all pixels.
    Also returns the best-F1 point ON THIS SPLIT (oracle threshold, for reference only)."""
    precision, recall, thr = precision_recall_curve(labels, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best = int(f1.argmax())
    fpr, tpr, _ = roc_curve(labels, scores)
    out = {"auprc": average_precision_score(labels, scores), "auroc": roc_auc_score(labels, scores),
           "prevalence": float(np.mean(labels)),
           "oracle": {"threshold": float(thr[best]), "f1": float(f1[best]),
                      "precision": float(precision[best]), "recall": float(recall[best])}}
    out["recall"], out["precision"] = _thin(recall, precision)
    out["fpr"], out["tpr"] = _thin(fpr, tpr)
    return out