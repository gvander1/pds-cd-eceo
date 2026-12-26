"""Land-cover class structure of the encoder features on Hi-UCD (between classes only, no change analysis),
for every encoder that has a feature cache. Four figures per encoder, in results/hiucd/<encoder>/ (and on W&B):

  tsne_classes_<split>.png            PATCH level. t-SNE of patch features, one colour per land-cover class: up to
                                      n_per_class patches per class from T1 (z1, majority class lc1) and T2 (z2, lc2)
                                      pooled. Title: k-NN class accuracy (see below).
  class_cosine_T1_<split>.png         PATCH level, T1 only. Cosine between patch features of the same / different
                                      classes.
                                      left  = class x class table: cell (a, b) = mean cosine over ALL pairs of T1
                                              patches of class a and class b (diagonal: same class, p != q), exact.
                                      right = per class, two boxes (distributions over pairs of patches):
                                              same class  : pairs of two patches of the class
                                              other class : one patch of the class and one of another class (each other
                                                            class equally represented, as in the row mean of the table)
                                              from random pools of pool_per_class patches per class; dot = mean,
                                              bar = median.
  class_cosine_T1_centered_<split>.png  same with the CENTERED cosine: cos(a - mu, b - mu), mu = ONE mean feature
                                      vector (mean over all T1 and T2 patches of the TRAIN cache if available, else of
                                      the analysed split). Removes the component shared by all features (raw cosines
                                      are high everywhere for some encoders, e.g. ~0.9 for SMARTIES).
  probe_T1_<split>.png                (probe_T1_natural_<split>.png with --probe_sampling natural)
                                      PIXEL level. T1 linear probe: a logistic regression predicts the land-cover class
                                      of a pixel from its feature z1 upsampled to pixel resolution (bilinear). Trained
                                      on the train split if its cache has pixel maps (else 5-fold cross-validation on
                                      the split, folds grouped by image), evaluated on every labelled T1 pixel.
                                      Confusion matrix + recall / precision / IoU per class.
Plus a summary table (terminal and W&B): k-NN class accuracy, mean same / other class cosine (raw and centered),
probe pixel accuracy, mean per-class accuracy and mIoU.

    python scripts/tsne_features.py                                   # every encoder in features/hiucd/
    python scripts/tsne_features.py --encoders dinov3_vitb16,clip_vitb16 --split val
    python scripts/tsne_features.py --min_patches 1 --min_pixels 1    # keep every class that exists
    python scripts/tsne_features.py --no_probe --no_wandb

Needs features/hiucd/<encoder>/<split>.npz (python scripts/extract_features.py --data hiucd --encoder <name>).
The probe also needs the pixel maps (lc1_px) in it; train.npz (optional) is used to train the probe (if it has pixel
maps) and for the centering mean. Re-extract old caches with
    python scripts/extract_features.py --data hiucd --encoder <encoder name> --splits train,val --overwrite
Runs on GPU if available, otherwise CPU.

Minimum sizes: --min_patches (default 30) for the class cosine, --min_pixels (default 1000) for the probe;
1 keeps every class that exists (values of tiny classes are then very noisy).

Exact means over all pairs without building them: with u = unit feature and S_a = sum of u over the n_a patches of
class a, mean over p != q in a = (|S_a|^2 - n_a) / (n_a (n_a - 1)); between classes S_a.S_b / (n_a n_b).

k-NN class accuracy (t-SNE title): on the t-SNE patches, in PCA-50 (not in the 2D map). Each patch gets the majority
class of its k = 10 nearest neighbours (Euclidean), taken from other images only (5 folds grouped by image).
Balanced accuracy = mean over classes of the fraction of patches given their own class; chance = 1 / n_classes.
Classes with fewer than 5 patches are left out of this score.
"""
import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_predict  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from pds_cd.config import ROOT  # noqa: E402

DATASET = "hiucd"
UNLABELED = 0
# Hi-UCD land-cover ids (github.com/Daisy-7/Hi-UCD-S)
CLASS_NAMES = {0: "unlabeled", 1: "water", 2: "grass", 3: "building", 4: "greenhouse", 5: "road",
               6: "bridge", 7: "others", 8: "bare land", 9: "woodland"}
# fixed categorical order (colour follows the class, identical in every figure and every encoder);
# "others" and "unlabeled" are neutral grey
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, LIGHT_GREY = "#8c8c8c", "#d0d0d0"
CLASS_COLORS = {1: PALETTE[0], 2: PALETTE[2], 3: PALETTE[7], 4: PALETTE[4], 5: PALETTE[3],
                6: PALETTE[1], 7: GREY, 8: PALETTE[6], 9: PALETTE[5], 0: LIGHT_GREY}
warnings.filterwarnings("ignore", message=".*vert: bool.*")  # bxp(vert=...) kept for older matplotlib versions
NBINS = 2000  # histograms of cosines on [-1, 1]: quartiles exact to 0.001
VARIANTS = (("raw", "cosine"), ("centered", "centered cosine"))


def cname(c):
    return CLASS_NAMES.get(int(c), str(c))


# ------------------------------------------------------------------ data

def cache_path(root, encoder, split):
    return Path(root) / DATASET / encoder / f"{split}.npz"


def _check(path, meta, keys):
    missing = [k for k in ("change", "lc1_px", "lc2_px") if k not in keys]
    if missing:
        raise ValueError(f"{path} has no pixel maps {missing} (cache made before pixel land-cover maps were saved): "
                         f"re-extract with  python scripts/extract_features.py --data hiucd "
                         f"--encoder {meta['cfg'].get('encoder', '<encoder name>')} --splits {meta['split']} --overwrite")


def load_pixel_maps(path):
    """Pixel maps (change, lc1_px, lc2_px: (n_samples, H, W) uint8) + patch labels (lc1, lc2, sample) + meta."""
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        _check(path, meta, f.files)
        d = {k: f[k] for k in ("change", "lc1_px", "lc2_px", "lc1", "lc2", "sample")}
    d["meta"] = meta
    return d


def load_features_grid(path, meta):
    """x, y as (n_samples, h, w, C) float16 (patch grid of every crop)."""
    h, w = meta["grid"]
    n = meta["n_samples"]
    with np.load(path) as f:
        x, y = f["x"], f["y"]
    return x.reshape(n, h, w, -1), y.reshape(n, h, w, -1)


def load_patches(path):
    """Patch-level arrays of a cache: x, y (N, C) float16, label, lc1, lc2, sample (N,), meta.
    One row per patch; lc1 / lc2 = majority land-cover class of the patch at T1 / T2."""
    with np.load(path) as f:
        d = {k: f[k] for k in ("x", "y", "lc1", "lc2", "sample")}
        d["meta"] = json.loads(str(f["meta"]))
    if not d["meta"].get("has_landcover", False):
        raise ValueError(f"{path} has no land-cover arrays (lc1 / lc2)")
    return d


def feature_mean(path, split, chunk=65536):
    """mu = mean feature over all patches of T1 and T2 of the TRAIN cache next to `path` (else of `path` itself)."""
    tr = Path(path).with_name("train.npz")
    src = tr if tr.exists() else Path(path)
    with np.load(src) as f:
        x, y = f["x"], f["y"]
    s = np.zeros(x.shape[1], np.float64)
    for a in (x, y):
        for i in range(0, len(a), chunk):
            s += a[i:i + chunk].astype(np.float64).sum(0)
    return (s / (len(x) + len(y))).astype(np.float32), ("train" if src == tr else split)


def sample_patches(d, n_per_class, keep_unlabeled, rng):
    """Pool T1 patches (class = majority lc1) and T2 patches (lc2), up to n_per_class per class.
    Returns rows (patch index), date (0 = T1, 1 = T2), cls, sample (crop index)."""
    n = len(d["lc1"])
    rows = np.concatenate([np.arange(n), np.arange(n)])
    date = np.repeat([0, 1], n)
    cls = np.concatenate([d["lc1"], d["lc2"]]).astype(int)
    keep = np.ones(len(cls), bool) if keep_unlabeled else cls != UNLABELED
    picked = []
    for c in np.unique(cls[keep]):
        idx = np.where(keep & (cls == c))[0]
        picked.append(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
    picked = np.sort(np.concatenate(picked))
    return {"rows": rows[picked], "date": date[picked], "cls": cls[picked], "sample": d["sample"][rows[picked]]}


# ------------------------------------------------------------------ statistics

def hist_stats(hist, label, mean):
    """Box-plot statistics from a histogram of values in [-1, 1] (for ax.bxp)."""
    n = hist.sum()
    edges = np.linspace(-1, 1, NBINS + 1)
    cdf = np.cumsum(hist) / n

    def q(p):
        i = int(np.searchsorted(cdf, p))
        prev = cdf[i - 1] if i > 0 else 0.0
        frac = (p - prev) / max(cdf[i] - prev, 1e-12)
        return edges[i] + frac * (edges[i + 1] - edges[i])

    q1, med, q3 = q(0.25), q(0.5), q(0.75)
    nz = np.flatnonzero(hist)
    lo_data, hi_data = edges[nz[0]], edges[nz[-1] + 1]
    iqr = q3 - q1
    return {"label": label, "med": med, "q1": q1, "q3": q3, "mean": mean, "n": int(n),
            "whislo": max(lo_data, q1 - 1.5 * iqr), "whishi": min(hi_data, q3 + 1.5 * iqr), "fliers": []}


def class_cosine(Z, cls, classes, mu=None):
    """T1 class x class mean cosine over ALL pairs of patches (diagonal: p != q), exact:
    with u = unit feature and S_a = sum of u over the n_a patches of class a, same class = (|S_a|^2 - n_a) /
    (n_a (n_a - 1)), between classes = S_a.S_b / (n_a n_b). mu given: centered features z - mu."""
    S, n = [], []
    for c in classes:
        z = Z[cls == c].astype(np.float32)
        if mu is not None:
            z = z - mu
        S.append((z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)).sum(0, dtype=np.float64))
        n.append(len(z))
    S, nc = np.array(S), np.array(n, np.float64)
    Gm = S @ S.T
    M = Gm / np.outer(nc, nc)
    with np.errstate(invalid="ignore", divide="ignore"):
        np.fill_diagonal(M, np.where(nc > 1, (np.diag(Gm) - nc) / (nc * (nc - 1)), np.nan))
    K = len(classes)
    other = np.array([np.nanmean(np.delete(M[i], i)) if K > 1 else np.nan for i in range(K)])
    return {"classes": classes, "n": nc, "M": M, "within": np.diag(M).copy(), "other": other}


@torch.no_grad()
def pair_boxes(pools, classes, mu, device):
    """Distributions of pair cosines per class: same class (all pairs inside the pool of the class) and other
    classes (pool of the class x pools of every other class, pools of equal size: each class equally represented).
    pools: list of (n_c, C) feature arrays. Returns {variant: {class: (stats_same or None, stats_other or None)}}."""
    out = {}
    for v, _ in VARIANTS:
        U = [F.normalize(torch.from_numpy(p.astype(np.float32) - (mu if v == "centered" else 0)).to(device), dim=1)
             for p in pools]
        res = {}
        for i, c in enumerate(classes):
            iu = torch.triu_indices(len(U[i]), len(U[i]), 1, device=device)
            same = (U[i] @ U[i].T)[iu[0], iu[1]]  # empty if the class has a single patch
            hist_o, sum_o, cnt_o = torch.zeros(NBINS, dtype=torch.float64, device=device), 0.0, 0
            for j in range(len(classes)):
                if j != i:
                    o = (U[i] @ U[j].T).flatten()
                    hist_o += torch.bincount(((o + 1) * 0.5 * NBINS).long().clamp(0, NBINS - 1), minlength=NBINS).double()
                    sum_o += float(o.double().sum())
                    cnt_o += o.numel()
            hist_s = torch.bincount(((same + 1) * 0.5 * NBINS).long().clamp(0, NBINS - 1), minlength=NBINS).double()
            res[int(c)] = (hist_stats(hist_s.cpu().numpy(), "same class", float(same.double().mean()))
                           if same.numel() else None,
                           hist_stats(hist_o.cpu().numpy(), "other classes", sum_o / cnt_o) if cnt_o else None)
        out[v] = res
    return out


# ------------------------------------------------------------------ linear probe and pixel helpers

def tiles_per_image(meta):
    """Number of consecutive samples that come from the same image: the dataset tile grid (val / test with
    eval_tiles, extracted in order image by image) times the encoder tiles (tiles > 1, SAM: k x k per crop).
    Used to keep all tiles of one image in the same fold."""
    cfg = meta.get("cfg", {})
    enc_tiles = int(cfg.get("tiles", 1)) ** 2
    if meta.get("split") == "train" or not cfg.get("eval_tiles", False):
        return enc_tiles
    try:
        from pds_cd.datasets import build_dataset
        return enc_tiles * int(getattr(build_dataset(dict(cfg), meta["split"], augment=False), "tiles_per_image", 1))
    except Exception as err:  # dataset not reachable: fall back to one group per crop
        print(f"  [warning] could not read the tile grid ({err}); folds grouped by crop instead of by image")
        return enc_tiles


def interp_at(x, crop, row, col, H, W):
    """Bilinear-upsampled feature (F.interpolate, align_corners=False) of pixels (crop, row, col), computed
    directly from the patch grid x (n, h, w, C) without upsampling whole crops."""
    h, w = x.shape[1:3]

    def idx(dst, n_in, n_out):
        src = np.maximum((dst + 0.5) * (n_in / n_out) - 0.5, 0.0)
        i0 = np.floor(src).astype(int)
        i0 = np.minimum(i0, n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0)[:, None]

    r0, r1, ly = idx(row, h, H)
    c0, c1, lx = idx(col, w, W)
    f = lambda r, c: x[crop, r, c].astype(np.float32)
    return (1 - ly) * ((1 - lx) * f(r0, c0) + lx * f(r0, c1)) + ly * ((1 - lx) * f(r1, c0) + lx * f(r1, c1))


def _fit_probe(x, lc1, crops, classes, args, rng):
    """Logistic regression on T1 pixels of the given crops. Training pixels:
      balanced (default): up to args.probe_n_per_class pixels per class (every class equally represented)
      natural           : args.probe_n_per_class x n_classes pixels drawn at random from ALL labelled pixels of the
                          classes, so each class keeps its real frequency (rare classes get few examples)
    Returns the equivalent affine map on RAW features: logits = z @ Wt + b (classes never seen get -inf)."""
    n, h, w, C = x.shape
    H, W = lc1.shape[1:]
    K = len(classes)
    allowed = np.zeros(n, bool)
    allowed[crops] = True
    l1 = lc1.reshape(-1)
    feats, ys = [], []
    if args.probe_sampling == "natural":
        lut = np.full(256, -1, np.int64)
        lut[classes] = np.arange(K)
        idx = np.flatnonzero(lut[l1] >= 0)
        idx = idx[allowed[idx // (H * W)]]
        idx = rng.choice(idx, min(args.probe_n_per_class * K, len(idx)), replace=False)
        crop, row, col = np.unravel_index(idx, (n, H, W))
        feats.append(interp_at(x, crop, row, col, H, W))
        ys.append(lut[l1[idx]])
    for k, c in enumerate(classes if args.probe_sampling == "balanced" else []):
        idx = np.flatnonzero(l1 == c)
        idx = idx[allowed[idx // (H * W)]]
        if len(idx) == 0:
            continue
        idx = rng.choice(idx, min(args.probe_n_per_class, len(idx)), replace=False)
        crop, row, col = np.unravel_index(idx, (n, H, W))
        feats.append(interp_at(x, crop, row, col, H, W))
        ys.append(np.full(len(idx), k))
    Xtr, ytr = np.concatenate(feats), np.concatenate(ys)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(C=args.probe_C, max_iter=args.probe_iter)
    clf.fit((Xtr - mu) / sd, ytr)
    Wt = np.zeros((C, K), np.float32)
    b = np.full(K, -np.inf, np.float32)
    if len(clf.classes_) == 2:  # binary case: sklearn stores one row
        coef = np.vstack([-clf.coef_[0], clf.coef_[0]]) / 2
        icpt = np.array([-clf.intercept_[0], clf.intercept_[0]]) / 2
    else:
        coef, icpt = clf.coef_, clf.intercept_
    Wt[:, clf.classes_] = (coef / sd).T
    b[clf.classes_] = icpt - (coef / sd) @ mu
    return Wt, b, len(ytr)


@torch.no_grad()
def _eval_probe(conf, x, lc1, crops, Wt, b, classes, args, device):
    """Adds to conf (K x K, rows = true class) the predictions on EVERY labelled T1 pixel of the given crops.
    Exact shortcut: standardisation + linear layer is affine and bilinear weights sum to 1, so the logits of the
    upsampled features = the upsampled logits of the patch features -> only K maps are upsampled."""
    K = len(classes)
    H, W = lc1.shape[1:]
    cls_index = np.full(256, -1, np.int64)
    cls_index[classes] = np.arange(K)
    lut = torch.from_numpy(cls_index).to(device)
    Wt_t, b_t = torch.from_numpy(Wt).to(device), torch.from_numpy(b).to(device)
    bs = max(1, int(args.mem_gb * 1e9 // (K * H * W * 4 * 4)))
    for s0 in range(0, len(crops), bs):
        cr = crops[s0:s0 + bs]
        g = torch.from_numpy(x[cr]).to(device).float() @ Wt_t + b_t                      # (B, h, w, K)
        logits = F.interpolate(torch.nan_to_num(g, neginf=-1e30).permute(0, 3, 1, 2), size=(H, W),
                               mode="bilinear", align_corners=False)                    # (B, K, H, W)
        pred = logits.argmax(1)
        true = lut[torch.from_numpy(lc1[cr]).to(device).long()]
        k = true >= 0
        conf += torch.bincount(true[k] * K + pred[k], minlength=K * K).view(K, K).cpu().numpy()


def linear_probe(x, m, classes, tpi, args, device, train=None):
    """Pixel-level linear probe on T1: predict the land-cover class lc1 of a pixel from its upsampled feature z1
    (multinomial logistic regression, standardised features, L2, C = args.probe_C), scored on EVERY labelled
    T1 pixel of the evaluated split.
      train = (x_train, lc1_train): ONE model trained on the train split, evaluated on all val pixels.
      train = None: 5-fold cross-validation on val, folds grouped by IMAGE (all tiles of an image in one fold)."""
    n = x.shape[0]
    K = len(classes)
    rng = np.random.default_rng(args.seed)
    conf = np.zeros((K, K), np.int64)  # rows: true class, columns: predicted class
    if train is not None:
        x_tr, lc_tr = train
        Wt, b, n_fit = _fit_probe(x_tr, lc_tr, np.arange(len(x_tr)), classes, args, rng)
        _eval_probe(conf, x, m["lc1_px"], np.arange(n), Wt, b, classes, args, device)
        mode = f"{args.probe_sampling} classes, trained on train ({n_fit:,} px), tested on all {args.split} pixels"
    else:
        groups = np.arange(n) // tpi
        n_folds = min(5, len(np.unique(groups)))
        for tr_crops, te_crops in GroupKFold(n_folds).split(np.arange(n), groups=groups):
            Wt, b, _ = _fit_probe(x, m["lc1_px"], tr_crops, classes, args, rng)
            _eval_probe(conf, x, m["lc1_px"], te_crops, Wt, b, classes, args, device)
        mode = f"{args.probe_sampling} classes, {n_folds}-fold cross-validation on {args.split}, folds grouped by image"
    tp = np.diag(conf).astype(float)
    n_true, n_pred = conf.sum(1), conf.sum(0)
    recall = tp / np.maximum(n_true, 1)
    precision = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), np.nan)
    iou = tp / np.maximum(n_true + n_pred - tp, 1)
    return {"classes": classes, "conf": conf, "recall": recall, "precision": precision, "iou": iou,
            "n": n_true, "acc": tp.sum() / max(conf.sum(), 1), "bal_acc": recall.mean(), "miou": iou.mean(),
            "mode": mode}


def probe_train_data(path, args):
    """(x, lc1_px) of the train cache next to `path`, or None (then the probe falls back to cross-validation)."""
    if args.probe_train == "cv":
        return None
    tr_path = Path(path).with_name("train.npz")
    try:
        mt = load_pixel_maps(tr_path)
    except (FileNotFoundError, ValueError) as err:
        if args.probe_train == "train":
            raise
        reason = "no train cache" if isinstance(err, FileNotFoundError) else "train cache without pixel maps"
        print(f"  [probe] {reason} ({tr_path}): 5-fold cross-validation on {args.split} instead. To train on train: "
              f"python scripts/extract_features.py --data hiucd --encoder <enc> --splits train --overwrite")
        return None
    xt, _ = load_features_grid(tr_path, mt["meta"])
    return xt, mt["lc1_px"]


def pca_reduce(X, n_components, seed):
    k = min(n_components, X.shape[0] - 1, X.shape[1])
    return PCA(k, random_state=seed).fit_transform(X)


def tsne(X, perplexity, seed):
    perp = min(perplexity, max(5, (len(X) - 1) // 3))
    return TSNE(2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed,
                n_jobs=-1).fit_transform(X)


def knn_balanced_accuracy(X, y, groups, k=10, n_splits=5, seed=0):
    """k-NN balanced accuracy, folds grouped (no group in both train and test)."""
    counts = Counter(y.tolist())
    keep = np.isin(y, [c for c, k_ in counts.items() if k_ >= n_splits])  # classes with < n_splits samples: skipped
    X, y, groups = X[keep], y[keep], groups[keep]
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < n_splits:
        return float("nan")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(KNeighborsClassifier(k), X, y, groups=groups, cv=cv)
    return float(balanced_accuracy_score(y, pred))


def analyse_encoder(path, args, device):
    rng = np.random.default_rng(args.seed)
    d = load_patches(path)
    x, y, C = d["x"], d["y"], d["x"].shape[1]
    mu, mu_src = feature_mean(path, args.split)
    tpi = tiles_per_image(d["meta"])
    out = {"C": C, "n_patches": len(x), "n_crops": d["meta"]["n_samples"], "grid": d["meta"]["grid"],
           "mu_src": mu_src}

    # (1) PATCH-level t-SNE (+ k-NN class accuracy, folds grouped by image)
    sp = sample_patches(d, args.n_per_class, args.keep_unlabeled, rng)
    Z = np.where(sp["date"][:, None] == 0, x[sp["rows"]], y[sp["rows"]]).astype(np.float32)
    P = pca_reduce(Z, args.pca, args.seed)
    out.update({"classes_xy": tsne(P, args.perplexity, args.seed), "classes_cls": sp["cls"],
                "n_classes": len(np.unique(sp["cls"])),
                "knn_class": knn_balanced_accuracy(P, sp["cls"], sp["sample"] // tpi, seed=args.seed)})

    # (2) T1 class cosine: exact table over all pairs of T1 patches + box plots from pools of patches
    l1 = d["lc1"].astype(int)
    classes = np.flatnonzero(np.bincount(l1, minlength=256) >= args.min_patches)
    if not args.keep_unlabeled:
        classes = classes[classes != UNLABELED]
    pools = []
    for c in classes:
        idx = np.flatnonzero(l1 == c)
        pools.append(x[rng.choice(idx, min(args.pool_per_class, len(idx)), replace=False)])
    boxes = pair_boxes(pools, classes, mu, device)
    for v, _ in VARIANTS:
        out[f"class_cos_{v}"] = class_cosine(x, l1, classes, mu if v == "centered" else None)
        out[f"class_cos_{v}"]["boxes"] = boxes[v]
    del x, y, d

    # (3) PIXEL-level linear probe on T1 (needs the pixel maps)
    out["probe"] = None
    if not args.no_probe:
        m = load_pixel_maps(path)
        xg, _ = load_features_grid(path, m["meta"])
        out["probe_px"] = (m["meta"]["grid"], list(m["lc1_px"].shape[1:]))
        pclasses = np.flatnonzero(np.bincount(m["lc1_px"].reshape(-1), minlength=256) >= args.min_pixels)
        if not args.keep_unlabeled:
            pclasses = pclasses[pclasses != UNLABELED]
        train = probe_train_data(path, args)
        print(f"  linear probe on T1 pixels ({len(pclasses)} classes, "
              f"{'trained on train' if train is not None else f'cross-validation, {tpi} tiles / image'}) ...")
        out["probe"] = linear_probe(xg, m, pclasses, tpi, args, device, train)
    return out


# ------------------------------------------------------------------ figures

def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(LIGHT_GREY)


def _box_axes(ax):
    ax.tick_params(axis="x", labelsize=7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)


def draw_classes(ax, r):
    xy, cls = r["classes_xy"], r["classes_cls"]
    for c in np.unique(cls):
        k = cls == c
        ax.scatter(xy[k, 0], xy[k, 1], s=4, alpha=0.6, lw=0, color=CLASS_COLORS.get(int(c), GREY),
                   label=f"{cname(c)} (n={k.sum()})")
    _clean(ax)


def class_title(r):
    return f"k-NN class accuracy {r['knn_class']:.2f} (balanced, chance {1 / r['n_classes']:.2f})"


def _bxp(ax, items, colors, xr, ref=None, mean_fmt="{:.3f}"):
    """Horizontal boxes from precomputed stats, top to bottom; dot = mean (also written right of the axis)."""
    pos = np.arange(len(items))[::-1]
    bp = ax.bxp(items, positions=pos, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                medianprops={"color": "black", "lw": 1.2}, whiskerprops={"color": GREY},
                capprops={"color": GREY}, boxprops={"lw": 0})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    for p_, it in zip(pos, items):
        ax.plot(it["mean"], p_, "o", ms=4, color="black", zorder=3)
    ax.set_yticks(pos, [it["label"] for it in items], fontsize=7)
    if ref is not None:
        ax.axvline(ref, color=PALETTE[0], lw=1, ls="--", zorder=0)
    ax.set_xlim(*xr)
    for p_, it in zip(pos, items):
        ax.text(xr[1], p_, " " + mean_fmt.format(it["mean"]), va="center", ha="left", fontsize=7)
    _box_axes(ax)
    return pos


def _annotated_heatmap(ax, A, cmap, vmin, vmax, fmt="{:.3f}", fontsize=7):
    im = ax.imshow(A, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            if np.isfinite(A[i, j]):
                t = (A[i, j] - vmin) / (vmax - vmin + 1e-12)
                dark = t > 0.65 or (cmap in ("RdBu", "RdBu_r") and t < 0.2)
                ax.text(j, i, fmt.format(A[i, j]), ha="center", va="center", fontsize=fontsize,
                        color="white" if dark else "black")
    return im


def draw_class_matrix(ax, cc, label):
    M = cc["M"]
    names = [cname(c) for c in cc["classes"]]
    im = _annotated_heatmap(ax, M, "Blues", np.nanmin(M), np.nanmax(M))
    K = len(names)
    for i in range(K):  # outline the diagonal (same class)
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.2))
    ax.set_xticks(range(K), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(K), [f"{n}  ({int(k):,} patches)" for n, k in zip(names, cc["n"])], fontsize=8)
    ax.figure.colorbar(im, ax=ax, shrink=0.75, label=f"mean {label}")


def draw_class_boxes(ax, cc, label):
    """Per class: box of same-class pair cosines (class colour) and box of other-class pair cosines (grey)."""
    items, colors = [], []
    for c in cc["classes"]:
        same, other = cc["boxes"][int(c)]
        for st, lab, col in ((same, "same class", CLASS_COLORS.get(int(c), GREY)), (other, "other classes", LIGHT_GREY)):
            if st is not None:  # None: not enough pixels for a pair
                items.append(dict(st, label=f"{cname(c)}: {lab}"))
                colors.append(col)
    lo = min(it["whislo"] for it in items)
    hi = max(it["whishi"] for it in items)
    pad = 0.04 * (hi - lo + 1e-6)
    pos = _bxp(ax, items, colors, (lo - pad, min(1.0, hi + pad)))
    for k in range(1, len(items)):  # thin separator between classes
        if items[k]["label"].split(":")[0] != items[k - 1]["label"].split(":")[0]:
            ax.axhline(pos[k] + 0.5, color=LIGHT_GREY, lw=0.6)
    ax.set_xlabel(f"{label} between two T1 patches   (box: quartiles, bar: median, dot: mean)", fontsize=8)


def draw_confusion(ax, pr):
    """Row-normalised confusion matrix (%): row = true class, column = predicted class."""
    conf = pr["conf"].astype(float)
    A = 100 * conf / np.maximum(conf.sum(1, keepdims=True), 1)
    names = [cname(c) for c in pr["classes"]]
    im = _annotated_heatmap(ax, A, "Blues", 0, 100, fmt="{:.0f}")
    K = len(names)
    ax.set_xticks(range(K), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(K), [f"{n}  ({int(k):,} px)" for n, k in zip(names, pr["n"])], fontsize=8)
    ax.set_xlabel("predicted class", fontsize=9)
    ax.set_ylabel("true class (T1)", fontsize=9)
    ax.figure.colorbar(im, ax=ax, shrink=0.75, label="% of the true class's pixels")


def draw_probe_bars(ax, pr):
    names = [cname(c) for c in pr["classes"]]
    K = len(names)
    pos = np.arange(K)[::-1]
    hgt = 0.26
    for off, key, color, lab in ((hgt, "recall", PALETTE[0], "recall (= per-class accuracy)"),
                                 (0, "precision", "#9cc3f0", "precision"),
                                 (-hgt, "iou", PALETTE[1], "IoU")):
        v = pr[key]
        ax.barh(pos + off, np.nan_to_num(v), height=hgt, color=color, label=lab)
        for p_, v_ in zip(pos, v):
            if np.isfinite(v_):
                ax.text(v_ + 0.01, p_ + off, f"{v_:.2f}", va="center", fontsize=6)
    ax.set_xlim(0, 1.08)
    ax.set_yticks(pos, names, fontsize=8)
    ax.set_xlabel("pixel-level score on pixels never used for training", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=3, frameon=False)
    _box_axes(ax)


def probe_title(pr):
    return (f"pixel accuracy {pr['acc']:.3f} | mean per-class accuracy {pr['bal_acc']:.3f} "
            f"(chance {1 / len(pr['classes']):.3f}) | mIoU {pr['miou']:.3f}")


def encoder_figures(enc, r, args):
    tag = f"{DATASET} | {enc} | {args.split}"
    pl = f"PATCH level ({r['grid'][0]}x{r['grid'][1]} patches per crop, class = majority class of the patch)"
    figs = {}

    fig, ax = plt.subplots(figsize=(8.5, 7.5), constrained_layout=True)
    draw_classes(ax, r)
    ax.set_title(class_title(r), fontsize=10)
    ax.legend(markerscale=4, fontsize=8, loc="best")
    fig.suptitle(f"{tag} | {pl}\nt-SNE of patch features z1 (T1, class lc1) and z2 (T2, lc2) | C = {r['C']}",
                 fontsize=11)
    figs[f"tsne_classes_{args.split}"] = fig

    for v, label in VARIANTS:  # class_cosine_T1 (raw) and class_cosine_T1_centered
        sfx = "" if v == "raw" else "_centered"
        note = "" if v == "raw" else f" (mu = mean feature of the {r['mu_src']} patches)"
        cc = r[f"class_cos_{v}"]
        K = len(cc["classes"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 2.5 + 0.75 * K), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.15, 1]})
        draw_class_matrix(a1, cc, label)
        a1.set_title(f"mean {label} over ALL pairs of T1 patches p (row class) and q (column class)\n"
                     "diagonal (outlined): same class, p ≠ q", fontsize=10)
        draw_class_boxes(a2, cc, label)
        a2.set_title(f"same class vs other classes: distribution over pairs\n(random pools of {args.pool_per_class} "
                     f"patches per class; other classes equally represented)", fontsize=10)
        fig.suptitle(f"{tag} | {pl}\nT1 only: {label} between patch features of the same / different land-cover "
                     f"classes{note}", fontsize=11)
        figs[f"class_cosine_T1{sfx}_{args.split}"] = fig

    pr = r["probe"]
    if pr is not None:
        K = len(pr["classes"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 2.5 + 0.55 * K), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.2, 1]})
        draw_confusion(a1, pr)
        a1.set_title("confusion matrix (% of each true class), all labelled T1 pixels never used for training",
                     fontsize=10)
        draw_probe_bars(a2, pr)
        a2.set_title("per class", fontsize=10)
        (h, w), (H, W) = r["probe_px"]
        fig.suptitle(f"{tag} | PIXEL level (features upsampled {h}x{w} → {H}x{W})\n"
                     f"T1 linear probe (logistic regression on z1, {pr['mode']})\n{probe_title(pr)}", fontsize=11)
        sfx = "" if args.probe_sampling == "balanced" else f"_{args.probe_sampling}"
        figs[f"probe_T1{sfx}_{args.split}"] = fig
    return figs


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoders", default=None, help="comma-separated; default = every encoder with a cache")
    p.add_argument("--split", default="val")
    p.add_argument("--features_root", default=str(ROOT / "features"))
    p.add_argument("--n_per_class", type=int, default=1000, help="patches per land-cover class in the t-SNE")
    p.add_argument("--pool_per_class", type=int, default=2000,
                   help="T1 patches per class sampled for the same / other class box plots")
    p.add_argument("--min_patches", type=int, default=30,
                   help="T1 class cosine: classes with fewer T1 patches are skipped (1 = keep all)")
    p.add_argument("--min_pixels", type=int, default=1000,
                   help="linear probe: classes with fewer T1 pixels are skipped (1 = keep every class that exists)")
    p.add_argument("--keep_unlabeled", action="store_true",
                   help="also put class 0 (unlabeled) in the t-SNE and the T1 class cosine")
    p.add_argument("--pca", type=int, default=50, help="PCA components before t-SNE and k-NN")
    p.add_argument("--perplexity", type=float, default=30)
    p.add_argument("--no_probe", action="store_true", help="skip the T1 linear probe")
    p.add_argument("--probe_train", default="auto", choices=["auto", "train", "cv"],
                   help="auto: train on the train cache if it has pixel maps, else cross-validation on the split; "
                        "train: require the train cache; cv: always cross-validation")
    p.add_argument("--probe_n_per_class", type=int, default=3000,
                   help="training pixels per class (natural: x n_classes pixels in total)")
    p.add_argument("--probe_sampling", default="balanced", choices=["balanced", "natural"],
                   help="balanced: same number of training pixels per class; natural: real class frequencies")
    p.add_argument("--probe_C", type=float, default=1.0, help="inverse L2 strength of the logistic regression")
    p.add_argument("--probe_iter", type=int, default=1000)
    p.add_argument("--mem_gb", type=float, default=1.0, help="linear probe: size of one batch of upsampled logits (GB)")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--project", default="pds-cd-v2")
    args = p.parse_args()
    args.min_pixels = max(1, args.min_pixels)  # 0 would select class ids that do not exist
    args.min_patches = max(1, args.min_patches)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    root = Path(args.features_root)
    if args.encoders:
        encs = args.encoders.split(",")
    else:
        if not (root / DATASET).is_dir():
            raise FileNotFoundError(f"{root / DATASET} does not exist: extract features first, e.g.  python "
                                    f"scripts/extract_features.py --data hiucd --encoder <enc> --splits {args.split}"
                                    f"  (or point --features_root to the folder that contains {DATASET}/)")
        encs = sorted(q.name for q in (root / DATASET).iterdir() if cache_path(root, q.name, args.split).exists())
    missing = [e for e in encs if not cache_path(root, e, args.split).exists()]
    if missing:
        raise FileNotFoundError(f"no {args.split} cache for {missing}: run  python scripts/extract_features.py "
                                f"--data hiucd --encoder <enc> --splits {args.split}")
    if not encs:
        raise FileNotFoundError(f"no cache found under {root / DATASET}")
    print(f"encoders: {encs} | device: {device}")

    results, figs_all = {}, {}
    for e in encs:
        print(f"\n[{e}] t-SNE, class cosines, linear probe ...")
        r = analyse_encoder(cache_path(root, e, args.split), args, device)
        results[e] = r
        print(f"[{e}] C={r['C']} | {r['n_crops']} crops, {r['n_patches']:,} patches | centering mean from "
              f"{r['mu_src']} | k-NN class acc (patches) {r['knn_class']:.3f} (chance {1 / r['n_classes']:.3f})")
        for v, label in VARIANTS:
            cc = r[f"class_cos_{v}"]
            print(f"[{e}] T1 {label}, same / other class: " + "  ".join(
                      f"{cname(c)} {w_:.3f}/{o_:.3f}" for c, w_, o_ in zip(cc["classes"], cc["within"], cc["other"])))
        if r["probe"] is not None:
            pr = r["probe"]
            print(f"[{e}] T1 linear probe ({pr['mode']}): {probe_title(pr)}")
            print(f"[{e}]   IoU per class: " + "  ".join(f"{cname(c)} {v:.3f}" for c, v in zip(pr["classes"], pr["iou"])))
        out_dir = ROOT / "results" / DATASET / e
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in encoder_figures(e, r, args).items():
            fig.savefig(out_dir / f"{name}.png", dpi=130, bbox_inches="tight")
            figs_all[f"{e}/{name}"] = fig
        print(f"[{e}] figures saved to {out_dir}")

    cols = ["encoder", "C", "knn_class"]
    for v, _ in VARIANTS:
        cols += [f"{v}_T1_same", f"{v}_T1_other", f"{v}_T1_gap"]
    cols += ["probe_acc", "probe_bal", "probe_mIoU"]
    rows = []
    for e, r in results.items():
        row = [e, r["C"], r["knn_class"]]
        for v, _ in VARIANTS:
            k = r[f"class_cos_{v}"]
            same, other = float(np.nanmean(k["within"])), float(np.nanmean(k["other"]))
            row += [same, other, same - other]
        pr = r["probe"] or {}
        rows.append(row + [pr.get("acc", np.nan), pr.get("bal_acc", np.nan), pr.get("miou", np.nan)])
    w = [max(len(c) + 2, 8) for c in cols]
    print("\n" + f"{cols[0]:22s}{cols[1]:>6s}" + "".join(f"{c:>{wi}s}" for c, wi in zip(cols[2:], w[2:])))
    for row in rows:
        print(f"{row[0]:22s}{row[1]:6d}" + "".join(f"{v:>{wi}.3f}" for v, wi in zip(row[2:], w[2:])))

    if not args.no_wandb:  # figures are already saved locally: a W&B failure must not crash the run
        try:
            import wandb
            run = wandb.init(project=args.project, job_type="analysis", dir=ROOT,
                             name=f"feature-analysis-{DATASET}-{args.split}", tags=[DATASET, "pixel", "tsne"] + encs,
                             config=vars(args))
            log = {k: wandb.Image(f) for k, f in figs_all.items()}
            log["summary_table"] = wandb.Table(columns=cols, data=rows)
            wandb.log(log)
            run.finish()
        except Exception as err:
            print(f"\n[W&B] logging failed ({type(err).__name__}: {err}); figures are in {ROOT / 'results' / DATASET}")
    plt.close("all")


if __name__ == "__main__":
    main()