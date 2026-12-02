"""PIXEL-level feature analysis of Hi-UCD, for every encoder that has a feature cache.

The encoder gives one feature per patch (h x w grid, e.g. 16 x 16 for a 256 tile). Here every crop's feature
map is upsampled back to the crop size (H x W, e.g. 256 x 256) with bilinear interpolation (align_corners=False,
as F.interpolate in segmentation heads), so every PIXEL gets a feature and its own labels (pixel land cover at
T1 / T2, pixel change map) instead of the majority label of its patch.
Note: upsampling adds no new information: a pixel's feature is a weighted mean of the (up to 4) closest patch
features, so neighbouring pixels have almost the same feature and pixels near a class boundary get a mix.

    python scripts/tsne_features.py                                   # every encoder in features/hiucd/
    python scripts/tsne_features.py --encoders dinov3_vitb16,clip_vitb16 --split val
    python scripts/tsne_features.py --n_per_class 1500 --no_wandb

Needs features/hiucd/<encoder>/<split>.npz WITH the pixel land-cover maps (lc1_px, lc2_px) and the pixel change
map. Caches made before Dec 2 2026 don't have the land-cover maps: re-extract once per encoder with
    python scripts/extract_features.py --data hiucd --encoder <enc> --splits val --overwrite
Runs on GPU if available (upsampling), otherwise CPU.

Figures, per encoder (results/hiucd/<encoder>/):
  tsne_classes_<split>.png      t-SNE of PIXEL features, one colour per land-cover class: up to n_per_class pixels
                                per class, drawn at random from T1 pixels (feature z1, class lc1) and T2 pixels
                                (feature z2, class lc2), pooled.
  cosine_z1_z2_<split>.png      cos(z1, z2) = z1.z2 / (|z1| |z2|) of EVERY pixel (T1 vs T2 feature of the same pixel)
                                left  = unchanged pixels (change = 0, lc1 = lc2), one box per class
                                right = changed pixels (change = 1, lc1 != lc2), one box per transition lc1 -> lc2
                                dot = mean (written on the right), dashed line = mean of all unchanged pixels.
  class_cosine_T1_<split>.png   T1 only: cosine similarity between pixel features z1, for ALL pairs of T1 pixels.
                                left  = class x class table: cell (a, b) = mean cos(z1_p, z1_q) over all pairs of
                                        pixels p of class a and q of class b (diagonal: same class, p != q).
                                right = per class: mean cosine with pixels of the SAME class vs mean cosine with
                                        pixels of the OTHER classes (mean of the off-diagonal cells of its row).
                                        Also shown: same class, only pairs from DIFFERENT crops (neighbouring pixels
                                        of one crop have near-identical upsampled features, which raises the
                                        same-class value; this version removes that effect).
                                A class is well separated if same class >> other classes. Compare the GAP, not the
                                raw values: some encoders have high cosines everywhere.
  probe_T1_<split>.png          T1 linear probe: a logistic regression predicts the land-cover class of a pixel from
                                its upsampled feature z1. 5 folds grouped by IMAGE (all tiles of one image in the same
                                fold): trained on up to 3000 pixels per class of the training images, evaluated on
                                EVERY labelled T1 pixel of the held-out images.
                                left  = confusion matrix, % of each true class (row) predicted as each class (column)
                                right = per class: recall (fraction of the class's pixels predicted correctly),
                                        precision (fraction of the pixels predicted as the class that are right),
                                        IoU = TP / (TP + FP + FN)
                                title: pixel accuracy, mean per-class accuracy (= mean recall), mIoU.
                                A linear probe measures how LINEARLY SEPARABLE the classes are in the feature space.
Comparison of all encoders (results/hiucd/):
  tsne_comparison_<split>.png            one t-SNE per encoder
  cosine_z1_z2_comparison_<split>.png    mean cos(z1, z2) per class / transition x encoder; right: minus each
                                         encoder's mean over all unchanged pixels
  class_cosine_T1_comparison_<split>.png same-class mean cosine per class x encoder; right: same class minus
                                         mean over other classes
  probe_T1_comparison_<split>.png        linear probe IoU and recall per class x encoder (+ mIoU, mean recall)

Exact means over all pixel pairs without building the pairs: with u_p = z1_p / |z1_p| and S_a = sum of u_p over
the n_a pixels of class a,  mean over p != q in a of cos = (|S_a|^2 - n_a) / (n_a (n_a - 1)),  and between classes
mean cos = S_a . S_b / (n_a n_b). Same with per-crop sums removed for the "different crops" version.

k-NN class accuracy (title of the t-SNE): on the t-SNE pixels, in PCA-50 (not in the 2D map). Each pixel gets the
majority class of its k = 10 nearest neighbours (Euclidean), taken from other images only (5 folds grouped by image,
so neighbouring pixels of the same image never vote for each other). Balanced accuracy = mean over classes of the
fraction of pixels given their own class; chance = 1 / n_classes.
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
from matplotlib.lines import Line2D  # noqa: E402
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
NBINS = 2000  # histogram of cos(z1, z2) on [-1, 1]: quartiles exact to 0.001


def cname(c):
    return CLASS_NAMES.get(int(c), str(c))


def tname(t):
    return f"{cname(t[0])} → {cname(t[1])}"


# ------------------------------------------------------------------ data

def cache_path(root, encoder, split):
    return Path(root) / DATASET / encoder / f"{split}.npz"


def _check(path, meta, keys):
    missing = [k for k in ("change", "lc1_px", "lc2_px") if k not in keys]
    if missing:
        raise ValueError(f"{path} has no pixel maps {missing} (cache made before pixel land-cover maps were saved): "
                         f"re-extract with  python scripts/extract_features.py --data hiucd "
                         f"--encoder {meta['cfg'].get('encoder', '<enc>')} --splits {meta['split']} --overwrite")


def load_pixel_maps(path):
    """Pixel maps only (no features): change, lc1_px, lc2_px (n_samples, H, W) uint8, + meta."""
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        _check(path, meta, f.files)
        d = {k: f[k] for k in ("change", "lc1_px", "lc2_px")}
    d["meta"] = meta
    return d


def load_features_grid(path, meta):
    """x, y as (n_samples, h, w, C) float16 (patch grid of every crop)."""
    h, w = meta["grid"]
    n = meta["n_samples"]
    with np.load(path) as f:
        x, y = f["x"], f["y"]
    return x.reshape(n, h, w, -1), y.reshape(n, h, w, -1)


def pixel_transition_counts(m):
    ch = (m["change"] == 1) & (m["lc1_px"] != m["lc2_px"]) & (m["lc1_px"] != UNLABELED) & (m["lc2_px"] != UNLABELED)
    a, b = m["lc1_px"][ch].astype(np.int64), m["lc2_px"][ch].astype(np.int64)
    cnt = np.bincount(a * 256 + b, minlength=256 * 256)
    return Counter({(int(k // 256), int(k % 256)): int(v) for k in np.flatnonzero(cnt) for v in [cnt[k]]})


def sample_pixels(m, n_per_class, keep_unlabeled, rng):
    """Up to n_per_class pixels per class, drawn from T1 pixels (class lc1) and T2 pixels (class lc2) pooled.
    Returns dict of arrays crop, row, col, date (0 = T1, 1 = T2), cls, sorted by crop."""
    l1, l2 = m["lc1_px"].reshape(-1), m["lc2_px"].reshape(-1)
    classes = np.union1d(np.unique(l1), np.unique(l2))
    if not keep_unlabeled:
        classes = classes[classes != UNLABELED]
    flat, date, cls = [], [], []
    for c in classes:
        i1, i2 = np.flatnonzero(l1 == c), np.flatnonzero(l2 == c)
        tot = len(i1) + len(i2)
        pick = rng.choice(tot, min(n_per_class, tot), replace=False)
        p1, p2 = i1[pick[pick < len(i1)]], i2[pick[pick >= len(i1)] - len(i1)]
        flat += [p1, p2]
        date += [np.zeros(len(p1), int), np.ones(len(p2), int)]
        cls += [np.full(len(p1) + len(p2), int(c))]
    flat, date, cls = np.concatenate(flat), np.concatenate(date), np.concatenate(cls)
    crop, row, col = np.unravel_index(flat, m["lc1_px"].shape)
    o = np.argsort(crop, kind="stable")
    return {"crop": crop[o], "row": row[o], "col": col[o], "date": date[o], "cls": cls[o]}


# ------------------------------------------------------------------ one pass over all pixels

@torch.no_grad()
def pixel_pass(x, y, m, groups, samp, device, mem_gb):
    """Upsample every crop's features to pixel resolution and accumulate, over ALL pixels:
      - histogram, sum and count of cos(z1, z2) per group (unchanged class / transition / all unchanged / all changed)
      - T1: S[k] = sum of unit z1 over pixels of class k, n[k]; and the same per crop, to remove same-crop pairs
      - the upsampled features of the pixels sampled for the t-SNE."""
    n, h, w, C = x.shape
    H, W = m["change"].shape[1:]
    K = int(max(m["lc1_px"].max(), m["lc2_px"].max())) + 1
    G = len(groups["names"])
    lut = torch.from_numpy(groups["lut"]).to(device)                       # (K, K, 2) -> group id or -1
    hist = torch.zeros(G * NBINS, dtype=torch.float64, device=device)
    gsum = torch.zeros(G, dtype=torch.float64, device=device)
    gcnt = torch.zeros(G, dtype=torch.float64, device=device)
    S = torch.zeros(K, C, dtype=torch.float64, device=device)             # sum of unit z1 per class
    ncls = torch.zeros(K, dtype=torch.float64, device=device)
    P = torch.zeros(K, K, dtype=torch.float64, device=device)             # sum over crops of S_crop S_crop^T
    NN = torch.zeros(K, K, dtype=torch.float64, device=device)            # sum over crops of n_crop n_crop^T
    feats = np.empty((len(samp["crop"]), C), np.float32)

    b = max(1, int(mem_gb * 1e9 // (C * H * W * 4)))                      # crops per batch
    for s in range(0, n, b):
        e = min(n, s + b)
        up = lambda a: F.interpolate(torch.from_numpy(a[s:e]).to(device).permute(0, 3, 1, 2).float(),
                                     size=(H, W), mode="bilinear", align_corners=False)   # (B, C, H, W)
        X, Y = up(x), up(y)
        nx, ny = X.norm(dim=1).clamp_min(1e-8), Y.norm(dim=1).clamp_min(1e-8)          # (B, H, W)
        dot = torch.zeros_like(nx)
        for c0 in range(0, C, 128):                                                     # no (B, C, H, W) product
            dot += (X[:, c0:c0 + 128] * Y[:, c0:c0 + 128]).sum(1)
        cos = (dot / (nx * ny)).clamp(-1, 1)
        l1 = torch.from_numpy(m["lc1_px"][s:e]).to(device).long()
        l2 = torch.from_numpy(m["lc2_px"][s:e]).to(device).long()
        ch = torch.from_numpy(m["change"][s:e]).to(device).long().clamp(0, 1)

        # cos(z1, z2) per group: class / transition groups, then 'all unchanged' / 'all changed'
        bins = ((cos + 1) * 0.5 * NBINS).long().clamp(0, NBINS - 1)
        for gid in (lut[l1, l2, ch], groups["all_unchanged"] + ch):   # all_changed id = all_unchanged id + 1
            k = gid >= 0
            gk, bk, ck = gid[k], bins[k], cos[k].double()
            hist += torch.bincount(gk * NBINS + bk, minlength=G * NBINS).double()
            gsum += torch.bincount(gk, weights=ck, minlength=G)
            gcnt += torch.bincount(gk, minlength=G).double()

        # T1 class sums of unit features, global and per crop
        oh = F.one_hot(l1, K).permute(0, 3, 1, 2).float()                  # (B, K, H, W)
        Sb = torch.einsum("bkhw,bchw->bkc", oh / nx[:, None], X).double()   # (B, K, C) per crop
        nb = oh.sum((2, 3)).double()                                       # (B, K)
        S += Sb.sum(0)
        ncls += nb.sum(0)
        P += torch.einsum("bkc,blc->kl", Sb, Sb)
        NN += torch.einsum("bk,bl->kl", nb, nb)

        # features of the t-SNE pixels of these crops
        i0, i1 = np.searchsorted(samp["crop"], [s, e])
        if i1 > i0:
            ci = torch.from_numpy(samp["crop"][i0:i1] - s).to(device)
            ri = torch.from_numpy(samp["row"][i0:i1]).to(device)
            cc = torch.from_numpy(samp["col"][i0:i1]).to(device)
            t2 = torch.from_numpy(samp["date"][i0:i1] == 1).to(device)[:, None]
            feats[i0:i1] = torch.where(t2, Y[ci, :, ri, cc], X[ci, :, ri, cc]).cpu().numpy()
        del X, Y
    return {"hist": hist.view(G, NBINS).cpu().numpy(), "gsum": gsum.cpu().numpy(), "gcnt": gcnt.cpu().numpy(),
            "S": S.cpu().numpy(), "ncls": ncls.cpu().numpy(), "P": P.cpu().numpy(), "NN": NN.cpu().numpy(),
            "feats": feats, "C": C, "n_pixels": n * H * W, "n_crops": n}


def build_groups(m, transitions, min_pixels):
    """Groups for cos(z1, z2): unchanged class c (change 0, lc1 = lc2 = c), transition (a, b) (change 1, lc1 = a,
    lc2 = b), then 'all unchanged' (change 0) and 'all changed' (change 1). lut[lc1, lc2, change] = group id."""
    K = int(max(m["lc1_px"].max(), m["lc2_px"].max())) + 1
    unch = (m["change"] == 0) & (m["lc1_px"] == m["lc2_px"])
    cnt_u = np.bincount(m["lc1_px"][unch].astype(np.int64), minlength=K)
    lut = np.full((K, K, 2), -1, np.int64)
    names, kinds = [], []
    for c in range(K):
        if cnt_u[c] >= min_pixels:
            lut[c, c, 0] = len(names)
            names.append(cname(c))
            kinds.append(("unchanged", c))
    for a, b in transitions:
        if a < K and b < K:
            lut[a, b, 1] = len(names)
            names.append(tname((a, b)))
            kinds.append(("changed", (a, b)))
    all_u = len(names)
    names += ["all unchanged", "all changed"]
    kinds += [("all", 0), ("all", 1)]
    return {"lut": lut, "names": names, "kinds": kinds, "all_unchanged": all_u}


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


def class_cosine(acc, keep_unlabeled):
    """T1 class x class mean cosine over all pixel pairs (diagonal: p != q), and the same-class value over pairs
    from different crops only."""
    S, n, P, NN = acc["S"], acc["ncls"], acc["P"], acc["NN"]
    classes = np.flatnonzero(n >= 2)
    if not keep_unlabeled:
        classes = classes[classes != UNLABELED]
    Sc, nc = S[classes], n[classes]
    Gm = Sc @ Sc.T
    M = Gm / np.outer(nc, nc)
    np.fill_diagonal(M, (np.diag(Gm) - nc) / (nc * (nc - 1)))
    Pc, NNc = P[np.ix_(classes, classes)], NN[np.ix_(classes, classes)]
    denom = np.diag(np.outer(nc, nc) - NNc)
    within_xcrop = np.where(denom > 0, (np.diag(Gm) - np.diag(Pc)) / np.maximum(denom, 1), np.nan)
    K = len(classes)
    other = np.array([np.delete(M[i], i).mean() if K > 1 else np.nan for i in range(K)])
    return {"classes": classes, "n": nc, "M": M, "within": np.diag(M).copy(), "within_xcrop": within_xcrop,
            "other": other}


def pca_reduce(X, n_components, seed):
    k = min(n_components, X.shape[0] - 1, X.shape[1])
    return PCA(k, random_state=seed).fit_transform(X)


def tsne(X, perplexity, seed):
    perp = min(perplexity, max(5, (len(X) - 1) // 3))
    return TSNE(2, perplexity=perp, init="pca", learning_rate="auto", random_state=seed,
                n_jobs=-1).fit_transform(X)


def knn_balanced_accuracy(X, y, groups, k=10, n_splits=5, seed=0):
    """k-NN balanced accuracy, folds grouped by crop (no crop in both train and test)."""
    counts = Counter(y.tolist())
    if len(counts) < 2 or min(counts.values()) < n_splits or len(np.unique(groups)) < n_splits:
        return float("nan")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(KNeighborsClassifier(k), X, y, groups=groups, cv=cv)
    return float(balanced_accuracy_score(y, pred))


def tiles_per_image(meta):
    """Number of consecutive crops that come from the same image (val / test with eval_tiles: the tile grid,
    extracted in order image by image). Used to keep all tiles of one image in the same fold."""
    cfg = meta.get("cfg", {})
    if meta.get("split") == "train" or not cfg.get("eval_tiles", False):
        return 1
    try:
        from pds_cd.datasets import build_dataset
        return int(getattr(build_dataset(dict(cfg), meta["split"], augment=False), "tiles_per_image", 1))
    except Exception as err:  # dataset not reachable: fall back to one group per crop
        print(f"  [warning] could not read the tile grid ({err}); folds grouped by crop instead of by image")
        return 1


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


@torch.no_grad()
def linear_probe(x, m, classes, tpi, args, device):
    """Pixel-level linear probe on T1: predict the land-cover class lc1 of a pixel from its upsampled feature z1.
    5 folds grouped by IMAGE (all tiles of an image in the same fold). For each fold: multinomial logistic
    regression (standardised features, L2, C = args.probe_C) trained on up to args.probe_n_per_class pixels per
    class of the training images, then evaluated on EVERY labelled T1 pixel of the held-out images.
    Evaluation trick (exact): standardisation + linear layer is affine and bilinear weights sum to 1, so the
    logits of the upsampled features = the upsampled logits of the patch features -> only K maps are upsampled."""
    n, h, w, C = x.shape
    H, W = m["lc1_px"].shape[1:]
    K = len(classes)
    cls_index = np.full(256, -1, np.int64)
    cls_index[classes] = np.arange(K)
    groups = np.arange(n) // tpi
    n_folds = min(5, len(np.unique(groups)))
    rng = np.random.default_rng(args.seed)
    l1 = m["lc1_px"].reshape(-1)
    pix_by_class = [np.flatnonzero(l1 == c) for c in classes]
    conf = np.zeros((K, K), np.int64)  # rows: true class, columns: predicted class
    lut = torch.from_numpy(cls_index).to(device)
    for tr_crops, te_crops in GroupKFold(n_folds).split(np.arange(n), groups=groups):
        in_tr = np.zeros(n, bool)
        in_tr[tr_crops] = True
        feats, ys = [], []
        for k, idx in enumerate(pix_by_class):
            idx = idx[in_tr[idx // (H * W)]]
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
        # affine map on raw features: logits = x @ Wt + b (classes never seen in training get -inf)
        Wt = np.zeros((C, K), np.float32)
        b = np.full(K, -np.inf, np.float32)
        if len(clf.classes_) == 2:  # binary case: sklearn stores one row
            coef = np.vstack([-clf.coef_[0], clf.coef_[0]]) / 2
            icpt = np.array([-clf.intercept_[0], clf.intercept_[0]]) / 2
        else:
            coef, icpt = clf.coef_, clf.intercept_
        Wt[:, clf.classes_] = (coef / sd).T
        b[clf.classes_] = icpt - (coef / sd) @ mu
        Wt_t, b_t = torch.from_numpy(Wt).to(device), torch.from_numpy(b).to(device)
        bs = max(1, int(args.mem_gb * 1e9 // (K * H * W * 4 * 4)))
        for s0 in range(0, len(te_crops), bs):
            cr = te_crops[s0:s0 + bs]
            g = torch.from_numpy(x[cr]).to(device).float() @ Wt_t + b_t                  # (B, h, w, K)
            logits = F.interpolate(torch.nan_to_num(g, neginf=-1e30).permute(0, 3, 1, 2), size=(H, W),
                                   mode="bilinear", align_corners=False)                # (B, K, H, W)
            pred = logits.argmax(1)
            true = lut[torch.from_numpy(m["lc1_px"][cr]).to(device).long()]
            k = true >= 0
            conf += torch.bincount(true[k] * K + pred[k], minlength=K * K).view(K, K).cpu().numpy()
    tp = np.diag(conf).astype(float)
    n_true, n_pred = conf.sum(1), conf.sum(0)
    recall = tp / np.maximum(n_true, 1)
    precision = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), np.nan)
    iou = tp / np.maximum(n_true + n_pred - tp, 1)
    return {"classes": classes, "conf": conf, "recall": recall, "precision": precision, "iou": iou,
            "n": n_true, "acc": tp.sum() / max(conf.sum(), 1), "bal_acc": recall.mean(), "miou": iou.mean(),
            "n_folds": n_folds, "tpi": tpi}


def analyse_encoder(path, transitions, args, device):
    rng = np.random.default_rng(args.seed)
    m = load_pixel_maps(path)
    x, y = load_features_grid(path, m["meta"])
    samp = sample_pixels(m, args.n_per_class, args.keep_unlabeled, rng)
    groups = build_groups(m, transitions, args.min_pixels)
    acc = pixel_pass(x, y, m, groups, samp, device, args.mem_gb)
    tpi = tiles_per_image(m["meta"])
    probe = None
    if not args.no_probe:
        classes = np.flatnonzero(np.bincount(m["lc1_px"].reshape(-1), minlength=256) >= args.min_pixels)
        if not args.keep_unlabeled:
            classes = classes[classes != UNLABELED]
        print(f"  linear probe on T1 pixels ({len(classes)} classes, folds grouped by image, {tpi} tiles / image) ...")
        probe = linear_probe(x, m, classes, tpi, args, device)
    del x, y

    P = pca_reduce(acc["feats"], args.pca, args.seed)
    out = {"C": acc["C"], "n_pixels": acc["n_pixels"], "n_crops": acc["n_crops"],
           "grid": m["meta"]["grid"], "size": list(m["change"].shape[1:]),
           "classes_xy": tsne(P, args.perplexity, args.seed), "classes_cls": samp["cls"],
           "n_classes": len(np.unique(samp["cls"])),
           "knn_class": knn_balanced_accuracy(P, samp["cls"], samp["crop"] // tpi, seed=args.seed),
           "probe": probe}
    stats = {}
    for gid, (name, kind) in enumerate(zip(groups["names"], groups["kinds"])):
        if acc["gcnt"][gid] > 0:
            stats[kind] = hist_stats(acc["hist"][gid], name, acc["gsum"][gid] / acc["gcnt"][gid])
    out["cos"] = stats
    out["cos_hist_all"] = acc["hist"][groups["all_unchanged"]:].sum(0)
    out["class_cos"] = class_cosine(acc, args.keep_unlabeled)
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


def draw_cosine(ax, r, which, xr):
    """Horizontal boxes of cos(z1, z2) per group (from the histograms of all pixels)."""
    st = r["cos"]
    if which == "unchanged":
        keys = [("all", 0)] + [k for k in st if k[0] == "unchanged"]
        color = PALETTE[0]
    else:
        keys = [("all", 1)] + [k for k in st if k[0] == "changed"]
        color = PALETTE[1]
    keys = [k for k in keys if k in st]
    items = [dict(st[k], label=f"{st[k]['label']}  (n={st[k]['n']:,} px)") for k in keys]
    pos = np.arange(len(items))[::-1]
    bp = ax.bxp(items, positions=pos, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                medianprops={"color": "black", "lw": 1.2}, whiskerprops={"color": GREY},
                capprops={"color": GREY}, boxprops={"lw": 0})
    for k, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(GREY if k == 0 else color)
        patch.set_alpha(0.85)
    for p_, it in zip(pos, items):
        ax.plot(it["mean"], p_, "o", ms=4, color="black", zorder=3)
    ax.set_yticks(pos, [it["label"] for it in items], fontsize=7)
    ax.axhline(pos[0] - 0.5, color=LIGHT_GREY, lw=0.8)
    if ("all", 0) in st:
        ax.axvline(st[("all", 0)]["mean"], color=PALETTE[0], lw=1, ls="--", zorder=0)
    ax.set_xlim(*xr)
    for p_, it in zip(pos, items):
        ax.text(xr[1], p_, f" {it['mean']:.3f}", va="center", ha="left", fontsize=7)
    ax.set_xlabel("cos(z1, z2) of each pixel   (box: quartiles, bar: median, dot: mean; dashed: mean of all "
                  "unchanged pixels)", fontsize=8)
    _box_axes(ax)


def _cos_range(r):
    h = r["cos_hist_all"]
    cdf = np.cumsum(h) / h.sum()
    edges = np.linspace(-1, 1, NBINS + 1)
    lo, hi = edges[np.searchsorted(cdf, 0.005)], edges[np.searchsorted(cdf, 0.995) + 1]
    pad = 0.03 * (hi - lo)
    return lo - pad, min(1.0, hi + pad)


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


def draw_class_matrix(ax, cc):
    M = cc["M"]
    names = [cname(c) for c in cc["classes"]]
    im = _annotated_heatmap(ax, M, "Blues", np.nanmin(M), np.nanmax(M))
    K = len(names)
    for i in range(K):  # outline the diagonal (same class)
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.2))
    ax.set_xticks(range(K), names, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(K), [f"{n}  ({int(k):,} px)" for n, k in zip(names, cc["n"])], fontsize=8)
    ax.figure.colorbar(im, ax=ax, shrink=0.75, label="mean cosine similarity")


def draw_class_bars(ax, cc):
    names = [cname(c) for c in cc["classes"]]
    K = len(names)
    pos = np.arange(K)[::-1]
    hgt = 0.26
    ax.barh(pos + hgt, cc["within"], height=hgt, color=PALETTE[0], label="same class (all pairs)")
    ax.barh(pos, cc["within_xcrop"], height=hgt, color="#9cc3f0", label="same class (pairs from different crops)")
    ax.barh(pos - hgt, cc["other"], height=hgt, color=GREY, label="other classes (mean of the row, off-diagonal)")
    lo = min(np.nanmin(cc["within"]), np.nanmin(cc["within_xcrop"]), np.nanmin(cc["other"]))
    hi = max(np.nanmax(cc["within"]), np.nanmax(cc["within_xcrop"]), np.nanmax(cc["other"]))
    pad = 0.08 * (hi - lo + 1e-6)
    ax.set_xlim(min(0, lo - pad), hi + 4 * pad)
    for p_, w_, o_ in zip(pos, cc["within"], cc["other"]):
        ax.text(hi + pad, p_, f"gap {w_ - o_:+.3f}", va="center", fontsize=7)
    ax.set_yticks(pos, names, fontsize=8)
    ax.set_xlabel("mean cosine similarity between T1 pixel features", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=3, frameon=False)
    _box_axes(ax)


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
    ax.set_xlabel("pixel-level score on held-out images", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=3, frameon=False)
    _box_axes(ax)


def probe_title(pr):
    return (f"pixel accuracy {pr['acc']:.3f} | mean per-class accuracy {pr['bal_acc']:.3f} "
            f"(chance {1 / len(pr['classes']):.3f}) | mIoU {pr['miou']:.3f}")


def encoder_figures(enc, r, args):
    tag = f"{DATASET} | {enc} | {args.split} | pixel level (features upsampled {r['grid'][0]}x{r['grid'][1]} → " \
          f"{r['size'][0]}x{r['size'][1]})"
    figs = {}

    fig, ax = plt.subplots(figsize=(8.5, 7.5), constrained_layout=True)
    draw_classes(ax, r)
    ax.set_title(class_title(r), fontsize=10)
    ax.legend(markerscale=4, fontsize=8, loc="best")
    fig.suptitle(f"{tag}\nt-SNE of pixel features z1 (T1, class lc1) and z2 (T2, class lc2) | C = {r['C']}",
                 fontsize=11)
    figs[f"tsne_classes_{args.split}"] = fig

    st = r["cos"]
    n_rows = max(sum(k[0] == "unchanged" for k in st), sum(k[0] == "changed" for k in st)) + 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 1.6 + 0.38 * n_rows), constrained_layout=True)
    xr = _cos_range(r)
    draw_cosine(a1, r, "unchanged", xr)
    a1.set_title("unchanged pixels (change = 0, lc1 = lc2), per class", fontsize=10)
    draw_cosine(a2, r, "changed", xr)
    a2.set_title("changed pixels (change = 1, lc1 ≠ lc2), per transition lc1 → lc2", fontsize=10)
    fig.suptitle(f"{tag}\ncosine similarity between the T1 and T2 features of the same pixel, cos(z1, z2) "
                 f"(all {r['n_pixels']:,} pixels of the split)", fontsize=11)
    figs[f"cosine_z1_z2_{args.split}"] = fig

    cc = r["class_cos"]
    K = len(cc["classes"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 2.5 + 0.55 * K), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.2, 1]})
    draw_class_matrix(a1, cc)
    a1.set_title("mean cos(z1_p, z1_q) over all pairs of T1 pixels p (row class) and q (column class)\n"
                 "diagonal (outlined): same class, p ≠ q", fontsize=10)
    draw_class_bars(a2, cc)
    a2.set_title("same class vs other classes", fontsize=10)
    fig.suptitle(f"{tag}\nT1 only: cosine similarity between pixel features of the same / different land-cover "
                 f"classes", fontsize=11)
    figs[f"class_cosine_T1_{args.split}"] = fig

    pr = r["probe"]
    if pr is not None:
        K = len(pr["classes"])
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 2.5 + 0.55 * K), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.2, 1]})
        draw_confusion(a1, pr)
        a1.set_title("confusion matrix (% of each true class), all labelled T1 pixels of the held-out images",
                     fontsize=10)
        draw_probe_bars(a2, pr)
        a2.set_title("per class", fontsize=10)
        fig.suptitle(f"{tag}\nT1 linear probe (logistic regression on z1, {pr['n_folds']} folds grouped by image) | "
                     f"{probe_title(pr)}", fontsize=11)
        figs[f"probe_T1_{args.split}"] = fig
    return figs


def tsne_comparison_figure(results, args):
    encs = list(results)
    ncols = min(3, len(encs))
    nrows = int(np.ceil(len(encs) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5.6 * nrows), squeeze=False, constrained_layout=True)
    for ax in axs.flat[len(encs):]:
        ax.axis("off")
    for ax, enc in zip(axs.flat, encs):
        draw_classes(ax, results[enc])
        ax.set_title(f"{enc}\n{class_title(results[enc])}", fontsize=9)
    cls_present = sorted({int(c) for r in results.values() for c in np.unique(r["classes_cls"])})
    h_cls = [Line2D([], [], ls="", marker="o", color=CLASS_COLORS.get(c, GREY), label=cname(c)) for c in cls_present]
    fig.legend(handles=h_cls, title="land-cover class", loc="outside lower center", ncols=len(h_cls), fontsize=8)
    fig.suptitle(f"{DATASET} | {args.split} | t-SNE of PIXEL features per encoder, coloured by land-cover class")
    return fig


def _two_heatmaps(rows, encs, M, left_title, right_title, sep, suptitle):
    D = M - M[0][None, :]
    fig, axs = plt.subplots(1, 2, figsize=(5 + 2.6 * len(encs), 1.6 + 0.33 * len(rows)), constrained_layout=True)
    lim = np.nanmax(np.abs(D)) if np.isfinite(D).any() and np.nanmax(np.abs(D)) > 0 else 1
    for ax, A, cmap, vmin, vmax, title in ((axs[0], M, "Blues", np.nanmin(M), np.nanmax(M), left_title),
                                           (axs[1], D, "RdBu", -lim, lim, right_title)):
        im = _annotated_heatmap(ax, A, cmap, vmin, vmax)
        ax.set_xticks(range(len(encs)), encs, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), rows, fontsize=7)
        if sep is not None:
            ax.axhline(sep, color="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle(suptitle)
    return fig


def cosine_comparison_figure(results, transitions, args):
    """mean cos(z1, z2) per group (rows) x encoder (columns); right: minus the encoder's 'all unchanged' mean."""
    encs = list(results)
    unch = sorted({k[1] for r in results.values() for k in r["cos"] if k[0] == "unchanged"})
    keys = [("all", 0)] + [("unchanged", c) for c in unch] + [("all", 1)] + [("changed", t) for t in transitions]
    names = ["all unchanged"] + [f"= {cname(c)}" for c in unch] + ["all changed"] + [tname(t) for t in transitions]
    M = np.array([[results[e]["cos"][k]["mean"] if k in results[e]["cos"] else np.nan for e in encs] for k in keys])
    return _two_heatmaps(names, encs, M, "mean cos(z1, z2)", "mean cos(z1, z2) minus mean over all unchanged pixels",
                         len(unch) + 0.5, f"{DATASET} | {args.split} | pixel level | cos(z1, z2) per unchanged class "
                                          f"('= class') and per transition, per encoder")


def probe_comparison_figure(results, args):
    """Per-class IoU and recall of the T1 linear probe (rows) x encoder (columns), + overall scores."""
    encs = [e for e in results if results[e]["probe"] is not None]
    if not encs:
        return None
    classes = sorted({int(c) for e in encs for c in results[e]["probe"]["classes"]})
    rows = [cname(c) for c in classes] + ["mean (mIoU / mean recall)"]
    fig, axs = plt.subplots(1, 2, figsize=(5 + 2.6 * len(encs), 1.8 + 0.4 * len(rows)), constrained_layout=True)
    for ax, key, mean_key, title in ((axs[0], "iou", "miou", "IoU per class"),
                                     (axs[1], "recall", "bal_acc", "recall (per-class accuracy)")):
        A = np.full((len(rows), len(encs)), np.nan)
        for j, e in enumerate(encs):
            pr = results[e]["probe"]
            for c, v in zip(pr["classes"], pr[key]):
                A[classes.index(int(c)), j] = v
            A[-1, j] = pr[mean_key]
        im = _annotated_heatmap(ax, A, "Blues", 0, 1)
        ax.set_xticks(range(len(encs)), encs, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(rows)), rows, fontsize=8)
        ax.axhline(len(classes) - 0.5, color="black", lw=0.8)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle(f"{DATASET} | {args.split} | pixel level, T1 linear probe, held-out images, per encoder")
    return fig


def class_cosine_comparison_figure(results, args):
    """T1 same-class mean cosine per class (rows) x encoder (columns); right: minus the mean over other classes."""
    encs = list(results)
    classes = sorted({int(c) for r in results.values() for c in r["class_cos"]["classes"]})
    W = np.full((len(classes), len(encs)), np.nan)
    O = np.full_like(W, np.nan)
    for j, e in enumerate(encs):
        cc = results[e]["class_cos"]
        for c, w_, o_ in zip(cc["classes"], cc["within"], cc["other"]):
            W[classes.index(int(c)), j], O[classes.index(int(c)), j] = w_, o_
    names = [cname(c) for c in classes]
    fig, axs = plt.subplots(1, 2, figsize=(5 + 2.6 * len(encs), 1.8 + 0.4 * len(classes)), constrained_layout=True)
    G_ = W - O
    lim = np.nanmax(np.abs(G_)) if np.isfinite(G_).any() else 1
    for ax, A, cmap, vmin, vmax, title in (
            (axs[0], W, "Blues", np.nanmin(W), np.nanmax(W), "same class: mean cosine between T1 pixels of the class"),
            (axs[1], G_, "RdBu", -lim, lim, "same class minus mean over the other classes")):
        im = _annotated_heatmap(ax, A, cmap, vmin, vmax)
        ax.set_xticks(range(len(encs)), encs, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.6)
    fig.suptitle(f"{DATASET} | {args.split} | pixel level, T1 only | how similar the pixels of one land-cover class "
                 f"are, per encoder")
    return fig


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoders", default=None, help="comma-separated; default = every encoder with a cache")
    p.add_argument("--split", default="val")
    p.add_argument("--features_root", default=str(ROOT / "features"))
    p.add_argument("--n_per_class", type=int, default=1000, help="pixels per land-cover class in the t-SNE")
    p.add_argument("--n_transitions", type=int, default=15, help="most frequent transitions shown")
    p.add_argument("--min_pixels", type=int, default=1000, help="classes / transitions with fewer pixels are skipped")
    p.add_argument("--keep_unlabeled", action="store_true",
                   help="also put class 0 (unlabeled) in the t-SNE and the T1 class cosine")
    p.add_argument("--pca", type=int, default=50, help="PCA components before t-SNE and k-NN")
    p.add_argument("--perplexity", type=float, default=30)
    p.add_argument("--no_probe", action="store_true", help="skip the T1 linear probe")
    p.add_argument("--probe_n_per_class", type=int, default=3000, help="training pixels per class and fold")
    p.add_argument("--probe_C", type=float, default=1.0, help="inverse L2 strength of the logistic regression")
    p.add_argument("--probe_iter", type=int, default=1000)
    p.add_argument("--mem_gb", type=float, default=1.0, help="size of one batch of upsampled features (GB)")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--project", default="pds-cd-v2")
    args = p.parse_args()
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

    # same transitions for every encoder: most frequent in pixels (fractions summed over encoders, in case crops differ)
    total = Counter()
    for e in encs:
        cnt = pixel_transition_counts(load_pixel_maps(cache_path(root, e, args.split)))
        n = sum(cnt.values()) or 1
        for t, v in cnt.items():
            if v >= args.min_pixels:
                total[t] += v / n
    transitions = [t for t, _ in total.most_common(args.n_transitions)]
    print("transitions shown:", ", ".join(tname(t) for t in transitions))

    results, figs_all = {}, {}
    for e in encs:
        print(f"\n[{e}] upsampling to pixels, t-SNE, cosines ...")
        r = analyse_encoder(cache_path(root, e, args.split), transitions, args, device)
        results[e] = r
        cc = r["class_cos"]
        print(f"[{e}] C={r['C']} | {r['n_crops']} crops, {r['n_pixels']:,} pixels | k-NN class acc "
              f"{r['knn_class']:.3f} (chance {1 / r['n_classes']:.3f}) | mean cos(z1, z2): unchanged "
              f"{r['cos'][('all', 0)]['mean']:.3f}, changed {r['cos'][('all', 1)]['mean']:.3f}")
        if r["probe"] is not None:
            pr = r["probe"]
            print(f"[{e}] T1 linear probe: {probe_title(pr)}")
            print(f"[{e}]   IoU per class: " + "  ".join(f"{cname(c)} {v:.3f}" for c, v in zip(pr["classes"], pr["iou"])))
        print(f"[{e}] T1 class cosine:  " + "  ".join(
            f"{cname(c)} {w_:.3f}/{o_:.3f}" for c, w_, o_ in zip(cc["classes"], cc["within"], cc["other"]))
            + "   (same class / other classes)")
        out_dir = ROOT / "results" / DATASET / e
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in encoder_figures(e, r, args).items():
            fig.savefig(out_dir / f"{name}.png", dpi=130, bbox_inches="tight")
            figs_all[f"{e}/{name}"] = fig
        print(f"[{e}] figures saved to {out_dir}")

    out = ROOT / "results" / DATASET
    for name, fig in ((f"tsne_comparison_{args.split}", tsne_comparison_figure(results, args)),
                      (f"cosine_z1_z2_comparison_{args.split}", cosine_comparison_figure(results, transitions, args)),
                      (f"class_cosine_T1_comparison_{args.split}", class_cosine_comparison_figure(results, args)),
                      (f"probe_T1_comparison_{args.split}", probe_comparison_figure(results, args))):
        if fig is None:
            continue
        fig.savefig(out / f"{name}.png", dpi=110, bbox_inches="tight")
        figs_all[name] = fig
        print(f"saved {out / name}.png")

    rows = []
    for e, r in results.items():
        cu, cc_ = r["cos"][("all", 0)]["mean"], r["cos"][("all", 1)]["mean"]
        k = r["class_cos"]
        pr = r["probe"] or {}
        rows.append([e, r["C"], r["knn_class"], cu, cc_, cu - cc_, float(np.nanmean(k["within"])),
                     float(np.nanmean(k["other"])), pr.get("acc", np.nan), pr.get("bal_acc", np.nan),
                     pr.get("miou", np.nan)])
    print(f"\n{'encoder':22s}{'C':>6s}{'knn_class':>11s}{'cos_unch':>10s}{'cos_chg':>10s}{'gap':>8s}"
          f"{'T1_same':>9s}{'T1_other':>10s}{'probe_acc':>11s}{'probe_bal':>11s}{'probe_mIoU':>12s}")
    for row in rows:
        print(f"{row[0]:22s}{row[1]:6d}" + "".join(f"{v:>{w}.3f}" for v, w in
                                                 zip(row[2:], (11, 10, 10, 8, 9, 10, 11, 11, 12))))

    if not args.no_wandb:  # figures are already saved locally: a W&B failure must not crash the run
        try:
            import wandb
            run = wandb.init(project=args.project, job_type="analysis", dir=ROOT,
                             name=f"pixel-analysis-{DATASET}-{args.split}", tags=[DATASET, "pixel", "tsne"] + encs,
                             config=vars(args))
            log = {k: wandb.Image(f) for k, f in figs_all.items()}
            log["summary_table"] = wandb.Table(columns=["encoder", "C", "knn_class_bal_acc", "mean_cos_unchanged",
                                                        "mean_cos_changed", "gap", "T1_same_class_cos_mean",
                                                        "T1_other_class_cos_mean", "probe_pixel_acc",
                                                        "probe_mean_class_acc", "probe_mIoU"], data=rows)
            wandb.log(log)
            run.finish()
        except Exception as err:
            print(f"\n[W&B] logging failed ({type(err).__name__}: {err}); figures are in {ROOT / 'results' / DATASET}")
    plt.close("all")


if __name__ == "__main__":
    main()