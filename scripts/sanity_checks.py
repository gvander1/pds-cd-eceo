"""Data check: is the dataset on disk complete and readable? Looks only at the files and the label values,
not at what the images show (no model, no encoder).

    python scripts/sanity_checks.py --data hiucd
    python scripts/sanity_checks.py --data levir
    python scripts/sanity_checks.py --data hiucd --max_images 4        # first 4 images per split (smoke test)

For every split (train, val, test), as the dataloader reads them (folders from datasets.py, root from the config):
  1. files    : the T1, T2 and label folders exist and hold exactly the same file names
  2. count    : number of pairs per split (LEVIR: compared with the official 445 / 64 / 128, train_76 excluded)
  3. readable : every PNG opens and decodes completely (a truncated download fails here)
  4. sizes    : T1, T2 and label of a pair have the same size; all images of a split have the same size
  5. format   : images RGB; labels with the expected channels (Hi-UCD: 3 = lc1, lc2, change; LEVIR: 1)
  6. values   : label values in the expected set (Hi-UCD land cover 0..9, change 0 / 1 / 2). LEVIR: values other
                than 0 / 255 are listed as INFO with their pixel count (the loader thresholds at 127)
Prints PASS / FAIL per check and, per split, the fraction of changed pixels. Exit code 1 if any check fails.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

from pds_cd.config import load_config
from pds_cd.datasets import HIUCD_FOLDERS, LEVIRCD_Dataset, SPLITS, list_png

LEVIR_COUNTS = {"train": 445, "val": 64, "test": 128}   # official split sizes
HIUCD_LC = set(range(10))                                # 0 = unlabelled, 1..9 = land-cover classes
HIUCD_CHANGE = {0, 1, 2}                                 # change channel: 0 unlabelled, 1 no change, 2 change
LEVIR_LABEL = {0, 255}

failed = []


def report(ok, name, msg):
    tag = {True: "PASS", False: "FAIL", None: "INFO"}[ok]
    if ok is False:
        failed.append(name)
    print(f"[{tag}] {name}: {msg}")


def folders(cfg, split):
    if cfg["dataset"] == "hiucd":
        return [os.path.join(cfg["root"], f) for f in HIUCD_FOLDERS[split]]
    return [os.path.join(cfg["root"], split, sub) for sub in ("A", "B", "label")]


def read(path):
    """Fully decoded array, or the error message if the file is unreadable / truncated."""
    try:
        with Image.open(path) as im:
            im.load()
            return np.asarray(im), im.mode
    except Exception as err:   # truncated PNG, wrong format, permission ...
        return None, f"{type(err).__name__}: {err}"


def check_split(cfg, split, max_images):
    name = f"{cfg['dataset']} {split}"
    dirs = folders(cfg, split)
    missing = [d for d in dirs if not os.path.isdir(d)]
    if missing:
        report(False, f"{name} files", f"missing folder(s) {missing}")
        return
    lists = [list_png(d) for d in dirs]
    s1, s2, s3 = (set(l) for l in lists)
    if s1 == s2 == s3:
        report(True, f"{name} files", f"{len(lists[0])} pairs, same names in T1 / T2 / label")
    else:
        diff = sorted((s1 ^ s2) | (s1 ^ s3))
        report(False, f"{name} files", f"names differ between folders, e.g. {diff[:5]} ({len(diff)} in total)")
    names = sorted(s1 & s2 & s3)

    if cfg["dataset"] == "levir" and not max_images:
        n = len([x for x in names if x not in LEVIRCD_Dataset.EXCLUDE])
        expected = LEVIR_COUNTS[split] - len([x for x in LEVIRCD_Dataset.EXCLUDE if x.startswith(split)])
        report(n == expected, f"{name} count", f"{n} pairs used (expected {expected})")
    if max_images:
        names = names[:max_images]

    excluded = LEVIRCD_Dataset.EXCLUDE if cfg["dataset"] == "levir" else set()
    unreadable, sizes, size_err, fmt_err, val_err = [], set(), [], [], []
    odd_files, odd_px = [], 0   # LEVIR: label values other than 0 / 255
    changed = total = 0
    for n in names:
        (a1, m1), (a2, m2), (lab, ml) = (read(os.path.join(d, n)) for d in dirs)
        bad = [(d, m) for d, a, m in zip(("T1", "T2", "label"), (a1, a2, lab), (m1, m2, ml)) if a is None]
        if bad:
            if n not in excluded:
                unreadable.append(f"{n} {bad[0][0]} ({bad[0][1]})")
            continue
        sizes.add(a1.shape[:2])
        if not (a1.shape[:2] == a2.shape[:2] == lab.shape[:2]):
            size_err.append(f"{n}: T1 {a1.shape[:2]} T2 {a2.shape[:2]} label {lab.shape[:2]}")
        if m1 != "RGB" or m2 != "RGB":
            fmt_err.append(f"{n}: images {m1} / {m2}")
        if cfg["dataset"] == "hiucd":
            if lab.ndim != 3 or lab.shape[2] < 3:
                fmt_err.append(f"{n}: label shape {lab.shape}, expected 3 channels")
                continue
            for c, allowed in ((0, HIUCD_LC), (1, HIUCD_LC), (2, HIUCD_CHANGE)):
                extra = set(np.unique(lab[..., c]).tolist()) - allowed
                if extra:
                    val_err.append(f"{n} channel {c}: {sorted(extra)}")
            changed += int((lab[..., 2] == 2).sum())
        else:
            if lab.ndim == 3:   # saved as RGB: the loader takes .convert("L"), fine if the channels are equal
                fmt_err.append(f"{n}: label has {lab.shape[2]} channels (loader converts to grey)")
                lab = np.asarray(Image.open(os.path.join(dirs[2], n)).convert("L"))
            odd = ~np.isin(lab, list(LEVIR_LABEL))
            if odd.any():   # not a download error: the loader maps > 127 to change, the rest to no change
                odd_files.append(f"{n}: {sorted(np.unique(lab[odd]).tolist())}")
                odd_px += int(odd.sum())
            changed += int((lab > 127).sum())
        total += lab.shape[0] * lab.shape[1]

    report(not unreadable, f"{name} readable", f"{len(names) - len(unreadable)}/{len(names)} pairs decode"
           + (f"; e.g. {unreadable[:3]}" if unreadable else "")
           + (f" ({sorted(excluded & set(names))} excluded on purpose)" if excluded & set(names) else ""))
    report(not size_err and len(sizes) <= 1, f"{name} sizes",
           f"image size {sorted(sizes)}" + (f"; mismatches e.g. {size_err[:3]}" if size_err else ""))
    report(not fmt_err, f"{name} format", "images RGB, labels as expected" if not fmt_err else f"e.g. {fmt_err[:3]}")
    report(not val_err, f"{name} values", "label values in the expected set" if not val_err else f"e.g. {val_err[:3]}")
    if odd_files:
        report(None, f"{name} label values", f"{len(odd_files)} files with values other than 0 / 255 ({odd_px} pixels, "
               f"{odd_px / max(total, 1):.4%} of all), e.g. {odd_files[:3]}; the loader counts > 127 as change")
    if total:
        report(None, f"{name} changes", f"{changed / total:.2%} changed pixels")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args, rest = p.parse_known_args()
    cfg = load_config(rest)   # --data, --max_images and any other config key (ignored here)
    print(f"{cfg['dataset']} in {cfg['root']}\n")
    for split in SPLITS:
        check_split(cfg, split, cfg.get("max_images"))
        print()
    print(f"{'all checks passed' if not failed else f'{len(failed)} check(s) failed: {failed}'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()