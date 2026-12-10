"""Feature loss on CHANGED vs UNCHANGED val patches for existing checkpoints (no training).

    python scripts/changed_loss.py --hs-dir logs/hparam_search/hiucd-dinov3_vitb16      # every run of a search
    python scripts/changed_loss.py --ckpts checkpoints/a.pt checkpoints/b.pt              # any checkpoints
    add --split test to use the test split

Question: does the transformer learn the real changes? Per checkpoint, on the val patches:
  unchanged patches (no changed pixel)  : loss model vs raw -> should DROP (normal change predicted)
  changed patches (>= 50 % changed)     : loss model vs raw -> should stay HIGH (real change not predicted)
  contrast = loss changed / loss unchanged: the higher, the easier to separate. If the model lowers the changed
  loss as much as (or more than) the unchanged one, it has learnt the changes and the contrast drops.

The encoder is frozen and the val tiles are fixed, so the encoder features are computed ONCE per
(dataset, encoder, crop, tiles) and reused for every checkpoint: only the transformer runs per checkpoint.
Output: <out>.md and <out>.csv (default: in --hs-dir, or logs/changed_loss_<date>).
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pds_cd.config import ROOT
from pds_cd.datasets import build_dataset
from pds_cd.metrics import CHANGED_FRAC, patch_counts, patch_loss_sums
from pds_cd.model import build_encoder, build_transformer, split_tiles
from pds_cd.utils import fixed_rng, get_device

FEAT_KEYS = ("dataset", "root", "encoder", "crop", "tiles", "resize_to", "eval_tiles", "val_tiles")


@torch.no_grad()
def encode_split(cfg, split, device):
    """Encoder features of the whole split, kept on the CPU: list of (x, y, frac) batches, same loader and
    same fixed RNG as train.py / evaluate.py, so the patches are exactly those of the W&B metrics."""
    enc = build_encoder(cfg, device)
    ds = build_dataset(cfg, split)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)
    out = []
    with fixed_rng(cfg["eval_seed"]):
        for batch in loader:
            x, y = enc(batch[0].to(device)), enc(batch[1].to(device))
            cm = split_tiles(batch[2], getattr(enc, "tiles", 1))
            frac = F.adaptive_avg_pool2d(cm.to(device).float().unsqueeze(1), y.shape[-2:])
            out.append((x.cpu(), y.cpu(), frac.cpu()))
    del enc
    torch.cuda.empty_cache()
    print(f"  {split}: {len(ds)} samples encoded")
    return out


@torch.no_grad()
def losses(tr, feats, device):
    """Mean patch loss on unchanged / changed patches, for the model (x_hat) and raw (x)."""
    s = {k: 0.0 for k in ("unch_model", "chg_model", "unch_raw", "chg_raw")}
    n_u = n_c = 0.0
    tr.eval()
    for x, y, frac in feats:
        x, y, frac = x.to(device), y.to(device), frac.to(device)
        for m, pred in (("model", tr(x) if tr is not None else x), ("raw", x)):
            su, sc = patch_loss_sums(pred, y, frac)
            s[f"unch_{m}"] += su
            s[f"chg_{m}"] += sc
        nu, nc = patch_counts(frac)
        n_u += nu
        n_c += nc
    r = {k: v / max(n_u if k.startswith("unch") else n_c, 1) for k, v in s.items()}
    r["n_unch"], r["n_chg"] = int(n_u), int(n_c)
    return r


def load_names(hs_dir):
    """checkpoint path -> (name, seed, short config) from an hparam_search folder."""
    names = {}
    for line in (hs_dir / "results.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            c = r["search_cfg"]
            cfg = (f"lr={c['lr']:g} wd={c['weight_decay']:g} pct={c['pct_start']:g} ep={c['epochs']} "
                   f"L={c['n_encoder_layers']}/{c['n_decoder_layers']} drop={c['dropout']:g} aug={int(c['augment'])} "
                   f"norm={int(c['encoder_final_norm'])}")
            names[str(Path(r["checkpoint"]).resolve())] = (r["name"], r["seed"], cfg)
    return names


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hs-dir", type=Path, help="hparam_search folder: every checkpoint in its results.jsonl")
    p.add_argument("--ckpts", nargs="+", type=Path, default=[], help="checkpoint files")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--out", type=Path, help="output path without extension")
    args = p.parse_args()

    names, ckpts = {}, list(args.ckpts)
    if args.hs_dir:
        hs_dir = args.hs_dir if args.hs_dir.is_absolute() else ROOT / args.hs_dir
        names = load_names(hs_dir)
        ckpts += [Path(c) for c in names]
    if not ckpts:
        p.error("give --hs-dir or --ckpts")
    out = args.out or ((hs_dir if args.hs_dir else ROOT / "logs") / f"changed_loss_{args.split}_{datetime.now():%Y%m%d_%H%M}")

    device = get_device()
    cache, rows = {}, []
    for i, ck in enumerate(ckpts):
        if not ck.exists():
            print(f"!! missing {ck}, skipped")
            continue
        state = torch.load(ck, map_location=device)
        cfg = state["cfg"]
        fkey = tuple(cfg.get(k) for k in FEAT_KEYS)
        if fkey not in cache:
            print(f"encoding {args.split} with {cfg['encoder']} ({cfg['dataset']}) ...")
            cache[fkey] = encode_split(cfg, args.split, device)
        feats = cache[fkey]
        x0 = feats[0][0]
        tr = build_transformer(cfg, x0.shape[1], x0.shape[-2] * x0.shape[-1], device)
        tr.load_state_dict(state["transformer"])
        r = losses(tr, feats, device)
        name, seed, short = names.get(str(ck.resolve()), (ck.stem, cfg.get("seed"), ""))
        rows.append({"checkpoint": ck.stem, "name": name, "seed": seed, "config": short, **r})
        print(f"[{i + 1}/{len(ckpts)}] {name} seed {seed} | unchanged {r['unch_model']:.4f} (raw {r['unch_raw']:.4f}) "
              f"| changed {r['chg_model']:.4f} (raw {r['chg_raw']:.4f})")

    if not rows:
        return
    eps = 1e-12
    for r in rows:
        r["unch_drop_pct"] = 100 * (1 - r["unch_model"] / max(r["unch_raw"], eps))   # how much the model lowers the loss
        r["chg_drop_pct"] = 100 * (1 - r["chg_model"] / max(r["chg_raw"], eps))
        r["contrast_model"] = r["chg_model"] / max(r["unch_model"], eps)             # changed / unchanged loss
        r["contrast_raw"] = r["chg_raw"] / max(r["unch_raw"], eps)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    r0 = rows[0]
    L = [f"# Feature loss on changed vs unchanged {args.split} patches", "",
         f"{datetime.now():%Y-%m-%d %H:%M}. Unchanged patch = no changed pixel ({r0['n_unch']} patches); "
         f"changed patch = >= {CHANGED_FRAC:.0%} changed pixels ({r0['n_chg']} patches); mixed patches excluded.", "",
         f"**Raw (copy T1)**: unchanged {r0['unch_raw']:.4f}, changed {r0['chg_raw']:.4f}, "
         f"contrast changed/unchanged {r0['contrast_raw']:.2f}.", "",
         "Drop = how much the model lowers the loss vs raw. Wanted: large drop on unchanged, small drop on changed, "
         "contrast above raw.", "",
         "| run | seed | config | loss unch. | drop unch. | loss chg. | drop chg. | contrast model | contrast raw |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["name"], r["seed"] if r["seed"] is not None else -1)):
        L.append(f"| {r['name']} | {r['seed']} | {r['config']} | {r['unch_model']:.4f} | {r['unch_drop_pct']:.1f} % | "
                 f"{r['chg_model']:.4f} | {r['chg_drop_pct']:.1f} % | {r['contrast_model']:.2f} | {r['contrast_raw']:.2f} |")
    out.with_suffix(".md").write_text("\n".join(L) + "\n")
    print(f"\nwritten: {out.with_suffix('.md')} and .csv")


if __name__ == "__main__":
    main()