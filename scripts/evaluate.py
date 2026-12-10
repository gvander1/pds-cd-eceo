"""Evaluate a saved checkpoint. Never trains.

    python scripts/evaluate.py --ckpt checkpoints/<run-name>.pt
    python scripts/evaluate.py --ckpt checkpoints/<run-name>.pt --split test --thr-split val

Protocol: for each signal (model / raw), the threshold maximising F1 on --thr-split
(default: TRAIN without augmentation, as in the notebook) is applied to the evaluated split.
--thr-split must differ from --split (otherwise the F1 is optimistic).
Logs to W&B: thresholds, F1 / precision / recall / AUROC / AP (= AUPRC), predicted vs true
positive fractions, error histograms, PR / ROC curves and example predictions.
"""
import argparse

import torch
import wandb
from torch.utils.data import DataLoader

from pds_cd.config import ROOT
from pds_cd.datasets import build_dataset
from pds_cd.metrics import (METHODS, best_f1_threshold, collect_errors, pr_roc_curves, scores_at_threshold,
                            separability)
from pds_cd.model import build_models
from pds_cd.utils import fixed_rng, get_device
from pds_cd.viz import error_histograms, pick_indices, pr_roc_figure, predict_samples, visualize_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--thr-split", default="train", choices=["train", "val"],
                   help="split on which the F1-optimal threshold is chosen")
    p.add_argument("--eval-tiles", "--val-tiles", dest="eval_tiles", action="store_true",
                   help="val (LEVIR) / val and test (Hi-UCD) = full grid of tiles, every pixel scored")
    args = p.parse_args()
    if args.thr_split == args.split:
        raise ValueError("--thr-split must differ from --split (threshold chosen on the evaluated split)")
    ts = args.thr_split

    device = get_device()
    ckpt = torch.load(args.ckpt, map_location=device) 
    cfg = ckpt["cfg"]  # exactly the config used for training
    if args.eval_tiles:          # overrides the training config; recorded in the W&B config of this eval run
        cfg["val_tiles"] = True    # LEVIR: val tiled (test always is)
        cfg["eval_tiles"] = True   # Hi-UCD: val and test tiled
    enc, tr = build_models(cfg, device) #rebuilds the encoder and transformer models with the same architecture as used in training
    tr.load_state_dict(ckpt["transformer"]) #replaces the transformer's random initial weights with the trained weights

    run = wandb.init(project=cfg["project"], job_type="eval", dir=ROOT,
                     group=f"{cfg['dataset']}-{cfg['encoder']}", #same group as the training so they sit together in wandb
                     name=f"eval-{args.split}-thr{ts}{'-evaltiles' if args.eval_tiles else ''}-{ckpt['train_run_name']}",
                     tags=[cfg["dataset"], cfg["encoder"], args.split],
                     config={**cfg, "eval_split": args.split, "thr_split": ts,
                             "train_run_id": ckpt["train_run_id"]})

    #this part builds the two data source needed for the evaluation: the trainset to choose the threshold and the val to measure performance
    #loader: given a split name (train, val, test) and optionally an augmentation flag, it creates a dataset (access one sample with ds[6]) and a dataloader and returns both
    def loader(split, augment=None): 
        ds = build_dataset(cfg, split, augment=augment)
        return ds, DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)  # fixed: crops depend on these

    _, thr_loader = loader(ts, augment=False)  # threshold split, never augmented
    eval_ds, eval_loader = loader(args.split)

    with fixed_rng(cfg["eval_seed"]):
        tr_err = collect_errors(thr_loader, enc, tr, device)  # errors computede on the split used to chooose the changescore 
    with fixed_rng(cfg["eval_seed"]):
        ev_err = collect_errors(eval_loader, enc, tr, device)

    summary, thresholds, ops, curves = {}, {}, {}, {}
    for m in METHODS:
        thr, f1_train = best_f1_threshold(tr_err[m], tr_err["labels"]) #best F1 threshold and F1 score obtained on selected split (val by default)
        thresholds[m] = thr
        summary[f"{ts}/threshold_{m}"] = thr
        summary[f"{ts}/f1_{m}"] = f1_train
        for k, v in separability(tr_err[m], tr_err["labels"]).items():
            summary[f"{ts}/{k}_{m}"] = v
        ops[m] = scores_at_threshold(ev_err[m], ev_err["labels"], thr)
        for k, v in ops[m].items():
            summary[f"{args.split}/{k}_{m}"] = v
        curves[m] = pr_roc_curves(ev_err[m], ev_err["labels"])  # AUPRC (= AP), AUROC + curves
        summary[f"{args.split}/ap_{m}"] = curves[m]["auprc"]
        summary[f"{args.split}/auroc_{m}"] = curves[m]["auroc"]
        summary[f"{args.split}/oracle_f1_{m}"] = curves[m]["oracle"]["f1"]  # best F1 if thr chosen on this split
        summary[f"{args.split}/oracle_threshold_{m}"] = curves[m]["oracle"]["threshold"]
    summary[f"{args.split}/feat_loss_unchanged"] = ev_err["feat_loss_unchanged"]          # model, unchanged patches
    summary[f"{args.split}/feat_loss_unchanged_raw"] = ev_err["feat_loss_unchanged_raw"]  # copy T1, same patches
    summary[f"{args.split}/feat_loss_changed"] = ev_err["feat_loss_changed"]              # model, changed patches
    summary[f"{args.split}/feat_loss_changed_raw"] = ev_err["feat_loss_changed_raw"]      # copy T1, same patches
    run.summary.update(summary)

    for k, v in sorted(summary.items()):
        print(f"{k:32s} {v:.4f}")

    # --- figures ---  (every title says which dataset / encoder / seed it comes from)
    tag = f"{cfg['dataset']} | {cfg['encoder']} | seed {cfg['seed']}"
    figs = {f"hist/{ts}": error_histograms(tr_err, thresholds, f"{tag} | {ts}"),
            f"hist/{args.split}": error_histograms(ev_err, thresholds, f"{tag} | {args.split}"),
            f"curves/{args.split}": pr_roc_figure(curves, ops, f"{tag} | {args.split} (thr from {ts})")}
    out_dir = ROOT / "figures" / (run.name or run.id)  # run.name is None in offline mode
    out_dir.mkdir(parents=True, exist_ok=True)
    figs[f"curves/{args.split}"].savefig(out_dir / f"pr_roc_{args.split}.png", dpi=150)
    print(f"PR / ROC curves saved to {out_dir}")

    with fixed_rng(cfg["eval_seed"]):
        idx = pick_indices(eval_ds, cfg["n_vis"], seed=cfg["eval_seed"])
        im1, im2, labels, err_model, err_raw = predict_samples(enc, tr, eval_ds, device, idx)
    for m, err in (("model", err_model), ("raw", err_raw)):
        figs[f"examples/{m}"] = visualize_predictions(im1, im2, labels, err, threshold=thresholds[m],
                                                      indices=idx, title=f"{tag} | {args.split} | {m}")

    class_labels = {0: "no change", 1: "change"}
    overlays = [wandb.Image(im2[i].permute(1, 2, 0).numpy(), caption=f"{cfg['dataset']} #{idx[i]}", masks={
        "ground_truth": {"mask_data": labels[i].numpy().astype("uint8"), "class_labels": class_labels},
        "prediction": {"mask_data": (err_model[i] > thresholds["model"]).numpy().astype("uint8"),
                       "class_labels": class_labels},
    }) for i in range(len(idx))]

    wandb.log({**{k: wandb.Image(f) for k, f in figs.items()}, "examples/overlay_model": overlays})
    run.finish()


if __name__ == "__main__":
    main()