"""Train the FeatureTransformer (encoder frozen) and save a checkpoint. No thresholds, no F1.

    python scripts/train.py --data hiucd
    python scripts/train.py --data levir --epochs 30 --seed 1 --augment false

Logs to W&B every epoch: train loss, lr, val feature loss, val AUROC/AP (model and raw,
on a fixed pixel subsample). Saves checkpoints/<run-name>.pt with the weights AND the config.
"""
import json
import secrets
import torch
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader

from pds_cd.config import ROOT, load_config
from pds_cd.datasets import build_dataset
from pds_cd.model import build_models
from pds_cd.model import build_models, split_tiles
from pds_cd.utils import fixed_rng, get_device, seed_everything
from pds_cd.metrics import METHODS, collect_errors, collect_errors_cached, encode_split, separability_torch

def unchanged_crops(change):
    """change: (B, H, W) pixel change map (1 = change) -> (B,) bool, True for crops with no changed pixel."""
    return change.flatten(1).amax(dim=1) == 0
def main():
    cfg = load_config() #builds the config dict
    run_id = secrets.token_hex(4)  # short unique id, also used in the checkpoint file name
    run = wandb.init(project=cfg["project"], config=cfg, job_type="train", dir=ROOT,
                     group=f"{cfg['dataset']}-{cfg['encoder']}", id=run_id,
                     name=f"{cfg['dataset']}-{cfg['encoder']}-seed{cfg['seed']}-{run_id}")
    cfg = dict(wandb.config)  # a sweep may have overridden values --> reads the config from WandB
    seed_everything(cfg["seed"]) #fixies the transformers initial weights, the dropout mask and the random train crops so the same seed gives the same run 
    device = get_device()

    train_ds = build_dataset(cfg, "train") #creates the datasets, train has augmentaition if augment=true, val never does, for HiUCD both use everything=true so each sample is (im1, im2, changemap, lc1, lc2)
    val_ds = build_dataset(cfg, "val")
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=cfg["num_workers"],
                              generator=torch.Generator().manual_seed(cfg["seed"])) #so that shuffle order and worker (eugmentation and crops) seeds depend only on seed
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False,
                            num_workers=4)  # fixed: the random val crops depend on batch_size / num_workers
    print(f"train: {len(train_ds)} samples, {len(train_loader)} batches | val: {len(val_ds)} samples")

    enc, tr = build_models(cfg, device)                       # unchanged (line 61)

    # weight decay only on the weight matrices (2-D: attention, MLP, out_head);
    # none on biases, LayerNorm gamma/beta, pos_embed, query_embed
    decay = [p for p in tr.parameters() if p.ndim == 2]
    no_decay = [p for p in tr.parameters() if p.ndim != 2]
    param_groups = [{"params": decay, "weight_decay": cfg["weight_decay"]},
                    {"params": no_decay, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(param_groups, lr=cfg["lr"], betas=(0.9, cfg["beta2"]))

    if cfg["schedule"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], pct_start=cfg["pct_start"],
                                                    div_factor=cfg["div_factor"],
                                                    total_steps=cfg["epochs"] * len(train_loader))
    elif cfg["schedule"] == "constant":
        # linear warm-up, then constant lr: the model at epoch N does not depend on the total number of epochs,
        # so the best epoch on val (save_best) is a real early-stopping point
        warmup = max(1, int(cfg["warmup_epochs"] * len(train_loader)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warmup))
    else:
        raise ValueError(f"Unknown schedule {cfg['schedule']!r} (onecycle | constant)")
    val_feats = None  # cache_val: val encoder features, filled at the first evaluation
    history = []  # per-epoch val metrics, written to <checkpoint>.json at the end (read by hparam_search.py)
    best_ap, best_state = -1.0, None  # save_best: transformer weights at the best val AP epoch
    for ep in range(cfg["epochs"]):
        tr.train() #turns on trainnf mode : dropout active
        enc.eval() #keeps the encoder in inference mode because the evaluation at the end of each epoch also calls .eval(), and the next epoch must switch the transformer back to .train()
        tot, n_used, kept = 0.0, 0, 0.0 #accumulates the loss (and the kept-patch fraction) to average them over the epoch
        for batch in train_loader:
            im1, im2 = batch[0].to(device), batch[1].to(device) #takes t1 and t2 and moves them to the GPU
            change = split_tiles(batch[2].to(device), getattr(enc, "tiles", 1))  # pixel change map, only masks the loss; cut like the features
            with torch.no_grad(): #encodes both dates --> each image put into the feature embedding space, no gradient computed for the encoder
                x, y = enc(im1), enc(im2)
            if cfg["train_unchanged_only"]:
                keep = unchanged_crops(change)        # only crops with no changed pixel are used for training
            else:
                keep = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)   # every crop is used
            kept += float(keep.float().mean())
            if not keep.any(): #no unchanged crop in this batch: nothing to learn from, skip it
                sched.step()
                continue
            pe = ((tr(x[keep]) - y[keep]) ** 2).mean(dim=1).flatten()   # per-patch feature error (mean over channels)
            if cfg["trim_frac"] > 0:
                # trimmed loss: the trim_frac patches with the highest error (mostly real changes) get no gradient.
                # At step 0 x_hat = x, so the first ranking is by the raw error ||y - x||.
                n_keep = max(1, int(round((1 - cfg["trim_frac"]) * pe.numel())))
                thr = pe.detach().kthvalue(n_keep).values
                loss = pe[pe.detach() <= thr].mean()
            else:
                loss = pe.mean()                      # = F.mse_loss(x_hat, y)
            opt.zero_grad() #clears the gradients of the previous batch
            loss.backward() #compute the gradients of the loss w.r.t. the transformer parameters
            opt.step() #updates the weights 
            sched.step() #move the learning rate one step alorg the OneCycle schedule
            tot += loss.item() #.item() turns the 1-element tensor into a plain Python float
            n_used += 1

        with fixed_rng(cfg["eval_seed"]):  # same val crops every epoch, training RNG untouched
            if cfg["cache_val"]:     # encoder frozen + same crops: val features computed once, only the transformer runs
                if val_feats is None:
                    val_feats = encode_split(val_loader, enc, device)
                val = collect_errors_cached(val_feats, tr, device, on_device=True)
            else:
                val = collect_errors(val_loader, enc, tr, device, on_device=True)   # all val pixels, metrics on GPU
        #collect_errors runs the whole val set and retiurns val["model"]: per-pixel error ‖x̂ − y‖² (with transformer), val["raw"]: per-pixel error ‖x − y‖² (without transformer), val["labels"]: ground truth labels, val["feat_loss"]: mean of val["model"] over all pixels
        log = {"epoch": ep, "train/loss": tot / max(n_used, 1),
               "train/kept_crop_frac": kept / len(train_loader),
               "lr": sched.get_last_lr()[0],
               "val/feat_loss_unchanged": val["feat_loss_unchanged"],           # x_hat vs y, unchanged patches only
               "val/feat_loss_unchanged_raw": val["feat_loss_unchanged_raw"],   # x vs y (copy T1), same patches
               "val/feat_loss_changed": val["feat_loss_changed"],               # x_hat vs y, changed patches (>= 50 % changed)
               "val/feat_loss_changed_raw": val["feat_loss_changed_raw"],       # x vs y, same patches
               # contrast = loss changed / loss unchanged: must stay ABOVE the raw contrast for detection to improve
               "val/contrast": val["feat_loss_changed"] / max(val["feat_loss_unchanged"], 1e-12),
               "val/contrast_raw": val["feat_loss_changed_raw"] / max(val["feat_loss_unchanged_raw"], 1e-12)}
        #log builds the dictionary of metrics to log to WandB, including the average training loss, the current learning rate, and the validation feature loss
        for m in METHODS:
            for k, v in separability_torch(val[m], val["labels"]).items():
                log[f"val/{k}_{m}"] = v
        wandb.log(log)
        history.append(log)
        if cfg["save_best"] and log["val/ap_model"] > best_ap:
            best_ap = log["val/ap_model"]
            best_state = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items()}
        print(f"epoch {ep:3d} | train {log['train/loss']:.4f} | val unchanged {log['val/feat_loss_unchanged']:.4f} "
              f"(raw {log['val/feat_loss_unchanged_raw']:.4f}) | changed {log['val/feat_loss_changed']:.4f} "
              f"(raw {log['val/feat_loss_changed_raw']:.4f}) | contrast {log['val/contrast']:.2f} "
              f"(raw {log['val/contrast_raw']:.2f}) | "
              f"AUROC model {log['val/auroc_model']:.3f} raw {log['val/auroc_raw']:.3f}")

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    run_name = run.name or run.id  # run.name is None in offline mode
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({"transformer": tr.state_dict(), "cfg": cfg, "train_run_id": run.id,
                "train_run_name": run_name}, ckpt_path)
    run.summary["checkpoint"] = str(ckpt_path)
    best_path = None
    if cfg["save_best"]:
        best_path = ckpt_dir / f"{run_name}-best.pt"
        best_ep = max(history, key=lambda h: h["val/ap_model"])["epoch"]
        torch.save({"transformer": best_state, "cfg": cfg, "train_run_id": run.id,
                    "train_run_name": f"{run_name}-best", "epoch": best_ep}, best_path)
        run.summary["best_checkpoint"] = str(best_path)
        run.summary["best_epoch"] = best_ep

    # metrics summary next to the checkpoint: last epoch, mean of the last 5 epochs (val AP jumps ~±0.03
    # between epochs, so the mean is a steadier score), and best epoch on val AP (optimistic, for info only)
    val_keys = [k for k in history[-1] if k.startswith("val/")]
    last5 = history[-5:]
    best = max(history, key=lambda h: h["val/ap_model"])
    results = {"run_name": run_name, "run_id": run.id, "checkpoint": str(ckpt_path), "cfg": cfg,
               "last": {k: history[-1][k] for k in val_keys},
               "last5_mean": {k: sum(h[k] for h in last5) / len(last5) for k in val_keys},
               "best_epoch": best["epoch"], "best": {k: best[k] for k in val_keys},
               "train_loss_last": history[-1]["train/loss"],
               "best_checkpoint": str(best_path) if best_path else None}
    ckpt_path.with_suffix(".json").write_text(json.dumps(results, indent=1, default=str))
    if cfg["log_model"]:
        art = wandb.Artifact(f"transformer-{cfg['dataset']}-{cfg['encoder']}", type="model",
                             metadata={"seed": cfg["seed"]})
        art.add_file(str(ckpt_path))
        run.log_artifact(art)
    print(f"checkpoint saved: {ckpt_path}\nnext: python scripts/evaluate.py --ckpt {ckpt_path}")
    run.finish()


if __name__ == "__main__":
    main()