"""Hyperparameter search for the FeatureTransformer trained on the WHOLE train set (changed + unchanged):
does encoder + transformer beat the encoder alone (raw)?

One stage per call, so other encoders can be run between stages. Each (data, encoder) has its own folder
logs/hparam_search/<data>-<encoder>/ ; runs already done are skipped (re-launch = resume).

    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage 0
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage 1
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage 2
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage 3
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage 4       # short runs, constant lr, early stopping
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --stage all     # 0 -> 4 in one go (done runs skipped)
    python scripts/hparam_search.py --data hiucd --encoder dinov3_vitb16 --summary     # only rewrites summary.md
    add --dry-run to any stage to print the train.py commands without running them

Stage 0: SOCLE x seeds 0, 1, 2 x encoder_final_norm false / true (6 runs). Gives the seed noise and fixes
         encoder_final_norm for the later stages (true only if it beats false by more than the seed sd).
Stage 1: one factor at a time around the SOCLE (STAGE1 list, seed 0).
Stage 2: lr / pct_start / epochs / layers set to their stage-1 best when it beats the socle by more than the
         noise of a single-run difference (sqrt(2) x seed sd), then a 2 x 2 x 2 grid on the regularisation
         (dropout, weight decay, augment), seed 0.
Stage 3: top 3 configs of stages 1-2 on seeds 1 and 2, then evaluate.py --split test --thr-split val on those
         3 configs and on the socle (3 seeds each). The configs are chosen on val: test is the unbiased check.

Stage 4: constant lr (1-epoch warm-up) instead of OneCycle, STAGE4_EPOCHS epochs, checkpoint of the best val-AP epoch
         kept (early stopping). All STAGE4 lr on seed 0, then the STAGE4_TOP best (val AP at the best epoch) on seeds
         1 and 2; their best checkpoints (3 seeds) are evaluated on test. Reason: every run peaks
         slightly above raw early (epochs ~7-26) then degrades; with a constant lr the model at epoch N does not depend
         on the run length, so the best val epoch is a real stopping point.

Stage 5: transformer depth (STAGE5) with the best stage-4 lr, same protocol as stage 4.
Stage 7: base setup and trimmed loss 20 %, final model and early stopping (best val-AP epoch), on test; for any
         encoder / dataset without the earlier stages (see scripts/encoder_sweep.py).
Stage 6: trimmed loss (trim_frac 0.1 / 0.2 / 0.3) on the stage-0 socle, best on 3 seeds; reference with
         train_unchanged_only true (3 seeds) and per-patch MLP baseline (seed 0); final checkpoints tested.
         Judged on AP/AUROC vs raw AND on the contrast loss changed / loss unchanged (raw 1.83 on Hi-UCD val).

Score = val AP of the model, mean of the last 5 epochs (stages 4-5: best epoch) (written by train.py in <checkpoint>.json).
The raw score (copy T1) is the same for every run of a (data, encoder) pair.
"""
import argparse
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------------------------------------------
# Common to EVERY run (passed explicitly, so a later change of base.yaml cannot change the search silently)
FIXED = {
    "train_unchanged_only": False,   # whole train set: changed + unchanged crops
    "batch_size": 16,
    "div_factor": 25,                # OneCycle: starts at lr / 25, warm-up, cosine annealing
    "beta2": 0.999,
    "preload": True,
}
# n_heads per encoder: head dim 64 everywhere (fixed, not searched)
HEADS = {"dinov2_vits14": 6, "dinov3_vits16": 6, "dinov3_vitb16": 12, "resnet50_l3": 16,
         "dinov3_vitl16": 16, "dinov3_vitl16_sat": 16, "sam_vitb": 4,
         "clip_vitb16": 12, "clip_vitl14": 16, "smarties_vitb": 12, "smarties_vitl": 16, "anysat": 12}

# Reference config; every searched config = SOCLE + a few overrides
SOCLE = {"lr": 3e-4, "weight_decay": 1e-2, "pct_start": 0.1, "epochs": 100,
         "n_encoder_layers": 3, "n_decoder_layers": 3, "dropout": 0.0, "augment": False}

# Stage 1: one factor at a time (comment a line out to skip it)
STAGE1 = [
    ("lr",           {"lr": 1e-4}),
    ("lr",           {"lr": 1e-3}),
    ("weight_decay", {"weight_decay": 0.0}),
    ("weight_decay", {"weight_decay": 5e-2}),
    ("pct_start",    {"pct_start": 0.3}),
    ("epochs",       {"epochs": 50}),
    ("epochs",       {"epochs": 200}),
    ("layers",       {"n_encoder_layers": 1, "n_decoder_layers": 1}),
    ("layers",       {"n_encoder_layers": 6, "n_decoder_layers": 6}),
    ("layers",       {"n_encoder_layers": 3, "n_decoder_layers": 1}),
    ("layers",       {"n_encoder_layers": 1, "n_decoder_layers": 3}),
    ("dropout",      {"dropout": 0.1}),
    ("dropout",      {"dropout": 0.2}),
    ("augment",      {"augment": True}),
]
# Stage 4: short runs with constant lr + early stopping on val AP (comment a line out to skip it)
STAGE4_EPOCHS = 40
STAGE4 = [                       # exploration on seed 0, then the STAGE4_TOP best (val AP at the best epoch) on seeds 1, 2
    ("const-lr3e-5", {"lr": 3e-5}),
    ("const-lr1e-4", {"lr": 1e-4}),
    ("const-lr3e-4", {"lr": 3e-4}),
    ("const-lr1e-3", {"lr": 1e-3}),
    ("const-lr3e-3", {"lr": 3e-3}),
]
STAGE4_TOP = 2
STAGE4_FIXED = {"epochs": STAGE4_EPOCHS, "schedule": "constant", "warmup_epochs": 1, "save_best": True}
# Stage 5: transformer depth, with the best stage-4 lr (best mean over its 3 seeds, val AP at the best epoch),
# same constant lr + early stopping; exploration on seed 0, then the STAGE5_TOP best on seeds 1, 2, then test
STAGE5 = [
    ("layers-1-1", {"n_encoder_layers": 1, "n_decoder_layers": 1}),
    ("layers-1-3", {"n_encoder_layers": 1, "n_decoder_layers": 3}),
    ("layers-3-3", {"n_encoder_layers": 3, "n_decoder_layers": 3}),   # = the stage-4 run of the best lr (reused)
    ("layers-6-6", {"n_encoder_layers": 6, "n_decoder_layers": 6}),
]
STAGE5_TOP = 2
# Stage 6: trimmed loss (stage-0 socle: OneCycle lr 3e-4, 100 epochs, whole train set) at several trim fractions
# on seed 0, the STAGE6_TOP best (val AP, last-5 mean) on seeds 1, 2; plus references. Final checkpoints tested.
STAGE6_TRIM = [
    ("trim10", {"trim_frac": 0.1}),
    ("trim20", {"trim_frac": 0.2}),
    ("trim30", {"trim_frac": 0.3}),
]
STAGE6_TOP = 1
# Stage 7 (any encoder / dataset, no earlier stage needed): base setup and trimmed loss 20 %, both with the
# best-val-AP checkpoint saved; final AND best-epoch checkpoints evaluated on test. Run for every encoder x dataset
# by scripts/encoder_sweep.py.
STAGE7 = [
    ("base", {}),
    ("trim20", {"trim_frac": 0.2}),
]
STAGE7_SEEDS = (0,)
STAGE6_REFS = [                  # (name, overrides, seeds)
    ("ref-unchanged-only", {"train_unchanged_only": True}, (0, 1, 2)),   # ceiling of trimming: oracle removal of changed crops
    ("mlp-per-patch", {"arch": "mlp"}, (0,)),                           # no context between patches, plain MSE
]
OPTIM_FACTORS = ("lr", "pct_start", "epochs", "layers")   # stage 2: kept at their best value if above noise
SEEDS = (0, 1, 2)
TOP_K = 3


# ---------------------------------------------------------------------------------------------------------------
def make_cfg(over, norm):
    return {**SOCLE, **over, "encoder_final_norm": norm}


def key(cfg):
    return json.dumps(cfg, sort_keys=True)


def short(c):
    return (f"lr={c['lr']:g} wd={c['weight_decay']:g} pct={c['pct_start']:g} ep={c['epochs']} "
            f"L={c['n_encoder_layers']}/{c['n_decoder_layers']} drop={c['dropout']:g} "
            f"aug={int(c['augment'])} norm={int(c['encoder_final_norm'])}"
            + (f" sched={c['schedule']}" if c.get("schedule", "onecycle") != "onecycle" else "")
            + (f" trim={c['trim_frac']:g}" if c.get("trim_frac") else "")
            + (f" arch={c['arch']}" if c.get("arch", "transformer") != "transformer" else "")
            + (" UNCHANGED-ONLY" if c.get("train_unchanged_only") else ""))


def to_arg(v):
    return str(v).lower() if isinstance(v, bool) else str(v)


def ap(r, which="last5_mean", method="model", m="ap"):
    return r[which][f"val/{m}_{method}"]


class Search:
    def __init__(self, args):
        self.args = args
        self.dir = ROOT / "logs" / "hparam_search" / f"{args.data}-{args.encoder}"
        self.res_file, self.test_file = self.dir / "results.jsonl", self.dir / "tests.jsonl"
        self.records = self._load(self.res_file)
        self.tests = {t["run_name"]: t for t in self._load(self.test_file)}
        self.durations = []

    @staticmethod
    def _load(path):
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []

    def find(self, cfg, seed):
        k = key(cfg)
        return next((r for r in self.records if r["key"] == k and r["seed"] == seed), None)

    # ------------------------------------------------------------------ running
    def train(self, cfg, seed, stage, name):
        if self.find(cfg, seed):
            return self.find(cfg, seed)
        a = self.args
        cmd = [sys.executable, "scripts/train.py", "--data", a.data, "--encoder", a.encoder,
               "--n_heads", str(a.n_heads), "--seed", str(seed)]
        for k, v in {**FIXED, **cfg}.items():
            cmd += [f"--{k}", to_arg(v)]
        if a.dry_run:
            print(f"[stage {stage} | {name} | seed {seed}]\n  " + " ".join(cmd))
            return None
        self.dir.joinpath("runs").mkdir(parents=True, exist_ok=True)
        n = len(self.records)
        eta = f" | ~{statistics.mean(self.durations) / 60:.0f} min/run" if self.durations else ""
        print(f"\n[stage {stage} | {name} | seed {seed}] {short(cfg)} | {datetime.now():%H:%M}{eta}", flush=True)
        log = self.dir / "runs" / f"{n:03d}-s{stage}-{name}-seed{seed}.log"
        t0, ckpt = time.time(), None
        env = {**os.environ, "WANDB_TAGS": f"hparam_search,stage{stage}"}
        with open(log, "w") as f:
            f.write(" ".join(cmd) + "\n\n")
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                f.write(line)
                m = re.match(r"checkpoint saved: (\S+)", line)
                if m:
                    ckpt = Path(m.group(1))
            p.wait()
        self.durations.append(time.time() - t0)
        if p.returncode != 0 or ckpt is None or not ckpt.with_suffix(".json").exists():
            print(f"  !! train.py FAILED (exit {p.returncode}), see {log}")
            return None
        res = json.loads(ckpt.with_suffix(".json").read_text())
        rec = {"stage": stage, "name": name, "seed": seed, "key": key(cfg), "search_cfg": cfg,
               "run_name": res["run_name"], "checkpoint": res["checkpoint"],
               "last": res["last"], "last5_mean": res["last5_mean"], "best": res["best"],
               "best_epoch": res["best_epoch"], "best_checkpoint": res.get("best_checkpoint")}
        self.records.append(rec)
        with open(self.res_file, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(f"  val AP model {ap(rec):.3f} (raw {ap(rec, 'last', 'raw'):.3f}) | "
              f"AUROC model {ap(rec, m='auroc'):.3f} (raw {ap(rec, 'last', 'raw', 'auroc'):.3f})", flush=True)
        self.write_summary()
        return rec

    def evaluate_test(self, rec, best=False):
        """best=True: evaluate the best-val-epoch checkpoint (stage 4) instead of the final one."""
        test_name = rec["run_name"] + ("-best" if best else "")
        if test_name in self.tests:
            return
        ckpt = rec["best_checkpoint"] if best else rec["checkpoint"]
        cmd = [sys.executable, "scripts/evaluate.py", "--ckpt", ckpt, "--split", "test", "--thr-split", "val"]
        if self.args.dry_run:
            print("  " + " ".join(cmd))
            return
        print(f"\n[test] {rec['name']} seed {rec['seed']} ({test_name})", flush=True)
        out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (self.dir / "runs" / f"test-{test_name}.log").write_text(" ".join(cmd) + "\n\n" + out.stdout)
        if out.returncode != 0:
            print(f"  !! evaluate.py FAILED, see runs/test-{test_name}.log")
            return
        vals = {m.group(1): float(m.group(2)) for line in out.stdout.splitlines()
                if (m := re.match(r"^(test/\S+)\s+(-?[\d.]+(?:e-?\d+)?)$", line.strip()))}
        t = {"run_name": test_name, "key": rec["key"], "seed": rec["seed"], "best": best, **vals}
        print(f"  test AP model {vals.get('test/ap_model', float('nan')):.3f} (raw {vals.get('test/ap_raw', float('nan')):.3f}) | "
              f"AUROC {vals.get('test/auroc_model', float('nan')):.3f} (raw {vals.get('test/auroc_raw', float('nan')):.3f}) | "
              f"F1 {vals.get('test/f1_model', float('nan')):.3f} (raw {vals.get('test/f1_raw', float('nan')):.3f})", flush=True)
        self.tests[test_name] = t
        with open(self.test_file, "a") as f:
            f.write(json.dumps(t) + "\n")
        self.write_summary()

    # ------------------------------------------------------------------ decisions
    def stage0_groups(self):
        return {norm: [r for s in SEEDS if (r := self.find(make_cfg({}, norm), s))] for norm in (False, True)}

    def noise_and_norm(self, verbose=True):
        """seed sd (of the chosen norm) and encoder_final_norm decided from stage 0 (or forced with --final-norm)."""
        g = self.stage0_groups()
        if any(len(v) < 2 for v in g.values()):
            if self.args.dry_run:
                return 0.02, (self.args.final_norm or False)
            sys.exit("stage 0 not finished (needs >= 2 seeds per norm option): run --stage 0 first")
        mean = {n: statistics.mean(ap(r) for r in v) for n, v in g.items()}
        sd = {n: statistics.stdev(ap(r) for r in v) for n, v in g.items()}
        pooled = math.sqrt((sd[False] ** 2 + sd[True] ** 2) / 2)
        if self.args.final_norm is not None:
            norm, why = self.args.final_norm, "forced with --final-norm"
        else:
            norm = mean[True] - mean[False] > pooled
            why = f"true - false = {mean[True] - mean[False]:+.3f} vs seed sd {pooled:.3f}"
        if verbose:
            print(f"stage 0: AP no-norm {mean[False]:.3f} ± {sd[False]:.3f} | norm {mean[True]:.3f} ± {sd[True]:.3f}"
                  f" -> encoder_final_norm = {norm} ({why})")
        return max(sd[norm], 1e-3), norm

    # ------------------------------------------------------------------ stages
    def stage0(self):
        for norm, seed in itertools.product((False, True), SEEDS):
            self.train(make_cfg({}, norm), seed, 0, f"socle-norm{int(norm)}")
        if not self.args.dry_run:
            self.noise_and_norm()

    def stage1(self):
        _, norm = self.noise_and_norm()
        for i, (name, over) in enumerate(STAGE1):
            self.train(make_cfg(over, norm), 0, 1, f"{i:02d}-{name}")

    def best_of(self, factor, norm):
        """(best AP, overrides) among the stage-1 runs of this factor (seed 0) that finished."""
        c = [(ap(r), over) for name, over in STAGE1 if name == factor
             if (r := self.find(make_cfg(over, norm), 0))]
        return max(c, key=lambda t: t[0]) if c else None

    def stage2_configs(self, verbose=True):
        """Stage-2 configs and the decisions behind them (also written to summary.md)."""
        sd, norm = self.noise_and_norm(verbose=False)
        base = self.find(make_cfg({}, norm), 0)
        thr = math.sqrt(2) * sd   # noise of the difference between two single runs
        kept, notes = {}, []
        for f in OPTIM_FACTORS:
            b = self.best_of(f, norm)
            if b and base and b[0] - ap(base) > thr:
                kept.update(b[1])
                notes.append(f"{f}: **{b[1]}** kept (+{b[0] - ap(base):.3f} vs socle > noise {thr:.3f})")
            else:
                notes.append(f"{f}: socle value kept" + (f" (best {b[1]}: {b[0] - ap(base):+.3f} vs socle <= noise {thr:.3f})"
                                                         if b and base else " (no stage-1 run)"))
        levels = {}
        for f, socle_val in (("dropout", SOCLE["dropout"]), ("weight_decay", SOCLE["weight_decay"])):
            b = self.best_of(f, norm)
            levels[f] = [socle_val] + ([b[1][f]] if b else [])
        levels["augment"] = [False, True]
        notes.append(f"regularisation grid: dropout {levels['dropout']}, weight_decay {levels['weight_decay']}, "
                     f"augment {levels['augment']}")
        if verbose:
            print("\n".join("  " + n for n in notes))
        self.stage2_notes = notes
        return [(f"grid-drop{d:g}-wd{w:g}-aug{int(a)}", make_cfg({**kept, "dropout": d, "weight_decay": w, "augment": a}, norm))
                for d, w, a in itertools.product(levels["dropout"], levels["weight_decay"], levels["augment"])]

    def stage2(self):
        for name, cfg in self.stage2_configs():
            self.train(cfg, 0, 2, name)

    def top_configs(self):
        s0 = [r for r in self.records if r["seed"] == 0 and r["stage"] in (1, 2)]   # stage 4 not part of the top-k
        if not any(r["stage"] == 2 for r in s0) and not self.args.dry_run:
            sys.exit("stage 2 not run yet: run --stage 2 first")
        uniq = {}
        for r in sorted(s0, key=lambda r: -ap(r)):
            uniq.setdefault(r["key"], r)
        return list(uniq.values())[:TOP_K]

    def stage3(self):
        _, norm = self.noise_and_norm()
        top = self.top_configs()
        print("top configs:\n" + "\n".join(f"  {i + 1}. {r['name']}: {short(r['search_cfg'])} (AP {ap(r):.3f})"
                                           for i, r in enumerate(top)))
        for i, r in enumerate(top):
            for seed in SEEDS[1:]:
                self.train(r["search_cfg"], seed, 3, f"top{i + 1}-{r['name']}")
        socle = make_cfg({}, norm)
        for cfg in [r["search_cfg"] for r in top] + [socle]:
            for seed in SEEDS:
                if (rec := self.find(cfg, seed)):
                    self.evaluate_test(rec)
        self.write_summary()

    def stage4_cfg(self, over):
        _, norm = self.noise_and_norm(verbose=False)
        return make_cfg({**over, **STAGE4_FIXED}, norm)

    def explore_top(self, items, cfg_fn, n_top):
        """n_top items of the exploration (seed 0), by val AP at the best epoch."""
        done = [(ap(r, "best"), name, over) for name, over in items if (r := self.find(cfg_fn(over), 0))]
        return [(name, over) for _, name, over in sorted(done, key=lambda t: -t[0])[:n_top]]

    def explore_confirm_test(self, stage, items, cfg_fn, n_top, what):
        """Constant-lr protocol: every item on seed 0, the n_top best on seeds 1 and 2, then their best-epoch
        checkpoints (3 seeds) on test."""
        for name, over in items:                                    # 1. exploration, seed 0
            self.train(cfg_fn(over), 0, stage, name)
        top = self.explore_top(items, cfg_fn, n_top)
        if not self.args.dry_run:
            print(f"stage {stage} top {what}: " + ", ".join(
                f"{n} (val AP best ep {ap(self.find(cfg_fn(o), 0), 'best'):.3f})" for n, o in top))
        for (name, over), seed in itertools.product(top, SEEDS[1:]):  # 2. confirmation, seeds 1 and 2
            self.train(cfg_fn(over), seed, stage, name)
        for name, over in top:                                      # 3. test, best-epoch checkpoints, 3 seeds
            for seed in SEEDS:
                if (rec := self.find(cfg_fn(over), seed)) and rec.get("best_checkpoint"):
                    self.evaluate_test(rec, best=True)
        self.write_summary()

    def stage4_top(self):
        return self.explore_top(STAGE4, self.stage4_cfg, STAGE4_TOP)

    def stage4(self):
        self.noise_and_norm()
        self.explore_confirm_test(4, STAGE4, self.stage4_cfg, STAGE4_TOP, "lr")

    def best_stage4(self):
        """Best stage-4 lr: highest mean (over seeds 0-2) of the val AP at the best epoch, among the confirmed lr.
        Chosen on val only (test is never used to choose)."""
        cands = []
        for name, over in self.stage4_top():
            rs = [r for s in SEEDS if (r := self.find(self.stage4_cfg(over), s))]
            if len(rs) == len(SEEDS):
                cands.append((statistics.mean(ap(r, "best") for r in rs), name, over))
        if not cands:
            if self.args.dry_run:
                return "const-lr?", {"lr": SOCLE["lr"]}
            sys.exit("stage 4 not finished (top lr need 3 seeds): run --stage 4 first")
        _, name, over = max(cands, key=lambda t: t[0])
        return name, over

    def stage5_cfg(self, over):
        return self.stage4_cfg({**self.best_stage4()[1], **over})

    def stage5(self):
        self.noise_and_norm()
        name, over = self.best_stage4()
        print(f"stage 5: lr from stage 4 = {name} {over}")
        self.explore_confirm_test(5, STAGE5, self.stage5_cfg, STAGE5_TOP, "depth")

    def stage6_cfg(self, over):
        _, norm = self.noise_and_norm(verbose=False)
        return make_cfg({**over, "save_best": True}, norm)   # socle (OneCycle 3e-4, 100 ep); best epoch kept for info

    def stage6_top(self):
        done = [(ap(r), name, over) for name, over in STAGE6_TRIM if (r := self.find(self.stage6_cfg(over), 0))]
        return [(name, over) for _, name, over in sorted(done, key=lambda t: -t[0])[:STAGE6_TOP]]

    def stage6(self):
        self.noise_and_norm()
        for name, over in STAGE6_TRIM:                                       # 1. trim fractions, seed 0
            self.train(self.stage6_cfg(over), 0, 6, name)
        top = self.stage6_top()
        if not self.args.dry_run:
            print("stage 6 top trim: " + ", ".join(f"{n} (val AP {ap(self.find(self.stage6_cfg(o), 0)):.3f})" for n, o in top))
        for (name, over), seed in itertools.product(top, SEEDS[1:]):         # 2. best trim, seeds 1 and 2
            self.train(self.stage6_cfg(over), seed, 6, name)
        for name, over, seeds in STAGE6_REFS:                                # 3. references
            for seed in seeds:
                self.train(self.stage6_cfg(over), seed, 6, name)
        tested = [(o, SEEDS) for _, o in top] + [(o, seeds) for _, o, seeds in STAGE6_REFS]
        for over, seeds in tested:                                           # 4. test, final checkpoints
            for seed in seeds:
                if (rec := self.find(self.stage6_cfg(over), seed)):
                    self.evaluate_test(rec)
        self.write_summary()

    @staticmethod
    def stage7_cfg(over):
        # base setup, no final LayerNorm (no effect on ViT-B), best-epoch checkpoint saved. Same dict as the stage-6
        # trim20 run, so that run is reused for Hi-UCD / ViT-B.
        return make_cfg({**over, "save_best": True}, False)

    def stage7_rows(self):
        """One row per stage-7 run (config x seed) with its final and best-epoch test results (None if missing)."""
        rows = []
        for name, over in STAGE7:
            for seed in STAGE7_SEEDS:
                r = self.find(self.stage7_cfg(over), seed)
                if r:
                    rows.append({"name": name, "rec": r, "final": self.tests.get(r["run_name"]),
                                 "best": self.tests.get(r["run_name"] + "-best")})
        return rows

    def stage7(self):
        for name, over in STAGE7:
            for seed in STAGE7_SEEDS:
                rec = self.train(self.stage7_cfg(over), seed, 7, name)
                if rec:
                    self.evaluate_test(rec)                              # final model
                    if rec.get("best_checkpoint"):
                        self.evaluate_test(rec, best=True)               # early stopping
        self.write_summary()

    # ------------------------------------------------------------------ summary
    def decisions(self):
        """Decisions taken so far, in words (top of summary.md)."""
        g = self.stage0_groups()
        if any(len(v) < 2 for v in g.values()):
            return []
        sd, norm = self.noise_and_norm(verbose=False)
        mean = {n: statistics.mean(ap(r) for r in v) for n, v in g.items()}
        L = ["## Decisions", "",
             f"- Stage 0: seed noise (sd of val AP) = {sd:.3f}; single-run differences below {math.sqrt(2) * sd:.3f} are noise.",
             f"- Stage 0: encoder_final_norm = **{norm}** (AP {mean[True]:.3f} with vs {mean[False]:.3f} without"
             + (", forced with --final-norm)" if self.args.final_norm is not None else ")")]
        if any(r["stage"] == 1 for r in self.records):
            self.stage2_configs(verbose=False)
            L += [f"- Stage 2: {n}" for n in self.stage2_notes]
        if any(r["stage"] == 3 for r in self.records):
            L += [f"- Stage 3: top {i + 1} = {r['name']} ({short(r['search_cfg'])})" for i, r in enumerate(self.top_configs())]
        if any(r["stage"] == 4 for r in self.records):
            L += [f"- Stage 4: top {i + 1} lr = {n} (confirmed on seeds 1, 2 and tested)" for i, (n, _) in enumerate(self.stage4_top())]
        if any(r["stage"] == 5 for r in self.records):
            L.append(f"- Stage 5: lr used = {self.best_stage4()[0]} (best 3-seed mean of stage 4, val AP at the best epoch)")
            L += [f"- Stage 5: top {i + 1} depth = {n} (confirmed on seeds 1, 2 and tested)"
                  for i, (n, _) in enumerate(self.explore_top(STAGE5, self.stage5_cfg, STAGE5_TOP))]
        if any(r["stage"] == 6 for r in self.records):
            L += [f"- Stage 6: best trim = {n} (confirmed on seeds 1, 2 and tested)" for n, _ in self.stage6_top()]
        return L + [""]

    def write_summary(self):
        R = self.records
        if not R:
            return
        raw = {m: statistics.mean(ap(r, "last", "raw", m) for r in R) for m in ("ap", "auroc")}
        L = [f"# Hyperparameter search — {self.args.data} / {self.args.encoder} (train on changed + unchanged)", "",
             f"Updated {datetime.now():%Y-%m-%d %H:%M}, {len(R)} runs. Score = val metric, mean of the last 5 epochs.", "",
             f"**Encoder alone (raw)**: val AP {raw['ap']:.3f}, AUROC {raw['auroc']:.3f}. Δ = model − raw.", ""]
        L += self.decisions()
        groups = {}
        for r in R:
            groups.setdefault(r["key"], []).append(r)

        def row(rs):
            aps, aucs = [ap(r) for r in rs], [ap(r, m="auroc") for r in rs]
            sd = f" ± {statistics.stdev(aps):.3f}" if len(aps) > 1 else ""
            wins = sum(a > raw["ap"] for a in aps)
            return (f"{statistics.mean(aps):.3f}{sd} | {statistics.mean(aps) - raw['ap']:+.3f} | "
                    f"{statistics.mean(aucs):.3f} | {statistics.mean(aucs) - raw['auroc']:+.3f} | "
                    f"{','.join(str(r['seed']) for r in sorted(rs, key=lambda r: r['seed']))} | {wins}/{len(rs)}")

        head = ["| run | config | AP | ΔAP | AUROC | ΔAUROC | seeds | AP > raw |", "|---|---|---|---|---|---|---|---|"]
        for stage, title in ((0, "Stage 0 — socle, seed noise, encoder_final_norm"), (1, "Stage 1 — one factor at a time (seed 0)"),
                             (2, "Stage 2 — combinations (seed 0)")):
            ks = list(dict.fromkeys(r["key"] for r in R if r["stage"] == stage))
            if not ks:
                continue
            L += [f"## {title}", ""] + head
            for k in sorted(ks, key=lambda k: -statistics.mean(ap(r) for r in groups[k] if r["stage"] == stage)):
                rs = [r for r in groups[k] if r["stage"] == stage]
                L.append(f"| {rs[0]['name']} | {short(rs[0]['search_cfg'])} | {row(rs)} |")
            L.append("")
        multi = [g for g in groups.values() if len(g) > 1 and any(r["stage"] == 3 for r in g)]
        if multi:
            L += ["## Stage 3 — top configs over 3 seeds", ""] + head
            for g in sorted(multi, key=lambda g: -statistics.mean(ap(r) for r in g)):
                L.append(f"| {g[0]['name']} | {short(g[0]['search_cfg'])} | {row(g)} |")
            L.append("")
        for stage, title in ((4, "Stage 4 — constant lr, early stopping on val AP (checkpoint of the best epoch)"),
                             (5, "Stage 5 — transformer depth, best stage-4 lr, early stopping on val AP")):
            if stage == 5 and any(r["stage"] == 5 for r in R):   # incl. the 3/3 run reused from stage 4
                names = {key(self.stage5_cfg(o)): n for n, o in STAGE5}
                s4 = [{**r, "name": names[r["key"]]} for r in R if r["key"] in names]
            else:
                s4 = [r for r in R if r["stage"] == stage]
            if s4:
                by_test = self.tests
                L += [f"## {title}", "",
                      "Val AP at the best epoch is optimistic (max over epochs of a noisy curve): judge on test.", "",
                      "| run | config | val AP best ep | ΔAP val | best epochs | test AP | ΔAP test | test AUROC | ΔAUROC test | test F1 | ΔF1 test |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
                for k in dict.fromkeys(r["key"] for r in s4):
                    g = sorted([r for r in s4 if r["key"] == k], key=lambda r: r["seed"])
                    bv = [ap(r, "best") for r in g]
                    ts = [by_test[r["run_name"] + "-best"] for r in g if r["run_name"] + "-best" in by_test]

                    def tm(key):
                        v = [t[key] for t in ts if key in t]
                        return statistics.mean(v) if v else float("nan")

                    def f(v, sign=False):
                        return "-" if math.isnan(v) else (f"{v:+.3f}" if sign else f"{v:.3f}")
                    sd = f" ± {statistics.stdev(bv):.3f}" if len(bv) > 1 else ""
                    L.append(f"| {g[0]['name']} | {short(g[0]['search_cfg'])} | {statistics.mean(bv):.3f}{sd} | "
                             f"{statistics.mean(bv) - raw['ap']:+.3f} | {','.join(str(r['best_epoch']) for r in g)} | "
                             f"{f(tm('test/ap_model'))} | {f(tm('test/ap_model') - tm('test/ap_raw'), True)} | "
                             f"{f(tm('test/auroc_model'))} | {f(tm('test/auroc_model') - tm('test/auroc_raw'), True)} | "
                             f"{f(tm('test/f1_model'))} | {f(tm('test/f1_model') - tm('test/f1_raw'), True)} |")
                L.append("")
        s6 = [r for r in R if r["stage"] == 6]
        if s6:
            def lk(r, k):
                return r["last5_mean"].get(k)

            def contrast(r, suffix=""):
                c, u = lk(r, f"val/feat_loss_changed{suffix}"), lk(r, f"val/feat_loss_unchanged{suffix}")
                return c / u if c is not None and u else float("nan")

            def drop(r, k):
                m, rw = lk(r, f"val/{k}"), lk(r, f"val/{k}_raw")
                return 100 * (1 - m / rw) if m is not None and rw else float("nan")

            def f(v, fmt="{:.3f}"):
                return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v)
            L += ["## Stage 6 — trimmed loss and references (OneCycle lr 3e-4, 100 epochs, final model)", "",
                  "Contrast = loss changed / loss unchanged (val, last-5 mean): detection can improve only if it stays "
                  "ABOVE the raw contrast. Stage-0 socle for comparison: contrast 1.61 (changed_loss.py), test AP 0.465.", "",
                  "| run | config | seeds | val AP | ΔAP | val AUROC | drop unch. | drop chg. | contrast (raw) | test AP | ΔAP test | test AUROC | ΔAUROC test | test F1 | ΔF1 test |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for k in dict.fromkeys(r["key"] for r in s6):
                g = sorted([r for r in s6 if r["key"] == k], key=lambda r: r["seed"])
                aps = [ap(r) for r in g]
                ts = [self.tests[r["run_name"]] for r in g if r["run_name"] in self.tests]

                def tm(key):
                    v = [t[key] for t in ts if key in t]
                    return statistics.mean(v) if v else float("nan")
                mean = lambda xs: statistics.mean(xs) if xs else float("nan")
                sd = f" ± {statistics.stdev(aps):.3f}" if len(aps) > 1 else ""
                L.append(f"| {g[0]['name']} | {short(g[0]['search_cfg'])} | {','.join(str(r['seed']) for r in g)} | "
                         f"{statistics.mean(aps):.3f}{sd} | {statistics.mean(aps) - raw['ap']:+.3f} | "
                         f"{statistics.mean(ap(r, m='auroc') for r in g):.3f} | "
                         f"{f(mean([drop(r, 'feat_loss_unchanged') for r in g]), '{:.1f} %')} | "
                         f"{f(mean([drop(r, 'feat_loss_changed') for r in g]), '{:.1f} %')} | "
                         f"{f(mean([contrast(r) for r in g]), '{:.2f}')} ({f(mean([contrast(r, '_raw') for r in g]), '{:.2f}')}) | "
                         f"{f(tm('test/ap_model'))} | {f(tm('test/ap_model') - tm('test/ap_raw'), '{:+.3f}')} | "
                         f"{f(tm('test/auroc_model'))} | {f(tm('test/auroc_model') - tm('test/auroc_raw'), '{:+.3f}')} | "
                         f"{f(tm('test/f1_model'))} | {f(tm('test/f1_model') - tm('test/f1_raw'), '{:+.3f}')} |")
            L.append("")
        s7 = self.stage7_rows()
        if s7 and any(r["rec"]["stage"] == 7 for r in s7):
            L += ["## Stage 7 — base setup and trimmed loss 20 %: final model vs early stopping (test, threshold from val)", "",
                  "| run | seed | val AP (last 5) | best epoch | val AP best ep | contrast (raw) | test AP final | test AP best ep | test AP raw | test AUROC final / best (raw) | test F1 final / best (raw) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in s7:
                rec, fi, be = r["rec"], r["final"] or {}, r["best"] or {}
                g = lambda t, k: f"{t[k]:.3f}" if k in t else "-"
                c = rec["last5_mean"]
                con = (f"{c['val/feat_loss_changed'] / c['val/feat_loss_unchanged']:.2f} "
                       f"({c['val/feat_loss_changed_raw'] / c['val/feat_loss_unchanged_raw']:.2f})"
                       if "val/feat_loss_changed" in c else "-")
                raw_t = fi or be
                L.append(f"| {r['name']} | {rec['seed']} | {ap(rec):.3f} | {rec['best_epoch']} | {ap(rec, 'best'):.3f} | {con} | "
                         f"{g(fi, 'test/ap_model')} | {g(be, 'test/ap_model')} | {g(raw_t, 'test/ap_raw')} | "
                         f"{g(fi, 'test/auroc_model')} / {g(be, 'test/auroc_model')} ({g(raw_t, 'test/auroc_raw')}) | "
                         f"{g(fi, 'test/f1_model')} / {g(be, 'test/f1_model')} ({g(raw_t, 'test/f1_raw')}) |")
            L.append("")
        if self.tests:
            L += ["## Test (threshold chosen on val)", "",
                  "| config | seed | AP model | AP raw | AUROC model | AUROC raw | F1 model | F1 raw |",
                  "|---|---|---|---|---|---|---|---|"]
            by_run = {r["run_name"]: r for r in R}
            for t in sorted(self.tests.values(), key=lambda t: (t["key"], t["seed"])):
                r = by_run.get(t["run_name"].removesuffix("-best"))
                g = lambda k: f"{t[k]:.3f}" if k in t else "-"
                L.append(f"| {r['name'] if r else '?'}{' (best ep)' if t.get('best') else ''}: {short(r['search_cfg']) if r else ''} | {t['seed']} | "
                         f"{g('test/ap_model')} | {g('test/ap_raw')} | {g('test/auroc_model')} | {g('test/auroc_raw')} | "
                         f"{g('test/f1_model')} | {g('test/f1_raw')} |")
            L.append("")
        L.append("Single-run differences below ~sqrt(2) x the stage-0 seed sd are noise. "
                 "Configs are chosen on val, so their val gain is optimistic: trust stage 3 and test.")
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "summary.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, choices=["hiucd", "levir"])
    p.add_argument("--encoder", required=True)
    p.add_argument("--stage", choices=["0", "1", "2", "3", "4", "5", "6", "7", "all"],
                   help="all = stages 0 to 6 one after the other (stage 7 is run separately, see encoder_sweep.py)")
    p.add_argument("--summary", action="store_true", help="only rewrite summary.md")
    p.add_argument("--n-heads", type=int, help="default: HEADS[encoder] (head dim 64)")
    p.add_argument("--final-norm", type=lambda s: s.lower() == "true", default=None,
                   help="true / false: force encoder_final_norm for stages 1-3 instead of the stage-0 decision")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.n_heads = args.n_heads or HEADS.get(args.encoder)
    if args.n_heads is None:
        p.error(f"no default n_heads for {args.encoder}: pass --n-heads")
    s = Search(args)
    if args.summary:
        s.write_summary()
    elif args.stage is None:
        p.error("--stage or --summary required")
    else:
        stages = range(7) if args.stage == "all" else [int(args.stage)]
        for st in stages:
            print(f"\n===== {args.data} / {args.encoder} | n_heads {args.n_heads} | stage {st} | folder {s.dir} =====")
            [s.stage0, s.stage1, s.stage2, s.stage3, s.stage4, s.stage5, s.stage6, s.stage7][st]()
            s.write_summary()
    print(f"summary: {s.dir / 'summary.md'}")


if __name__ == "__main__":
    main()