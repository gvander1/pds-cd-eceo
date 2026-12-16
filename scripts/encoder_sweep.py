"""Run stage 7 of hparam_search.py for every encoder x dataset, one after the other, and build one combined table.

    python scripts/encoder_sweep.py                 # everything (resumes: finished runs and tests are skipped)
    python scripts/encoder_sweep.py --dry-run       # print the train.py commands only
    python scripts/encoder_sweep.py --summary       # only rebuild the combined table

Per pair (stage 7): base setup and trimmed loss 20 % (OneCycle lr 3e-4, 100 epochs, 3/3 layers, whole train set,
seed 0), each evaluated on test twice: final model and best-val-AP epoch (early stopping).
If one pair fails (missing weights, out of memory...), it is logged and the sweep goes on with the next one.

Outputs: logs/hparam_search/encoder_sweep.md and .csv (rewritten after every pair), encoder_sweep.log (full output),
and each pair's own folder logs/hparam_search/<data>-<encoder>/ (summary.md, runs/*.log).
"""
import argparse
import csv
import importlib.util
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "hparam_search"

# (dataset, encoder) in run order: cheaper encoders first, ViT-L last. Comment a line out to skip it.
PAIRS = [
    ("hiucd", "dinov3_vits16"),
    ("hiucd", "dinov3_vitb16"),
    ("hiucd", "clip_vitb16"),
    ("hiucd", "smarties_vitb"),
    ("hiucd", "anysat"),
    ("hiucd", "sam_vitb"),
    ("levir", "dinov3_vits16"),
    ("levir", "dinov3_vitb16"),
    ("levir", "clip_vitb16"),
    ("levir", "smarties_vitb"),
    ("levir", "anysat"),
    ("levir", "sam_vitb"),
    ("hiucd", "dinov3_vitl16_sat"),
    ("levir", "dinov3_vitl16_sat"),
]


def load_hs():
    spec = importlib.util.spec_from_file_location("hparam_search", ROOT / "scripts" / "hparam_search.py")
    hs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hs)
    return hs


def rows_for(hs, data, encoder):
    """Stage-7 results of one pair, one row per run x checkpoint (final / best epoch)."""
    args = argparse.Namespace(data=data, encoder=encoder, dry_run=False, final_norm=None, n_heads=hs.HEADS.get(encoder))
    s = hs.Search(args)
    out = []
    for r in s.stage7_rows():
        rec = r["rec"]
        c = rec["last5_mean"]
        contrast = (c["val/feat_loss_changed"] / c["val/feat_loss_unchanged"]) if "val/feat_loss_changed" in c else None
        contrast_raw = (c["val/feat_loss_changed_raw"] / c["val/feat_loss_unchanged_raw"]) if "val/feat_loss_changed" in c else None
        for ckpt, t, val_ap, ep in (("final", r["final"], hs.ap(rec), "final"),
                                    ("best epoch", r["best"], hs.ap(rec, "best"), rec["best_epoch"])):
            t = t or {}
            out.append({"dataset": data, "encoder": encoder, "run": r["name"], "seed": rec["seed"],
                        "checkpoint": ckpt, "epoch": ep,
                        "val_ap": val_ap, "val_ap_raw": hs.ap(rec, "last", "raw"),
                        "contrast": contrast, "contrast_raw": contrast_raw,
                        **{k: t.get(f"test/{k}") for k in ("ap_model", "ap_raw", "auroc_model", "auroc_raw",
                                                             "f1_model", "f1_raw")}})
    return out


def write_summary(hs):
    rows = []
    for data, encoder in PAIRS:
        if (OUT / f"{data}-{encoder}" / "results.jsonl").exists():
            rows += rows_for(hs, data, encoder)
    OUT.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(OUT / "encoder_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def f3(v):
        return "-" if v is None else f"{v:.3f}"

    def d3(a, b):
        return "-" if a is None or b is None else f"{a - b:+.3f}"

    L = ["# Encoder sweep — base setup and trimmed loss 20 %, final model vs early stopping", "",
         f"Updated {datetime.now():%Y-%m-%d %H:%M}. OneCycle lr 3e-4, 100 epochs, 3/3 layers, whole train set "
         "(changed + unchanged), seed 0. Test threshold (F1) chosen on val. Δ = model − raw (encoder alone).", "",
         "Contrast = val loss changed / loss unchanged (model, last-5 mean); raw contrast in brackets.", ""]
    for data in dict.fromkeys(d for d, _ in PAIRS):
        sub = [r for r in rows if r["dataset"] == data]
        if not sub:
            continue
        L += [f"## {data}", "",
              "| encoder | run | checkpoint | test AP | Δ AP | test AUROC | Δ AUROC | test F1 | Δ F1 | val AP (raw) | contrast (raw) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sub:
            con = "-" if r["contrast"] is None else f"{r['contrast']:.2f} ({r['contrast_raw']:.2f})"
            ck = r["checkpoint"] if r["checkpoint"] == "final" else f"best epoch ({r['epoch']})"
            L.append(f"| {r['encoder']} | {r['run']} | {ck} | {f3(r['ap_model'])} | {d3(r['ap_model'], r['ap_raw'])} | "
                     f"{f3(r['auroc_model'])} | {d3(r['auroc_model'], r['auroc_raw'])} | {f3(r['f1_model'])} | "
                     f"{d3(r['f1_model'], r['f1_raw'])} | {f3(r['val_ap'])} ({f3(r['val_ap_raw'])}) | {con} |")
        L.append("")
        L += [f"Raw (encoder alone) on {data} test:", "", "| encoder | test AP | test AUROC | test F1 |", "|---|---|---|---|"]
        for enc in dict.fromkeys(r["encoder"] for r in sub):
            t = next((r for r in sub if r["encoder"] == enc and r["ap_raw"] is not None), None)
            if t:
                L.append(f"| {enc} | {f3(t['ap_raw'])} | {f3(t['auroc_raw'])} | {f3(t['f1_raw'])} |")
        L.append("")
    missing = [f"{d}/{e}" for d, e in PAIRS if not any(r["dataset"] == d and r["encoder"] == e for r in rows)]
    if missing:
        L += ["Not done (yet, or failed: see encoder_sweep.log): " + ", ".join(missing), ""]
    (OUT / "encoder_sweep.md").write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summary", action="store_true", help="only rebuild encoder_sweep.md / .csv")
    args = p.parse_args()
    hs = load_hs()
    if args.summary:
        write_summary(hs)
        print(f"written: {OUT / 'encoder_sweep.md'}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "encoder_sweep.log"
    for i, (data, encoder) in enumerate(PAIRS):
        cmd = [sys.executable, "scripts/hparam_search.py", "--data", data, "--encoder", encoder, "--stage", "7"]
        if args.dry_run:
            cmd.append("--dry-run")
        print(f"\n##### [{i + 1}/{len(PAIRS)}] {data} / {encoder} | {datetime.now():%Y-%m-%d %H:%M}", flush=True)
        with open(log, "a") as f:
            f.write(f"\n##### [{i + 1}/{len(PAIRS)}] {data} / {encoder} | {datetime.now():%Y-%m-%d %H:%M}\n")
            p_ = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p_.stdout:
                print(line, end="", flush=True)
                f.write(line)
            p_.wait()
        if p_.returncode != 0:
            print(f"!! {data} / {encoder} FAILED (exit {p_.returncode}): going on with the next pair", flush=True)
        if not args.dry_run:
            try:
                write_summary(hs)
            except Exception as e:   # a broken summary must not stop the sweep
                print(f"!! summary not written: {e}", flush=True)
    print(f"\nsweep finished {datetime.now():%Y-%m-%d %H:%M}. Combined table: {OUT / 'encoder_sweep.md'}")


if __name__ == "__main__":
    main()