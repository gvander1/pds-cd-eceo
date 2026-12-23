"""Smoke test: runs the whole pipeline on a few images and checks that every step finishes and writes its outputs.
python scripts/smoke_test.py                                  # Hi-UCD + LEVIR, dinov3_vitb16, 4 images per split                             
    python scripts/smoke_test.py --data hiucd --encoder dinov3_vitb16 --n-images 2
    python scripts/smoke_test.py --keep                           # keep the temporary folder to look at the outputs

Steps, for each dataset:
  1. data      : every split loads; shapes match; labels in {0, 1}; Hi-UCD land-cover maps present
  2. files     : scripts/sanity_checks.py (files present, readable, sizes, label values)
  3. train     : scripts/train.py, 2 epochs, save_best on
  4. eval val  : scripts/evaluate.py --split val   (threshold from train)
  5. eval test : scripts/evaluate.py --split test --thr-split val
Hi-UCD only:
  6. domain gap: scripts/train.py --domain_shift fixed (1 epoch) + scripts/raw_shift.py on val
  7. features  : scripts/extract_features.py (train, val)
  8. t-SNE     : scripts/tsne_features.py on val

Nothing touches your real outputs: the code (src/, scripts/, configs/) is copied to a temporary folder and run from
there, so checkpoints/, figures/, features/, results/, logs/ and wandb/ are all written inside that copy (ROOT of
pds_cd.config is the copy). W&B runs offline. The data is read from the roots in configs/<data>.yaml.
Numbers are meaningless on 4 images: only "does it run and produce its files" is tested.
Exit code 0 = all passed.
"""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DATA_CHECK = r"""
import torch
from pds_cd.config import load_config
from pds_cd.datasets import build_dataset
cfg = load_config(["--data", "{data}", "--max_images", "{n}"])
for split in ("train", "val", "test"):
    ds = build_dataset(cfg, split)
    assert len(ds) > 0, f"{{split}}: empty dataset"
    s = ds[0]
    im1, im2, cm = s[0], s[1], s[2]
    assert im1.shape == im2.shape and im1.shape[0] == 3, f"{{split}}: image shapes {{im1.shape}} {{im2.shape}}"
    assert tuple(cm.shape) == tuple(im1.shape[-2:]), f"{{split}}: label {{tuple(cm.shape)}} vs image {{tuple(im1.shape)}}"
    assert 0 <= im1.min() and im1.max() <= 1, f"{{split}}: images not in [0, 1]"
    vals = set(torch.unique(cm).tolist())
    assert vals <= {{0, 1}}, f"{{split}}: label values {{vals}}"
    if cfg["dataset"] == "hiucd":
        assert len(s) == 5 and s[3].shape == cm.shape, f"{{split}}: land-cover maps missing"
    print(f"{{split}}: {{len(ds)}} samples, image {{tuple(im1.shape)}}, label values {{sorted(vals)}}")
"""


def default_heads(encoder):
    """n_heads as in hparam_search.py (head dim 64)."""
    spec = importlib.util.spec_from_file_location("hparam_search", REPO / "scripts" / "hparam_search.py")
    hs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hs)
    return hs.HEADS.get(encoder, 6)


def make_copy():
    tmp = Path(tempfile.mkdtemp(prefix="pds-smoke-"))
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc")
    for d in ("src", "scripts", "configs"):
        shutil.copytree(REPO / d, tmp / d, ignore=ignore)
    return tmp


class Runner:
    def __init__(self, tmp, verbose):
        self.tmp, self.verbose, self.results = tmp, verbose, []
        self.env = {**os.environ, "PYTHONPATH": str(tmp / "src"), "WANDB_MODE": "offline", "WANDB_SILENT": "true",
                    "MPLBACKEND": "Agg"}

    def run(self, name, cmd, expect=(), fail_on=("[FAIL]",)):
        """Run cmd in the copy; PASS if exit code 0, no line starting with a fail_on marker, every file in expect
        (glob patterns relative to the copy) exists."""
        t0 = time.time()
        shown = cmd[:2] + ["<inline check>"] if "-c" in cmd else cmd
        print(f"--> {name}: {' '.join(shown)}", flush=True)
        p = subprocess.run(cmd, cwd=self.tmp, env=self.env, capture_output=True, text=True)
        out = p.stdout + p.stderr
        problems = []
        if p.returncode:
            problems.append(f"exit code {p.returncode}")
        problems += [ln.strip() for ln in out.splitlines() if any(ln.lstrip().startswith(m) for m in fail_on)]
        problems += [f"missing output {pat}" for pat in expect if not list(self.tmp.glob(pat))]
        ok = not problems
        self.results.append((name, ok, time.time() - t0, problems))
        print(f"    {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)", flush=True)
        if self.verbose or not ok:
            for pr in problems:
                print(f"    ! {pr}")
            print("    " + "\n    ".join(out.strip().splitlines()[-25:]))
        return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", default=["hiucd", "levir"], choices=["hiucd", "levir"])
    p.add_argument("--encoder", default="dinov3_vitb16")
    p.add_argument("--n-images", type=int, default=4, help="images per split (max_images)")
    p.add_argument("--n-heads", type=int, default=None, help="default: as in hparam_search.py for this encoder")
    p.add_argument("--keep", action="store_true", help="keep the temporary folder (always kept on failure)")
    p.add_argument("--verbose", action="store_true", help="print the end of every step's output")
    args = p.parse_args()

    tmp = make_copy()
    r = Runner(tmp, args.verbose)
    py = sys.executable
    heads = str(args.n_heads or default_heads(args.encoder))
    print(f"copy of the code in {tmp}\n")

    # the copy must be the code that runs, not the installed package
    r.run("import", [py, "-c", f"import pds_cd, sys; f = pds_cd.__file__; print(f); "
                               f"sys.exit(0 if f.startswith({str(tmp)!r}) else 'pds_cd imported from ' + f)"])

    for data in args.data:
        common = ["--data", data, "--encoder", args.encoder, "--max_images", str(args.n_images), "--n_heads", heads]
        quick = common + ["--batch_size", "2", "--num_workers", "0"]
        print(f"\n========== {data} | {args.encoder} | {args.n_images} images per split ==========")
        if not r.run(f"{data} data", [py, "-c", DATA_CHECK.format(data=data, n=args.n_images)]):
            continue   # nothing else can run without data
        r.run(f"{data} files", [py, "scripts/sanity_checks.py"] + common)

        before = set(tmp.glob("checkpoints/*.pt"))
        if r.run(f"{data} train", [py, "scripts/train.py"] + quick + ["--epochs", "2", "--save_best", "true"],
                 expect=["checkpoints/*.pt", "checkpoints/*.json", "checkpoints/*-best.pt"]):
            ckpt = next((str(f) for f in set(tmp.glob("checkpoints/*.pt")) - before if "-best" not in f.name), None)
            r.run(f"{data} eval val", [py, "scripts/evaluate.py", "--ckpt", ckpt, "--split", "val"],
                  expect=["figures/*/pr_roc_val.png"])
            r.run(f"{data} eval test", [py, "scripts/evaluate.py", "--ckpt", ckpt, "--split", "test",
                                        "--thr-split", "val"], expect=["figures/*/pr_roc_test.png"])

        if data == "hiucd":
            r.run("hiucd domain gap train", [py, "scripts/train.py"] + quick + ["--epochs", "1", "--domain_shift", "fixed"])
            r.run("hiucd domain gap raw", [py, "scripts/raw_shift.py"] + common + ["--splits", "val", "--presets",
                                                                                 "none", "colour_strong"],
                  expect=[f"logs/raw_shift/hiucd-{args.encoder}.md"])
            if r.run("hiucd features", [py, "scripts/extract_features.py"] + common + ["--splits", "train,val"],
                     expect=[f"features/hiucd/{args.encoder}/train.npz", f"features/hiucd/{args.encoder}/val.npz"]):
                r.run("hiucd t-SNE", [py, "scripts/tsne_features.py", "--encoders", args.encoder, "--split", "val",
                                      "--min_patches", "1", "--min_pixels", "1", "--n_per_class", "100",
                                      "--pool_per_class", "100", "--probe_n_per_class", "300"],
                      expect=[f"results/hiucd/{args.encoder}/tsne_classes_val.png"])

    print("\n========== summary ==========")
    for name, ok, dt, problems in r.results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:26s} {dt:5.0f} s" + (f"   {problems[0]}" if problems else ""))
    failed = [n for n, ok, _, _ in r.results if not ok]
    if failed or args.keep:
        print(f"\noutputs kept in {tmp}")
    else:
        shutil.rmtree(tmp)
    print(f"\n{len(r.results) - len(failed)}/{len(r.results)} steps passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()