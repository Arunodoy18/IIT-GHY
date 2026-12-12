"""Command line: `mouseauth run --mode paper --variant full --repeats 3`."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .data import load_balabit, load_sapimouse
from .preprocess import WindowSet, build_windows
from .protocols import AUTHENTICATORS, run_official, run_paper, run_session, run_user_split
from .train import TrainConfig

MODES = ["paper", "session", "official"]
VARIANTS = ["full", "lstm", "no_mixconv", "no_slstm", "raw"]
DIAGNOSTIC_VARIANTS = ["full_noskip", "full_embed"]   # not part of --variant all


def _cached_windows(root: Path, window: int, stride: int | None, test: bool, dataset: str = "balabit") -> WindowSet:
    cache = root.parent / "cache" / f"{dataset}_{'test' if test else 'train'}_w{window}_s{stride or window}.npz"
    if cache.exists():
        d = np.load(cache)
        return WindowSet(d["X"], d["user"], d["session"], d["is_illegal"])
    if dataset == "sapimouse":
        sessions = load_sapimouse(root)
    else:
        sessions = [s for s in load_balabit(root, include_test=test) if s.split == ("test" if test else "train")]
    ws = build_windows(sessions, window, stride, pad_short=test)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=ws.X, user=ws.user, session=ws.session, is_illegal=ws.is_illegal)
    return ws


def cmd_run(args) -> None:
    root = Path(args.data or f"data/{args.dataset}")
    sapi = args.dataset == "sapimouse"
    modes = (["paper", "session"] if sapi else MODES) if args.mode == "all" else [args.mode]
    if sapi and "official" in modes:
        raise SystemExit("SapiMouse has no official test set; use --mode paper or session")
    variants = VARIANTS if args.variant == "all" else args.variant.split(",")
    auths = AUTHENTICATORS if args.auth == "all" else args.auth.split(",")
    for a in auths:
        if a not in AUTHENTICATORS:
            raise SystemExit(f"unknown authenticator {a}; choose from {AUTHENTICATORS}")
    if (args.tune or args.val == "session") and (sapi or modes != ["session"]):
        raise SystemExit("--tune and --val session only apply to Balabit with --mode session")
    cfg = TrainConfig(epochs=args.epochs, device=args.device, dropout=args.dropout, weight_decay=args.weight_decay)
    # a saved run is reused by --resume only if it was made with exactly these settings
    settings = {"window": args.window, "stride": args.stride or args.window, "epochs": args.epochs, "auth": auths,
                "dropout": args.dropout, "weight_decay": args.weight_decay, "val": args.val, "tune": args.tune}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ws = _cached_windows(root, args.window, args.stride, test=False, dataset=args.dataset)
    print(f"train windows: {len(train_ws)}  shape {train_ws.X.shape[1:]}  users {len(set(train_ws.user))}")
    test_ws = None
    if "official" in modes:
        test_ws = _cached_windows(root, args.window, args.stride, test=True)
        print(f"official test windows: {len(test_ws)}  sessions {len(set(test_ws.session))}")

    rows = []
    for mode in modes:
        for variant in variants:
            runs = []
            for r in range(args.repeats):
                seed = args.seed + r
                print(f"\n=== mode={mode} variant={variant} repeat={r + 1}/{args.repeats} seed={seed} ===")
                run_file = out_dir / f"run_{args.dataset}_{mode}_{variant}_seed{seed}.json"
                if args.resume and run_file.exists():
                    saved = json.loads(run_file.read_text())
                    if saved["settings"] == settings:
                        print("  already done, reusing saved result", flush=True)
                        runs.append(saved["result"])
                        continue
                t0 = time.time()
                if sapi:
                    res = run_user_split(train_ws, variant, cfg, seed, within="random" if mode == "paper" else "session",
                                         verbose=not args.quiet, auths=auths)
                elif mode == "paper":
                    res = run_paper(train_ws, variant, cfg, seed, verbose=not args.quiet, auths=auths)
                elif mode == "session":
                    res = run_session(train_ws, variant, cfg, seed, verbose=not args.quiet, auths=auths,
                                      session_val=args.val == "session", tune=args.tune)
                else:
                    res = run_official(train_ws, test_ws, variant, cfg, seed, verbose=not args.quiet, auths=auths)
                res["seconds"] = time.time() - t0
                hist = res.pop("history")
                if hist is not None:
                    (out_dir / f"history_{args.dataset}_{mode}_{variant}_seed{seed}.json").write_text(json.dumps(asdict(hist)))
                print(f"  -> AUC {res['auc']:.4f}  EER {res['eer']:.4f}  ({res['seconds']:.0f}s)", flush=True)
                for a, v in res.get("by_auth", {}).items():
                    print(f"     {a:12s} AUC {v['auc']:.4f}  EER {v['eer']:.4f}", flush=True)
                for t in res.get("tuning", []):
                    print(f"     tried {t}", flush=True)
                tmp = run_file.with_suffix(".tmp")          # write then rename: an interrupted save is never reused
                tmp.write_text(json.dumps({"settings": settings, "result": res}))
                tmp.replace(run_file)
                runs.append(res)
            row = {
                "dataset": args.dataset, "mode": mode, "variant": variant, "repeats": len(runs),
                "auc_mean": float(np.mean([x["auc"] for x in runs])), "auc_std": float(np.std([x["auc"] for x in runs])),
                "eer_mean": float(np.mean([x["eer"] for x in runs])), "eer_std": float(np.std([x["eer"] for x in runs])),
                "params": runs[0]["params"], "settings": settings, "runs": runs,
            }
            if "by_auth" in runs[0]:
                row["by_auth"] = {
                    a: {"auc_mean": float(np.mean([x["by_auth"][a]["auc"] for x in runs])),
                        "auc_std": float(np.std([x["by_auth"][a]["auc"] for x in runs])),
                        "eer_mean": float(np.mean([x["by_auth"][a]["eer"] for x in runs])),
                        "eer_std": float(np.std([x["by_auth"][a]["eer"] for x in runs]))}
                    for a in runs[0]["by_auth"]}
            rows.append(row)
            (out_dir / f"result_{args.dataset}_{mode}_{variant}.json").write_text(json.dumps(row, indent=2))

    print("\nmode      variant      AUC (%)          EER (%)          params")
    for r in rows:
        print(f"{r['mode']:9s} {r['variant']:12s} {100 * r['auc_mean']:6.2f} ± {100 * r['auc_std']:4.2f}   "
              f"{100 * r['eer_mean']:6.2f} ± {100 * r['eer_std']:4.2f}   {r['params']}")
    if any("by_auth" in r for r in rows):
        print("\nmode      variant      authenticator  AUC (%)          EER (%)")
        for r in rows:
            for a, v in r.get("by_auth", {}).items():
                print(f"{r['mode']:9s} {r['variant']:12s} {a:13s}  {100 * v['auc_mean']:6.2f} ± {100 * v['auc_std']:4.2f}   "
                      f"{100 * v['eer_mean']:6.2f} ± {100 * v['eer_std']:4.2f}")


def main() -> None:
    p = argparse.ArgumentParser(prog="mouseauth")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train + evaluate")
    r.add_argument("--dataset", choices=["balabit", "sapimouse"], default="balabit")
    r.add_argument("--data", default=None, help="dataset folder (default: data/<dataset>)")
    r.add_argument("--mode", choices=MODES + ["all"], default="paper")
    r.add_argument("--variant", default="full",
                   help=f"one of {VARIANTS + DIAGNOSTIC_VARIANTS}, a comma list, or 'all'")
    r.add_argument("--auth", default="iforest", help=f"authenticator(s): {AUTHENTICATORS}, comma list, or 'all'")
    r.add_argument("--repeats", type=int, default=3, help="Monte Carlo repetitions")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--window", type=int, default=160)
    r.add_argument("--stride", type=int, default=None, help="default: = window (no overlap)")
    r.add_argument("--epochs", type=int, default=100)
    r.add_argument("--device", default="auto", help="auto | mps | cpu | cuda")
    r.add_argument("--out", default="results")
    r.add_argument("--dropout", type=float, default=0.0)
    r.add_argument("--weight-decay", type=float, default=0.01)
    r.add_argument("--val", choices=["random", "session"], default="random",
                   help="early stopping on random windows or on whole held-out sessions (session mode only)")
    r.add_argument("--tune", action="store_true",
                   help="choose dropout / weight decay on held-out validation sessions (session mode only)")
    r.add_argument("--resume", action="store_true", help="skip seeds already finished with the same settings")
    r.add_argument("--quiet", action="store_true")
    r.set_defaults(func=cmd_run)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
