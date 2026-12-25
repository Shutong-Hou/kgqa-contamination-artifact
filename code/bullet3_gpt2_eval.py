#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Closed-loop WebQSP evaluation for the GPT-2 three-arm family (canonical protocol).

Delegates to the upstream evaluation module (<REFDATA>1127/eval_e2e.py) with the
same protocol as code/bullet3_eval.py (beam 200, topk_rel 15, max_children 128,
max_hops 2, length_mode all, score_norm mean, ban_generic all, verifier_top 200,
beta 2.0, gamma 0.5, double feature norms, no reachability prefilter).

  --arm decontam|randomdrop --seed 42 : train-arm relhead + verifier
  --arm ... --panel-heads             : diagnostic arm (panel relhead + arm verifier)
  --panel                             : published GPT-2 panel (heads + verifier)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
LOGS = PROJECT / "logs"
CKPT = PROJECT / "ckpt" / "bullet3_gpt2"
CODE_1127 = Path(r"<REFDATA>1127")
REF = Path(os.environ.get("REFDATA", "REFDATA"))
PANEL_HEADS = REF / "webqsp_gpt2_heads.pt"
PANEL_VERIFIER = REF / "verifier_ft_webqsp_gpt2_listwise_beam200.pt"

# Optional local staging for large dumps/logs (synced drives are slow for them);
# final files are copied back into results/ when an eval finishes.
STAGE = Path(os.environ.get("KGQA_STAGE", str(RESULTS)))
STAGE.mkdir(parents=True, exist_ok=True)
STAGE_LOGS = Path(os.environ.get("KGQA_STAGE", str(LOGS)))
STAGE_LOGS.mkdir(parents=True, exist_ok=True)
STAGE_CKPT = Path(os.environ.get("KGQA_TMP", str(CKPT)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["decontam", "randomdrop"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--panel-heads", action="store_true",
                    help="diagnostic arm: panel relhead + arm verifier")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.panel:
        tag = "panel_s42"
        heads = PANEL_HEADS
        verifier = PANEL_VERIFIER
    else:
        if not args.arm:
            ap.error("--arm required unless --panel")
        tag = f"{args.arm}_s{args.seed}"
        heads = CKPT / f"{args.arm}_s{args.seed}_relhead.pt"
        verifier = CKPT / f"{args.arm}_s{args.seed}_verifier.pt"
        if args.panel_heads:
            tag = f"{args.arm}v_s{args.seed}"
            heads = PANEL_HEADS
        local_verifier = STAGE_CKPT / f"{args.arm}_s{args.seed}_verifier.pt"
        if local_verifier.exists():
            verifier = local_verifier
    if not heads.exists():
        raise FileNotFoundError(heads)
    if not verifier.exists():
        raise FileNotFoundError(verifier)

    dump = STAGE / f"bullet3_gpt2_{tag}_dump.json"
    out = STAGE / f"bullet3_gpt2_{tag}_result.json"
    log = STAGE_LOGS / f"bullet3_gpt2_eval_{tag}.log"
    cmd = [
        sys.executable, "-u", "eval_e2e.py",
        "--dataset", "webqsp", "--backing", "gpt2", "--split", "test",
        "--beam", "200", "--topk-rel", "15", "--max-children", "128",
        "--max-hops", "2", "--length-mode", "all", "--score-norm", "mean",
        "--ban-generic", "--no-reach",
        "--head-feat-norm", "double", "--verifier-feat-norm", "double",
        "--verifier-top", "200", "--beta", "2.0", "--gamma", "0.5",
        "--heads", str(heads), "--verifier-ft", str(verifier),
        "--dump", str(dump), "--out", str(out),
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    env = dict(os.environ)
    env.setdefault("GOOSERAG_ROGQA", str(REF))
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"== {time.strftime('%H:%M:%S')} eval {tag}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=str(CODE_1127), env=env, stdout=f,
                           stderr=subprocess.STDOUT)
    print(f"{tag}: exit={p.returncode} elapsed={(time.time()-t0)/60:.1f}min -> {dump}")
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
