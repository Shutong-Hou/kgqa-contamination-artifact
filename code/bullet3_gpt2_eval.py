#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Closed-loop WebQSP evaluation for the GPT-2 three-arm family (canonical protocol).

Delegates to upstream eval_e2e.py with the same protocol as code/bullet3_eval.py
(beam 200, topk_rel 15, max_children 128, max_hops 2, length_mode all,
score_norm mean, ban_generic all, verifier_top 200, beta 2.0, gamma 0.5,
double feature norms, no reachability prefilter).

  --arm decontam|randomdrop --seed S : arm relhead + arm verifier
  --arm ... --panel-heads            : diagnostic arm (panel relhead + arm verifier)
  --panel --seed 42                  : published GPT-2 panel (heads + verifier)
  --panel --seed S (S != 42)         : published panel heads + leaked panel verifier retrained at seed S
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
LOGS = PROJECT / "logs"
CKPT = PROJECT / "ckpt" / "bullet3_gpt2"
CODE_1127 = Path(os.environ.get("ROGQA_CODE", "<REFDATA>/code/rog_qa_1127"))
REF = Path(os.environ.get("REFDATA", "<REFDATA>/rog_qa"))
G1 = Path(os.environ.get("G1DATA", str(REF.parent)))
PANEL_HEADS = REF / "webqsp_gpt2_heads.pt"
PANEL_VERIFIER = REF / "verifier_ft_webqsp_gpt2_listwise_beam200.pt"

# Optional local staging via KGQA_STAGE (stage root with results/ and logs/ subdirs).
USE_STAGE = bool(os.environ.get("KGQA_STAGE"))
STAGE = Path(os.environ.get("KGQA_STAGE", str(RESULTS)))
STAGE_RESULTS = (STAGE / "results") if USE_STAGE else RESULTS
STAGE_LOGS = (STAGE / "logs") if USE_STAGE else LOGS
STAGE_CKPT = Path(os.environ.get("KGQA_TMP", str(CKPT)))
STAGE_RESULTS.mkdir(parents=True, exist_ok=True)
STAGE_LOGS.mkdir(parents=True, exist_ok=True)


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
        tag = f"panel_s{args.seed}"
        heads = PANEL_HEADS
        verifier = (PANEL_VERIFIER if args.seed == 42 else
                    CKPT / f"panel_s{args.seed}_verifier.pt")
    else:
        if not args.arm:
            ap.error("--arm required unless --panel")
        tag = f"{args.arm}_s{args.seed}"
        heads = CKPT / f"{args.arm}_s{args.seed}_relhead.pt"
        verifier = CKPT / f"{args.arm}_s{args.seed}_verifier.pt"
        if args.panel_heads:
            # diagnostic arm B2/C2: panel relhead + arm verifier (pool held at
            # panel level, isolates the selection-stage direct channel)
            tag = f"{args.arm}v_s{args.seed}"
            heads = PANEL_HEADS
    if args.panel and args.seed != 42:
        lv = STAGE_CKPT / f"panel_s{args.seed}_verifier.pt"
        if lv.exists():
            verifier = lv
    if not heads.exists():
        raise FileNotFoundError(heads)
    if not verifier.exists():
        raise FileNotFoundError(verifier)

    # Prefer the local copy of the arm checkpoint (avoids re-reading 650MB from
    # the synced G: drive).
    local_verifier = STAGE_CKPT / f"{args.arm}_s{args.seed}_verifier.pt" if args.arm else None
    if local_verifier is not None and local_verifier.exists():
        verifier = local_verifier
    dump = STAGE_RESULTS / f"bullet3_gpt2_{tag}_dump.json"
    out = STAGE_RESULTS / f"bullet3_gpt2_{tag}_result.json"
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
    env.setdefault("GOOSERAG_DATA", str(G1))
    env.setdefault("GOOSERAG_GPT2", os.environ.get("GPT2_MODEL", "<REFDATA>/models/gpt2"))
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
