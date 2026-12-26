#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end GPT-2 three-arm replication over three seeds (42, 1234, 2027).

Trains (or reuses existing) leaked panel verifiers (seeds 1234/2027; seed 42 uses the
published panel verifier), decontam/randomdrop relation heads and verifiers on the
frozen kept-ID lists in data/, then runs closed-loop WebQSP evaluation for arms
A/B/C and diagnostics B2/C2. Seed 42 A uses the published panel heads+verifier.

Environment:
  KGQA_STAGE : optional staging dir on local disk for dumps/logs/large copies
  KGQA_TMP   : local temp dir for ~650MB verifier checkpoints

Outputs in results/:
  bullet3_gpt2_{panel,decontam,randomdrop,decontamv,randomdropv}_s{seed}_{dump,result}.json
  bullet3_gpt2_3seed_summary.json
"""
from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
CKPT = PROJECT / "ckpt" / "bullet3_gpt2"
CODE = PROJECT / "code"
PY = sys.executable
STAGE = Path(os.environ.get("KGQA_STAGE", str(PROJECT / "stage" / "gpt2_3seeds")))
STAGE.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 1234, 2027]


def run(cmd: list[str], env: dict, logname: str) -> None:
    log = STAGE / logname
    print(time.strftime("%H:%M:%S"), "RUN", " ".join(cmd[1:4]), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.run(cmd, env=env, cwd=str(PROJECT), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"step failed ({p.returncode}), see {log}")


def main() -> int:
    env = dict(os.environ)
    env["KGQA_STAGE"] = str(STAGE)
    env.setdefault("KGQA_TMP", str(STAGE / "ckpt_tmp"))

    for s in SEEDS:
        if s != 42:
            ck = CKPT / f"panel_s{s}_verifier.pt"
            if not ck.exists():
                run([PY, "-u", str(CODE / "bullet3_gpt2_train.py"), "--arm", "panel",
                     "--seed", str(s), "--component", "verifier"], env, f"train_panel_{s}.log")
        for arm in ("decontam", "randomdrop"):
            for comp, suffix in (("relhead", "relhead"), ("verifier", "verifier")):
                ck = CKPT / f"{arm}_s{s}_{suffix}.pt"
                if not ck.exists():
                    run([PY, "-u", str(CODE / "bullet3_gpt2_train.py"), "--arm", arm,
                         "--seed", str(s), "--component", comp], env, f"train_{arm}_{s}_{comp}.log")

    jobs = []
    for s in SEEDS:
        jobs.append(("panel", s, False))
        for arm in ("decontam", "randomdrop"):
            jobs.append((arm, s, False))
            jobs.append((arm, s, True))
    for kind, s, pheads in jobs:
        if kind == "panel":
            cmd = [PY, "-u", str(CODE / "bullet3_gpt2_eval.py"), "--panel", "--seed", str(s)]
            tag = f"panel_s{s}"
        else:
            cmd = [PY, "-u", str(CODE / "bullet3_gpt2_eval.py"), "--arm", kind, "--seed", str(s)]
            tag = f"{kind}_s{s}"
            if pheads:
                cmd.append("--panel-heads")
                tag = f"{kind}v_s{s}"
        if not (RESULTS / f"bullet3_gpt2_{tag}_dump.json").exists():
            run(cmd, env, f"eval_{tag}.log")

    sys.path.insert(0, str(CODE))
    from bullet3_did import compute_dump

    def dump_path(tag: str) -> Path:
        staged = STAGE / "results" / f"bullet3_gpt2_{tag}_dump.json"
        if staged.exists():
            return staged
        return RESULTS / f"bullet3_gpt2_{tag}_dump.json"

    arms = {
        "A_leaked_panel": [f"panel_s{s}" for s in SEEDS],
        "B_decontam": [f"decontam_s{s}" for s in SEEDS],
        "C_randomdrop": [f"randomdrop_s{s}" for s in SEEDS],
        "B2_decontamv": [f"decontamv_s{s}" for s in SEEDS],
        "C2_randomdropv": [f"randomdropv_s{s}" for s in SEEDS],
    }
    out = {"arms": {}, "seeds": SEEDS}
    for arm, tags in arms.items():
        vals, rows = [], []
        for t in tags:
            m = compute_dump(dump_path(t))
            vals.append(m["did"] * 100)
            rows.append({"tag": t, "did_pt": m["did"] * 100, "hit_exp": m["hit_exp"],
                         "hit_cln": m["hit_cln"]})
        out["arms"][arm] = {"n": len(vals), "did_mean_pt": statistics.mean(vals),
                            "did_std_pt": (statistics.stdev(vals) if len(vals) > 1 else 0.0),
                            "did_per_seed_pt": vals, "rows": rows}
    a = out["arms"]["A_leaked_panel"]["did_mean_pt"]
    b = out["arms"]["B_decontam"]["did_mean_pt"]
    out["delta_bc_pt"] = a - b
    (RESULTS / "bullet3_gpt2_3seed_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for tag in [t for tags in arms.values() for t in tags]:
        for suffix in ("_dump.json", "_result.json"):
            src = STAGE / "results" / f"bullet3_gpt2_{tag}{suffix}"
            if src.exists():
                shutil.copyfile(src, RESULTS / src.name)
    for arm, v in out["arms"].items():
        print(f"{arm:16s} {v['did_mean_pt']:+.2f}+-{v['did_std_pt']:.2f}pt "
              f"seeds={[round(x, 2) for x in v['did_per_seed_pt']]}", flush=True)
    print(f"Delta_BC = {out['delta_bc_pt']:+.2f}pt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
