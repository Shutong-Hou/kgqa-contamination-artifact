#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Run the Qwen2.5-0.5B three-arm replication over three seeds (42, 1234, 2027).

Sequential: trains missing checkpoints (panel verifier, decontam/randomdrop relhead
and verifier per seed) then runs 15 closed-loop WebQSP evaluations (5 arms x 3 seeds:
A panel, B decontam, C randomdrop, B2 decontamv, C2 randomdropv; the *v arms reuse
the panel relation head and only swap the verifier). Dumps are staged on local disk
(KGQA_STAGE, default E:\kgqa_runs\qwen) and copied back to work/results.

Assumes (built beforehand): feat_qwen_webqsp cache (qwen_build_feat.py), panel head
webqsp_qwen_heads.pt (qwen_train_panel_head.py), Qwen walker groups
walker_cands_qwen_webqsp_train_beam200.jsonl (qwen_gen_walker.py).
Produces work/results/bullet3_qwen_3seed_summary.json.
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
CODE = PROJECT / "code"
CKPT = Path(os.environ.get("KGQA_CKPT", str(PROJECT / "ckpt" / "bullet3_qwen")))
PY = sys.executable
STAGE = Path(os.environ.get("KGQA_STAGE", str(PROJECT / "stage" / "qwen")))
STAGE.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 1234, 2027]


def run(cmd: list[str], env: dict, logname: str) -> None:
    log = STAGE / logname
    print(time.strftime("%H:%M:%S"), "RUN", " ".join(Path(c).name if c.endswith(".py") else c for c in cmd[1:5]), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.run(cmd, env=env, cwd=str(PROJECT), stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise RuntimeError(f"step failed ({p.returncode}), see {log}")


def main() -> int:
    env = dict(os.environ)
    env["KGQA_STAGE"] = str(STAGE)
    env.setdefault("KGQA_TMP", str(STAGE / "ckpt_tmp"))

    # 1. training (skip existing)
    for s in SEEDS:
        if not (CKPT / f"panel_s{s}_verifier.pt").exists():
            run([PY, "-u", str(CODE / "bullet3_qwen_train.py"), "--arm", "panel",
                 "--seed", str(s), "--component", "verifier"], env, f"train_panel_{s}.log")
    for s in SEEDS:
        for arm in ("decontam", "randomdrop"):
            if not (CKPT / f"{arm}_s{s}_relhead.pt").exists():
                run([PY, "-u", str(CODE / "bullet3_qwen_train.py"), "--arm", arm,
                     "--seed", str(s), "--component", "relhead"], env, f"train_{arm}_{s}_rh.log")
            if not (CKPT / f"{arm}_s{s}_verifier.pt").exists():
                run([PY, "-u", str(CODE / "bullet3_qwen_train.py"), "--arm", arm,
                     "--seed", str(s), "--component", "verifier"], env, f"train_{arm}_{s}_vf.log")

    # 2. closed-loop evals (skip existing staged dump)
    jobs = []
    for s in SEEDS:
        jobs.append(("panel", s, False))
    for s in SEEDS:
        for arm in ("decontam", "randomdrop"):
            jobs.append((arm, s, False))
            jobs.append((arm, s, True))
    for kind, s, pheads in jobs:
        if kind == "panel":
            cmd = [PY, "-u", str(CODE / "bullet3_qwen_eval.py"), "--panel", "--seed", str(s)]
            tag = f"panel_s{s}"
        else:
            cmd = [PY, "-u", str(CODE / "bullet3_qwen_eval.py"), "--arm", kind, "--seed", str(s)]
            tag = f"{kind}_s{s}"
            if pheads:
                cmd.append("--panel-heads")
                tag = f"{kind}v_s{s}"
        if (STAGE / "results" / f"bullet3_qwen_{tag}_dump.json").exists():
            print(time.strftime("%H:%M:%S"), "SKIP existing", tag, flush=True)
            continue
        run(cmd, env, f"eval_{tag}.log")

    # 3. aggregate DID over 3 seeds
    sys.path.insert(0, str(CODE))
    from bullet3_did import compute_dump

    def dump_path(tag: str) -> Path:
        staged = STAGE / "results" / f"bullet3_qwen_{tag}_dump.json"
        if staged.exists():
            return staged
        return RESULTS / f"bullet3_qwen_{tag}_dump.json"

    arms = {
        "A_leaked_panel": [f"panel_s{s}" for s in SEEDS],
        "B_decontam": [f"decontam_s{s}" for s in SEEDS],
        "C_randomdrop": [f"randomdrop_s{s}" for s in SEEDS],
        "B2_decontamv": [f"decontamv_s{s}" for s in SEEDS],
        "C2_randomdropv": [f"randomdropv_s{s}" for s in SEEDS],
    }
    out = {"arms": {}, "per_seed": {}}
    for arm, tags in arms.items():
        vals, hits, rows = [], [], []
        for t in tags:
            m = compute_dump(dump_path(t))
            vals.append(m["did"] * 100)
            h1 = (m["hit_exp"] * m["n_exp"] + m["hit_cln"] * m["n_cln"]) / m["n"]
            hits.append(h1)
            rows.append({"tag": t, "did_pt": m["did"] * 100, "hits1": h1,
                         "hit_exp": m["hit_exp"], "hit_cln": m["hit_cln"]})
        out["arms"][arm] = {"n": len(vals), "did_mean_pt": statistics.mean(vals),
                            "did_std_pt": (statistics.stdev(vals) if len(vals) > 1 else 0.0),
                            "did_per_seed_pt": vals,
                            "hits1_mean": statistics.mean(hits),
                            "hits1_std": statistics.stdev(hits) if len(hits) > 1 else 0.0,
                            "hits1_per_seed": hits, "rows": rows}
    a = out["arms"]["A_leaked_panel"]["did_mean_pt"]
    b = out["arms"]["B_decontam"]["did_mean_pt"]
    out["delta_bc_pt"] = a - b
    out["delta_bc_per_seed_pt"] = [
        x - y for x, y in zip(out["arms"]["A_leaked_panel"]["did_per_seed_pt"],
                              out["arms"]["B_decontam"]["did_per_seed_pt"])]
    out["seeds"] = SEEDS
    (RESULTS / "bullet3_qwen_3seed_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for tags in arms.values():
        for t in tags:
            for suffix in ("_dump.json", "_result.json"):
                src = STAGE / "results" / f"bullet3_qwen_{t}{suffix}"
                if src.exists():
                    shutil.copyfile(src, RESULTS / src.name)
    for arm, v in out["arms"].items():
        print(f"{arm:16s} {v['did_mean_pt']:+.2f}+-{v['did_std_pt']:.2f}pt "
              f"seeds={[round(x, 2) for x in v['did_per_seed_pt']]} "
              f"hits1={v['hits1_mean']:.4f}+-{v['hits1_std']:.4f}", flush=True)
    print(f"Delta_BC = {out['delta_bc_pt']:+.2f}pt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
