#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Bullet-3 three-arm training for the second fine-tuned family (GPT-2-124M, WebQSP).

Same protocol as code/bullet3_train.py (RWKV7 0.19B); only backbone, feature cache
and output directory differ:
  relhead  : linear relation head on the frozen GPT-2 feature cache, rows aligned
             with g1_webqsp_train.jsonl and filtered by the arm kept-ids.
  verifier : GPT-2 listwise FT verifier on the SAME frozen walker candidate
             groups (walker_cands_webqsp_train_beam200.jsonl) filtered by the arm
             kept-ids; epochs=1, lr=1e-5, max_len=160, batch_groups=2, accum=2,
             feat_norm=double, group logsumexp loss. --arm panel trains on all
             non-eval training groups (leaked panel arm for non-published seeds).

Environment variables for local data/code locations:
  REFDATA    : directory containing walker_cands_webqsp_train_beam200.jsonl and webqsp/
  G1DATA     : directory containing g1_webqsp_train.jsonl, g1_webqsp_relations.json,
               feat_gpt2_webqsp/ (defaults to parent of REFDATA)
  ROGQA_CODE : directory containing upstream train_verifier_ft.py (rog_qa_1127)
  KGQA_TMP   : local temp dir for writing ~650MB verifier blobs before copying

Outputs (ckpt/bullet3_gpt2/):
  {arm}_s{seed}_relhead.pt
  {arm}_s{seed}_verifier.pt
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
DATA_OUT = PROJECT / "data"
CKPT = PROJECT / "ckpt" / "bullet3_gpt2"
LOGS = PROJECT / "logs"
CKPT.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

REF = Path(os.environ.get("REFDATA", "<REFDATA>/rog_qa"))
G1 = Path(os.environ.get("G1DATA", str(REF.parent)))
CODE_1127 = Path(os.environ.get("ROGQA_CODE", "<REFDATA>/code/rog_qa_1127"))
sys.path.insert(0, str(CODE_1127))
from train_verifier_ft import FTVerifier, MODELS, collate, norm_q  # noqa: E402

WALKER_TRAIN = REF / "walker_cands_webqsp_train_beam200.jsonl"
G1_TRAIN = G1 / "g1_webqsp_train.jsonl"
G1_RELS = G1 / "g1_webqsp_relations.json"
FEAT = G1 / "feat_gpt2_webqsp"
TRAIN_JSONL = REF / "webqsp" / "train.jsonl"

log_f = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if log_f:
        log_f.write(line + "\n")
        log_f.flush()


def load_kept_ids(arm: str, seed: int) -> set | None:
    if arm == "panel":
        return None  # full training set (leaked panel arm)
    if arm == "decontam":
        return set(json.load(open(DATA_OUT / "bullet3_decontam_kept_ids.json", encoding="utf-8"))["kept_ids"])
    if arm == "randomdrop":
        return set(json.load(open(DATA_OUT / f"bullet3_randomdrop_kept_ids_s{seed}.json", encoding="utf-8"))["kept_ids"])
    raise ValueError(arm)


# ---------------- rel-head ----------------

def train_relhead(arm: str, seed: int, epochs: int = 80) -> Path:
    import torch.nn as nn

    rels = json.load(open(G1_RELS, encoding="utf-8"))
    blobs = {sp: torch.load(FEAT / f"{sp}.pt", map_location="cpu", weights_only=False)
             for sp in ("train", "val", "test")}
    g1_rows = [json.loads(l) for l in open(G1_TRAIN, encoding="utf-8")]
    assert len(g1_rows) == blobs["train"]["f"].shape[0], "feat cache misaligned with g1 rows"

    id_by_nq = {}
    with open(TRAIN_JSONL, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            nq = norm_q(r["question"])
            assert nq not in id_by_nq, f"ambiguous train question: {r['question']}"
            id_by_nq[nq] = r["id"]

    kept = load_kept_ids(arm, seed)
    keep_mask = []
    for r in g1_rows:
        qid = id_by_nq[norm_q(r["question"])]
        keep_mask.append(True if kept is None else (qid in kept))
    n_kept = sum(keep_mask)
    log(f"relhead[{arm} s{seed}]: g1 rows kept {n_kept}/{len(keep_mask)}")

    f_all = blobs["train"]["f"]
    y_all = blobs["train"]["y"].long()
    idx = [i for i, m in enumerate(keep_mask) if m]
    train_f = f_all[idx]
    train_y = y_all[idx]
    val_f, val_y = blobs["val"]["f"], blobs["val"]["y"].long()
    test_f, test_y = blobs["test"]["f"], blobs["test"]["y"].long()
    assert int(train_y.max()) < len(rels) and int(val_y.max()) < len(rels)

    device = "cpu"
    torch.manual_seed(seed)
    head = nn.Linear(train_f.shape[1], len(rels)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss()

    def topk(feat, y, k):
        head.eval()
        with torch.no_grad():
            logits = head(feat.to(device))
        return (logits.topk(k, dim=1).indices == y.to(device)[:, None]).any(1).float().mean().item()

    best_val, best_state, bad = -1.0, None, 0
    patience = 10
    curve = []
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(train_f), device=device)
        for j in range(0, len(perm), 1024):
            i2 = perm[j:j + 1024]
            loss = lossf(head(train_f[i2]), train_y[i2])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
        v5 = topk(val_f, val_y, 5)
        curve.append(round(v5, 6))
        if v5 > best_val:
            best_val, best_state, bad = v5, {k: t.clone() for k, t in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    t1 = topk(test_f, test_y, 1)
    t5 = topk(test_f, test_y, 5)
    log(f"relhead[{arm} s{seed}]: epochs_run={len(curve)} best_val_top5={best_val:.4f} "
        f"test_top1={t1:.4f} test_top5={t5:.4f}")

    out = CKPT / f"{arm}_s{seed}_relhead.pt"
    torch.save({
        "rel_state": head.state_dict(), "rels": rels,
        "hidden": train_f.shape[1], "backing": "gpt2", "dataset": "webqsp",
        "test_top1": t1, "test_top5": t5,
        "arm": arm, "seed": seed, "epochs": epochs, "epochs_run": len(curve),
        "n_train_rows": int(n_kept), "n_train_rows_total": len(keep_mask),
        "n_train_questions": len({id_by_nq[norm_q(r['question'])] for r, m in zip(g1_rows, keep_mask) if m}),
        "val_top5_curve": curve,
        "lr": 1e-3, "wd": 1e-4, "patience": patience,
    }, out)
    log(f"relhead[{arm} s{seed}]: saved -> {out}")
    return out


# ---------------- listwise verifier ----------------

def prompt(q, e):
    return f"Question: {q}\nCandidate: {e}\nIs this the final answer?"


def load_groups_filtered(arm: str, seed: int):
    kept = load_kept_ids(arm, seed)
    groups = []
    n_total = 0
    for line in open(WALKER_TRAIN, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        n_total += 1
        if not r.get("cands"):
            continue
        if kept is not None and r["id"] not in kept:
            continue
        groups.append(r)
    return groups, n_total


def make_batch(groups, tok, pad_id, max_len):
    flat = []
    sizes = []
    for g in groups:
        for c in g["cands"]:
            flat.append((tok(prompt(g["question"], c["entity"]))["input_ids"],
                         int(c["label"])))
        sizes.append(len(g["cands"]))
    ids, mask, ys = collate(flat, pad_id, max_len)
    return ids, mask, ys, sizes


def group_loss(scores, ys, sizes):
    loss = scores.new_zeros(())
    n = 0
    start = 0
    for gs in sizes:
        s = scores[start:start + gs]
        y = ys[start:start + gs].to(s.device)
        pos = y.bool()
        if pos.any():
            loss = loss + (torch.logsumexp(s, 0) - torch.logsumexp(s[pos], 0))
            n += 1
        start += gs
    return loss / max(n, 1)


@torch.no_grad()
def evaluate_groups(model, groups, tok, pad_id, max_len, device, batch_groups):
    model.eval()
    hit = tot = 0
    mrr = 0.0
    for j in range(0, len(groups), batch_groups):
        b = groups[j:j + batch_groups]
        ids, mask, ys, sizes = make_batch(b, tok, pad_id, max_len)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids.to(device), mask.to(device))
        scores = (logits[:, 1] - logits[:, 0]).float().cpu()
        start = 0
        for gs in sizes:
            s = scores[start:start + gs]
            y = ys[start:start + gs]
            start += gs
            pos = (y == 1).nonzero(as_tuple=False).flatten().tolist()
            if not pos:
                continue
            pred = int(s.argmax().item())
            hit += int(pred in pos)
            order = s.argsort(descending=True).tolist()
            first = next(i for i, idx in enumerate(order) if idx in pos) + 1
            mrr += 1.0 / first
            tot += 1
    model.train()
    return hit / max(tot, 1), mrr / max(tot, 1), tot


def train_verifier(arm: str, seed: int, epochs: int = 1) -> Path:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model_path = MODELS["gpt2"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    groups, n_total = load_groups_filtered(arm, seed)
    eval_q = set()
    for sp in ("validation", "test"):
        p = REF / "webqsp" / f"{sp}.jsonl"
        for line in open(p, encoding="utf-8"):
            if line.strip():
                q = json.loads(line).get("question")
                if q:
                    eval_q.add(norm_q(q))
    n0 = len(groups)
    groups = [g for g in groups if norm_q(g["question"]) not in eval_q]
    log(f"verifier[{arm} s{seed}]: groups {n0}(of {n_total}) -> {len(groups)} after eval-q dedup")

    tr, va = [], []
    for g in groups:
        h = int(hashlib.md5(g["question"].encode()).hexdigest(), 16) % 10
        (va if h == 0 else tr).append(g)
    n_pairs_tr = sum(len(g["cands"]) for g in tr)
    n_pos_tr = sum(sum(int(c["label"]) for c in g["cands"]) for g in tr)
    n_pairs_va = sum(len(g["cands"]) for g in va)
    log(f"verifier[{arm} s{seed}]: train_groups={len(tr)} ({n_pairs_tr} pairs, {n_pos_tr} pos) "
        f"val_groups={len(va)} ({n_pairs_va} pairs)")
    assert any(sum(int(c["label"]) for c in g["cands"]) for g in va), "val has no positive group"

    device = "cuda"
    model = FTVerifier(model_path, "double").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    batch_groups, accum, max_len = 2, 2, 160
    best_hit, best_lm, best_head = -1.0, None, None
    loss_traj = []
    curve = []

    for ep in range(epochs):
        random.shuffle(tr)
        model.train()
        opt.zero_grad()
        t_ep = time.time()
        for i in range(0, len(tr), batch_groups):
            b = tr[i:i + batch_groups]
            ids, mask, ys, sizes = make_batch(b, tok, pad_id, max_len)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids.to(device), mask.to(device))
            scores = logits[:, 1] - logits[:, 0]
            loss = group_loss(scores.float(), ys, sizes) / accum
            loss.backward()
            if (i // batch_groups + 1) % accum == 0:
                opt.step()
                opt.zero_grad()
            if (i // batch_groups) % 20 == 0:
                loss_traj.append(round(loss.item() * accum, 6))
            if (i // batch_groups) % 50 == 0:
                step = i // batch_groups
                total = (len(tr) + batch_groups - 1) // batch_groups
                el = time.time() - t_ep
                log(f"verifier[{arm} s{seed}] step {step}/{total} loss={loss.item()*accum:.4f} "
                    f"({el/max(step,1):.2f}s/step, eta {el/max(step,1)*(total-step)/60:.0f}min)")
        opt.step()
        opt.zero_grad()
        hit, mrr, n = evaluate_groups(model, va, tok, pad_id, max_len, device, batch_groups)
        curve.append({"epoch": ep, "val_hit1": round(hit, 6), "val_mrr": round(mrr, 6), "n_val": n})
        log(f"verifier[{arm} s{seed}] ep{ep} val_hit1={hit:.4f} mrr={mrr:.4f} n={n}")
        if hit > best_hit:
            best_hit = hit
            best_lm = {k: v.detach().cpu().clone() for k, v in model.lm.state_dict().items()}
            best_head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}

    out = CKPT / f"{arm}_s{seed}_verifier.pt"
    # Write the ~650MB blob to local disk first: writing it directly into the
    # synced G: folder intermittently fails mid-zip (Errno 22 / unexpected pos).
    tmp_dir = Path(os.environ.get("KGQA_TMP", str(PROJECT / "tmp")))
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / out.name
    torch.save({
        "lm_state": best_lm, "head_state": best_head,
        "dataset": "webqsp", "backing": "gpt2",
        "val_acc": best_hit, "seed": seed, "epochs": epochs,
        "lr": 1e-5, "mode": "listwise", "feat_norm": "double",
        "arm": arm, "n_groups_total": n_total, "n_groups_kept": len(groups),
        "n_train_groups": len(tr), "n_train_pairs": n_pairs_tr, "n_train_pos": n_pos_tr,
        "n_val_groups": len(va), "n_val_pairs": n_pairs_va,
        "val_curve": curve, "loss_traj": loss_traj,
        "walker_train_file": WALKER_TRAIN.name,
    }, tmp)
    shutil.copyfile(tmp, out)
    log(f"verifier[{arm} s{seed}]: best val_hit1={best_hit:.4f} saved -> {out}")
    return out


def main() -> int:
    global log_f
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["panel", "decontam", "randomdrop"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--component", required=True, choices=["relhead", "verifier"])
    args = ap.parse_args()
    tag = f"gpt2_{args.arm}_s{args.seed}_{args.component}"
    log_f = open(LOGS / f"bullet3_train_{tag}.log", "a", encoding="utf-8")
    log(f"== bullet3 gpt2 train {tag}")
    if args.component == "relhead":
        train_relhead(args.arm, args.seed)
    else:
        train_verifier(args.arm, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
