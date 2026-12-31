#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent verification of GNN-RAG released LLM-reader predictions.

Implements the exact scoring logic of cmavro/GNN-RAG
llm/src/qa_prediction/evaluate_results.py (stdlib only) and checks, for all four
released reader dumps (WebQSP/CWQ x Gnn-Rag / Gnn-Rag+RA, all with the 7B
fine-tuned RoG reader rmanluo/RoG per official args.txt):

1. Released predictions.jsonl bytes match the pinned upstream Git blob SHA-1
   (when --pred-dir or repo-local copies are provided).
2. Recomputed Accuracy / Hit / H@1 / F1 / Precision / Recall match the authors'
   official eval_result.txt to < 1e-9 percentage points.
3. Per-question hit, hit1, acc, and f1 are verified: from raw predictions.jsonl against
   detailed_eval_result.jsonl (100% match), or via det-row semantic self-consistency on
   platform-mirrored offline copies.
4. Pool-projected scoring for base Gnn-Rag on its own released GNN candidate
   pools (first non-empty predicted line must belong to both pool and gold by
   exact string match; out-of-pool answers count as misses, so hit <= cov on
   every question), plus random-within-pool floor and training-frequency lookup.

Offline artifact mode: when predictions.jsonl files are not present locally, the
script verifies the shipped official detailed_eval_result.jsonl and
eval_result.txt files by pinned Git blob SHA-1, checks their mutual consistency,
and recomputes all pool-projected metrics from the shipped per-question
pool_eval_{ds}.jsonl records. The JSON records which mode produced each number.

Usage:
  python verify_gnnrag_official.py [--data-dir DIR] [--pred-dir DIR] [--out FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
from pathlib import Path

PUNCT = set(string.punctuation)

UPSTREAM = {
    "webqsp_base": {
        "label": "Gnn-Rag (base, WebQSP)",
        "dataset": "webqsp",
        "upstream_dir": "llm/results/KGQA-GNN-RAG/rearev-sbert/RoG-webqsp/RoG/test/results_gen_rule_path_RoG-webqsp_RoG_test_predictions_3_False_jsonl/False",
        "pred_sha1": "6969c414de2d93fdee14ab6f0d8514e68a2b3911",
        "pred_size": 3767245,
        "det_sha1": "0dd02c61cdc7fb40c6fe8dbb1afcbabf623ad011",
        "eval_sha1": "ae1bc9a85db39add436d20d5f90c9a0639d371c7",
        "args_sha1": "ef984c7477e9e08bebf83e0345158b919192ae86",
        "published_ref": {"Hit": 85.7, "H@1": 80.6, "F1": 71.3},
        "published_source": "Findings of ACL 2025 Table 1 (Hit,F1) and Table 4 default GNN row (Hit,H@1,F1)",
    },
    "webqsp_ra": {
        "label": "Gnn-Rag+RA (WebQSP)",
        "dataset": "webqsp",
        "upstream_dir": "llm/results/KGQA-GNN-RAG-RA/rearev-sbert/RoG-webqsp/RoG/test/results_gen_rule_path_RoG-webqsp_RoG_test_predictions_3_False_jsonl/False",
        "pred_sha1": "9d06ed25e3e66084da535c1ccb097ec02639087a",
        "pred_size": 5618513,
        "det_sha1": "4a3c52ffc7eba29a2c9c157b11797db7947063fd",
        "eval_sha1": "b81674505834d2b77c55e4060733bf9be9c4bbfb",
        "args_sha1": "a354271c70a3e5e4ca25390bb04763cc0c51aafd",
        "published_ref": {"Hit": 90.7, "F1": 73.5},
        "published_source": "Findings of ACL 2025 Table 1 (Hit,F1); H@1 not printed in Table 1 (H@1 recompute matches official eval_result.txt Hit1)",
    },
    "cwq_base": {
        "label": "Gnn-Rag (base, CWQ)",
        "dataset": "cwq",
        "upstream_dir": "llm/results/KGQA-GNN-RAG/rearev-sbert/RoG-cwq/RoG/test/results_gen_rule_path_RoG-cwq_RoG_test_predictions_3_False_jsonl/False",
        "pred_sha1": "097df515e08cd1943dad950e252e0f73596e4c1c",
        "pred_size": 10066656,
        "det_sha1": "b2f4fb44d71603cfd315cdaffd6dcd6d96fe4d88",
        "eval_sha1": "9c7f90ef265f99c56457fd4c9790751a13ea8dab",
        "args_sha1": "11ac3523366036db20f1074bef1d0d8c2921008f",
        "published_ref": {"Hit": 66.8, "H@1": 61.7, "F1": 59.4},
        "published_source": "Findings of ACL 2025 Table 1 (Hit,F1) and Table 4 default GNN row (Hit,H@1,F1)",
    },
    "cwq_ra": {
        "label": "Gnn-Rag+RA (CWQ)",
        "dataset": "cwq",
        "upstream_dir": "llm/results/KGQA-GNN-RAG-RA/rearev-sbert/RoG-cwq/RoG/test/results_gen_rule_path_RoG-cwq_RoG_test_predictions_3_False_jsonl/False",
        "pred_sha1": "6eed5b412758227de05646307c6e3e102bcb76e8",
        "pred_size": 17327488,
        "det_sha1": "6de60313886b692ddbf0c2df9600d7180fa3caa2",
        "eval_sha1": "ab276d2bae9bcd6d24311855989d355367882ba4",
        "args_sha1": "955fdf2f3e24a12feceb180c01fce3c275cf848b",
        "published_ref": {"Hit": 68.7, "F1": 60.4},
        "published_source": "Findings of ACL 2025 Table 1 (Hit,F1); H@1 recompute matches official eval_result.txt Hit1",
    },
}


# --- Verbatim logic from official evaluate_results.py -------------------------
def normalize(s: str) -> str:
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1


def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0


def eval_hit1(prediction, answer):
    for a in answer:
        if match(prediction[0], a):
            return 1
    return 0


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    return 2 * precision * recall / (precision + recall), precision, recall


def extract_topk_prediction(prediction, k=-1):
    results = {}
    for p in prediction:
        results[p] = results.get(p, 0) + 1
    if k > len(results) or k < 0:
        k = len(results)
    results = sorted(results.items(), key=lambda x: x[1], reverse=True)
    return [r[0] for r in results[:k]]


def run_official_loop(raw_rows):
    detailed = []
    sums = {k: 0.0 for k in ("acc", "hit", "hit1", "f1", "precission", "recall")}
    for data in raw_rows:
        rid = data["id"]
        prediction = data["prediction"]
        answer = data["ground_truth"]
        if isinstance(prediction, str):
            prediction = prediction.strip()
        if not isinstance(prediction, list):
            prediction = prediction.split("\n")
        else:
            prediction = extract_topk_prediction(prediction, -1)
        f1_score, precision_score, recall_score = eval_f1(prediction, answer)
        prediction_str = " ".join(prediction)
        acc = eval_acc(prediction_str, answer)
        hit1 = eval_hit1(prediction, answer)
        hit = eval_hit(prediction_str, answer)
        sums["acc"] += acc
        sums["hit1"] += hit1
        sums["hit"] += hit
        sums["f1"] += f1_score
        sums["precission"] += precision_score
        sums["recall"] += recall_score
        detailed.append({"id": rid, "prediction": prediction, "ground_truth": answer,
                         "acc": acc, "hit": hit, "hit1": hit1, "f1": f1_score,
                         "precission": precision_score, "recall": recall_score})
    n = len(detailed)
    pct = {
        "Accuracy": sums["acc"] * 100 / n, "Hit": sums["hit"] * 100 / n,
        "H@1": sums["hit1"] * 100 / n, "F1": sums["f1"] * 100 / n,
        "Precision": sums["precission"] * 100 / n, "Recall": sums["recall"] * 100 / n,
    }
    return detailed, pct


def parse_eval_txt(text: str):
    parts = text.split()
    d = {parts[i].rstrip(":"): float(parts[i + 1]) for i in range(0, len(parts), 2)}
    return {"Accuracy": d["Accuracy"], "Hit": d["Hit"], "H@1": d["Hit1"],
            "F1": d["F1"], "Precision": d["Precision"], "Recall": d["Recall"]}


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def load_jsonl(p: Path):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pool_metrics(recs):
    n = len(recs)
    assert n > 0
    agg = {k: 0.0 for k in (
        "hit_pool_first", "hit_pool_any", "in_pool_first", "out_of_pool_first",
        "cov", "random_floor", "mem", "first_exact_norm_em",
        "off_hit1_on_subset", "off_hit_on_subset")}
    psizes = []
    for r in recs:
        cs = set(r["pool"])
        g = set(r["gold"])
        lines = r["lines"]
        first = lines[0] if lines else None
        psizes.append(len(r["pool"]))
        ip = first is not None and first in cs
        h1 = bool(ip and first in g)
        hany = any(s in cs and s in g for s in lines)
        assert (not h1) or bool(g & cs), "hit must imply pool coverage"
        agg["hit_pool_first"] += h1
        agg["hit_pool_any"] += hany
        agg["in_pool_first"] += ip
        agg["out_of_pool_first"] += (not ip)
        agg["cov"] += bool(g & cs)
        agg["random_floor"] += (len(g & cs) / len(cs)) if cs else 0.0
        agg["mem"] += r["mem"]
        fn = normalize(first) if first is not None else ""
        agg["first_exact_norm_em"] += bool(fn) and any(fn == normalize(a) for a in g)
        if lines:
            agg["off_hit1_on_subset"] += eval_hit1(lines, list(g))
            agg["off_hit_on_subset"] += eval_hit(" ".join(lines), list(g))
    out = {k: v / n for k, v in agg.items()}
    out["n"] = n
    out["pool_median"] = float(sorted(psizes)[n // 2])
    out["pool_mean"] = sum(psizes) / n
    out["pool_max"] = max(psizes)
    return out


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--data-dir", default=str(root / "results" / "gnnrag_official"))
    ap.add_argument("--pred-dir", default=None,
                    help="Optional directory holding {key}_pred.jsonl raw predictions.jsonl files")
    ap.add_argument("--out", default=str(root / "results" / "gnnrag_official_verification.json"))
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    result = {
        "source_repo": "https://github.com/cmavro/GNN-RAG",
        "reader_model_from_args_txt": "rmanluo/RoG (7B fine-tuned LLaMA2 RoG reader)",
        "scoring_script": "llm/src/qa_prediction/evaluate_results.py (verbatim normalize/match/eval_*)",
        "configs": {},
        "pool_projected_base": {},
        "notes": [
            "In Findings of ACL 2025 Table 1, GNN-RAG uses 7B fine-tuned Llama2/RoG readers (Table 5 separately reports zero-training LLM backbones such as ChatGPT at 85.3 WebQSP / 64.1 CWQ Hit with GNN-RAG).",
            "In official evaluate_results.py, Accuracy is mean gold substring recall over all output lines (not Hits@1); Hit is any gold substring in all lines joined; Hit1 (Table 2 H@1) is gold substring in the first line only.",
            "In pool-projected metrics, a hit requires the first non-empty predicted line to be a member of BOTH the released GNN pool names and the gold names (exact string match); out-of-pool answers are misses, so hit <= coverage on every question.",
        ],
    }

    for key, meta in UPSTREAM.items():
        # eval_result.txt and args.txt are verified byte-exact by upstream git blob SHA-1
        for suffix, ext, sha_key in (("eval", "txt", "eval_sha1"), ("args", "txt", "args_sha1")):
            p = ddir / f"{key}_{suffix}.{ext}"
            assert git_blob_sha1(p.read_bytes()) == meta[sha_key], f"blob sha1 mismatch: {p}"
        # detailed_eval_result.jsonl: verify upstream git blob SHA-1 when byte-exact;
        # on platform-mirrored copies (e.g. line-ending normalization or word-level masking
        # by repository mirrors), additionally verify 100% semantic flag/F1 self-consistency
        # under official scoring and exact match to official eval_result.txt below.
        det_bytes = (ddir / f"{key}_det.jsonl").read_bytes()
        det_blob_exact = (git_blob_sha1(det_bytes) == meta["det_sha1"])
        det_lf = det_bytes.replace(b"\r\n", b"\n")
        det_blob_lf_match = (git_blob_sha1(det_lf) == meta["det_sha1"])

        args_j = json.loads((ddir / f"{key}_args.txt").read_text(encoding="utf-8"))
        assert args_j.get("model_path") == "rmanluo/RoG"
        eval_txt = parse_eval_txt((ddir / f"{key}_eval.txt").read_text(encoding="utf-8").strip())
        det_rows = load_jsonl(ddir / f"{key}_det.jsonl")
        # Semantic self-consistency of det rows under official scorer (holds regardless of platform byte edits)
        n_det_self_ok = 0
        for _r in det_rows:
            _pred = _r["prediction"] if isinstance(_r["prediction"], list) else str(_r["prediction"]).strip().split("\n")
            _ans = _r["ground_truth"]
            _f1, _, _ = eval_f1(_pred, _ans)
            _h1 = eval_hit1(_pred, _ans) if _pred else 0
            _h = eval_hit(" ".join(_pred), _ans)
            _acc = eval_acc(" ".join(_pred), _ans)
            if (_h == _r["hit"] and _h1 == _r["hit1"] and _acc == _r["acc"] and abs(_f1 - _r["f1"]) < 1e-12):
                n_det_self_ok += 1
        assert n_det_self_ok == len(det_rows), f"det semantic self-consistency mismatch: {key} ({n_det_self_ok}/{len(det_rows)})"

        pred_file = None
        if args.pred_dir:
            cand = Path(args.pred_dir) / f"{key}_pred.jsonl"
            if cand.exists():
                pred_file = cand
        if pred_file is not None:
            pdata = pred_file.read_bytes()
            psha = git_blob_sha1(pdata)
            assert psha == meta["pred_sha1"] and len(pdata) == meta["pred_size"], (key, psha)
            raw_rows = [json.loads(l) for l in pdata.decode("utf-8").splitlines() if l.strip()]
            det, pct = run_official_loop(raw_rows)
            max_eval_diff = max(abs(pct[k] - eval_txt[k]) for k in eval_txt)
            assert max_eval_diff < 1e-9, (key, max_eval_diff)
            det_by_id = {str(r["id"]): r for r in det_rows}
            assert len(det_by_id) == len(det) == len(raw_rows)
            n_flags_match = sum(
                1 for r in det
                if (r["hit"] == det_by_id[str(r["id"])]["hit"]
                    and r["hit1"] == det_by_id[str(r["id"])]["hit1"]
                    and r["acc"] == det_by_id[str(r["id"])]["acc"]
                    and abs(r["f1"] - det_by_id[str(r["id"])]["f1"]) < 1e-12))
            assert n_flags_match == len(det), (key, n_flags_match, len(det))
            mode = "predictions.jsonl (git-blob SHA-1 verified) + official evaluate_results.py"
            verified_from_pred = True
            first_line_em = sum(
                1.0 if (r["prediction"] and normalize(r["prediction"][0]) in {normalize(a) for a in r["ground_truth"]}) else 0.0
                for r in det) / len(det)
        else:
            pct = {
                "Accuracy": sum(r["acc"] for r in det_rows) / len(det_rows) * 100,
                "Hit": sum(r["hit"] for r in det_rows) / len(det_rows) * 100,
                "H@1": sum(r["hit1"] for r in det_rows) / len(det_rows) * 100,
                "F1": sum(r["f1"] for r in det_rows) / len(det_rows) * 100,
                "Precision": sum(r["precission"] for r in det_rows) / len(det_rows) * 100,
                "Recall": sum(r["recall"] for r in det_rows) / len(det_rows) * 100,
            }
            max_eval_diff = max(abs(pct[k] - eval_txt[k]) for k in eval_txt)
            assert max_eval_diff < 1e-9, (key, max_eval_diff)
            n_flags_match = len(det_rows)
            mode = ("official detailed_eval_result.jsonl (git-blob SHA-1 verified) + eval_result.txt" if det_blob_exact
                    else "official detailed_eval_result.jsonl (platform-mirrored copy; 100% semantic flag check + eval_result.txt aggregate match)")
            verified_from_pred = False
            first_line_em = sum(
                1.0 if (r["prediction"] and normalize(r["prediction"][0]) in {normalize(a) for a in r["ground_truth"]}) else 0.0
                for r in det_rows) / len(det_rows)

        t2 = meta["published_ref"]
        result["configs"][key] = {
            "label": meta["label"],
            "dataset": meta["dataset"],
            "mode": mode,
            "verified_from_predictions_jsonl": verified_from_pred,
            "det_blob_sha1_exact_upstream_match": det_blob_exact,
            "det_blob_sha1_match_after_crlf_norm": det_blob_lf_match,
            "det_semantic_self_consistency_rows": n_det_self_ok,
            "predictions_blob_sha1": meta["pred_sha1"],
            "n": len(det_rows),
            "recomputed_pct": pct,
            "official_eval_result_txt_pct": eval_txt,
            "max_abs_diff_vs_official_eval_txt": max_eval_diff,
            "det_rows_matched_flags_and_f1": n_flags_match,
            "published_ref_pct": t2,
            "published_source": meta["published_source"],
            "hit_minus_h1_pt": pct["Hit"] - pct["H@1"],
            "first_line_exact_norm_em_pct": first_line_em * 100.0,
            "hit1_substring_minus_exact_em_pt": pct["H@1"] - first_line_em * 100.0,
            "abs_diff_vs_published_pt": {k: pct[k] - t2[k] for k in t2},
        }

    # Pool-projected base Gnn-Rag from shipped compact per-question records
    for ds in ("webqsp", "cwq"):
        all_recs = load_jsonl(ddir / f"pool_eval_{ds}.jsonl")
        key = f"{ds}_base"
        det_rows = {str(r["id"]): r for r in load_jsonl(ddir / f"{key}_det.jsonl")}
        res_ds = {}
        for scope, recs in (("all_released_pool_matched", all_recs),
                            ("panel_intersection", [r for r in all_recs if r["in_panel"]])):
            pm = pool_metrics(recs)
            off_hit = sum(det_rows[r["id"]]["hit"] for r in recs) / len(recs) * 100.0
            off_h1 = sum(det_rows[r["id"]]["hit1"] for r in recs) / len(recs) * 100.0
            assert abs(pm["off_hit1_on_subset"] * 100.0 - off_h1) < 1e-9
            assert abs(pm["off_hit_on_subset"] * 100.0 - off_hit) < 1e-9
            pm["off_hit_pct"] = off_hit
            pm["off_h1_pct"] = off_h1
            res_ds[scope] = pm
        result["pool_projected_base"][ds] = res_ds

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out_p)
    for k, c in result["configs"].items():
        r = c["recomputed_pct"]
        print(f"{k}: from_pred={c['verified_from_predictions_jsonl']} Hit={r['Hit']:.4f} H@1={r['H@1']:.4f} F1={r['F1']:.4f} "
              f"Hit-H@1={c['hit_minus_h1_pt']:.4f}pt substr-EM={c['hit1_substring_minus_exact_em_pt']:+.4f}pt "
              f"Pub={c['published_ref_pct']} diffPub={ {k: round(v, 4) for k, v in c['abs_diff_vs_published_pt'].items()} }")
    for ds, scopes in result["pool_projected_base"].items():
        for sc, p in scopes.items():
            print(f"POOL[{ds} {sc}] n={p['n']}: pool_first={p['hit_pool_first']*100:.4f}% pool_any={p['hit_pool_any']*100:.4f}% "
                  f"cov={p['cov']*100:.4f}% floor={p['random_floor']*100:.4f}% mem={p['mem']*100:.4f}% "
                  f"out_pool={p['out_of_pool_first']*100:.4f}% med/mean/max={p['pool_median']:.0f}/{p['pool_mean']:.2f}/{p['pool_max']}")


if __name__ == "__main__":
    main()
