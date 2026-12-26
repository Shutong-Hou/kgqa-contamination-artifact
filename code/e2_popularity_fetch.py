#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Fetch Wikipedia pageviews for WebQSP question/gold entities (world-popularity proxy).

For each unique entity name (question entities + gold entities of short-gold questions):
  1) try the Wikimedia pageviews REST API directly with the name as article title;
  2) on miss, search the English Wikipedia (api.wikimedia.org core REST search) and use
     the top hit's article key;
  3) record mean/median monthly pageviews over 2024-01..2024-12.

Output: work/data/wiki_pageviews.json
  {"meta": {...}, "entities": {name: {"ok": bool, "method": "direct"|"search"|"none",
     "title": str|None, "views_mean": float|None, "views_median": float|None,
     "n_months": int, "search_title": str|None}}}
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT
DATA_OUT = WORK / "data"
OUT = DATA_OUT / "wiki_pageviews.json"
UA = "kgqa-contamination-audit/1.0 (research; contact: anonymous@example.org)"
PV_BASE = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
           "en.wikipedia/all-access/user/{title}/monthly/2024010100/2024120100")
SEARCH = "https://api.wikimedia.org/core/v1/wikipedia/en/search/page?q={q}&limit=3"

_lock = threading.Lock()


def get_json(url: str, tries: int = 3) -> tuple[int, dict | None]:
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, None
            if e.code in (429, 500, 502, 503, 504) and t < tries - 1:
                time.sleep(2 + 2 * t)
                continue
            return e.code, None
        except Exception:
            if t < tries - 1:
                time.sleep(1.5 + 1.5 * t)
                continue
            return 0, None
    return 0, None


def pv_stats(title: str) -> dict | None:
    url = PV_BASE.format(title=urllib.parse.quote(title, safe=""))
    st, j = get_json(url)
    if st != 200 or not j or not j.get("items"):
        return None
    views = [int(it["views"]) for it in j["items"]]
    return {"views_mean": float(statistics.mean(views)), "views_median": float(statistics.median(views)),
            "n_months": len(views), "title": title}


def fetch_one(name: str, allow_search: bool = True) -> tuple[str, dict]:
    cands = [name.replace(" ", "_")]
    cap = cands[0][0].upper() + cands[0][1:] if cands[0] else cands[0]
    if cap not in cands:
        cands.append(cap)
    for t0 in cands:
        s = pv_stats(t0)
        if s is not None:
            return name, {"ok": True, "method": "direct", "search_title": None, **s}
    if not allow_search:
        return name, {"ok": False, "method": "direct_miss", "search_title": None,
                      "title": None, "views_mean": None, "views_median": None, "n_months": 0}
    # search fallback
    st, j = get_json(SEARCH.format(q=urllib.parse.quote(name)))
    hit_title = None
    if st == 200 and j and j.get("pages"):
        p0 = j["pages"][0]
        hit_title = p0.get("key") or (p0.get("title") or "").replace(" ", "_")
    if hit_title:
        s = pv_stats(hit_title)
        if s is not None:
            return name, {"ok": True, "method": "search", "search_title": hit_title, **s}
        return name, {"ok": False, "method": "search_no_pv", "search_title": hit_title,
                      "title": None, "views_mean": None, "views_median": None, "n_months": 0}
    return name, {"ok": False, "method": "none", "search_title": None,
                  "title": None, "views_mean": None, "views_median": None, "n_months": 0}


def collect_names(mode: str = "both") -> list[str]:
    rows = [json.loads(l) for l in open(WORK / "results" / "e2_dump" / "qwen2.5-7b_webqsp_pool100.jsonl",
                                        encoding="utf-8") if l.strip()]
    ids = {r["id"] for r in rows}
    ref = Path(os.environ.get("REFDATA", "<REFDATA>/rog_qa"))
    test = [json.loads(l) for l in open(ref / "webqsp" / "test.jsonl",
                                        encoding="utf-8") if l.strip()]
    names = set()
    if mode in ("both", "qentity"):
        for r in test:
            if r["id"] not in ids:
                continue
            for e in (r.get("q_entity") or []):
                names.add(e)
    # gold entities of short-gold questions (<=5), for the answer-popularity variant;
    # date-like gold entities (e.g. "1841-03-04") are excluded (they are not topics).
    import re
    date_like = re.compile(r"^\d{1,4}(-\d{1,2}(-\d{1,2})?)?$")
    if mode in ("both", "gold"):
        for r in rows:
            if len(r["gold"]) <= 5:
                for g in r["gold"]:
                    if not date_like.match(g):
                        names.add(g)
    return sorted(names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--mode", choices=["both", "qentity", "gold"], default="both")
    ap.add_argument("--no-search", action="store_true",
                    help="direct article-title pageviews only (skip api.wikimedia.org search)")
    args = ap.parse_args()
    import socket
    socket.setdefaulttimeout(15)
    names = collect_names(args.mode)
    if args.limit:
        names = names[:args.limit]
    print(f"names to fetch: {len(names)}", flush=True)
    out_path = Path(args.out)
    existing = {}
    if out_path.exists():
        try:
            existing = json.load(open(out_path, encoding="utf-8")).get("entities", {})
        except Exception:
            existing = {}
    todo = [n for n in names if n not in existing or not existing[n].get("_done")]
    print(f"cached: {len(existing)}, todo: {len(todo)}", flush=True)
    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(fetch_one, n, not args.no_search): n for n in todo}
        for fu in as_completed(futs):
            name, rec = fu.result()
            rec["_done"] = True
            with _lock:
                existing[name] = rec
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(todo)} ({time.time()-t0:.0f}s) last={name[:40]} "
                          f"ok={rec['ok']} method={rec['method']}", flush=True)
                    tmp = out_path.with_suffix(".tmp")
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump({"meta": {"n": len(existing), "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
                                   "entities": existing}, f, ensure_ascii=False)
                    tmp.replace(out_path)
    ok = sum(1 for n in names if existing.get(n, {}).get("ok"))
    methods = {}
    for n in names:
        m = existing.get(n, {}).get("method", "missing")
        methods[m] = methods.get(m, 0) + 1
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"meta": {"n": len(existing), "n_ok": ok, "methods": methods,
                            "range": "2024-01..2024-12 monthly, en.wikipedia all-access user",
                            "source": "wikimedia.org pageviews REST API; title resolution by direct "
                                      "article title then api.wikimedia.org core search",
                            "updated": time.strftime("%Y-%m-%d %H:%M:%S")},
                   "entities": existing}, f, ensure_ascii=False)
    print(f"done: ok={ok}/{len(names)} methods={methods} -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
