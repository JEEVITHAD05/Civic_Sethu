"""Isolated 3-way benchmark: BM25-only vs Cloudflare BGE-M3 dense-only vs BM25+BGE-M3 RRF.

Does not modify production retrieval, DemoRetriever, or Streamlit app behavior.
Reads CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN from .env without logging them.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import httpx
import numpy as np
import psutil
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from civic_saathi.citation_display import (
    citation_excerpt,
    citation_matches_query,
    section_for_excerpt,
)
from civic_saathi.citations import citation_for_result
from civic_saathi.config import BM25_CANDIDATE_DEPTH, BM25_MIN_SCORE
from civic_saathi.demo_retriever import DemoRetriever
from civic_saathi.evidence_relevance import is_demo1_evidence_sufficient
from civic_saathi.hybrid_retrieval import reciprocal_rank_fusion
from civic_saathi.query_normalizer import normalize_for_retrieval

BGE_M3_MODEL = "@cf/baai/bge-m3"
RRF_CONSTANT = 60
TOP_K = 5

ANSWERABLE_BENCHMARK = [
    {
        "id": "RTC_EN",
        "topic": "RTC information",
        "language": "English",
        "question": "What information is recorded in a Record of Rights (RTC)?",
        "gold_ids": ["KLR_ACT_S127"],
        "subsection_checks": [
            ("KLR_ACT_S127", "127", ["(1)", "(a)", "(b)", "(c)", "(d)", "particulars"]),
        ],
    },
    {
        "id": "RTC_KN",
        "topic": "RTC information",
        "language": "Kannada",
        "question": "ಹಕ್ಕುಗಳ ದಾಖಲೆಯಲ್ಲಿ (RTC / ಪಹಣಿ) ಯಾವ ವಿವರಗಳನ್ನು ದಾಖಲಿಸಲಾಗುತ್ತದೆ?",
        "gold_ids": ["KLR_ACT_S127"],
        "subsection_checks": [
            ("KLR_ACT_S127", "127", ["(1)", "(a)", "(b)", "(c)", "(d)", "particulars"]),
        ],
    },
    {
        "id": "RTC_KG",
        "topic": "RTC information",
        "language": "Kanglish",
        "question": "RTC athava pahaniyalli yava vivaragalu record aaguttave?",
        "gold_ids": ["KLR_ACT_S127"],
        "subsection_checks": [
            ("KLR_ACT_S127", "127", ["(1)", "(a)", "(b)", "(c)", "(d)", "particulars"]),
        ],
    },
    {
        "id": "INH_EN",
        "topic": "Inheritance and mutation",
        "language": "English",
        "question": (
            "My father passed away. How is inheritance of his agricultural land "
            "reported and reflected in the RTC?"
        ),
        "gold_ids": ["KLR_ACT_S128", "KLR_ACT_S129"],
        "subsection_checks": [
            ("KLR_ACT_S128", "128", ["succession, survivorship, inheritance", "three months"]),
            ("KLR_ACT_S129", "129", ["Register of Mutations"]),
        ],
    },
    {
        "id": "INH_KN",
        "topic": "Inheritance and mutation",
        "language": "Kannada",
        "question": (
            "ನನ್ನ ತಂದೆ ನಿಧನರಾಗಿದ್ದಾರೆ. ಅವರ ಕೃಷಿ ಭೂಮಿಯ ವಾರಸುದಾರಿಕೆ ಹಕ್ಕನ್ನು ಹೇಗೆ "
            "ವರದಿ ಮಾಡಬೇಕು ಮತ್ತು RTC ಯಲ್ಲಿ ಹೇಗೆ ನಮೂದಿಸಲಾಗುತ್ತದೆ?"
        ),
        "gold_ids": ["KLR_ACT_S128", "KLR_ACT_S129"],
        "subsection_checks": [
            ("KLR_ACT_S128", "128", ["succession, survivorship, inheritance", "three months"]),
            ("KLR_ACT_S129", "129", ["Register of Mutations"]),
        ],
    },
    {
        "id": "INH_KG",
        "topic": "Inheritance and mutation",
        "language": "Kanglish",
        "question": (
            "Nanna tande teerikondiddare. Avara krishi bhoomiya varasudarike hakku "
            "report maadi RTC yalli hege mutation aaguttade?"
        ),
        "gold_ids": ["KLR_ACT_S128", "KLR_ACT_S129"],
        "subsection_checks": [
            ("KLR_ACT_S128", "128", ["succession, survivorship, inheritance", "three months"]),
            ("KLR_ACT_S129", "129", ["Register of Mutations"]),
        ],
    },
    {
        "id": "OBJ_EN",
        "topic": "Mutation objections",
        "language": "English",
        "question": (
            "What happens when someone objects to a mutation entry or wants to "
            "appeal a mutation order?"
        ),
        "gold_ids": ["KLR_ACT_S129", "KLR_ACT_S136"],
        "subsection_checks": [
            ("KLR_ACT_S129", "129", ["Register of Disputed Cases"]),
            ("KLR_ACT_S136", "136", ["within a period of sixty days"]),
        ],
    },
    {
        "id": "OBJ_KN",
        "topic": "Mutation objections",
        "language": "Kannada",
        "question": (
            "ಭೂಮಿ ಮ್ಯೂಟೇಶನ್ ದಾಖಲೆಗೆ ಯಾರಾದರೂ ಆಕ್ಷೇಪಣೆ ಸಲ್ಲಿಸಿದರೆ ಏನಾಗುತ್ತದೆ "
            "ಮತ್ತು ಮ್ಯೂಟೇಶನ್ ಆದೇಶದ ವಿರುದ್ಧ ಮೇಲ್ಮನವಿ ಹೇಗೆ ಸಲ್ಲಿಸುವುದು?"
        ),
        "gold_ids": ["KLR_ACT_S129", "KLR_ACT_S136"],
        "subsection_checks": [
            ("KLR_ACT_S129", "129", ["Register of Disputed Cases"]),
            ("KLR_ACT_S136", "136", ["within a period of sixty days"]),
        ],
    },
    {
        "id": "OBJ_KG",
        "topic": "Mutation objections",
        "language": "Kanglish",
        "question": (
            "Mutation entry ge yaaradaru objection hakidre enu aaguttade mattu "
            "mutation order mele appeal hege maaduvudu?"
        ),
        "gold_ids": ["KLR_ACT_S129", "KLR_ACT_S136"],
        "subsection_checks": [
            ("KLR_ACT_S129", "129", ["Register of Disputed Cases"]),
            ("KLR_ACT_S136", "136", ["within a period of sixty days"]),
        ],
    },
]

ABSTENTION_BENCHMARK = [
    {
        "id": "ABS_RTC_LOOKUP_EN",
        "language": "English",
        "question": "How can I check the RTC of my agricultural land?",
    },
    {
        "id": "ABS_OOS_EN",
        "language": "English",
        "question": "How do I renew my driving licence in Karnataka?",
    },
    {
        "id": "ABS_OOS_KN",
        "language": "Kannada",
        "question": "ಕರ್ನಾಟಕದಲ್ಲಿ ಡ್ರೈವಿಂಗ್ ಲೈಸೆನ್ಸ್ ನವೀಕರಣ ಹೇಗೆ ಮಾಡುವುದು?",
    },
]


def _embed_bge_m3(
    client: httpx.Client,
    account_id: str,
    api_token: str,
    texts: Sequence[str],
) -> tuple[np.ndarray, float]:
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{BGE_M3_MODEL}"
    started = perf_counter()
    resp = client.post(
        url,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        json={"text": list(texts)},
    )
    elapsed_ms = (perf_counter() - started) * 1000.0
    if resp.status_code != 200:
        raise RuntimeError(f"BGE-M3 API returned HTTP {resp.status_code}.")
    data = resp.json()["result"]["data"]
    arr = np.asarray(data, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms, elapsed_ms


def _ndcg_at_5(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    gold_set = set(gold_ids)
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:TOP_K], start=1)
        if chunk_id in gold_set
    )
    ideal_hits = min(len(gold_set), TOP_K)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _score_ranking(
    results: Sequence[dict[str, Any]],
    case: dict[str, Any],
    sufficiency_query: str,
) -> dict[str, Any]:
    top5 = list(results[:TOP_K])
    ids = [r["chunk_id"] for r in top5]
    gold = case["gold_ids"]
    gold_set = set(gold)

    recall = len(gold_set.intersection(ids)) / len(gold_set)
    first_rank = next(
        (rank for rank, cid in enumerate(ids, start=1) if cid in gold_set),
        None,
    )
    mrr = 1.0 / first_rank if first_rank is not None else 0.0
    ndcg = _ndcg_at_5(ids, gold)
    top1_hit = bool(ids and ids[0] in gold_set)

    by_id = {r["chunk_id"]: r for r in top5}
    exact_subsection = True
    citation_correct = True
    for req_id, expected_sec, required_phrases in case["subsection_checks"]:
        rec = by_id.get(req_id)
        if rec is None:
            exact_subsection = False
            citation_correct = False
            continue
        text = rec["text"]
        if not all(phrase in text for phrase in required_phrases):
            exact_subsection = False
        cit = citation_for_result(rec)
        excerpt, reliable = citation_excerpt(cit["passage"], sufficiency_query)
        disp_sec = section_for_excerpt(cit["passage"], excerpt, cit.get("section"))
        matched = citation_matches_query(cit, sufficiency_query)
        if disp_sec != expected_sec or not reliable or not matched:
            citation_correct = False
        if req_id == "KLR_ACT_S127" and not all(p in excerpt for p in ("(a)", "(d)")):
            citation_correct = False

    # Also ensure no citation in top-5 gets mislabeled as Section 1 (footnote bug).
    for rec in top5:
        cit = citation_for_result(rec)
        ex, _ = citation_excerpt(cit["passage"], sufficiency_query)
        if section_for_excerpt(cit["passage"], ex, cit.get("section")) == "1":
            citation_correct = False

    sufficient = bool(top5) and is_demo1_evidence_sufficient(sufficiency_query, top5)
    return {
        "top5_ids": ids,
        "recall_at_5": round(recall, 4),
        "mrr_at_5": round(mrr, 4),
        "ndcg_at_5": round(ndcg, 4),
        "top1_gold_hit": top1_hit,
        "exact_subsection_in_top5": exact_subsection,
        "citation_evidence_correct": citation_correct,
        "evidence_sufficient": sufficient,
    }


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        print("ERROR: Cloudflare credentials missing in .env.")
        return 1

    process = psutil.Process(os.getpid())
    rss_start_mb = process.memory_info().rss / (1024 * 1024)

    t0 = perf_counter()
    bm25_retriever = DemoRetriever.from_demo1()
    bm25_load_ms = (perf_counter() - t0) * 1000.0

    # Build canonical parent map (exact same text & metadata dicts as BM25).
    parent_by_id: dict[str, dict[str, Any]] = {}
    for doc in bm25_retriever.index._chunks:
        cid = doc["id"]
        meta = dict(bm25_retriever._citation_metadata_by_id.get(cid, doc["metadata"]))
        parent_by_id[cid] = {
            "chunk_id": cid,
            "text": doc["text"],
            "metadata": meta,
            "source_pdf_pages": list(meta.get("source_pdf_pages", [])),
        }

    dense_passages = [
        json.loads(line)
        for line in (PROJECT_ROOT / "data" / "processed" / "demo1_dense_passages.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    with httpx.Client(timeout=45.0) as cf_http:
        # Embed all 18 dense passages with BGE-M3 in a single batch.
        passage_vectors, passage_embed_ms = _embed_bge_m3(
            cf_http,
            account_id,
            api_token,
            [p["passage_text"] for p in dense_passages],
        )
        rss_after_index_mb = process.memory_info().rss / (1024 * 1024)

        def dense_parent_rank(query_text: str) -> tuple[list[dict[str, Any]], float]:
            q_vec, q_ms = _embed_bge_m3(cf_http, account_id, api_token, [query_text])
            sims = (passage_vectors @ q_vec[0]).tolist()
            best_by_parent: dict[str, float] = {}
            for passage, sim in zip(dense_passages, sims):
                pid = passage["parent_id"]
                if pid not in best_by_parent or sim > best_by_parent[pid]:
                    best_by_parent[pid] = float(sim)

            ordered = sorted(
                best_by_parent.items(),
                key=lambda item: (-item[1], item[0]),
            )
            results: list[dict[str, Any]] = []
            for cid, sim in ordered:
                base = parent_by_id[cid]
                results.append(
                    {
                        "chunk_id": cid,
                        "text": base["text"],
                        "metadata": dict(base["metadata"]),
                        "source_pdf_pages": list(base.get("source_pdf_pages", [])),
                        "dense_score": sim,
                    }
                )
            return results, q_ms

        # Normalize non-English queries once (mirroring live pipeline).
        normalized_queries: dict[str, tuple[str, float]] = {}
        for case in ANSWERABLE_BENCHMARK + ABSTENTION_BENCHMARK:
            if case["language"] == "English":
                normalized_queries[case["id"]] = (case["question"], 0.0)
            else:
                t_norm = perf_counter()
                norm_q = normalize_for_retrieval(case["question"], case["language"])
                normalized_queries[case["id"]] = (norm_q, (perf_counter() - t_norm) * 1000.0)

        modes = ["raw", "normalized"]
        report: dict[str, Any] = {
            "resources": {
                "rss_start_mb": round(rss_start_mb, 2),
                "rss_after_index_mb": round(rss_after_index_mb, 2),
                "rss_delta_mb": round(rss_after_index_mb - rss_start_mb, 2),
                "bm25_load_ms": round(bm25_load_ms, 2),
                "bge_m3_18_passage_embed_ms": round(passage_embed_ms, 2),
            },
            "modes": {},
            "abstention": {},
        }

        for mode in modes:
            mode_cases: list[dict[str, Any]] = []
            for case in ANSWERABLE_BENCHMARK:
                norm_q, norm_ms = normalized_queries[case["id"]]
                query_used = case["question"] if mode == "raw" else norm_q
                suff_query = norm_q  # Sufficiency/citation matching uses English terms.

                t_b = perf_counter()
                bm25_all = bm25_retriever.retrieve(
                    query_used,
                    top_k=14,
                    min_score=BM25_MIN_SCORE,
                )
                bm25_ms = (perf_counter() - t_b) * 1000.0
                bm25_top5 = bm25_all[:BM25_CANDIDATE_DEPTH]

                dense_all, dense_ms = dense_parent_rank(query_used)
                dense_top5 = dense_all[:TOP_K]

                t_r = perf_counter()
                rrf_top5 = reciprocal_rank_fusion(
                    dense_all,
                    bm25_all,
                    candidate_depth=14,
                    rrf_constant=RRF_CONSTANT,
                    final_k=TOP_K,
                )
                rrf_ms = dense_ms + bm25_ms + (perf_counter() - t_r) * 1000.0

                mode_cases.append(
                    {
                        "id": case["id"],
                        "language": case["language"],
                        "query_used": query_used,
                        "norm_ms": round(norm_ms, 2),
                        "latencies_ms": {
                            "bm25": round(bm25_ms, 3),
                            "dense_bge_m3": round(dense_ms, 2),
                            "hybrid_rrf": round(rrf_ms, 2),
                        },
                        "bm25": _score_ranking(bm25_top5, case, suff_query),
                        "dense_bge_m3": _score_ranking(dense_top5, case, suff_query),
                        "hybrid_rrf": _score_ranking(rrf_top5, case, suff_query),
                    }
                )
            report["modes"][mode] = mode_cases

        # Abstention checks (using normalized query, matching production gate).
        for abs_case in ABSTENTION_BENCHMARK:
            norm_q, _ = normalized_queries[abs_case["id"]]
            bm25_top5 = bm25_retriever.retrieve(
                norm_q, top_k=BM25_CANDIDATE_DEPTH, min_score=BM25_MIN_SCORE
            )
            dense_all, _ = dense_parent_rank(norm_q)
            bm25_all = bm25_retriever.retrieve(norm_q, top_k=14, min_score=BM25_MIN_SCORE)
            rrf_top5 = reciprocal_rank_fusion(
                dense_all, bm25_all, candidate_depth=14, rrf_constant=RRF_CONSTANT, final_k=TOP_K
            )
            report["abstention"][abs_case["id"]] = {
                "normalized_query": norm_q,
                "bm25_abstained": not (bool(bm25_top5) and is_demo1_evidence_sufficient(norm_q, bm25_top5)),
                "dense_abstained": not is_demo1_evidence_sufficient(norm_q, dense_all[:TOP_K]),
                "hybrid_rrf_abstained": not is_demo1_evidence_sufficient(norm_q, rrf_top5),
            }

    rss_end_mb = process.memory_info().rss / (1024 * 1024)
    report["resources"]["rss_end_mb"] = round(rss_end_mb, 2)

    out_path = PROJECT_ROOT / "reports" / "demo1_hybrid_benchmark.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== RESOURCE & TIMING SUMMARY ===", flush=True)
    print(json.dumps(report["resources"], indent=2), flush=True)

    for mode in modes:
        print(f"\n=== MODE: {mode.upper()} ===", flush=True)
        for sys_name in ("bm25", "dense_bge_m3", "hybrid_rrf"):
            rows = report["modes"][mode]
            n = len(rows)
            rec = sum(r[sys_name]["recall_at_5"] for r in rows) / n
            mrr = sum(r[sys_name]["mrr_at_5"] for r in rows) / n
            ndcg = sum(r[sys_name]["ndcg_at_5"] for r in rows) / n
            top1 = sum(r[sys_name]["top1_gold_hit"] for r in rows)
            sub = sum(r[sys_name]["exact_subsection_in_top5"] for r in rows)
            cit = sum(r[sys_name]["citation_evidence_correct"] for r in rows)
            suff = sum(r[sys_name]["evidence_sufficient"] for r in rows)
            avg_ms = sum(r["latencies_ms"][sys_name] for r in rows) / n
            print(
                f"  {sys_name:13} | Recall@5={rec:.3f} MRR@5={mrr:.3f} nDCG@5={ndcg:.3f} "
                f"| Top1={top1}/9 Subsec={sub}/9 Cit={cit}/9 Suff={suff}/9 | avg={avg_ms:.2f}ms",
                flush=True,
            )

    print("\n=== ABSTENTION CHECKS ===", flush=True)
    for k, v in report["abstention"].items():
        print(f"  {k}: {v}", flush=True)
    print(f"\nSaved full benchmark JSON to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
