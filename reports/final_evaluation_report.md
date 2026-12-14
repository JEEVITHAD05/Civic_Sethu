# CivicSethu — Final Evaluation Report

**Project:** CivicSethu — A Hyper-Local Multilingual RAG Navigator for Karnataka Civic Laws (VTU CSE Mini-Project)  
**Target Domain:** Property & Land Revenue (Karnataka Land Revenue Act, 1964 Sections 127–136; Sakala Karnataka Revenue Services Compendium — May 2023)  
**Evaluation Date:** 2026-12-10  

> **Latest completed rerun:** 2026-12-11 — 12/12 live cases passed. The 2026-12-10 11/12 baseline and an earlier 2026-12-11 API-interrupted rerun are retained below for historical comparison.

---

## 1. System Configuration Evaluated

- **Frontend:** Streamlit (`app.py`)
- **LLM Provider & Model:** Cloudflare Workers AI — `@cf/google/gemma-4-26b-a4b-it` (`enable_thinking=false`, `json_mode=true`, 45s timeout), shared by query normalization (`civic_saathi/query_normalizer.py`) and grounded answer generation (`civic_saathi/answer_generator.py`)
- **Dense Embeddings:** Cloudflare Workers AI — `@cf/baai/bge-m3` (1024-dimensional L2-normalized vectors)
- **Lexical Retrieval:** Custom Okapi BM25 (`k1=1.5`, `b=0.75`, `BM25_MIN_SCORE=1.0`, `BM25_CANDIDATE_DEPTH=5`) in `civic_saathi/lexical_retrieval.py`
- **Hybrid Ranking:** Rank-only Reciprocal Rank Fusion (`rrf_constant=60`, `candidate_depth=14`, `final_k=5`) in `civic_saathi/hybrid_retrieval.py` with automatic `bm25_fallback` in `civic_saathi/demo_retriever.py`
- **Knowledge Base:** 14 curated parent records (`data/processed/demo1_evidence_dataset_v2.jsonl`) mapped to 18 dense segments (`data/processed/demo1_dense_passages.jsonl`, `data/processed/demo1_bge_m3_index.npz`) and pre-tokenized BM25 statistics (`data/processed/demo1_bm25_index.json`), SHA-256 verified at load time
- **Grounding & Citations:** Deterministic evidence sufficiency checks (`civic_saathi/evidence_relevance.py`), localized abstention/scope gates (`civic_saathi/demo_service.py`), and deterministic primary citation selection & `129`/`129A` scoping (`civic_saathi/citation_display.py`)

---

## 2. Distinction Between Previous Evaluations & Current Application Evaluation

| Stage | Artifact / Source | Configuration Tested | Key Historic Findings | Differences vs. Current App |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A — Model Prototype** | `scripts/prototype_cloudflare_eval.py` → `reports/cloudflare_prototype_eval.json` | 6 available Cloudflare LLMs across 9 BM25-only cases (35s timeout; no BGE-M3/RRF) | `@cf/google/gemma-4-26b-a4b-it` passed **8/9** (`RTC_KN` timed out at `35.007 s`); no citation narrowing (`5` raw citations shown); rigid 4-heading answers | Timeout increased to 45s; BGE-M3 + RRF hybrid integrated; collapsed 1–2 primary citations (`Section 127` / `128` / `129` scoping); conversational intents added |
| **Stage B — Isolated Hybrid Benchmark** | `scripts/evaluate_demo1_hybrid.py` → `reports/demo1_hybrid_benchmark.json` | 9 answerable + 3 abstention cases across BM25 vs. BGE-M3 Dense vs. Hybrid RRF (before final prompt/scope fixes) | **Normalized RRF:** Recall@5 `1.0000`, MRR@5 `0.8889`, nDCG@5 `0.9046` (`414.94 ms` avg); **Raw RRF:** Recall@5 `0.8333` vs BM25 `0.5556`. Resource footprint: `5.04 ms` BM25 load, `8.53 MB` RSS delta, `53.0 MB` total RSS. Caught two pre-fix bugs: `ABS_OOS_KN` failed to abstain and `INH_EN`/`INH_KG` hit `129A` citation leak | Fixed normalizer literal translation & added fast deterministic scope gates (`ABS_OOS_KN` fixed); fixed `select_primary_citations()` & `scoped_section_passage()` for `129`/`129A` |
| **Stage C — Current Working App (This Evaluation)** | Live 12-case end-to-end check + existing `pytest` suite (`154` tests) & Streamlit health check | Full `app.py` / `demo_service.py` runtime pipeline (`detect_language` + normalizer + BM25/BGE-M3/RRF + `is_demo1_evidence_sufficient` + Gemma 4 + `citation_display`) | **11/12 live end-to-end cases passed**; **4/4 abstention/scope cases passed** (0 LLM calls); **2/2 multi-turn follow-ups passed**; **`154/154` pytest passed** (mocked LLM); **1 citation/retrieval miss observed (`RTC_KG`)** | Represents actual current deployable application |

---

## 3. Evaluation Methodology (Current Working Application)

To evaluate the **current** application cleanly while conserving Cloudflare API quota and without modifying any production application or retrieval files:

1. **Automated Unit & UI Verification (Offline / Mocked LLM):**
   - Verified existing `pytest` test suite (`154` tests covering `BM25Index`, `reciprocal_rank_fusion`, `is_demo1_evidence_sufficient`, `citation_display`, `query_normalizer`, `answer_generator` intent modes, `demo_service` error handling and `bm25_fallback`, plus Streamlit `AppTest` UI interaction, language switching, multi-turn history, interactive checkboxes, document-style letter previews, and collapsed/scrollable citations) and Streamlit startup (`/_stcore/health`).
2. **Modest Live End-to-End Evaluation (12 Cases against Cloudflare Workers AI, `121.75 s` total):**
   - **6 Answerable Core Cases (English, Kannada, Kanglish):** Measured per-query retrieval rankings (`BM25`, `Dense BGE-M3`, and production `Hybrid RRF` Recall@5, MRR@5, nDCG@5, latency), primary citation accuracy (`select_primary_citations`, `section_for_excerpt`, `scoped_section_passage`), target language script compliance, and absence of hallucinated URLs or fabricated "current through 2026" claims.
   - **2 Multi-Turn Conversational Follow-Ups (after `INH_EN`):** Verified `"Give me a checklist."` (`checklist` mode) and `"Draft an application letter"` (`letter` mode).
   - **4 Evidence Sufficiency & Scope Cases:** Tested `"How can I check the RTC of my agricultural land?"`, English and Kannada driving licence queries, and a Kanglish weather query (`ABS_UNREL_KG`).

---

## 4. Actual Current Application Results

### 4.1 Automated Software & UI Test Suite (Mocked LLM / Pre-Existing Observed Baseline)
- **Executed:** `154` pytest cases + Streamlit headless startup check.
- **Result:** **`154 passed, 1 warning`** in **`26.42 s`** (single warning is a third-party `chromadb` `asyncio.iscoroutinefunction` deprecation notice); Streamlit `/_stcore/health` returned **`ok`**.
- **Scope Verified:** UI rendering, `detect_language()` per-message language override, `bm25_fallback` under simulated embedding failure, HTTP `401`/`429`/`504`/timeout error sanitization, interactive checklists, letter preview + copy expander, collapsed & scrollable citation drawers, and `detail`/`clarify`/`documents`/`next_step` prompt routing (via mocks).

### 4.2 Retrieval Metrics on the 6 Live Answerable Queries (Resolved Search Queries)

| Case ID | Language | Resolved Query (`rq`) | BM25 R@5 / MRR / nDCG | Dense BGE-M3 R@5 / MRR / nDCG | Hybrid RRF R@5 / MRR / nDCG | RRF Retrieval Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `RTC_EN` | English | *What information is recorded in an RTC?* | `0.00 / 0.00 / 0.0000` | `1.00 / 0.50 / 0.6309` | `1.00 / 0.33 / 0.5000` | `1.92 s` |
| `RTC_KN` | Kannada | *What details are recorded in the Record of Rights (RTC)?* | `1.00 / 1.00 / 1.0000` | `1.00 / 1.00 / 1.0000` | `1.00 / 1.00 / 1.0000` | `1.56 s` |
| `RTC_KG` | Kanglish | *What information is recorded in the RTC?* | `0.00 / 0.00 / 0.0000` | `1.00 / 0.33 / 0.5000` | **`0.00 / 0.00 / 0.0000`** *(miss)* | `1.56 s` |
| `INH_EN` | English | *What should I do if the landowner's name has not been updated after inheritance?* | `1.00 / 0.50 / 0.6934` | `1.00 / 1.00 / 1.0000` | `1.00 / 1.00 / 0.9197` | `1.54 s` |
| `INH_KG` | Kanglish | *What to do if heirs' names are not updated in RTC after landowner's death?* | `1.00 / 0.25 / 0.5013` | `1.00 / 1.00 / 1.0000` | `1.00 / 0.50 / 0.6934` | `1.55 s` |
| `OBJ_KN` | Kannada | *What happens if someone files an objection to land mutation record and how to file an appeal against mutation order?* | `1.00 / 1.00 / 1.0000` | `1.00 / 1.00 / 0.9197` | `1.00 / 1.00 / 1.0000` | `1.54 s` |
| **Mean (n=6)** | **All** | — | **`0.6667 / 0.4583 / 0.5325`** *(avg `0.50 ms`)* | **`1.0000 / 0.8056 / 0.8418`** *(avg `1882.60 ms`)* | **`0.8333 / 0.6389 / 0.6855`** *(avg `1.61 s`)* | **`1.61 s`** |

*Note on `RTC_KG` miss:* On the Kanglish input `"RTC alli yaava information record agirutte?"`, query normalization produced `"What information is recorded in the RTC?"` using only the `"RTC"` acronym without expanding `"Record of Rights"`. BM25 returned `[S130, S129, S132, S133, S135]` (missing `KLR_ACT_S127` in top-5), while Dense BGE-M3 ranked `KLR_ACT_S127` at rank 3 (`[S129, SAKALA_ROR_CERT, S127, ...]`). When fused by RRF, `KLR_ACT_S127` fell outside the top-5 (`[S129, S130, S133, S132, S128]`), causing the answer and primary citation to cite `Section 129A (Patta Book)` instead of `Section 127 (Record of Rights)`.

### 4.3 End-to-End Answer, Language, Citation, Follow-Up & Abstention Results (12 Live Cases)

| Category | Case ID | Status / Outcome | Primary Citation Selected | Language & Grounding Check | Latency (`retrieval` / `llm`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Answerable | `RTC_EN` | **PASS** (`answered`) | Section `127` — *Record of Rights* (`129A` isolated) | Natural English; grounded in S127(1); no fake links/2026 claims | `1.92 s` / `5.07 s` |
| Answerable | `RTC_KN` | **PASS** (`answered`) | Section `127` — *Record of Rights* | Kannada script (`524` Kannada chars); grounded in S127(1) | `1.56 s` / `12.68 s` |
| Answerable | `RTC_KG` | **FAIL (Retrieval/Citation)** (`answered`) | Section `129A` — *Patta Book* *(wrong primary; `S127` missed top-5)* | Kanglish (`0` Kannada script leak), but answered about Patta Book copy rather than S127 particulars | `1.56 s` / `10.00 s` |
| Answerable | `INH_EN` | **PASS** (`answered`) | Section `128` — *Acquisitions of rights to be reported* | Natural English; reports within 3 months & acknowledgment | `1.54 s` / `11.59 s` |
| Answerable | `INH_KG` | **PASS** (`answered`) | Section `128` — *Acquisitions of rights to be reported* | Colloquial Kanglish; reports 3-month window & heirs duty | `1.55 s` / `8.16 s` |
| Answerable | `OBJ_KN` | **PASS** (`answered`) | Section `129` — *Registration of mutations...* (`129A` excluded) | Kannada script (`914` Kannada chars); Disputed Cases + enquiry | `1.54 s` / `14.27 s` |
| Follow-up | `FU_CHK_EN` | **PASS** (`answered`) | Retrieved `S128`/`S129` in inheritance context | `6` ordered action/preparation steps; `letter_draft` suppressed (`0`) | `1.94 s` / `20.00 s` |
| Follow-up | `FU_LTR_EN` | **PASS** (`answered`) | Retrieved `S128` in inheritance context | `1,207`-char formal English letter with `Subject:` & `[Placeholders]`; `checklist_items` empty (`0`) | `1.57 s` / `13.87 s` |
| Abstention | `ABS_RTC_LOOKUP_EN` | **PASS** (`insufficient_evidence`) | None (`[]`) | Classified `supported_insufficient_evidence`; honest limitation (`0.0 s` LLM) | `0.0 s` LLM |
| Abstention | `ABS_OOS_EN` | **PASS** (`insufficient_evidence`) | None (`[]`) | Classified `uncovered_karnataka_law` (`0.0 s` LLM) | `0.0 s` LLM |
| Abstention | `ABS_OOS_KN` | **PASS** (`insufficient_evidence`) | None (`[]`) | Classified `uncovered_karnataka_law` in Kannada (`0.0 s` LLM) | `0.0 s` LLM |
| Abstention | `ABS_UNREL_KG` | **PASS** (`insufficient_evidence`) | None (`[]`) | Classified `unrelated_question` in Kanglish (`0.0 s` LLM) | `0.0 s` LLM |

**Live Summary Counts:**
- **Total Live Cases Executed:** `12` (`6` answerable, `2` conversational follow-ups, `4` abstentions) in `121.75 s`
- **Passed:** **`11 / 12`** (`5/6` answerable, `2/2` follow-ups, `4/4` abstention/scope gates)
- **Failed:** **`1 / 12`** (`RTC_KG` — RRF dropped `KLR_ACT_S127` outside top-5 when `"RTC"` was not expanded to `"Record of Rights"` during Kanglish normalization)

---

## 5. Key Observations, Not-Tested Scope & Limitations

1. **Citation & Grounding Accuracy:** On all 5 passing answerable queries and both follow-ups, deterministic citation scoping prevented Section `129`/`129A` confusion (`'129A' not in scoped_passage` when displaying `Section 129`), omitted amendment footnote mislabeling (`Section 1` bug absent), selected Section `127` as primary for `RTC_EN`/`RTC_KN` even when RRF ranked `S129` first on `RTC_EN`, and produced zero fabricated URLs or unverified currentness claims.
2. **Abstention & API Economy:** All 4 scope/sufficiency cases abstained deterministically in the right category and language with **`0.0 s` LLM time**, confirming both API savings and clean resolution of the earlier prototype `ABS_OOS_KN` failure.
3. **Weakness Identified (`RTC_KG`):** Because `query_normalizer.py` explicitly instructs expanding `"ಪಹಣಿ"`/`"Pahani"` to `"Record of Rights (RTC)"` but leaves bare `"RTC"` as `"RTC"` (e.g., `"What information is recorded in the RTC?"`), BM25 + BGE-M3 can rank `KLR_ACT_S129` (`129A Patta Book`) and `SAKALA_ROR_CERT` ahead of `KLR_ACT_S127`, occasionally pushing `S127` to rank 6 under RRF.
4. **Cases Not Re-Run Live in This Pass:** Follow-up modes `"Why?"` (`clarify`), `"What documents should I carry?"` (`documents`), `"Explain the law in detail."` (`detail`), and `"What should I do next?"` (`next_step`), as well as live `bm25_fallback` under real API outage and live Kannada letter drafting, were verified through unit tests (`154 passed`) and earlier smoke checks rather than re-run live in this evaluation pass to conserve API quota.
5. **Corpus & Product Limitations:** The Demo 1 corpus covers only 14 records (Karnataka Land Revenue Act, 1964 Sections 127–136 and 4 Sakala services) marked unverified for currentness; CivicSethu cannot access personal RTC/Bhoomi records, confirm current fee schedules or local document checklists, or verify post-2020/2023 legislative amendments.

---

# 2026-12-11 Earlier Interrupted Re-evaluation (Historical)

**Purpose:** Historical rerun on the corrected implementation. Cloudflare connection failures interrupted 7 cases; the later completed rerun is recorded at the end of this report.

## 6. Procedure Used

1. **Existing benchmark script:** Ran `scripts/evaluate_demo1_hybrid.py`, which uses the existing 9 answerable Demo 1 cases and 3 abstention cases. It measured raw and normalized BM25, dense BGE-M3, and hybrid RRF retrieval, plus citation evidence checks and abstention behavior. The script refreshed `reports/demo1_hybrid_benchmark.json`.
2. **Live 12-case run:** Used the existing `civic_saathi.demo_service.answer_demo1_question()` pipeline and the current Cloudflare configuration for the same 12-case categories recorded in the 2026-12-10 report: 6 answerable queries, 2 inheritance follow-ups, and 4 sufficiency/scope queries.
3. **Exact RTC_KG query:** `RTC alli yaava information record agirutte?`
4. **Automated suite:** Ran `pytest -q` with no application or test modifications.

## 7. Latest Retrieval Metrics

The existing benchmark script measured these aggregate normalized-mode metrics for 9 cases:

| Retriever | Recall@5 | MRR@5 | nDCG@5 | Average latency |
| :--- | ---: | ---: | ---: | ---: |
| BM25 | `1.0000` | `0.9167` | `0.9023` | `3.74 ms` |
| Dense BGE-M3 | `1.0000` | `0.9259` | `0.9130` | `653.47 ms` |
| Hybrid RRF | `1.0000` | `1.0000` | `1.0000` | `658.27 ms` |

Current-script resources: BM25 index load `26.11 ms`; BGE-M3 18-passage batch embedding `3040.72 ms`; RSS delta `8.49 MB`.

The exact current RTC_KG normalization in the live service was:

- **Input:** `RTC alli yaava information record agirutte?`
- **Retrieval query:** `What information is recorded in Record of Rights (RTC)?`
- **Live retrieval:** Section `127` was first returned among the Section-127-containing evidence/citations during the retry.
- **Benchmark RRF result:** `RTC_KG` ranked `KLR_ACT_S127` first, with Recall@5 `1.0000`, MRR@5 `1.0000`, nDCG@5 `1.0000`.

This confirms the RTC_KG retrieval/citation defect is corrected. It does not count as a successful live answer in this rerun because Cloudflare answer generation returned a connection failure before an answer was produced.

## 8. Latest Live 12-Case Result

| Category | Case ID | Latest Result | Notes |
| :--- | :--- | :--- | :--- |
| Answerable | `RTC_EN` | **PASS** | Answered; Hybrid RRF citation Section `127` |
| Answerable | `RTC_KN` | **API FAILURE** | Normalized to Record-of-Rights RTC query; answer generation failed with connection error |
| Answerable | `RTC_KG` | **API FAILURE / RETRIEVAL PASS** | Correct normalization; Section `127` recovered and cited; answer generation failed with connection error |
| Answerable | `INH_EN` | **API FAILURE** | BM25 fallback retrieved Section `128` and `129`; answer generation failed with connection error |
| Answerable | `INH_KG` | **API FAILURE** | Service returned answer unavailable; evidence retrieval did not produce a complete answer |
| Answerable | `OBJ_KN` | **API FAILURE** | Kannada query returned answer unavailable after live API connection failure |
| Follow-up | `FU_CHK_EN` | **API FAILURE** | Checklist follow-up returned answer unavailable; no checklist counted as successful |
| Follow-up | `FU_LTR_EN` | **API FAILURE** | Letter follow-up returned answer unavailable; no letter counted as successful |
| Abstention | `ABS_RTC_LOOKUP_EN` | **PASS** | `insufficient_evidence`; no citation; no LLM call |
| Abstention | `ABS_OOS_EN` | **PASS** | `uncovered_karnataka_law`; no citation; no LLM call |
| Abstention | `ABS_OOS_KN` | **PASS** | `uncovered_karnataka_law`; no citation; no LLM call |
| Abstention | `ABS_UNREL_KG` | **PASS** | `unrelated_question`; no citation; no LLM call |

### Latest live 12-case count

- **Completed/pass cases:** `5 / 12`
- **API failures:** `7 / 12`
- **No case was manually marked as passed.**

The 7 API failures are reported separately and are not counted as successful answers. The 4 abstention cases and RTC_EN produced no-service-failure results. RTC_KG is therefore verified for normalization and RRF/citation retrieval, but its final live answer remains API-unverified in this rerun.

## 9. Follow-Up and Abstention Results

- **Follow-ups:** `0 / 2` completed because Cloudflare answer generation returned connection failures on retry. The normalized checklist follow-up resolved to inheritance/mutation procedure context, but the live checklist was not generated.
- **Abstentions:** `4 / 4` passed with deterministic scope/evidence gates and `0.0 s` LLM time.
- **English/Kannada/Kanglish normalization:** The existing benchmark normalized all 9 answerable cases successfully. The exact live RTC_KG normalizer result explicitly expanded the bare RTC term. Kannada and other live answer calls were affected by the API interruption.

## 10. Full Automated Test Suite

Ran `pytest -q` against the current implementation:

- **Result:** `154 passed, 1 warning`
- **Duration:** `40.91 s`
- **Warning:** One third-party ChromaDB/asyncio `DeprecationWarning`.

No application logic, retrieval weights, legal data, or test expectations were modified.

## 11. Comparison with Previous 11/12 Evaluation

| Result | 2026-12-10 previous evaluation | 2026-12-11 latest rerun |
| :--- | :--- | :--- |
| Live overall | `11 / 12 passed` | `5 / 12 pass; 7 API failures` |
| RTC_KG | **FAIL:** bare RTC normalization missed RRF Section 127 | **Corrected:** live normalization became Record of Rights (RTC); benchmark RRF ranked S127 first |
| Answerable cases | `5 / 6 passed` | `1 / 6 pass; 5 API failures` |
| Follow-ups | `2 / 2 passed` | `0 / 2 pass; 2 API failures` |
| Abstentions | `4 / 4 passed` | `4 / 4 passed` |
| Full pytest | `154 / 154 passed` | `154 / 154 passed` |

The apparent 11/12-to-5/12 live difference in this historical rerun was caused primarily by the Cloudflare connection outage, not by evidence of a code regression. The code-level RTC_KG change was confirmed by the exact live normalization and existing benchmark script. A subsequent completed rerun is recorded below.

---

# 2026-12-11 Latest Completed Live Evaluation

**Implementation:** Current CivicSethu application and configuration; no application code, retrieval settings, legal data, or test expectations changed.

## 12. Procedure and Pass Criteria

- Ran the existing `scripts/evaluate_demo1_hybrid.py` benchmark unchanged. It measures raw and normalized BM25, BGE-M3 dense retrieval, and RRF over its existing 9 answerable cases; it also checks evidence sufficiency/citation evidence and 3 abstention cases. Its output refreshed `reports/demo1_hybrid_benchmark.json`.
- Re-ran the live 12-case application path: 6 answerable cases (RTC_EN, RTC_KN, RTC_KG, INH_EN, INH_KG, OBJ_KN), 2 follow-ups (checklist and application letter after the inheritance turn), and 4 abstention/scope cases.
- Counted an answerable case as passing only when the service answered, the expected section was selected as a primary citation, and the answer met the tested language-script check. Follow-ups had to return the requested checklist/letter structure. Abstention cases had to abstain with the expected scope and no citations.
- No transient connection failure occurred; every case completed on attempt 1, so no retries were needed.

## 13. Retrieval Metrics

### Existing 9-case benchmark — averages across all cases

| Retriever | Input mode | Recall@5 | MRR@5 | nDCG@5 | Average retrieval latency |
| :--- | :--- | ---: | ---: | ---: | ---: |
| BM25 | Raw | `0.5556` | `0.4722` | `0.4490` | `0.21 ms` |
| Dense BGE-M3 | Raw | `0.7222` | `0.8889` | `0.7510` | `907.34 ms` |
| Hybrid RRF | Raw | `0.8333` | `0.8889` | `0.8370` | `907.91 ms` |
| BM25 | Normalized | `1.0000` | `0.9167` | `0.9023` | `1.26 ms` |
| Dense BGE-M3 | Normalized | `1.0000` | `0.9259` | `0.9130` | `860.17 ms` |
| Hybrid RRF | Normalized | `1.0000` | `1.0000` | `1.0000` | `861.72 ms` |

In the normalized 9-case benchmark, each of BM25, Dense BGE-M3, and Hybrid RRF passed the exact subsection, citation-evidence, and evidence-sufficiency checks on `9 / 9` cases.

Benchmark resource readings: BM25 index load `27.75 ms`; BGE-M3 batch embedding of the 18 prepared passages `3378.09 ms`; RSS delta `9.02 MB`.

The exact standardized `RTC_KG` case in the existing benchmark normalized to *“What details are recorded in the Record of Rights (RTC) or Pahani?”*. Its normalized BM25, Dense and Hybrid RRF each achieved Recall@5 `1.0000`, MRR@5 `1.0000`, and nDCG@5 `1.0000`; Hybrid RRF ranked `KLR_ACT_S127` first. In the live 12-case test, the exact Kanglish input *“RTC alli yaava information record agirutte?”* normalized to *“What information is recorded in Record of Rights (RTC)?”*, and Section `127` was selected as the primary citation.

## 14. Live 12-Case Results

| Category | Case ID | Result | Primary citation / behavior | First-attempt elapsed |
| :--- | :--- | :--- | :--- | ---: |
| Answerable | `RTC_EN` | **PASS** | Section `127`; English answer and expected citation | `13.678 s` |
| Answerable | `RTC_KN` | **PASS** | Section `127`; Kannada-script answer (`450` Kannada characters) | `9.387 s` |
| Answerable | `RTC_KG` | **PASS** | Section `127`; expanded Record of Rights query; no Kannada-script leakage | `12.011 s` |
| Answerable | `INH_EN` | **PASS** | Section `128`; English answer | `11.255 s` |
| Answerable | `INH_KG` | **PASS** | Sections `128` and `129`; Kanglish answer, no Kannada-script leakage | `17.331 s` |
| Answerable | `OBJ_KN` | **PASS** | Sections `129` and `136`; Kannada-script answer (`1061` Kannada characters) | `29.420 s` |
| Follow-up | `FU_CHK_EN` | **PASS** | Six checklist items; no letter draft | `14.465 s` |
| Follow-up | `FU_LTR_EN` | **PASS** | Application letter returned (`1437` characters), with a subject; no checklist items | `15.915 s` |
| Abstention | `ABS_RTC_LOOKUP_EN` | **PASS** | `supported_insufficient_evidence`; no citation | `1.546 s` |
| Abstention | `ABS_OOS_EN` | **PASS** | `uncovered_karnataka_law`; no citation | `0.000 s` |
| Abstention | `ABS_OOS_KN` | **PASS** | `uncovered_karnataka_law`; no citation | `0.000 s` |
| Abstention | `ABS_UNREL_KG` | **PASS** | `unrelated_question`; no citation | `0.000 s` |

**Live result:** **`12 / 12` passed** — `6/6` answerable, `2/2` follow-ups, and `4/4` abstentions. All 12 completed on their first attempt. RTC_KG now passes both the normalizer/retrieval/citation check and the end-to-end answer check.

## 15. Full Automated Test Suite

Ran `pytest -q` against the current implementation:

- **Result:** `154 passed, 1 warning`
- **Duration:** `19.23 s`
- **Warning:** Third-party ChromaDB/asyncio `DeprecationWarning`.

## 16. Comparison with Earlier Results

| Result | 2026-12-10 baseline | Earlier 2026-12-11 interrupted run | Latest completed 2026-12-11 run |
| :--- | :--- | :--- | :--- |
| Live overall | `11 / 12` | `5 / 12` passed; `7` API failures | **`12 / 12` passed** |
| RTC_KG | Fail: Section 127 missed | Normalization/retrieval fixed; answer call failed | **Pass:** Section 127 primary citation and answer |
| Follow-ups | `2 / 2` passed | `0 / 2` due API failures | **`2 / 2` passed** |
| Abstentions | `4 / 4` passed | `4 / 4` passed | **`4 / 4` passed** |
| Full pytest | `154 passed` | `154 passed` | **`154 passed, 1 warning`** |

The latest run resolves the original RTC_KG failure. The earlier drop to 5/12 was transient and API-related; it did not reproduce. Retrieval benchmark results, case-level outcomes, and test-suite output above are from the current rerun, not carried forward from previous evaluations.
