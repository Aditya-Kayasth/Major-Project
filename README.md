# Supreme Court Criminal Precedents RAG

**A measured, reproducible precedent-retrieval system for Indian criminal law, and a study of which components matter.**

A lawyer types a legal question or the facts of a matter. The system returns ranked Supreme Court of India judgments with:
- the exact passages that matched
- an answer that cites only those judgments
- a citation check on that answer

This is an academic research project (B.E. major project), not a product. It is **not legal advice**.

---

## 1. Problem

Junior lawyers spend hours finding precedents. A practising Mumbai lawyer confirmed that solving the whole problem needs a specialised search engine.

We solve a measurable part of it: **finding the right Supreme Court criminal judgment for a legal issue or a fact pattern, and answering only from it.**

Not claimed: replacing legal research, overruling/treatment tracking, or courts other than the Supreme Court.

## 2. Data

All Supreme Court of India **criminal** judgments (by case number) from **2018–2025**, taken from the AWS Open Data dataset "Indian Supreme Court Judgments" (CC-BY-4.0).

| | |
|---|---|
| Selected (case number contains CRIMINAL / CRL) | 1,891 |
| Indexed (English PDF available) | **1,889** |
| Parent sections / passages | 52,101 / 129,707 |

Selection rule, case types, the author-marker finding, exclusions and gaps: [docs/DATA_CARD.md](docs/DATA_CARD.md). Exploration: [docs/data_exploration.md](docs/data_exploration.md).

## 3. Architecture

```mermaid
flowchart LR
    subgraph Offline["Indexing (CPU, spawned extraction workers)"]
        A[AWS metadata parquet + English PDFs] --> B[Manifest: case no., Coram bench, citation, dates]
        B --> C[PDF text: NFKC, furniture removal, headnote / body split]
        C --> D[Parents 2000 chars, children 800 / 120 overlap, role tags]
        D --> E[(ChromaDB: bge-small vectors + metadata)]
        D --> F[(BM25 index)]
        D --> G[(SQLite per collection: parents + documents)]
    end
    subgraph Online["Answering a question"]
        Q[Question / facts] --> X[IPC/CrPC/IEA <-> BNS/BNSS/BSA concordance]
        X --> FL[Filters: year, bench size -> doc_ids]
        FL --> R1[Dense top 60]
        FL --> R2[BM25 top 60]
        R1 --> RRF[Reciprocal Rank Fusion]
        R2 --> RRF
        RRF --> CE[Cross-encoder rerank x bounded bench prior]
        CE --> J[One result per judgment, <= 2 passages]
        J --> L[Grounded answer: Precedent N only] --> CC[Citation check]
    end
    E -.-> R1
    F -.-> R2
    G -.-> J
```

| Component | Choice |
|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, CPU fp32; BGE query instruction on queries only) |
| Reranker | `BAAI/bge-reranker-base` (top 30 passages) |
| Authority prior | Constitution Bench > 3–4 judges > 2 judges > single judge, bounded to ±5% (`AUTHORITY_STRENGTH=0` disables it) |
| Low-confidence refusal | No LLM call if the best relevance is below `MIN_RELEVANCE` (calibrated in §4) |
| Answer LLM / judge | `openai/gpt-oss-120b` via Groq / Gemini (judge only); every call cached |

Nothing is trained or fine-tuned; all models are pretrained.

## 4. Evaluation

> **Run metadata:** evaluation artifacts were written under `/home/ajadhav/Pratik/workspace/benchmarks/{v2,v3a,v3b}/results.json` (commit `f18137f`, timestamp `2026-12-07`, collection `sc_criminal_cpu`: 1,889 judgments / 52,101 parents / 129,707 chunks).

**Benchmark v2** (`scripts/generate_benchmark_v2.py`, seed 42; `n = 150` in-scope queries, `out_of_scope` `n = 5`):
- **legal-issue queries:** 100, written from judgment body sections (never from headnotes)
- **fact-pattern queries:** 50
- **out-of-scope queries:** 5
- **human queries:** a template for 20

Queries are stratified by year, and a leakage filter rejects party names, case numbers, citations and dates.

The ground truth is the target judgment's `doc_id`, and ranking is at judgment level with k = 10. The tables report 95% bootstrap CIs (1,000 resamples).

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 [95% CI] | nDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| Dense | 0.3067 | 0.4533 | 0.5400 | 0.6067 | 0.3971 [0.3254, 0.4651] | 0.4471 | 48.9 | 59.1 |
| BM25 | 0.5200 | 0.6333 | 0.7133 | 0.7933 | 0.5971 [0.5218, 0.6667] | 0.6434 | 1278.0 | 3082.9 |
| Hybrid RRF | 0.4000 | 0.5533 | 0.6600 | 0.7667 | 0.5033 [0.4338, 0.5718] | 0.5660 | 1301.7 | 3101.8 |
| Full funnel | 0.4400 | 0.6533 | 0.6933 | 0.8133 | 0.5582 [0.4922, 0.6229] | 0.6191 | 2281.2 | 4630.7 |
| Full without authority prior | 0.4467 | 0.6533 | 0.7000 | 0.8067 | 0.5648 [0.4990, 0.6308] | 0.6228 | 2281.7 | 4621.2 |

- **By query type (`fact_pattern` n = 50 / `legal_issue` n = 100):**
  - **Dense:** `fact_pattern` (Hit@1 `0.28`, Hit@3 `0.44`, Hit@5 `0.50`, Hit@10 `0.60`, MRR@10 `0.3736`, nDCG@10 `0.4273`) | `legal_issue` (Hit@1 `0.32`, Hit@3 `0.46`, Hit@5 `0.56`, Hit@10 `0.61`, MRR@10 `0.4088`, nDCG@10 `0.4570`)
  - **BM25:** `fact_pattern` (Hit@1 `0.82`, Hit@3 `0.86`, Hit@5 `0.88`, Hit@10 `0.94`, MRR@10 `0.8531`, nDCG@10 `0.8733`) | `legal_issue` (Hit@1 `0.37`, Hit@3 `0.52`, Hit@5 `0.63`, Hit@10 `0.72`, MRR@10 `0.4691`, nDCG@10 `0.5285`)
  - **Hybrid RRF:** `fact_pattern` (Hit@1 `0.50`, Hit@3 `0.64`, Hit@5 `0.76`, Hit@10 `0.88`, MRR@10 `0.5977`, nDCG@10 `0.6644`) | `legal_issue` (Hit@1 `0.35`, Hit@3 `0.51`, Hit@5 `0.61`, Hit@10 `0.71`, MRR@10 `0.4561`, nDCG@10 `0.5169`)
  - **Full funnel:** `fact_pattern` (Hit@1 `0.50`, Hit@3 `0.68`, Hit@5 `0.70`, Hit@10 `0.88`, MRR@10 `0.6118`, nDCG@10 `0.6747`) | `legal_issue` (Hit@1 `0.41`, Hit@3 `0.64`, Hit@5 `0.69`, Hit@10 `0.78`, MRR@10 `0.5315`, nDCG@10 `0.5914`)
  - **Full without authority prior:** `fact_pattern` (Hit@1 `0.50`, Hit@3 `0.68`, Hit@5 `0.70`, Hit@10 `0.88`, MRR@10 `0.6118`, nDCG@10 `0.6747`) | `legal_issue` (Hit@1 `0.42`, Hit@3 `0.64`, Hit@5 `0.70`, Hit@10 `0.77`, MRR@10 `0.5413`, nDCG@10 `0.5968`)
- **Paired deltas (`MRR@10` / `Hit@5`, 95% bootstrap CI):**
  - `Full − Full without prior`: MRR@10 `-0.0066` `[-0.0190, 0.0050]`, Hit@5 `-0.0067` `[-0.0200, 0.0000]`
  - `Full − Hybrid RRF`: MRR@10 `+0.0549` `[-0.0032, 0.1176]`, Hit@5 `+0.0333` `[-0.0333, 0.1067]`
  - `Hybrid RRF − BM25`: MRR@10 `-0.0938` `[-0.1532, -0.0362]`, Hit@5 `-0.0533` `[-0.1200, 0.0133]`
  - `Hybrid RRF − Dense`: MRR@10 `+0.1062` `[0.0643, 0.1500]`, Hit@5 `+0.1200` `[0.0600, 0.1868]`
- **Refusal calibration** (`MIN_RELEVANCE = 0.02`; `out_of_scope` `n = 5`, `2 / 5` (`0.40`) refused at `0.02`; in-scope best relevance `p05 = 0.0699`, `median = 0.9586`; out-of-scope best relevance `[0.6881, 0.9465, 0.0088, 0.9424, 0.0166]`):
  - Threshold `0.02`: OOS refused `0.40`, in-scope refused `0.0067`, Hit@1 refused `0.0000`
  - Threshold `0.05`: OOS refused `0.40`, in-scope refused `0.0267`, Hit@1 refused `0.0152`
  - Threshold `0.10`: OOS refused `0.40`, in-scope refused `0.0733`, Hit@1 refused `0.0455`
  - Threshold `0.15`: OOS refused `0.40`, in-scope refused `0.0933`, Hit@1 refused `0.0606`
  - Threshold `0.20`: OOS refused `0.40`, in-scope refused `0.1200`, Hit@1 refused `0.0606`
  - Threshold `0.30`: OOS refused `0.40`, in-scope refused `0.1533`, Hit@1 refused `0.0909`
- **Answer quality** (Gemini judge `gemini-3.5-flash` on `n = 10` judged queries from `judge_rows.json`, 5 precedents each, `passages_shortened = false`; vs 15 mentioned in prompt template):
  - Mean scores (/10): Groundedness `8.30`, Ratio/Obiter distinction `7.90`, Statutory accuracy `9.20`, Reasoning `8.00`.

**Benchmark v3 (held-out citations)** checks retrieval against the Court's own citations:
- **Query:** the court-written issue of an **unseen 2026 judgment**, which is not in the index.
- **Relevant judgments:** the precedents that the 2026 Court itself cited, mapped to our corpus by SCR or neutral citation.
- **Scores are lower bounds:** the labels are incomplete, because relevant judgments the Court did not cite count as misses.
- Construction details are in [docs/data_exploration.md](docs/data_exploration.md).

**Benchmark v3a** (`results/v3a/results.json`, held-out 2026, `n = 13`):

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 [95% CI] | nDCG@10 | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 0.3077 | 0.3077 | 0.3077 | 0.5385 | 0.3443 [0.1136, 0.5769] | 0.2384 | 0.2885 | 49.1 | 62.9 |
| BM25 | 0.2308 | 0.3077 | 0.3846 | 0.5385 | 0.3084 [0.1154, 0.5356] | 0.2501 | 0.3590 | 1646.9 | 2929.6 |
| Hybrid RRF | 0.1538 | 0.3077 | 0.3077 | 0.4615 | 0.2385 [0.0641, 0.4488] | 0.1991 | 0.3205 | 1641.9 | 2858.9 |
| Full funnel | 0.1538 | 0.3077 | 0.3077 | 0.4615 | 0.2564 [0.0769, 0.4744] | 0.2180 | 0.3205 | 3122.5 | 4430.2 |
| Full without authority prior | 0.2308 | 0.3077 | 0.3077 | 0.4615 | 0.2949 [0.1026, 0.5256] | 0.2354 | 0.3205 | 3185.2 | 4559.2 |

**Benchmark v3b** (`results/v3b/results.json`, in-corpus 2023–2025, `--exclude-self`, `n = 150`):

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 [95% CI] | nDCG@10 | Recall@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 0.1000 | 0.1733 | 0.2600 | 0.3533 | 0.1671 [0.1216, 0.2208] | 0.1690 | 0.2671 | 52.0 | 69.9 |
| BM25 | 0.0800 | 0.2067 | 0.3067 | 0.3867 | 0.1675 [0.1251, 0.2148] | 0.1828 | 0.2999 | 1499.8 | 10346.8 |
| Hybrid RRF | 0.1067 | 0.2000 | 0.2933 | 0.4267 | 0.1874 [0.1423, 0.2416] | 0.1977 | 0.3171 | 1462.0 | 10423.8 |
| Full funnel | 0.1133 | 0.2067 | 0.2667 | 0.4067 | 0.1844 [0.1349, 0.2451] | 0.1945 | 0.3206 | 2615.4 | 12098.4 |
| Full without authority prior | 0.1133 | 0.2133 | 0.2667 | 0.4067 | 0.1861 [0.1370, 0.2470] | 0.1959 | 0.3206 | 2658.2 | 12745.1 |

The web UI has an **Evaluation** page that draws these charts in the browser from the same `results.json`.

## 5. Demo

1. **Warm the cache:** run `python scripts/run_demo_queries.py`, which answers the five demo queries in [data/demo_queries.json](data/demo_queries.json). Each query is checked against the full index before it is marked `"verified": true`.
2. **Start the web UI:** `nohup python server.py --port 8000 > ~/Pratik/workspace/logs/server.log 2>&1 &`. Never run it at the same time as indexing.
3. **Open it** through the port-forward or tunnel command given in the run instructions.

In the UI each judgment appears as one card. It shows:
- **chips:** citation, date, bench, author, disposal, statutes
- up to two passages, each with its role
- year and bench filters
- a stage-timing line
- the **LOW CONFIDENCE** and citation-check badges

## 6. Running it (server)

```bash
python scripts/download_aws_sc.py --years 2018-2025 --criminal-only --workers 8    # PDFs + manifest
python index_corpus.py --collection sc_criminal_cpu                                 # resumable index
python scripts/generate_benchmark_v2.py --collection sc_criminal_cpu                # benchmark v2 queries
python scripts/evaluate_v2.py --collection sc_criminal_cpu                          # results.json/.md
python -m unittest discover tests                                                   # unit tests
```

## 7. Limitations

- **Small models:** CPU only (no GPU was available), so only small embedding and reranker models are used.
- **Synthetic queries:** they share vocabulary with their source passages, which favours BM25. The human query set is small.
- **Heuristic tags:** role tags are heuristic (about 47% of passages are Unclassified). Statute extraction is regex-based.
- **No overruling detection.**
- **Narrow scope:** Supreme Court criminal judgments 2018–2025 only, English only.
- **Answers:** the answer LLM and the judge LLM come from different providers, but both are automated judgments. Always verify citations on the official source.

## 8. Future work

- **Temporal RAG:** Model statutory effective dates (e.g., pre- vs. post-2024 IPC/CrPC/IEA ↔ BNS/BNSS/BSA transitions and amendments) and precedent chronology (affirming, distinguishing, and overruling over time) so retrieval is point-in-time accurate and avoids citing superseded law.
- **Graph RAG (citation & statute graphs):** Construct a knowledge graph connecting judgments, cited precedents, statutory sections, and treatment edges to support multi-hop citation traversal and improve retrieval precision and recall.
- **Built for junior lawyers:** Combine temporal/graph retrieval signals, learned role classification, and calibrated refusal to deliver reliable, everyday legal research workflows tailored for junior lawyers.
- **Pan-India, all-domain legal coverage:** Scale training/adaptation and indexing beyond 2018–2025 Supreme Court criminal cases to cover civil, constitutional, commercial, property, family, and criminal law across the **Supreme Court, High Courts, and District Courts**.
- **Structured indexing, lawyer search engine & API / MCP integration:** Design a unified, court- and statute-aware indexing pipeline for Indian law (hybrid vector + lexical + graph storage, e.g., Qdrant + SQLite/graph) exposed both as a dedicated **search engine for lawyers** and as streamlined **REST APIs and MCP (Model Context Protocol) servers** for AI assistant integration.
- **Lawyer-validated benchmark:** Build a human-written, lawyer-validated evaluation set with graded relevance across court tiers and legal domains.
