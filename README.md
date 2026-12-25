# Supreme Court Criminal Precedents RAG

**A measured, reproducible precedent-retrieval system for Indian criminal law, and a study of which components matter.**

A lawyer types a legal question or the facts of a matter. The system returns ranked Supreme Court of India judgments with:

- the exact passages that matched
- an answer that cites only those judgments
- a citation check on that answer

This is an academic research project (B.E. major project), not a product. It is **not legal advice**.

> **New to Legal AI or IR metrics?** Read the [Plain-English Project & Evaluation Guide](docs/PLAIN_ENGLISH_GUIDE.md) for a jargon-free walkthrough with real examples of every test.

---

## 1. Problem

Junior lawyers spend hours finding precedents. A practising Mumbai lawyer confirmed that solving the whole problem needs a specialised search engine.

We solve a measurable part of it: **finding the right Supreme Court criminal judgment for a legal issue or a fact pattern, and answering only from it.**

Not claimed: replacing legal research, overruling/treatment tracking, or courts other than the Supreme Court.

## Live Demo & Visual Results

### Web UI Screenshots

- **Hybrid Search & 2024 Concordance** — *Section 103 BNS automatically expands to Section 302 IPC and surfaces `JAYAMMA & ANR v. STATE OF KARNATAKA` (`2021 INSC 287`) with `Ratio/Analysis` and editorial `Headnote` passages.*  
  ![Hybrid Search UI with 2024 Concordance](docs/images/search_ui.png)
- **Out-of-Scope Low-Confidence Refusal** — *An Indian capital-gains tax query scores `0.009 < 0.02`, triggering the refusal gate with zero LLM calls.*  
  ![Out-of-Scope Low-Confidence Refusal](docs/images/oos_refusal.png)
- **Precedent Cards (Below-Gate Retrieval)** — *Judgment cards from the OOS capital-gains tax query showing citation, date, bench strength, author, disposal, extracted statutes, rhetorical role tags, and low-relevance scores (`0.009`, `0.007`).*  
  ![Precedent Cards with Metadata Chips](docs/images/precedent_cards.png)
- **Built-in Evaluation Dashboard** — *Browser-rendered `Hit@k`, `MRR@10` with 95% bootstrap CIs, latency percentiles, and query-type breakdown read from `results.json`.*  
  ![Built-in Evaluation Dashboard](docs/images/evaluation_dashboard.png)

### Evaluation Figures

Generated from the verified metrics below via `scripts/generate_ieee_figures.py` (300 DPI `.png` and vector `.pdf` in `docs/images/`):

- **Synthetic vs. Real-Citation Gap & Query-Type Split** — *`MRR@10` drops from ~`0.56` on synthetic `v2` to ~`0.18` on real court citations (`v3b`), while BM25 leads lexical fact patterns and the reranker leads paraphrased legal issues.*  
  ![Retrieval Gap and Query-Type Breakdown](docs/images/fig_retrieval_gap.png)
- **2024 Statutory Concordance Ablation (ON vs. OFF)** — *Enabling IPC/CrPC/IEA ↔ BNS/BNSS/BSA expansion restores `Hit@10` on `v2` (`0.737 → 0.789`) and delivers a statistically significant `+17.4 pp` gain on `v3b` (`0.304 → 0.478`, 95% CI `[+4.4, +34.8]`).*  
  ![2024 Statutory Concordance Ablation](docs/images/fig_concordance_ablation.png)
- **Expanded Out-of-Scope (OOS) Refusal Calibration** — *Scalar reranker thresholding separates foreign/non-legal queries cleanly (`AUROC 0.962`), whereas near-domain Indian civil law scores up to `0.999` and forces a sharp false-refusal trade-off.*  
  ![Expanded OOS Refusal Calibration](docs/images/fig_oos_calibration.png)

## 2. Data

All Supreme Court of India **criminal** judgments (by case number) from **2018–2025**, taken from the AWS Open Data dataset "Indian Supreme Court Judgments" (CC-BY-4.0).

|                                                |                  |
| ---------------------------------------------- | ---------------- |
| Selected (case number contains CRIMINAL / CRL) | 1,891            |
| Indexed (English PDF available)                | **1,889**        |
| Parent sections / passages                     | 52,101 / 129,707 |

**Verified full-corpus SQLite audit** (`sc_criminal_cpu`: 1,889 judgments / 52,101 parent sections / 129,707 child chunks; `scripts/run_ieee_ablations.py`, commit `0830980`):

- **PDF layouts:** `old_scr`: 1,159 | `escr_2024`: 629 | `escr_2023`: 101.
- **Headnote split:** `details`: 1,870 | `body_marker`: 13 | `none`: 6 (`1,883/1,889` = 99.7%).
- **Author resolution (`author_source`, summing to 1,889):** PDF-derived **1,711** (`pdf_running_header`: 712, `pdf_star`: 317, `pdf_delivered_by`: 289, `pdf_body_signature`: 252, `pdf_order`: 137, `pdf_delivered_by_unmatched`: 4); metadata `coram_star`: 136; `judge_column`: 6; `unknown`: 36.
  - Full-corpus PDF-vs-metadata agreement (`author_pdf_agrees`): 796 agree, 711 disagree, 382 empty/null.
- **Bench composition:** `bench_source`: `coram` 1,875, `declared` 14; `bench_strength`: 1-judge (12), 2-judge (1,509), 3-judge (357), 5-judge (10), 7-judge (1).

**Parent rhetorical role distribution (`n = 52,101` parents):**

| Role             | Count  | %      |
| ---------------- | ------ | ------ |
| Unclassified     | 21,723 | 41.69% |
| Headnote         | 8,611  | 16.53% |
| Submissions      | 5,829  | 11.19% |
| Ratio/Analysis   | 5,724  | 10.99% |
| Facts            | 4,798  | 9.21%  |
| Precedents Cited | 4,152  | 7.97%  |
| Order            | 1,091  | 2.09%  |
| Issues           | 173    | 0.33%  |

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

| Component              | Choice                                                                                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------- |
| Embeddings             | `BAAI/bge-small-en-v1.5` (384-dim, CPU fp32; BGE query instruction on queries only)                            |
| Reranker               | `BAAI/bge-reranker-base` (top 30 passages)                                                                     |
| Authority prior        | Constitution Bench > 3–4 judges > 2 judges > single judge, bounded to ±5% (`AUTHORITY_STRENGTH=0` disables it) |
| Low-confidence refusal | No LLM call if the best relevance is below `MIN_RELEVANCE` (calibrated in §4)                                  |
| Answer LLM / judge     | `openai/gpt-oss-120b` via Groq / Gemini (judge only); every call cached                                        |

Nothing is trained or fine-tuned; all models are pretrained.

## 4. Evaluation

> **Run metadata:** evaluation artifacts were written under `$BENCHMARKS_DIR/{v2,v3a,v3b}/results.json` (commit `f18137f`, timestamp `2026-12-07`, collection `sc_criminal_cpu`: 1,889 judgments / 52,101 parents / 129,707 chunks); additional retrieval-only ablations were written to `$BENCHMARKS_DIR/ieee_ablations.json` (`scripts/run_ieee_ablations.py`, commit `0830980`).

**Benchmark v2** (`scripts/generate_benchmark_v2.py`, seed 42; `n = 150` in-scope queries, `out_of_scope` `n = 5`):

- **legal-issue queries:** 100, written from judgment body sections (never from headnotes)
- **fact-pattern queries:** 50
- **out-of-scope queries:** 5
- **human queries:** a template for 20

Queries are stratified by year, and a leakage filter rejects party names, case numbers, citations and dates.

The ground truth is the target judgment's `doc_id`, and ranking is at judgment level with k = 10. The tables report 95% bootstrap CIs (1,000 resamples).

| Configuration                | Hit@1  | Hit@3  | Hit@5  | Hit@10 | MRR@10 [95% CI]         | nDCG@10 | p50 ms | p95 ms |
| ---------------------------- | ------ | ------ | ------ | ------ | ----------------------- | ------- | ------ | ------ |
| Dense                        | 0.3067 | 0.4533 | 0.5400 | 0.6067 | 0.3971 [0.3254, 0.4651] | 0.4471  | 48.9   | 59.1   |
| BM25                         | 0.5200 | 0.6333 | 0.7133 | 0.7933 | 0.5971 [0.5218, 0.6667] | 0.6434  | 1278.0 | 3082.9 |
| Hybrid RRF                   | 0.4000 | 0.5533 | 0.6600 | 0.7667 | 0.5033 [0.4338, 0.5718] | 0.5660  | 1301.7 | 3101.8 |
| Full funnel                  | 0.4400 | 0.6533 | 0.6933 | 0.8133 | 0.5582 [0.4922, 0.6229] | 0.6191  | 2281.2 | 4630.7 |
| Full without authority prior | 0.4467 | 0.6533 | 0.7000 | 0.8067 | 0.5648 [0.4990, 0.6308] | 0.6228  | 2281.7 | 4621.2 |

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
- **Generation, refusal & answer quality:**
  - **Generated answers:** 20 total (15 in-scope + 5 OOS).
  - **Deterministic `citation_precision`:** `1.0000` over `n = 15` in-scope answers (0 unknown external citations; 15/15 include the verification notice).
  - **OOS refusal on the original 5 v2 OOS prompts:** `2/5` (`0.40`) at the retrieval gate (`MIN_RELEVANCE = 0.02`, no LLM call; best relevance `[0.6881, 0.9465, 0.0088, 0.9424, 0.0166]`) and `4/5` end-to-end (LLM grounding rules refused 2 more; only `OOS-02` on Maharashtra Rent Control was answered).
  - **LLM-as-a-Judge** (`gemini-3.5-flash`, `n = 10` valid answers, 5 precedents each, `passages_shortened = false`): Groundedness `8.3`, Ratio/Obiter `7.9`, Statutory accuracy `9.2`, Reasoning `8.0`.

**Benchmark v3 (held-out citations)** checks retrieval against the Court's own citations:

- **Query:** the court-written issue of an **unseen 2026 judgment**, which is not in the index.
- **Relevant judgments:** the precedents that the 2026 Court itself cited, mapped to our corpus by SCR or neutral citation.
- **Scores are lower bounds:** the labels are incomplete, because relevant judgments the Court did not cite count as misses.
- Construction details are in [docs/data_exploration.md](docs/data_exploration.md).

**Benchmark v3a** (`results/v3a/results.json`, held-out 2026, `n = 13`):

| Configuration                | Hit@1  | Hit@3  | Hit@5  | Hit@10 | MRR@10 [95% CI]         | nDCG@10 | Recall@10 | p50 ms | p95 ms |
| ---------------------------- | ------ | ------ | ------ | ------ | ----------------------- | ------- | --------- | ------ | ------ |
| Dense                        | 0.3077 | 0.3077 | 0.3077 | 0.5385 | 0.3443 [0.1136, 0.5769] | 0.2384  | 0.2885    | 49.1   | 62.9   |
| BM25                         | 0.2308 | 0.3077 | 0.3846 | 0.5385 | 0.3084 [0.1154, 0.5356] | 0.2501  | 0.3590    | 1646.9 | 2929.6 |
| Hybrid RRF                   | 0.1538 | 0.3077 | 0.3077 | 0.4615 | 0.2385 [0.0641, 0.4488] | 0.1991  | 0.3205    | 1641.9 | 2858.9 |
| Full funnel                  | 0.1538 | 0.3077 | 0.3077 | 0.4615 | 0.2564 [0.0769, 0.4744] | 0.2180  | 0.3205    | 3122.5 | 4430.2 |
| Full without authority prior | 0.2308 | 0.3077 | 0.3077 | 0.4615 | 0.2949 [0.1026, 0.5256] | 0.2354  | 0.3205    | 3185.2 | 4559.2 |

**Benchmark v3b** (`results/v3b/results.json`, in-corpus 2023–2025, `--exclude-self`, `n = 150`):

| Configuration                | Hit@1  | Hit@3  | Hit@5  | Hit@10 | MRR@10 [95% CI]         | nDCG@10 | Recall@10 | p50 ms | p95 ms  |
| ---------------------------- | ------ | ------ | ------ | ------ | ----------------------- | ------- | --------- | ------ | ------- |
| Dense                        | 0.1000 | 0.1733 | 0.2600 | 0.3533 | 0.1671 [0.1216, 0.2208] | 0.1690  | 0.2671    | 52.0   | 69.9    |
| BM25                         | 0.0800 | 0.2067 | 0.3067 | 0.3867 | 0.1675 [0.1251, 0.2148] | 0.1828  | 0.2999    | 1499.8 | 10346.8 |
| Hybrid RRF                   | 0.1067 | 0.2000 | 0.2933 | 0.4267 | 0.1874 [0.1423, 0.2416] | 0.1977  | 0.3171    | 1462.0 | 10423.8 |
| Full funnel                  | 0.1133 | 0.2067 | 0.2667 | 0.4067 | 0.1844 [0.1349, 0.2451] | 0.1945  | 0.3206    | 2615.4 | 12098.4 |
| Full without authority prior | 0.1133 | 0.2133 | 0.2667 | 0.4067 | 0.1861 [0.1370, 0.2470] | 0.1959  | 0.3206    | 2658.2 | 12745.1 |

### 2024 Statutory Concordance Ablation (ON vs. OFF)

Retrieval-only ablation via `scripts/run_ieee_ablations.py` (commit `0830980`): mapped IPC/CrPC/Evidence Act sections are rewritten to their exact 2024 BNS/BNSS/BSA equivalents with strict anti-leakage verification, then evaluated under concordance OFF vs. ON (paired bootstrap 95% CI, 1,000 resamples, seed 42).

**v2 (`n = 19` verified BNS/BNSS/BSA rewrites):**

| Condition                    | Hit@1  | Hit@3  | Hit@5  | Hit@10 | MRR@10 [95% CI]         | nDCG@10 |
| ---------------------------- | ------ | ------ | ------ | ------ | ----------------------- | ------- |
| Original old-code (OFF)      | 0.4211 | 0.6842 | 0.7895 | 0.7895 | 0.5561 [0.3631, 0.7246] | 0.6140  |
| Rewritten BNS/BNSS/BSA (OFF) | 0.4737 | 0.5789 | 0.6842 | 0.7368 | 0.5566 [0.3447, 0.7474] | 0.5997  |
| Rewritten BNS/BNSS/BSA (ON)  | 0.4737 | 0.5789 | 0.6842 | 0.7895 | 0.5651 [0.3611, 0.7566] | 0.6179  |

- **Paired delta (ON − OFF, 95% CI):** Hit@10 `+0.0526 [+0.0000, +0.1579]`, MRR@10 `+0.0085 [-0.0015, +0.0250]`, nDCG@10 `+0.0182 [-0.0015, +0.0544]`.

**v3b (`n = 23` verified BNS/BNSS/BSA rewrites, `exclude_self=True`):**

| Condition                    | Hit@1  | Hit@3  | Hit@5  | Hit@10 | MRR@10 [95% CI]         | nDCG@10 |
| ---------------------------- | ------ | ------ | ------ | ------ | ----------------------- | ------- |
| Original old-code (OFF)      | 0.0435 | 0.1304 | 0.1739 | 0.4348 | 0.1285 [0.0473, 0.2343] | 0.1594  |
| Rewritten BNS/BNSS/BSA (OFF) | 0.0870 | 0.1739 | 0.2174 | 0.3043 | 0.1440 [0.0459, 0.2754] | 0.1516  |
| Rewritten BNS/BNSS/BSA (ON)  | 0.0870 | 0.1304 | 0.1739 | 0.4783 | 0.1568 [0.0600, 0.2875] | 0.1786  |

- **Paired delta (ON − OFF, 95% CI):** Hit@10 `+0.1739 [+0.0435, +0.3478]` (statistically significant), MRR@10 `+0.0129 [-0.0149, +0.0396]`, nDCG@10 `+0.0270 [-0.0054, +0.0681]`.

### Expanded Out-of-Scope (OOS) Refusal Calibration (`n = 40` OOS vs. `n = 150` in-scope v2)

Retrieval-only calibration via `scripts/run_ieee_ablations.py` (commit `0830980`), combining the 5 existing v2 OOS prompts with 35 additional prompts across Indian non-criminal law and foreign/non-legal domains against the 150 in-scope v2 `best_relevance` scores.

- **`best_relevance` quartile summary:**

| Subset                         | `n` | `min`    | `p25`    | `median` | `mean`   | `p75`    | `max`    |
| ------------------------------ | --- | -------- | -------- | -------- | -------- | -------- | -------- |
| In-scope (v2)                  | 150 | `0.0199` | `0.6355` | `0.9586` | `0.7629` | `0.9968` | `1.0000` |
| All OOS                        | 40  | `0.0000` | `0.0172` | `0.0665` | `0.2274` | `0.3290` | `0.9986` |
| OOS: Indian civil/non-criminal | 29  | `0.0055` | `0.0330` | `0.0834` | `0.2853` | `0.4422` | `0.9986` |
| OOS: Foreign / non-legal       | 11  | `0.0000` | `0.0003` | `0.0166` | `0.0745` | `0.0619` | `0.4366` |
| Foreign law only               | 6   | `0.0014` | `0.0211` | `0.0619` | `0.1335` | `0.1895` | `0.4366` |
| Non-legal only                 | 5   | `0.0000` | `0.0001` | `0.0002` | `0.0036` | `0.0003` | `0.0174` |

- **Exact AUROC (higher `best_relevance` = in-scope):** In-scope vs. All OOS (`n = 40`): `0.8808` | vs. Indian civil/non-criminal (`n = 29`): `0.8498` | vs. Foreign / non-legal (`n = 11`): `0.9624`.

| Threshold | All OOS refused (`n=40`) | Indian non-criminal refused (`n=29`) | Foreign / non-legal refused (`n=11`) | In-scope false refusal (`n=150`) | In-scope Hit@1 lost (`n=66`) |
| --------- | ------------------------ | ------------------------------------ | ------------------------------------ | -------------------------------- | ---------------------------- |
| `0.02`    | 12/40 (0.3000)           | 5/29 (0.1724)                        | 7/11 (0.6364)                        | 1/150 (0.0067)                   | 0/66 (0.0000)                |
| `0.05`    | 17/40 (0.4250)           | 9/29 (0.3103)                        | 8/11 (0.7273)                        | 4/150 (0.0267)                   | 1/66 (0.0152)                |
| `0.10`    | 24/40 (0.6000)           | 15/29 (0.5172)                       | 9/11 (0.8182)                        | 11/150 (0.0733)                  | 3/66 (0.0455)                |
| `0.15`    | 26/40 (0.6500)           | 17/29 (0.5862)                       | 9/11 (0.8182)                        | 14/150 (0.0933)                  | 4/66 (0.0606)                |
| `0.20`    | 26/40 (0.6500)           | 17/29 (0.5862)                       | 9/11 (0.8182)                        | 18/150 (0.1200)                  | 4/66 (0.0606)                |
| `0.30`    | 30/40 (0.7500)           | 20/29 (0.6897)                       | 10/11 (0.9091)                       | 23/150 (0.1533)                  | 6/66 (0.0909)                |
| `0.50`    | 33/40 (0.8250)           | 22/29 (0.7586)                       | 11/11 (1.0000)                       | 34/150 (0.2267)                  | 10/66 (0.1515)               |
| `0.70`    | 35/40 (0.8750)           | 24/29 (0.8276)                       | 11/11 (1.0000)                       | 44/150 (0.2933)                  | 13/66 (0.1970)               |
| `0.85`    | 36/40 (0.9000)           | 25/29 (0.8621)                       | 11/11 (1.0000)                       | 57/150 (0.3800)                  | 20/66 (0.3030)               |
| `0.90`    | 36/40 (0.9000)           | 25/29 (0.8621)                       | 11/11 (1.0000)                       | 63/150 (0.4200)                  | 25/66 (0.3788)               |

Scalar reranker thresholding cleanly rejects non-legal and foreign-law queries (AUROC `0.9624`), while near-domain Indian civil law drives false positives (scoring up to `0.9986`). Raising the threshold to capture most civil OOS queries therefore creates a sharp trade-off against in-scope false refusals (up to `63/150` and `25/66` Hit@1 lost at `0.90`).

The web UI has an **Evaluation** page that draws these charts in the browser from the same `results.json`.

## 5. Demo

1. **Warm the demo cache:** `python scripts/run_demo_queries.py` runs the five demo queries in [data/demo_queries.json](data/demo_queries.json) and verifies each against the index.
2. **Start the web UI:** `python server.py --port 8000` (serves the FastAPI backend and static frontend at `http://localhost:8000`).

Each judgment appears as one card displaying:
- **metadata chips:** citation, date, bench strength, author (with source), disposal, and extracted statutes
- up to two matched passages with rhetorical role labels
- year and bench-strength filters, per-stage timing breakdown, **LOW CONFIDENCE** and citation-check badges, and official PDF links

## 6. Running It

```bash
python scripts/download_aws_sc.py --years 2018-2025 --criminal-only --workers 8    # PDFs + manifest
python index_corpus.py --collection sc_criminal_cpu                                 # resumable index
python scripts/generate_benchmark_v2.py --collection sc_criminal_cpu                # benchmark v2 queries
python scripts/evaluate_v2.py --collection sc_criminal_cpu                          # results.json / results.md
python scripts/run_ieee_ablations.py --collection sc_criminal_cpu                   # audit, concordance & OOS ablations
python -m unittest discover tests                                                   # unit tests
```

## 7. Limitations

- **Small models:** CPU only (no GPU was available), so only small embedding and reranker models are used.
- **Synthetic queries:** they share vocabulary with their source passages, which favours BM25. The human query set is small.
- **Heuristic tags:** role tags are heuristic (`21,723 / 52,101` parent sections, `41.69%`, are Unclassified across the full corpus). Statute extraction is regex-based.
- **No overruling detection.**
- **Narrow scope:** Supreme Court criminal judgments 2018–2025 only, English only.
- **Answers:** the answer LLM and the judge LLM come from different providers, but both are automated judgments. Always verify citations on the official source.
