# FINAL_CHANGES: last round of changes before the demo

Project name from now on: **CaseCompass: Precedent Retrieval System for Indian Law**.
The college report is final and cannot be edited, so the repo must agree with it (same name, same numbers, same team roles).

Work through the parts in order. Commit and push after each part, with a clear message.
The PC runs nothing heavy: write code here, push, and give me the exact server commands to pull, test and restart.

## Hard rules (apply to every part)

1. **No invented numbers.** Every number in the README must come from the "Verified results" section below, which were produced by our scripts on the server and match the report. If a number is not there, do not write it.
2. **No compute/hardware disclosure** anywhere in tracked files: no GPU, CPU-only, cores, RAM, DGX, MIG, B200, server specs, peak memory, throughput. Describe models and methods only.
3. **No secrets.** Never print, log or commit `.env` values or API keys.
4. Plain, formal, simple English.
5. Do not change retrieval, ranking or evaluation logic. The evaluated system must stay exactly as reported.

---

## Part 1: Clickable source links (new feature, no re-indexing)

Every passage already stores `source_path` (the PDF path used at indexing, e.g. `.../year=2019/<name>_EN.pdf`). The official PDF is public in the AWS Open Data bucket at
`https://indian-supreme-court-judgments.s3.amazonaws.com/data/pdf/year=YYYY/english/<name>_EN.pdf`
(the same `S3_BASE` and key format as `scripts/download_aws_sc.py`).

1. Add a small helper in `src/` (reuse `S3_BASE` / `s3_key` logic, do not duplicate the format string) that turns a `source_path` into that URL. Return `""` if the year or file name cannot be parsed. Handle both `/` and `\` separators.
2. `server.py` → `judgment_card()`: add `"pdf_url"`.
3. `web/app.js` → `renderResults()`:
   - the case title becomes a link to `pdf_url` (`target="_blank" rel="noopener"`), only if `pdf_url` is not empty;
   - add an "Open official PDF" button on each card;
   - give each card `id="judgment-<rank>"`.
4. `web/app.js` → answer rendering:
   - every `[Precedent N]` (also "Precedents 1 and 3", "1, 2") becomes a link that scrolls to `#judgment-N`;
   - under the answer, add a **Sources** list: one line per cited precedent with number, case title, citation and an "Open PDF" link.
   - First confirm in `src/rag_pipeline.py` that Precedent N in `build_context()` is the same judgment as result rank N returned by `/api/search`. If the order can differ, return an explicit precedent-number → doc_id map from the API and use it.
5. Add unit tests for the URL helper (normal path, Windows path, missing year, empty input) and for `judgment_card()` including `pdf_url`.
6. Style the new link and button in `web/style.css` to match the existing chips.

## Part 2: Rename to CaseCompass in the app

- `web/index.html`: `<title>` and `<h1>` → "CaseCompass", with the subtitle "Precedent Retrieval System for Indian Law".
- `server.py`: docstring, FastAPI title and argparse description → CaseCompass.
- Keep the footer disclaimer: academic research prototype, not legal advice.
- Do not rename Python modules, collections or file paths (the index on the server must keep working).

## Part 3: Repo hygiene

- `CLAUDE.md` contains server and hardware details. Stop tracking it: `git rm --cached CLAUDE.md`, add `CLAUDE.md` to `.gitignore`, keep the local file.
- Remove hardware mentions (rule 2) from `docs/DATA_CARD.md`, `docs/data_exploration.md` and `docs/phase0_audit.md`. Change wording only, not findings or counts.
- Tell me (do not do it) that the old commits still contain `CLAUDE.md`, so I can decide whether that matters.

## Part 4: Final README.md (replace the current one completely)

Remove every TODO. Use Mermaid for diagrams. Sections, in this order:

1. **Title and one-line description**: "CaseCompass: Precedent Retrieval System for Indian Law". Badge-free. One short paragraph: what a user types, what comes back (ranked judgments, matched passages, grounded answer, citation check, link to the official PDF). State: academic B.Tech major project, RCOEM Nagpur, 2026–27; not legal advice.
2. **Problem**: junior lawyers spend hours finding precedents; keyword search misses paraphrases; dense search finds the topic not the case; LLMs invent citations; the 1 July 2024 change IPC/CrPC/IEA → BNS/BNSS/BSA. Scope: Supreme Court criminal judgments 2018–2025, English.
3. **Objectives**: the six objectives (pipeline; hybrid retrieval + filters + concordance; reranker + bounded bench prior + one result per judgment; grounded answers + citation check + refusal; three benchmarks with CIs and ablation; documenting metadata quality issues).
4. **Data** (provenance must be explicit): source dataset and links, licence CC-BY-4.0, selection rule (case number contains CRIMINAL or CRL), the counts table, metadata fields used, fields derived, and a link to `docs/DATA_CARD.md`. Mention the 77 unseen 2026 judgments used only as a test set and that an earlier Kaggle prototype corpus was discarded.
5. **Architecture**: keep the existing Mermaid flowchart (update labels to CaseCompass, remove any hardware wording) and add the link-to-PDF step at the end.
6. **Method**: chunking (parent 2,000 / child 800 / overlap 120, 8 role tags, deterministic IDs); concordance (54 pairs: 23 IPC–BNS, 21 CrPC–BNSS, 10 IEA–BSA); dense top 60 + BM25 top 60; RRF with k = 60; cross-encoder on top 30; authority prior `a = 1 + clamp(α·ln w, −0.05, +0.05)`, α = 0.1, w = 1.25 / 1.15 / 1.05 / 1.0; judgment grouping (max passage score, ≤ 2 passages); refusal if best score < MIN_RELEVANCE = 0.02; grounded answer citing only [Precedent N]; deterministic citation checker. Models table: bge-small-en-v1.5 (384-d, query instruction on queries only), bge-reranker-base, openai/gpt-oss-120b via Groq (answers), Gemini (judge only). Nothing is trained.
7. **Evaluation**: benchmarks v2 / v3a / v3b explained in 2–3 lines each, metrics, then all tables from "Verified results". Add the honest reading: BM25 best MRR on v2 and significantly better than Hybrid; Full funnel best Hit@10; on v3b no significant differences; the prior has no measurable effect on relevance, by design.
8. **Demo / web interface**: what a card shows (chips, passages with roles, filters, timing line, LOW CONFIDENCE and citation-check badges, the new PDF links and Sources list), and the Evaluation page.
9. **How to run**: `.env` keys (names only, from `.env.example`), install, and the command order: `scripts/download_aws_sc.py`, `index_corpus.py`, `scripts/generate_benchmark_v2.py`, `scripts/evaluate_v2.py`, `scripts/build_citation_benchmark.py` (v3a/v3b; check its real flags in the file), `python -m unittest discover tests`, `python server.py --port 8000`. Use the real flags from the scripts; do not invent flags. Do not state a test count.
10. **Repository structure**: table of `src/` modules and `scripts/` with one line each (input → output).
11. **Limitations**: compact pretrained models; synthetic-query lexical bias; incomplete citation labels; heuristic role tags (about 47% Unclassified in a test index) and regex statutes; no overruling detection; Supreme Court criminal 2018–2025 only; SCC/AIR citations not mapped; free-tier LLM rate limits limited the number of judged answers; one out-of-scope query (rent control) answered instead of refused; PDF links open the judgment, not the exact page.
12. **Future work**: larger embedding models (BGE-M3, zembed-1) and InLegalBERT; bm25s for lower latency; rerank the union of BM25 and dense candidates; section-aware ranking and a learned role classifier; overruling graph; High Court data; SCC/AIR mapping; lawyer-written queries; Qdrant; query rewriting for fact patterns; page-level PDF links.
13. **Team**: the table in "Team roles" below, Pratik Mulay first. Guide: Prof. Sruthi Nair.
14. **References**: the 25 references below, IEEE style, same numbering. Cite them in the README text with [n] where the report does (BM25 [2], DPR [3], BGE [4], BEIR [5], RRF [6], cross-encoder [7], RAG [8], AILA [9], nDCG [16], bootstrap [17], LLM judge [18], dataset [25]).
15. **Disclaimer and licence**: academic prototype, not legal advice, verify every citation on the official source; data CC-BY-4.0 from the AWS Open Data registry.

### Verified results (the only numbers allowed)

**Data and index**
- Supreme Court judgments 2018–2025 in the metadata: 6,676
- Criminal by case number: 1,891; civil cases that only mention "criminal" (excluded): 82; PDFs missing on S3 (404): 2
- Downloaded and indexed: 1,889 PDFs (564.8 MB), 0 indexing failures
- Passages (ChromaDB and BM25): 129,707; parent sections (SQLite): 52,101
- Per year (selected): 2018 185, 2019 264, 2020 132, 2021 196, 2022 244, 2023 250, 2024 273, 2025 347 (total 1,891)
- Headnote split: 1,870 details / 13 body marker / 6 none (99.7%)
- Author source: PDF 1,711 / metadata 136 / unknown 36
- Author-marker check: in 13 of 20 checked judgments the PDF author differed from the metadata `*` judge (the `*` usually marks the presiding judge)
- Disposition in PDF agrees with metadata: 1,667 of 1,690 (98.6%)
- Judgments with at least one statute section found: 1,751 of 1,889 (most frequent: IPC 302, IPC 34, CrPC 482)

**Benchmark v2** (150 in-scope queries + 5 out-of-scope; judgment level, k = 10; 95% bootstrap CI, 1,000 resamples, seed 42)

| Configuration | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 [95% CI] | nDCG@10 | p50 ms |
|---|---|---|---|---|---|---|---|
| Dense | 0.300 | 0.447 | 0.533 | 0.600 | 0.389 [0.319, 0.460] | 0.440 | 50 |
| BM25 | 0.513 | 0.627 | 0.707 | 0.793 | 0.591 [0.517, 0.659] | 0.639 | 1,220 |
| Hybrid RRF | 0.393 | 0.547 | 0.653 | 0.760 | 0.497 [0.427, 0.566] | 0.559 | 1,224 |
| Full funnel | 0.427 | 0.640 | 0.687 | 0.813 | 0.546 [0.480, 0.614] | 0.610 | 2,204 |
| Full without authority prior | 0.433 | 0.640 | 0.693 | 0.807 | 0.554 [0.487, 0.619] | 0.614 | 2,151 |

- By query type: legal-issue queries Hit@5 / MRR@10: Full funnel 0.69 / 0.525, BM25 0.63 / 0.469. Fact-pattern queries: BM25 0.86 / 0.836.
- A repeated run gave identical results.

**Paired differences in MRR@10 (95% CI)**

| Comparison | v2 | v3b |
|---|---|---|
| Hybrid − Dense | +0.107 [+0.065, +0.152] (significant) | +0.020 [−0.015, +0.057] |
| Full − Hybrid | +0.050 [−0.014, +0.114] | −0.003 [−0.039, +0.032] |
| Hybrid − BM25 | −0.095 [−0.157, −0.039] (significant) | +0.020 [−0.018, +0.058] |
| Prior (with − without) | −0.008 [−0.021, +0.004] | −0.002 [−0.005, +0.000] |

**Citation benchmarks** (labels = precedents the Court itself cited; judgment level, k = 10)

| Benchmark | Configuration | Hit@5 | Hit@10 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| v3a (13, unseen 2026) | Dense | 0.308 | 0.538 | 0.288 | 0.344 |
| | BM25 | 0.385 | 0.538 | 0.359 | 0.308 |
| | Hybrid RRF | 0.308 | 0.462 | 0.321 | 0.238 |
| | Full funnel | 0.308 | 0.462 | 0.321 | 0.256 |
| | Full without prior | 0.308 | 0.462 | 0.321 | 0.295 |
| v3b (150, in-corpus 2023–25) | Dense | 0.260 | 0.353 | 0.267 | 0.167 |
| | BM25 | 0.307 | 0.387 | 0.300 | 0.168 |
| | Hybrid RRF | 0.293 | 0.427 | 0.317 | 0.187 |
| | Full funnel | 0.267 | 0.407 | 0.321 | 0.184 |
| | Full without prior | 0.267 | 0.407 | 0.321 | 0.186 |

**Answer quality**
- Citation precision (deterministic check): 1.00 on 20 answers
- Out-of-scope refusal: 4 of 5 (OOS-02, rent control, was answered)
- Gemini judge, 10 legal-issue answers, 0–10 (answers scoring ≥ 9): statutory accuracy 9.2 (8/10), groundedness 8.3 (7/10), reasoning 8.0 (6/10), ratio vs obiter 7.9 (5/10). Weakest: LQ-003, LQ-006, LQ-009. Single-judge estimate.

**AILA 2019 context (not comparable: different corpus and queries)**: track BM25 baseline MAP ≈ 0.126, RR ≈ 0.20; another team MAP 0.149, RR 0.288.

**Earlier prototype (superseded, not comparable)**: 400 judgments of 2025 from Kaggle, embedding model zembed-1, 40 synthetic queries.

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Naive Dense | 0.325 | 0.375 | 0.450 | 0.369 |
| BM25 | 0.775 | 0.875 | 0.925 | 0.832 |
| Hybrid RRF | 0.425 | 0.750 | 0.875 | 0.587 |
| Full funnel | 0.775 | 0.950 | 1.000 | 0.861 |

### Team roles (use exactly; Pratik Mulay first)

| Student | Roll no. | Role |
|---|---|---|
| Pratik Mulay | 70 | Lexical retrieval and metadata: parsing of the official metadata (case number, Coram, bench strength, author marker), the BM25 keyword index and search, and Reciprocal Rank Fusion of the dense and BM25 results. |
| Aditya Kayasth | 8 | Core backend: embedding generation (bge-small-en-v1.5) and the end-to-end RAG pipeline, including cross-encoder reranking, the bench-strength authority prior, judgment grouping and LLM answer generation with the provider chain and response cache. |
| Devang Choudhary | 40 | Data processing and database: PDF text extraction and cleaning, hierarchical parent/child chunking with role tags, and the storage layer (SQLite tables and the ChromaDB vector store); statutory concordance (IPC–BNS, CrPC–BNSS, IEA–BSA). |
| Janhavi Welekar | 53 | Data collection and evaluation: download of judgments and metadata from the AWS Open Data registry, criminal-case selection and manifest, benchmark creation (v2, v3a, v3b), evaluation runs and the deterministic citation checker. |
| Usha Sahu | 57 | Frontend: browser interface (search page, judgment cards, year and bench filters, confidence and citation badges, evaluation page) and its connection to the FastAPI endpoints. |

### References (IEEE, keep this numbering)

[1] Government of India, "The Constitution of India," Art. 141; "The Bharatiya Nyaya Sanhita, 2023" (Act 45 of 2023); "The Bharatiya Nagarik Suraksha Sanhita, 2023" (Act 46 of 2023); "The Bharatiya Sakshya Adhiniyam, 2023" (Act 47 of 2023).
[2] S. Robertson and H. Zaragoza, "The probabilistic relevance framework: BM25 and beyond," Found. Trends Inf. Retr., vol. 3, no. 4, pp. 333–389, 2009.
[3] V. Karpukhin et al., "Dense passage retrieval for open-domain question answering," in Proc. EMNLP, 2020, pp. 6769–6781.
[4] S. Xiao, Z. Liu, P. Zhang, and N. Muennighoff, "C-Pack: Packaged resources to advance general Chinese embedding," arXiv:2309.07597, 2023.
[5] N. Thakur, N. Reimers, A. Rücklé, A. Srivastava, and I. Gurevych, "BEIR: A heterogeneous benchmark for zero-shot evaluation of information retrieval models," in Proc. NeurIPS Datasets and Benchmarks Track, 2021.
[6] G. V. Cormack, C. L. A. Clarke, and S. Büttcher, "Reciprocal rank fusion outperforms Condorcet and individual rank learning methods," in Proc. ACM SIGIR, 2009, pp. 758–759.
[7] R. Nogueira and K. Cho, "Passage re-ranking with BERT," arXiv:1901.04085, 2019.
[8] P. Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks," in Proc. NeurIPS, 2020.
[9] P. Bhattacharya et al., "Overview of the FIRE 2019 AILA track: Artificial intelligence for legal assistance," in FIRE 2019 Working Notes, CEUR-WS, vol. 2517, 2019.
[10] S. Paul, A. Mandal, P. Goyal, and S. Ghosh, "Pre-trained language models for the legal domain: A case study on Indian law," in Proc. ICAIL, 2023.
[11] A. Joshi et al., "IL-TUR: Benchmark for Indian legal text understanding and reasoning," in Proc. ACL, 2024.
[12] P. Kalamkar et al., "Corpus for automatic structuring of legal documents," in Proc. LREC, 2022.
[13] M. Dahl, V. Magesh, M. Suzgun, and D. E. Ho, "Large legal fictions: Profiling legal hallucinations in large language models," J. Legal Analysis, vol. 16, no. 1, 2024.
[14] V. Magesh, F. Surani, M. Dahl, M. Suzgun, C. D. Manning, and D. E. Ho, "Hallucination-free? Assessing the reliability of leading AI legal research tools," arXiv:2405.20362, 2024.
[15] L. Bonifacio, H. Abonizio, M. Fadaee, and R. Nogueira, "InPars: Data augmentation for information retrieval using large language models," arXiv:2202.05144, 2022.
[16] K. Järvelin and J. Kekäläinen, "Cumulated gain-based evaluation of IR techniques," ACM Trans. Inf. Syst., vol. 20, no. 4, pp. 422–446, 2002.
[17] B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.
[18] L. Zheng et al., "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in Proc. NeurIPS Datasets and Benchmarks Track, 2023.
[19] S. K. Nigam, B. D. Patnaik, S. Mishra, A. V. Thomas, N. Shallum, K. Ghosh, and A. Bhattacharya, "NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system," in Proc. IJCNLP-AACL, Mumbai, India, Dec. 2025, pp. 1709–1726.
[20] S. Paul, D. Ghumare, P. Goyal, S. Ghosh, and A. Modi, "IL-PCSR: Legal corpus for prior case and statute retrieval," in Proc. EMNLP, Suzhou, China, Nov. 2025, pp. 14588–14611.
[21] R. Goel, S. P. Kumar, A. Agrawal, D. Poddar, P. Narang, and D. Kumar, "Domain-partitioned hybrid RAG for legal reasoning: Toward modular and explainable legal AI for India," arXiv:2602.23371, 2025.
[22] R. Arulanandam and N. de Silva, "Section-weighted hybrid approach for legal case retrieval," arXiv:2606.03138, Jun. 2026.
[23] A.-R. Butler and U. Butler, "Legal RAG Bench: An end-to-end benchmark for legal RAG," arXiv:2603.01710, Mar. 2026.
[24] S. Das, S. Abualhaija, and D. Bianculli, "Fine-grained claim-level RAG benchmark for law," arXiv:2605.21071, May 2026.
[25] "Indian Supreme Court Judgments," Registry of Open Data on AWS. [Online]. Available: https://registry.opendata.aws/indian-supreme-court-judgments/ (source repository: github.com/vanga/indian-supreme-court-judgments). Accessed: Nov. 2026.

---

## Part 5: Hand-off to me (the server)

When all parts are pushed, give me, one step at a time:
1. The command to pull on the server.
2. The command to run the unit tests, and what a pass looks like.
3. The commands to restart the web server (stop the old process first).
4. A curl command that calls `/api/search` with the D1 demo query and prints the first card's `case_title` and `pdf_url`, so I can open the link and check it is the right judgment.

Wait for my output after each step before giving the next.