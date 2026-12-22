# Plain-English Project & Evaluation Guide

A jargon-free walkthrough of how this project works, what is genuinely new about it, what every score means, and real examples from every test we ran.

---

## 1. What This App Does & What Is Actually New

This app searches **1,889 Supreme Court of India criminal judgments (2018–2025)** on a regular CPU (peaking at **2.29 GB of memory** and taking about **2.3 seconds** per search in our main test). You type a legal question or describe the facts of a case, and it brings back the most relevant past judgments along with the exact passages it matched. It then writes a short answer that is strictly allowed to cite only those retrieved cases, followed by an automatic check to make sure no fake case citations slipped in.

### Four genuinely new engineering findings & contributions

1. **Catching a hidden bug in official Supreme Court metadata:** The official metadata often marked the *presiding* judge (the senior judge sitting first on the bench) instead of the judge who actually *wrote* the opinion. When we checked against the real PDF text, it disagreed in **13 out of 20** inspected cases and **711 times** across the full corpus (796 agreed, 711 disagreed, 382 had no comparison available). Our PDF reader fixed **1,711** opinion authors directly from PDF clues, caught **11** wrong bench counts (where the metadata listed 1 judge but declared 2), handled **3 different PDF layouts** (1,159 old SCR, 101 2023 e-SCR, and 629 2024 e-SCR), and separated editorial summaries ("headnotes") from the court's actual words in **99.7% (1,883 / 1,889)** of cases.
2. **Mistake-proof 2024 criminal-law translator (54 pairs):** On July 1, 2024, India replaced three major criminal laws — IPC, CrPC, and the Evidence Act — with BNS, BNSS, and BSA, changing almost every section number. Our translator converts old numbers to new ones and back across **54 major pairs**, and *only* triggers when the Act name is written out explicitly — so a bare "Section 107" never gets mixed up between two different laws.
3. **Proving why AI-written tests look much easier than real court questions:** When we tested the exact same search system on AI-written practice questions, top ranking scores looked fairly high (around **0.56** on a 0-to-1 ranking scale). When we switched to real questions written by Supreme Court judges asking about older cited cases, scores dropped sharply to about **0.17–0.19** on the large 150-case real-world test (`v3b`) and **0.24–0.34** on the small 13-case unseen 2026 test (`v3a`) — proving that synthetic tests alone make legal search look much easier than it really is.
4. **Mapping exactly where a confidence cutoff ("door bouncer") fails:** Using a single relevance score to block off-topic questions works very well on non-legal topics and foreign law (**0.96** separation grade, where 1.00 is perfect). However, it gets fooled by *Indian civil law* (rent, divorce, property, tax) because those cases use very similar courtroom English — scoring as high as **0.9986** and making it impossible to block them cleanly without also wrongly turning away valid criminal-law questions.

### Honest note on borrowed standard tech

The core search-and-answer pieces are standard, off-the-shelf tools — not newly invented algorithms:
- **Word search (`BM25`):** classic keyword search that rewards exact matching words and section numbers.
- **Meaning search (`bge-small`):** a pretrained compact AI reader that matches similar ideas even when the wording differs.
- **Tie-merger (`RRF`, Reciprocal Rank Fusion):** a standard way to blend two ranked lists based on positions rather than raw scores.
- **Careful reader (`bge-reranker-base`):** a pretrained AI re-scorer that reads the question and each passage together side by side.
- **AI writer & AI grader:** hosted large language models used to draft grounded answers and grade them against the retrieved passages.
- **How text is split ("chunking"):** we group whole paragraphs into big blocks (up to **2,000 characters**), flushing early on headings or transition lines, and then slice each big block into small overlapping reading cards (**800 characters** with **120-character overlap**). We do *not* do full legal-clause graph chunking or automatic cross-reference expansion.

---

## 2. How a Question Travels Through the System

Think of the system as a small team passing a folder from desk to desk:

1. **The Library:** Every PDF is cleaned and organized into **1,889 judgments**, broken into **52,101 big parent sections** (up to 2,000 characters each) and **129,707 small searchable cards** (800 characters each, overlapping by 120 characters so sentences aren't torn apart at the edges).
2. **Optional Law Translator:** If your question names a section with its Act (like "Section 528 BNSS"), the translator appends its old-law twin ("Section 482 CrPC") so older judgments aren't missed.
3. **Two Search Scouts (60 + 60):** One scout does **keyword search** (`BM25`, exact words and section numbers) and pulls its top **60** cards. The second scout does **meaning search** (`bge-small`, similar legal ideas) and pulls its top **60** cards.
4. **The Tie-Merger (`RRF`):** A fair blender combines both scouts' lists into one ranking, rewarding cards that show up high on *both* lists.
5. **The Careful Reader (Top 30):** A closer-reading AI (`bge-reranker-base`) reads your question side by side with the top **30** merged cards and assigns each a **relevance score from 0.0 (unrelated) to 1.0 (spot-on)**.
6. **The Bigger-Bench Tie-Breaker:** In Indian law, larger benches carry more weight. We apply a tiny, bounded **±5% nudge** favoring 5-judge Constitution Benches and 3-judge benches over 2-judge or single-judge rulings — enough to break close ties without overpowering relevance. Results are then grouped so each case appears once (keeping up to its best **2** cards).
7. **The Door Bouncer (`MIN_RELEVANCE` cutoff):** If the very best relevance score is below the cutoff (set to **0.02** in our server benchmark run), the system stops early without calling the AI writer and says there isn't enough precedent.
8. **The Writer (`gpt-oss-120b`):** If the question gets past the bouncer, the writer reads up to **2 passages** (about **1,500 characters** around each match) per top case and writes an answer that may only cite those numbered precedents.
9. **The Fake-Case Checker (`citation_check.py`):** A simple rule-based checker (no AI involved) scans the finished answer to verify every `[Precedent N]` tag exists and no unprovided Supreme Court, SCR, SCC, AIR, or Cri LJ citations were made up.

---

## 3. What Every Score Means (Plain-English Cheat Sheet)

| Metric | Plain-English Meaning | Everyday Example |
|---|---|---|
| **Hit@1 / Hit@10** | Did the right judgment show up at **#1**, or anywhere in the **top 10**? | `Hit@10 = 0.8133` means the right case was in the top 10 about **81 times out of 100**. |
| **MRR@10** *(Mean Reciprocal Rank)* | How high up the top 10 did the *first* right case land? (1st = 1.00, 2nd = 0.50, 5th = 0.20, missing = 0.00, averaged across all questions.) | `MRR@10 = 0.56` means on average the right case shows up around **#2**. |
| **nDCG@10** *(Ranking Quality)* | Like MRR, but also gives extra credit when *multiple* right cases (not just the first one) are placed near the top. | Higher is better; `0.62` means good results are clustered near the top rather than buried at #9–#10. |
| **Recall@10** | When a real judgment cited several older cases, what *fraction* of them made it into our top 10? | If a case cited 4 precedents and we found 2 in the top 10, `Recall@10 = 0.50`. |
| **95% Confidence Range** *(Bootstrap CI)* | The wiggle room around a score from repeating the test with resampled questions (1,000 times). If two systems' ranges overlap heavily, the difference might just be luck. | `0.56 [0.49, 0.62]` means the true average is very likely between **0.49 and 0.62**. |
| **p50 / p95 Speed** | `p50` is the **typical** wait time (half of searches are faster); `p95` is the **slow-day** wait time (only 5% of searches are slower). | `p50 = 2,281 ms` (~2.3 sec typical), `p95 = 4,631 ms` (~4.6 sec slow query). |
| **Relevance Score & Cutoff** | The careful reader's 0.0–1.0 guess at whether a passage matches. Anything below the cutoff (`MIN_RELEVANCE`) gets refused before the writer runs. | Score `0.95` = very strong match; score `0.009` = unrelated, blocked at the door. |
| **AUROC** *(Separation Grade)* | How reliably the relevance score tells **good in-scope** questions apart from **wrong-topic** questions (`0.50` = coin flip, `1.00` = perfect). | `0.96` on foreign/non-legal = almost always cleanly separated; `0.85` on Indian civil = much noisier. |
| **Citation Precision** | Out of all case citations the AI writer put in its answer, how many were genuinely from the retrieved cases? | `1.0000` (100%) means zero invented or outside case citations. |
| **AI Judge (/10)** | A separate AI reviewer (`gemini-3.5-flash`) grades each answer from 0 to 10 on staying faithful to the text, separating binding rulings from side remarks, citing the right law, and sound reasoning. | `9.2 / 10` on Statutory Accuracy means almost every law section was right and dated properly. |

---

## 4. Every Test Explained With 2 Real Examples Each

### Test 1 — Easy AI-Written Legal Questions (`v2` Legal Issue)
- **What it tests:** **100** legal-principle questions generated by an AI from the *body* of Supreme Court judgments (never from editorial summaries).
- **Headline result:** The **Full funnel** scored **MRR@10 = 0.5315**, clearly beating plain keyword search (`BM25 = 0.4691`) because abstract legal questions use different words from the judgment text.
- **Example 1 — `LQ-001`:**
  > *"Can a legal services authority be directed to provide video conferencing between a criminal defence counsel and an accused lodged in jail under legal aid provisions?"*
  - Target case: **Imtiyaz Ramzan Khan v. State of Maharashtra**.
- **Example 2 — `LQ-002`:**
  > *"When can an Indian court permit a minor child to be taken to a foreign country and defer custody and financial obligations to the competent courts of that foreign jurisdiction?"*
  - Target case: **Mrs. Kanika Goel v. State of Delhi**.

### Test 2 — Easy AI-Written Story Questions (`v2` Fact Pattern)
- **What it tests:** **50** mini case-fact stories written from judgment facts sections, with names and dates stripped out.
- **Headline result:** Plain keyword search (`BM25`) scored **MRR@10 = 0.8531** vs. Hybrid merging **0.5977**, because these rewritten stories still share many exact factual words (like "whisky bottle" or "haystack") with the source judgment.
- **Example 1 — `FQ-001`:**
  > *"The accused is charged under Sections 22 and 29 of the NDPS Act for possession of narcotics. The trial court has proceeded to trial, and the accused applied for anticipatory bail under Section 438 of the Cr.P.C. The High Court rejected the application..."*
  - Target case: **Satpal Singh v. State of Punjab**.
- **Example 2 — `FQ-002`:**
  > *"The accused is charged with murder. The deceased was last seen with the accused, and they together visited a liquor shop where a whisky bottle was purchased. The body was later recovered from a haystack with bleeding injuries; the accused's fingerprints..."*
  - Target case: **Gorusu Nagaraju v. State of Andhra Pradesh**.

### Test 3 — Hard Real-World Unseen 2026 Cases (`v3a`)
- **What it tests:** **13** brand-new 2026 Supreme Court judgments that are *never* put in the index. We use the Court's own "Issue for Consideration" question and check if we retrieve the older 2018–2025 precedents the Court itself cited.
- **Headline result:** Much harder than synthetic questions — **MRR@10** lands in **0.2385–0.3443** (Full funnel **0.2564**, Dense **0.3443**, BM25 **0.3084**), with wide uncertainty because there are only 13 cases.
- **Example 1 — `V3A-001`:**
  > *"Whether the conviction of the appellant solely on the basis of circumstantial evidence ought to be interfered with since the chain of circumstances is not complete and the appellant be given the benefit of doubt; whether the appellant’s statement u/s. 313..."*
  - **2** older cited target cases in our index.
- **Example 2 — `V3A-002`:**
  > *"Issue arose whether the appellant-promoter and non-executive Chairman of a group entity, entitled to bail in a money laundering case when there has been long period of incarceration and the trial has not even commenced."*
  - **4** older cited target cases in our index.

### Test 4 — Hard Real-World 2023–2025 Court Questions (`v3b`)
- **What it tests:** **150** real court-written "Issue for Consideration" questions from our own 2023–2025 judgments — **with the source judgment itself hidden** from the rankings so the app can't cheat by matching the question to its own case.
- **Headline result:** All five search setups cluster tightly at **MRR@10 ≈ 0.17–0.19** (Dense **0.1671**, BM25 **0.1675**, Hybrid **0.1874**, Full funnel **0.1844**). Real precedent search is genuinely hard.
- **Example 1 — `V3B-001`:**
  > *"Whether the High Court was justified in setting aside the order passed by the trial court whereunder, the trial court rejected the application filed by the complainant u/s. 216/319 CrPC seeking the summoning of, and the impleadment of the appellants as accused..."*
  - **1** cited target case.
- **Example 2 — `V3B-002`:**
  > *"The appellants herein have preferred appeal against their conviction. Appellant-W was convicted by the Trial Court for offence punishable u/s. 392 r/w. s. 397 IPC and appellant-A was convicted u/s. 392 r/w. s. 397 IPC and s. 25(1) of the Arms Act..."*
  - **1** cited target case.

### Test 5 — 2024 Old-Law vs. New-Law Translator ON/OFF Test
- **What it tests:** We took real questions containing old IPC / CrPC / Evidence Act section numbers (`v2`: **19** questions; `v3b`: **23** questions), replaced them with their exact 2024 BNS / BNSS / BSA equivalents (leaving zero old numbers behind), and compared searching with the translator **OFF** vs. **ON**.
- **Headline result:** Turning the translator **ON** jumped **Hit@10** on `v3b` by **+17.39 percentage points** (from **30.43%** to **47.83%**, a statistically clear win) and improved `v2` Hit@10 from **73.68%** to **78.95%**.
- **Example 1 — `LQ-013` (`IPC 302 → BNS 103`):**
  > *"Is a dying declaration admissible and sufficient to convict under Section 103 BNS when eye-witnesses turn hostile?"*
  - Translator **OFF:** missed completely (outside the top 10).
  - Translator **ON:** automatically added `Section 302 IPC` and recovered the case at **Rank 8**.
- **Example 2 — `V3B-018` (`CrPC 482 → BNSS 528`):**
  > *"Whether the High Court was justified in dismissing the petitions filed under Section 528 BNSS for quashing of criminal proceedings."*
  - Translator **OFF:** missed completely.
  - Translator **ON:** added `Section 482 CrPC` and recovered the case at **Rank 8**.

### Test 6 — Wrong-Topic "Know When to Say No" Test
- **What it tests:** **40** out-of-scope questions (Indian civil law, foreign law, and non-legal everyday questions) tested against our **150** real in-scope criminal questions.
- **Headline result:** Separation grade (**AUROC**) is **0.8808** overall, **0.9624** on foreign/non-legal topics (easy to spot), and **0.8498** on Indian civil law (hard to separate without blocking valid criminal questions).
- **Indian civil (hard to block):**
  - **`OOS-01`:** *"What is the limitation period for filing a suit for specific performance of an agreement to sell immovable property?"* — Relevance **0.6881** (slipped past the `0.02` bouncer, but caught by the AI writer's own strict prompt rules).
  - **`OOS-02`:** *"Can a landlord evict a tenant for non-payment of rent under the Maharashtra Rent Control Act?"* — Relevance **0.9465** (fooled *both* the bouncer and the AI writer).
- **Foreign law:**
  - **`OOS-05`:** *"Under United States federal law, when does qualified immunity protect a police officer from a civil rights suit?"* — Relevance **0.0166** (cleanly blocked right at the door).
  - **`OOS-X26`:** *"Under the United States Fourth Amendment, when does the inevitable discovery exception allow admission of unlawfully seized evidence?"* — Relevance **0.4366** (shows even foreign criminal phrasing can fool a generic AI reader).

### Test 7 — Final Written Answers & AI Grading
- **What it tests:** **20** generated answers (**15** in-scope + **5** original out-of-scope). On the 15 in-scope answers, our fake-case checker found **100% valid citations (`1.0000`)** and **0** invented external citations. **10** answers were graded by Gemini (`gemini-3.5-flash`), averaging **8.3** Groundedness, **7.9** Ratio/Obiter distinction, **9.2** Statutory Accuracy, and **8.0** Reasoning (out of 10).
- **Example 1 — `LQ-001` (video conferencing for jail defence counsel):**
  - Scored **10 / 10** across all four checks — accurately cited mandatory legal-aid directions without mixing them up.
- **Example 2 — `LQ-002` (taking a minor child abroad in custody cases):**
  - Scored **9** Groundedness, **7** Ratio/Obiter, **10** Statutory Accuracy, **9** Reasoning — the AI grader specifically caught that the answer accidentally placed a lawyer's argument ("submission") from Precedent 5 under the binding court ruling ("Ratio Decidendi").

---

## 5. What Our Tests Do NOT Check Yet (Honest Blind Spots)

- **Quote-twisting vs. fake cases:** Our automatic checker verifies that cited cases exist in the retrieved list, *not* whether the AI subtly paraphrased or twisted a sentence inside a passage.
- **Overruled older law:** The system does not know if an older judgment from 2018–2025 was later overruled, modified, or distinguished by a newer bench.
- **No practising-lawyer test set yet:** Our human-written query template is still unfilled, and only **10** answers were graded by an AI judge rather than lawyers.
- **Limited law translator:** The 2024 translator covers **54** major pairs and only fires when the Act name is explicitly written out (like "Section 482 CrPC", not bare "Section 482").
- **Untested real-world messiness:** It has not been stress-tested on spelling typos, Hindi or regional-language legal terms, or multi-step legal research chains spanning several connected cases.
